"""Step 14c: the agent loop.

An agent is a model that asks for tools in a loop. Each round:

    1 ASK       send the messages and the tool menu to the model
    2 DECIDE    a plain reply is the final answer; tool requests mean "look something up first"
    3 ACT       run each requested tool through the ToolBox (checked, read-only)
    4 OBSERVE   add the results to the messages, then go round again

Everything that keeps this safe lives here, not in the model:

    max_steps              the loop is bounded, so a confused model cannot run (and bill) forever
    repeat detection       the same search twice gets an error, not a second search
    error limit            several failed rounds in a row end the loop
    token budget, timeout  checked before every model call
    no evidence, no answer an answer is only ever built from passages the tools returned

When a limit ends the loop, the model gets one last call with tools switched off, so it still
answers from what it found (or says it found nothing). The model itself is injected as a plain
function, so the tests drive this loop with scripted replies and no network.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from rag_lab.agent.prompt import AGENT_SYSTEM_PROMPT, WRAP_UP_MESSAGE
from rag_lab.agent.tools import Evidence, ToolBox
from rag_lab.llm.answer import NO_SOURCES_TEXT, Answer, build_answer, no_sources_answer
from rag_lab.prompts import Prompt, SourceRef

log = logging.getLogger("rag_lab.agent")

DEFAULT_MAX_STEPS = 5
MAX_STEPS_CEILING = 8


# ---------------------------------------------------------------- the model's side of the conversation
@dataclass(frozen=True)
class ToolCall:
    """One tool the model asked for. ``arguments`` is the raw JSON text, exactly as the model wrote it."""
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ModelReply:
    """What the model returned: a final text, tool requests, or (rarely) both."""
    content: str | None
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str = "stop"          # stop | tool_calls | length | content_filter
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    refused: bool = False


# (messages, tools, tool_choice) -> reply. ``tool_choice``: "auto", "required" or "none".
AgentModel = Callable[[list[dict[str, Any]], list[dict[str, Any]], str], ModelReply]


# ---------------------------------------------------------------- limits and results
@dataclass(frozen=True)
class AgentLimits:
    max_steps: int = DEFAULT_MAX_STEPS            # model rounds that may ask for tools
    max_calls_per_step: int = 4                   # tool requests run per round; extra ones get an error reply
    max_total_tokens: int = 40_000                # input + output over the whole run
    timeout_s: float = 90.0                       # wall-clock for the whole run
    max_consecutive_errors: int = 3               # rounds in a row where every tool request failed
    require_search_first: bool = True             # the first round must use a tool

    def __post_init__(self) -> None:
        if not 1 <= self.max_steps <= MAX_STEPS_CEILING:
            raise ValueError(f"max_steps must be between 1 and {MAX_STEPS_CEILING}")
        if self.max_calls_per_step < 1 or self.max_consecutive_errors < 1:
            raise ValueError("max_calls_per_step and max_consecutive_errors must be at least 1")
        if self.max_total_tokens < 1 or self.timeout_s <= 0:
            raise ValueError("max_total_tokens and timeout_s must be positive")


@dataclass(frozen=True)
class Step:
    """One line of the trace: what the agent did in one round, for the page and for debugging."""
    number: int
    kind: str                       # "tool" (it searched) | "answer" (final reply) | "wrap-up" (forced last answer)
    tool: str | None
    arguments: dict[str, Any]
    summary: str                    # e.g. "2 passages (1 new)", "no relevant results", "error: ..."
    is_error: bool
    passages: int
    seconds: float
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class AgentResult:
    answer: Answer
    steps: tuple[Step, ...]
    evidence: tuple[Evidence, ...]
    stopped: str                    # answered | step_limit | token_budget | timeout | errors
    llm_calls: int
    tool_calls: int
    seconds: float


@dataclass
class _Tally:
    """Running totals for one run."""
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    model: str | None = None

    def add(self, reply: ModelReply) -> None:
        self.input_tokens += reply.input_tokens
        self.output_tokens += reply.output_tokens
        self.llm_calls += 1
        self.model = reply.model or self.model

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


# ---------------------------------------------------------------- the loop
def run_agent(
    question: str,
    model: AgentModel,
    toolbox: ToolBox,
    limits: AgentLimits = AgentLimits(),
    *,
    clock: Callable[[], float] = time.monotonic,
) -> AgentResult:
    """Answer ``question`` by letting ``model`` use ``toolbox`` until it can answer or a limit is reached.

    Errors raised by the model call itself (network, bad key, no credit) are not hidden: they
    propagate, so the caller can log them and show a generic message.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must not be empty")

    started = clock()
    tools = toolbox.definitions()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]
    tally = _Tally()
    steps: list[Step] = []
    seen: set[str] = set()                 # searches already run, to refuse exact repeats
    tool_calls = 0
    errors_in_a_row = 0
    stopped = "step_limit"

    for number in range(1, limits.max_steps + 1):
        over = _over_budget(tally, limits, clock() - started)
        if over:
            stopped = over
            break

        choice = "required" if number == 1 and limits.require_search_first else "auto"
        t0 = clock()
        reply = model(messages, tools, choice)
        tally.add(reply)

        if not reply.tool_calls:                                       # the model answered
            steps.append(Step(number, "answer", None, {}, "final answer", False, 0, clock() - t0, reply.input_tokens, reply.output_tokens))
            return _finish(reply, toolbox, steps, tally, "answered", tool_calls, clock() - started)

        calls = _with_ids(reply.tool_calls, number)
        messages.append(_assistant_message(reply, calls))
        outputs = []
        for index, call in enumerate(calls):
            if index >= limits.max_calls_per_step:
                content = f"error: too many tool requests in one step. Only the first {limits.max_calls_per_step} were run; ask for the rest in your next step."
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
                continue
            out = toolbox.run(call.name, call.arguments)
            tool_calls += 1
            if not out.is_error:                                       # an exact repeat is refused, not run twice
                key = json.dumps([out.tool, sorted(_normalised(out.arguments).items())])
                if key in seen:
                    out = replace(out, content="error: you already ran this exact search and its results are above. "
                                               "Use different words, another source, or answer now.", is_error=True, evidence=(), scores=())
                seen.add(key)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": out.content})
            outputs.append(out)

        for out in outputs:
            steps.append(_tool_step(number, out, clock() - t0, reply, first=out is outputs[0]))
        errors_in_a_row = errors_in_a_row + 1 if outputs and all(o.is_error for o in outputs) else 0
        if errors_in_a_row >= limits.max_consecutive_errors:
            stopped = "errors"
            break

    return _wrap_up(model, tools, messages, toolbox, steps, tally, stopped, tool_calls, clock() - started, clock)


def _over_budget(tally: _Tally, limits: AgentLimits, elapsed: float) -> str | None:
    if tally.total >= limits.max_total_tokens:
        return "token_budget"
    if elapsed >= limits.timeout_s:
        return "timeout"
    return None


def _normalised(arguments: dict[str, Any]) -> dict[str, str]:
    """Search words in a comparable form, so "Run tests" and "run  tests " count as the same search."""
    return {k: " ".join(str(v).casefold().split()) for k, v in arguments.items()}


def _with_ids(calls: Sequence[ToolCall], step: int) -> list[ToolCall]:
    """Every request needs a unique id (the result is matched to it). Some providers omit or repeat them."""
    used: set[str] = set()
    fixed = []
    for i, call in enumerate(calls):
        cid = call.id if call.id and call.id not in used else f"call_{step}_{i}"
        used.add(cid)
        fixed.append(replace(call, id=cid))
    return fixed


def _assistant_message(reply: ModelReply, calls: Sequence[ToolCall]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": reply.content,
        "tool_calls": [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}} for c in calls],
    }


def _tool_step(number: int, out, seconds: float, reply: ModelReply, first: bool) -> Step:
    if out.is_error:
        summary = out.content[:160]
    elif out.evidence:
        summary = f"{len(out.evidence)} passage(s)"
    elif out.tool == "list_sources":
        summary = "listed the sources"
    else:
        summary = "no relevant results"
    # a round's model tokens are shown once, on its first tool line
    return Step(number, "tool", out.tool, dict(out.arguments), summary, out.is_error, len(out.evidence), seconds,
                reply.input_tokens if first else 0, reply.output_tokens if first else 0)


def _wrap_up(model, tools, messages, toolbox, steps, tally, stopped, tool_calls, elapsed_so_far, clock) -> AgentResult:
    """A limit ended the loop. Ask once more, with tools off, for an answer from what was found."""
    started = clock()
    if not toolbox.evidence:
        steps.append(Step(len(steps) + 1, "wrap-up", None, {}, f"stopped ({stopped}) with nothing found", False, 0, 0.0, 0, 0))
        return AgentResult(_unknown(tally), tuple(steps), (), stopped, tally.llm_calls, tool_calls, elapsed_so_far)
    messages.append({"role": "user", "content": WRAP_UP_MESSAGE})
    reply = model(messages, tools, "none")
    tally.add(reply)
    steps.append(Step(len(steps) + 1, "wrap-up", None, {}, f"stopped ({stopped}); answered from what was found", False, 0,
                      clock() - started, reply.input_tokens, reply.output_tokens))
    return _finish(reply, toolbox, steps, tally, stopped, tool_calls, elapsed_so_far + (clock() - started))


def _unknown(tally: _Tally) -> Answer:
    """The honest "nothing found" answer, with the real token use (a model was called, unlike the no-search path)."""
    base = no_sources_answer()
    return replace(base, called_model=tally.llm_calls > 0, model=tally.model,
                   input_tokens=tally.input_tokens, output_tokens=tally.output_tokens)


def _finish(reply: ModelReply, toolbox: ToolBox, steps, tally: _Tally, stopped: str, tool_calls: int, seconds: float) -> AgentResult:
    """Turn the model's final text into an ``Answer``. No evidence means no answer, whatever the model wrote."""
    evidence = tuple(toolbox.evidence)
    text = (reply.content or "").strip()
    if not evidence or (not text and not reply.refused):
        answer = _unknown(tally)
    else:
        refs = tuple(SourceRef(number=e.number, chunk_id=e.chunk_id, doc_id=e.doc_id) for e in evidence)
        prompt = Prompt(system=AGENT_SYSTEM_PROMPT, user="", sources=refs, dropped=0)
        answer = build_answer(
            prompt, text, refused=reply.refused or reply.finish_reason == "content_filter",
            truncated=reply.finish_reason == "length", model=tally.model,
            input_tokens=tally.input_tokens, output_tokens=tally.output_tokens,
        )
    return AgentResult(answer, tuple(steps), evidence, stopped, tally.llm_calls, tool_calls, seconds)
