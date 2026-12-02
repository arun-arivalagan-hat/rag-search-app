"""Step 14g: measure the agent, don't just watch it.

An agent can look right in a demo and still route badly, and its choices vary from run to run. So we
ask each labelled question several times and count. The labels are the ones the page checks use
(``data/eval/source_checks.json``): each question names the source whose passage must be found, and
some questions must find nothing at all.

Scores (all plain counts, no model needed to compute them):

    found      the answer's evidence includes a passage from the expected source (and the phrase, if given)
    first      the agent's FIRST search already targeted the expected source
               ("right"), searched everything ("all"), or searched another source ("wrong")
    nothing    for questions that must find nothing: the agent said it did not know
    steps      model rounds used, tokens and seconds: the price of being flexible
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from rag_lab.agent.loop import AgentResult


@dataclass(frozen=True)
class RoutingCheck:
    source_name: str
    query: str
    expect_phrase: str | None = None


@dataclass(frozen=True)
class RunScore:
    query: str
    expected: str | None            # None for "must find nothing" questions
    ok: bool                        # found the expected passage / correctly found nothing
    first: str                      # right | all | wrong | none
    searches: int
    llm_calls: int
    tokens: int
    seconds: float
    stopped: str


def load_checks(path: Path) -> tuple[list[RoutingCheck], list[str]]:
    """Read the labelled questions: the routing checks and the questions that must find nothing."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    checks = [RoutingCheck(c["source_name"], c["query"], c.get("expect_phrase")) for c in data.get("checks", [])]
    return checks, list(data.get("should_find_nothing", []))


def _first_choice(result: AgentResult, expected: str | None) -> str:
    for step in result.steps:
        if step.tool == "search_source":
            return "right" if expected is not None and step.arguments.get("source") == expected else "wrong"
        if step.tool == "search_all":
            return "all"
    return "none"


def found_expected(check: RoutingCheck, evidence: Sequence) -> bool:
    """Did the evidence include a passage from the expected source (containing the phrase, if one is set)?"""
    phrase = check.expect_phrase.casefold() if check.expect_phrase else None
    return any(e.source_name == check.source_name and (phrase is None or phrase in e.text.casefold()) for e in evidence)


def score_check(check: RoutingCheck, result: AgentResult) -> RunScore:
    return RunScore(
        query=check.query, expected=check.source_name, ok=found_expected(check, result.evidence),
        first=_first_choice(result, check.source_name), searches=result.tool_calls, llm_calls=result.llm_calls,
        tokens=result.answer.input_tokens + result.answer.output_tokens, seconds=result.seconds, stopped=result.stopped,
    )


def score_nothing(query: str, result: AgentResult) -> RunScore:
    """A question the sources cannot answer: success is an honest "I don't know" (and no invented citations)."""
    ok = result.answer.unknown and not result.answer.cited
    return RunScore(
        query=query, expected=None, ok=ok, first=_first_choice(result, None), searches=result.tool_calls,
        llm_calls=result.llm_calls, tokens=result.answer.input_tokens + result.answer.output_tokens,
        seconds=result.seconds, stopped=result.stopped,
    )


def summarise(scores: Sequence[RunScore]) -> dict[str, float]:
    """Averages over a set of runs (empty input gives zeros)."""
    if not scores:
        return {"runs": 0, "ok": 0.0, "first_right": 0.0, "first_wrong": 0.0, "searches": 0.0, "llm_calls": 0.0, "tokens": 0.0, "seconds": 0.0}
    n = len(scores)
    return {
        "runs": n,
        "ok": sum(s.ok for s in scores) / n,
        "first_right": sum(s.first == "right" for s in scores) / n,
        "first_wrong": sum(s.first == "wrong" for s in scores) / n,
        "searches": mean(s.searches for s in scores),
        "llm_calls": mean(s.llm_calls for s in scores),
        "tokens": mean(s.tokens for s in scores),
        "seconds": mean(s.seconds for s in scores),
    }
