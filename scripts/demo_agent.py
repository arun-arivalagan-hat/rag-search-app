"""Ask the agent a question and print every step it took. Calls the real model (a few cents at most).

    python scripts/demo_agent.py "How much sunlight do tomato plants need?"
    python scripts/demo_agent.py "Compare what my notes and my repo say about testing" --max-steps 6
"""

from __future__ import annotations

import argparse
import logging

from rag_lab.agent import AgentLimits, ToolBox, make_agent_model, run_agent
from rag_lab.api.service import build_service
from rag_lab.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--max-steps", type=int, default=5)
    args = parser.parse_args()
    logging.disable(logging.WARNING)

    settings = get_settings()
    label, model = make_agent_model(settings)
    service = build_service(settings)
    print(f"model: {label}   store: {service.store.label}   chunks: {len(service.chunks)}\n")

    for question in args.questions:
        result = run_agent(question, model, ToolBox(service), AgentLimits(max_steps=args.max_steps))
        print("=" * 78)
        print("Q:", question)
        for step in result.steps:
            what = f"{step.tool}({_args(step.arguments)})" if step.tool else step.kind
            flag = " !" if step.is_error else ""
            print(f"  step {step.number}: {what} -> {step.summary}{flag}   [{step.seconds:.1f}s, {step.input_tokens}+{step.output_tokens} tok]")
        a = result.answer
        print(f"A: {a.text}")
        print(f"   cited: {[(c.number, c.doc_id) for c in a.cited]}  unknown={a.unknown}  stopped={result.stopped}")
        print(f"   {result.llm_calls} model call(s), {result.tool_calls} search(es), {a.input_tokens}+{a.output_tokens} tokens, {result.seconds:.1f}s\n")


def _args(arguments: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in arguments.items())


if __name__ == "__main__":
    main()
