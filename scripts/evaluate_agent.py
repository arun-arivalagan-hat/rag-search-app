"""Measure the agent against the labelled questions in data/eval/source_checks.json.

    python scripts/evaluate_agent.py              # every question, 3 runs each
    python scripts/evaluate_agent.py --runs 5
    python scripts/evaluate_agent.py --only my-repo

Costs real model calls (several per question per run), so start with --runs 1 --only <source>.
It also runs the plain search (no agent) on the same questions, so you can see whether the agent helps.
"""

from __future__ import annotations

import argparse
import logging

from rag_lab.agent import AgentLimits, ToolBox, make_agent_model, run_agent
from rag_lab.agent.evaluation import found_expected, load_checks, score_check, score_nothing, summarise
from rag_lab.api.service import build_service
from rag_lab.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=3, help="times each question is asked (the agent's choices vary)")
    parser.add_argument("--only", help="only questions whose expected source has this name")
    args = parser.parse_args()
    logging.disable(logging.WARNING)

    settings = get_settings()
    label, model = make_agent_model(settings)
    service = build_service(settings)
    checks, nothing = load_checks(settings.eval_dir / "source_checks.json")
    if args.only:
        checks = [c for c in checks if c.source_name == args.only]
        nothing = []

    print(f"agent model: {label}   runs per question: {args.runs}\n")
    print(f"{'expected source':14} {'plain search':>12} {'agent found':>12} {'first pick':>10} {'steps':>6} {'tokens':>7}   question")
    all_scores = []
    for check in checks:
        plain = found_expected(check, [_FakeEvidence(r.chunk) for r in service.search(check.query, "hybrid", 3)])
        scores = [score_check(check, run_agent(check.query, model, ToolBox(service), AgentLimits())) for _ in range(args.runs)]
        all_scores += scores
        s = summarise(scores)
        print(f"{check.source_name:14} {'yes' if plain else 'NO':>12} {s['ok']:>11.0%} {s['first_right']:>10.0%} {s['llm_calls']:>6.1f} {s['tokens']:>7.0f}   {check.query[:48]}")

    junk = []
    for query in nothing:
        scores = [score_nothing(query, run_agent(query, model, ToolBox(service), AgentLimits())) for _ in range(args.runs)]
        junk += scores
        print(f"{'(nothing)':14} {'':>12} {summarise(scores)['ok']:>11.0%} {'':>10} {summarise(scores)['llm_calls']:>6.1f} {summarise(scores)['tokens']:>7.0f}   {query[:48]}")

    total = summarise(all_scores)
    print(f"\nAGENT, {total['runs']} runs on {len(checks)} questions: found the right passage {total['ok']:.0%}, "
          f"first search on the right source {total['first_right']:.0%} (on a wrong source {total['first_wrong']:.0%})")
    print(f"cost of flexibility: {total['llm_calls']:.1f} model calls, {total['searches']:.1f} searches, {total['tokens']:.0f} tokens, {total['seconds']:.1f} s per question")
    if junk:
        print(f"questions that must find nothing: honest \"I don't know\" in {summarise(junk)['ok']:.0%} of {len(junk)} runs")


class _FakeEvidence:
    """Gives a plain search hit the two attributes ``found_expected`` reads."""

    def __init__(self, chunk):
        self.source_name = str(chunk.metadata.get("source_name") or "local")
        self.text = chunk.text


if __name__ == "__main__":
    main()
