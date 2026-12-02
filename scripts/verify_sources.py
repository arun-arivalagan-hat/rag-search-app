"""Check that every source's content really comes back from the running app.

    python scripts/verify_sources.py                          # the app on http://127.0.0.1:8000
    python scripts/verify_sources.py --url http://127.0.0.1:8001

It reads data/eval/source_checks.json: for each source a few questions whose answers exist only
in that source. A check passes when a result from the expected source (containing the expected
phrase, if one is given) is in the top results. Questions that should find nothing must return nothing.
Exit code 1 if any check fails, so it also works in CI.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

CHECKS = Path(__file__).resolve().parents[1] / "data" / "eval" / "source_checks.json"


def call(base: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="where the app is running")
    parser.add_argument("--k", type=int, default=3, help="how many top results to look at")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    plan = json.loads(CHECKS.read_text(encoding="utf-8"))

    try:
        listing = call(base, "/api/sources")
    except (urllib.error.URLError, OSError) as exc:
        print(f"Could not reach {base} ({exc}). Is the app running? Restart it so it picks up the latest code.")
        return 2

    print(f"The app at {base} holds {listing['total_documents']} documents from these sources:")
    present = {}
    for s in listing["sources"]:
        present[s["name"]] = s
        state = f"{s['documents']} docs, {s['chunks']} chunks" if s["synced"] else "NOT SYNCED (run scripts/sync_sources.py)"
        print(f"   {s['name']:12} {s['type']:11} {state}")

    failures = 0
    print(f"\nQuestions that should come from a specific source (top {args.k}, hybrid search)")
    for check in plan["checks"]:
        name, kind, phrase = check["source_name"], check["source_type"], check.get("expect_phrase")
        label = f"{kind} · {name}"
        if name not in present or not present[name]["synced"]:
            print(f"   FAIL  [{label}] source is not in the index")
            failures += 1
            continue
        results = call(base, "/api/search", {"question": check["query"], "method": "hybrid", "k": args.k})["results"]
        hit = next((r for r in results if r["source_name"] == name and (not phrase or phrase.casefold() in r["text"].casefold())), None)
        if hit:
            print(f"   PASS  [{label}] {check['query'][:58]!r}  -> #{hit['rank']} {hit['source']}")
        else:
            failures += 1
            got = ", ".join(f"{r['source_name']}" for r in results) or "no results"
            print(f"   FAIL  [{label}] {check['query'][:58]!r}  -> got: {got}" + (f" (expected phrase {phrase!r})" if phrase else ""))

    print("\nQuestions that should find nothing")
    for query in plan.get("should_find_nothing", []):
        results = call(base, "/api/search", {"question": query, "method": "hybrid", "k": args.k})["results"]
        if results:
            failures += 1
            print(f"   FAIL  {query!r} returned {len(results)} result(s)")
        else:
            print(f"   PASS  {query!r} -> nothing relevant")

    print(f"\n{'ALL CHECKS PASSED' if not failures else str(failures) + ' CHECK(S) FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
