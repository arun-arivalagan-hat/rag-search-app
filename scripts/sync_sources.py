"""Fetch the external sources listed in data/sources.json and save them to the cache.

    python scripts/sync_sources.py                 # sync every source
    python scripts/sync_sources.py --only docs     # just the source named "docs"
    python scripts/sync_sources.py --dry-run       # fetch and list, write nothing (use this to check a new source)
    python scripts/sync_sources.py --list          # show what is configured, fetch nothing

Then restart the API: it reads the cache, so it needs no Node, Docker, network or token at start-up.
Run it again whenever the sources change (or put it on a schedule). Exit code 1 if any source failed.
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from rag_lab.config import get_settings
from rag_lab.sources import ConfigError, DocumentCache, launch_for, load_sources, sync_sources
from rag_lab.sources.mcp_client import open_mcp
from rag_lab.utils import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", action="append", default=[], metavar="NAME", help="sync only this source (repeatable)")
    parser.add_argument("--dry-run", action="store_true", help="fetch and report, but do not write the cache")
    parser.add_argument("--list", action="store_true", help="list the configured sources and exit")
    args = parser.parse_args()

    settings = get_settings()                       # also loads .env, so tokens are in the environment
    configure_logging(settings.data_dir.parent / "logs")
    try:
        sources = load_sources(settings.sources_config)
    except ConfigError as exc:
        print(f"Config error in {settings.sources_config.name}: {exc}")
        return 2
    if not sources:
        print(f"No sources configured. Copy data/sources.example.json to {settings.sources_config} and edit it.")
        return 0

    cache = DocumentCache(settings.sources_cache_dir)
    if args.list:
        for c in sources:
            print(f"  {c.name:16} {c.source.source_type:11} cached: {len(cache.load(c.name))} documents")
        return 0

    log_dir = settings.data_dir.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / "mcp_servers.log", "a", encoding="utf-8") as server_log:      # the servers' own chatter goes here

        def open_caller(configured):                # called per source, so a missing token only breaks that source
            return open_mcp(launch_for(configured), errlog=server_log)

        try:
            outcomes = asyncio.run(sync_sources(sources, open_caller, cache, only=args.only, dry_run=args.dry_run))
        except ValueError as exc:
            print(exc)
            return 2

    print(f"\n{'DRY RUN: nothing was written' if args.dry_run else 'Cache: ' + str(settings.sources_cache_dir)}")
    print(f"   {'source':16} {'type':11} {'result':8} {'docs':>5} {'failed':>7} {'kept':>5} {'secs':>6}")
    for report, documents in outcomes:
        print(f"   {report.name:16} {report.source_type:11} {'ok' if report.ok else 'FAILED':8} {report.documents:5} "
              f"{report.failed_items:7} {report.kept_from_cache:5} {report.seconds:6.1f}")
        if report.error:
            print(f"      -> {report.error}")
        if args.dry_run:
            for d in documents[:15]:
                print(f"      {d.doc_id}  ({len(d.text)} chars)  {d.metadata.get('title', '')[:50]}")
            if len(documents) > 15:
                print(f"      ... and {len(documents) - 15} more")
    return 0 if all(r.ok for r, _ in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
