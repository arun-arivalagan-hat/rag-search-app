"""Step 13i: sync: fetch every configured source and save the result to the cache.

Rules that make it safe to run on a schedule:

* Sources are independent: one failing source never stops the others.
* A source that fails completely leaves its previous cache untouched.
* A source that reads most items but fails on a few keeps the previous copy of just those items
  (otherwise a hiccup would delete them from search the next time the server starts).
* ``dry_run`` fetches and reports but writes nothing.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass

from rag_lab.sources.base import SourceResult, ToolCaller
from rag_lab.sources.cache import CacheError, DocumentCache
from rag_lab.sources.mcp_client import describe
from rag_lab.sources.registry import ConfiguredSource
from rag_lab.types import Document

log = logging.getLogger("rag_lab.sources")

OpenCaller = Callable[[ConfiguredSource], AbstractAsyncContextManager[ToolCaller]]
SOURCE_TIMEOUT_S = 300.0


@dataclass(frozen=True)
class SourceReport:
    name: str
    source_type: str
    ok: bool
    documents: int = 0               # documents now in the cache for this source
    failed_items: int = 0            # items that could not be read this time
    kept_from_cache: int = 0         # of those, how many were carried over from the previous sync
    seconds: float = 0.0
    error: str | None = None


def _is_failed(doc_id: str, failed: Sequence[str]) -> bool:
    """A document counts as failed if its id equals a failed id or sits under a failed folder id."""
    return any(doc_id == f or doc_id.startswith(f + "/") for f in failed)


def merge_with_previous(result: SourceResult, previous: Sequence[Document]) -> tuple[list[Document], int]:
    """New documents, plus the previous copy of every item that failed this time."""
    fresh = {d.doc_id for d in result.documents}
    kept = [d for d in previous if d.doc_id not in fresh and _is_failed(d.doc_id, result.failed)]
    return list(result.documents) + kept, len(kept)


async def sync_one(
    configured: ConfiguredSource, open_caller: OpenCaller, cache: DocumentCache, *, dry_run: bool = False,
    timeout_s: float = SOURCE_TIMEOUT_S,
) -> tuple[SourceReport, list[Document]]:
    name, kind = configured.name, configured.source.source_type
    started = time.perf_counter()
    try:
        async with open_caller(configured) as caller:
            result = await asyncio.wait_for(configured.source.load(caller), timeout_s)
    except Exception as exc:                                 # one bad source must not stop the rest
        log.warning("source '%s' failed: %s", name, describe(exc))
        return SourceReport(name, kind, False, seconds=time.perf_counter() - started, error=describe(exc)), []
    try:
        previous = cache.load(name)
    except CacheError:
        previous = []                                        # a damaged old cache is simply replaced
    documents, kept = merge_with_previous(result, previous)
    if not documents:
        log.warning("source '%s' returned no documents", name)
    if not dry_run:
        cache.save(name, kind, documents)
    report = SourceReport(name, kind, True, len(documents), len(result.failed), kept, time.perf_counter() - started)
    return report, documents


async def sync_sources(
    configured: Sequence[ConfiguredSource], open_caller: OpenCaller, cache: DocumentCache, *,
    only: Sequence[str] = (), dry_run: bool = False, timeout_s: float = SOURCE_TIMEOUT_S,
) -> list[tuple[SourceReport, list[Document]]]:
    """Sync the chosen sources one after another (a few child processes at a time, not dozens)."""
    known = {c.name for c in configured}
    missing = set(only) - known
    if missing:
        raise ValueError(f"unknown source(s) {sorted(missing)}; configured: {sorted(known)}")
    chosen = [c for c in configured if not only or c.name in only]
    return [await sync_one(c, open_caller, cache, dry_run=dry_run, timeout_s=timeout_s) for c in chosen]
