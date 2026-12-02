"""Step 11d: bring a vector store up to date with the current chunks, embedding only what changed.

Before: every launch embedded every chunk (the slow part). Now each chunk gets a fingerprint
(its text + the embedding model). A chunk whose fingerprint is already stored keeps its stored
vector, a new or changed chunk is embedded, and a stored chunk that no longer exists is deleted.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rag_lab.types import Chunk
from rag_lab.vectorstore.base import VectorStore, fingerprint

EMBED_BATCH = 64


@dataclass(frozen=True)
class SyncReport:
    added: int          # chunks that were not stored before
    updated: int        # chunks whose text or embedding model changed
    removed: int        # stored chunks that no longer exist
    unchanged: int      # chunks whose stored vector was reused (no model call)

    @property
    def embedded(self) -> int:
        return self.added + self.updated


def sync_store(store: VectorStore, chunks: Sequence[Chunk], embedder: Any) -> SyncReport:
    """Make ``store`` hold exactly ``chunks``. Chunk ids must be unique."""
    if len({c.chunk_id for c in chunks}) != len(chunks):
        raise ValueError("chunk ids must be unique")
    model = getattr(embedder, "model_name", type(embedder).__name__)
    wanted = {c.chunk_id: fingerprint(c.text, model) for c in chunks}
    stored = store.fingerprints()

    todo = [c for c in chunks if stored.get(c.chunk_id) != wanted[c.chunk_id]]
    stale = [cid for cid in stored if cid not in wanted]
    for start in range(0, len(todo), EMBED_BATCH):
        batch = todo[start : start + EMBED_BATCH]
        vectors = embedder.embed_texts([c.text for c in batch], normalize=True)
        store.upsert(batch, vectors, [wanted[c.chunk_id] for c in batch])
    if stale:
        store.delete(stale)

    added = sum(1 for c in todo if c.chunk_id not in stored)
    return SyncReport(added=added, updated=len(todo) - added, removed=len(stale), unchanged=len(chunks) - len(todo))
