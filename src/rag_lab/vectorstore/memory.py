"""Step 11b: the original in-memory vector store (a NumPy matrix) behind the new interface.

Nothing is saved to disk, so everything is embedded again on every launch. It stays because it
is the simplest correct version: tests use it, and the evaluation compares Qdrant against it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from rag_lab.embeddings.index import nearest
from rag_lab.types import Chunk
from rag_lab.vectorstore.base import Filters, VectorHit, chunk_payload, normalise_filters, payload_matches


class MemoryStore:
    label = "memory"

    def __init__(self) -> None:
        self._vectors: dict[str, np.ndarray] = {}
        self._payloads: dict[str, dict] = {}
        self._matrix: np.ndarray | None = None      # rebuilt lazily after any change
        self._ids: list[str] = []

    def count(self) -> int:
        return len(self._vectors)

    def fingerprints(self) -> dict[str, str]:
        return {cid: p["fingerprint"] for cid, p in self._payloads.items()}

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray, fingerprints: Sequence[str]) -> None:
        if not (len(chunks) == len(vectors) == len(fingerprints)):
            raise ValueError("chunks, vectors and fingerprints must have the same length")
        for chunk, vector, fp in zip(chunks, vectors, fingerprints):
            self._vectors[chunk.chunk_id] = np.asarray(vector, dtype=np.float32)
            self._payloads[chunk.chunk_id] = chunk_payload(chunk, fp)
        self._matrix = None

    def delete(self, chunk_ids: Sequence[str]) -> None:
        for cid in chunk_ids:
            self._vectors.pop(cid, None)
            self._payloads.pop(cid, None)
        self._matrix = None

    def search(self, vector: np.ndarray, k: int, filters: Filters | None = None) -> list[VectorHit]:
        if k < 1:
            raise ValueError("k must be at least 1")
        wanted = normalise_filters(filters)
        if self._matrix is None:
            self._ids = list(self._vectors)
            self._matrix = np.vstack([self._vectors[i] for i in self._ids]) if self._ids else np.empty((0, 0), np.float32)
        if not self._ids:
            return []
        rows = [r for r, cid in enumerate(self._ids) if payload_matches(self._payloads[cid], wanted)]
        if not rows:
            return []
        subset = self._matrix[rows]
        return [VectorHit(self._ids[rows[i]], score) for i, score in nearest(np.asarray(vector, np.float32), subset, k=k)]
