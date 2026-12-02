"""Step 11a: the one interface every vector store follows.

The rest of the app only talks to ``VectorStore``. Today there are two implementations: the
NumPy matrix we started with (``MemoryStore``) and Qdrant (``QdrantStore``). Because both obey the
same interface, the same tests and the same evaluation run against both, and switching is one
setting (``VECTOR_STORE``).

A stored item is a "point": an id, a vector, and a payload (the chunk's text and metadata).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from rag_lab.types import Chunk

# Payload fields a search may filter on (the API only accepts these; Qdrant indexes them).
FILTER_FIELDS = ("doc_id", "source", "file_type", "topic", "level", "source_type", "source_name")
Filters = Mapping[str, "str | Sequence[str]"]


@dataclass(frozen=True)
class VectorHit:
    """One nearest-neighbour result: which chunk, and its cosine similarity to the query."""

    chunk_id: str
    score: float


class VectorStore(Protocol):
    """What the app needs from any vector storage."""

    label: str                       # shown in /api/health, for example "qdrant:rag_chunks"

    def count(self) -> int:
        """How many points are stored."""

    def fingerprints(self) -> dict[str, str]:
        """``chunk_id -> fingerprint`` for everything stored (used to find what changed)."""

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray, fingerprints: Sequence[str]) -> None:
        """Insert chunks, or overwrite them if their id is already stored."""

    def delete(self, chunk_ids: Sequence[str]) -> None:
        """Remove points by chunk id. Unknown ids are ignored."""

    def search(self, vector: np.ndarray, k: int, filters: Filters | None = None) -> list[VectorHit]:
        """The ``k`` most similar chunks, best first, optionally only those matching ``filters``."""


def fingerprint(text: str, embedding_model: str) -> str:
    """A short id for "this text, embedded by this model".

    If the text OR the embedding model changes, the fingerprint changes, and the chunk is
    embedded again. If neither changes, the stored vector is reused (no model call).
    """
    return hashlib.sha256(f"{embedding_model}\0{text}".encode()).hexdigest()[:16]


def chunk_payload(chunk: Chunk, fingerprint_value: str) -> dict[str, Any]:
    """The data stored next to a vector: readable fields plus the chunk's simple metadata."""
    payload: dict[str, Any] = {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "text": chunk.text,
        "start_char": chunk.start_char,
        "end_char": chunk.end_char,
        "fingerprint": fingerprint_value,
    }
    for key, value in chunk.metadata.items():
        if key not in payload and isinstance(value, (str, int, float, bool)):   # skip lists and nested data
            payload[key] = value
    return payload


def normalise_filters(filters: Filters | None) -> dict[str, list[str]]:
    """Check filter names and turn every value into a list: ``{"source": "a.md"}`` -> ``{"source": ["a.md"]}``."""
    clean: dict[str, list[str]] = {}
    for name, value in (filters or {}).items():
        if name not in FILTER_FIELDS:
            raise ValueError(f"cannot filter on {name!r}; allowed: {list(FILTER_FIELDS)}")
        values = [value] if isinstance(value, str) else list(value)
        if not values:
            raise ValueError(f"filter {name!r} needs at least one value")
        clean[name] = [str(v) for v in values]
    return clean


def payload_matches(payload: Mapping[str, Any], filters: Mapping[str, list[str]]) -> bool:
    """True when the payload satisfies every filter (AND between fields, OR between a field's values)."""
    return all(str(payload.get(name)) in values for name, values in filters.items())


def chunk_matches(chunk: Chunk, filters: Mapping[str, list[str]]) -> bool:
    """``payload_matches`` for a ``Chunk`` (used by keyword search, which has no database)."""
    return payload_matches(chunk_payload(chunk, ""), filters)
