"""Step 11c: store the chunk vectors in Qdrant, a vector database.

Words you will meet here:

* collection: one named table of points. We use one, ``rag_chunks``.
* point: one chunk = an id, its 384-number vector, and a payload.
* payload: the data stored next to the vector (text, doc_id, source, ...). Filters use it.
* HNSW index: a layered "map" over the vectors so a search visits a few hundred points instead
  of all of them. It is approximate (ANN): it can, rarely, miss the true best match.
* payload index: an extra index on a payload field so a filter on it stays fast.

The client can talk to a Qdrant server (``QDRANT_URL``) or run Qdrant inside this process and
save to a folder (local mode, no Docker needed). Local mode compares every vector, so it is exact
but has no HNSW; the HNSW index only exists on a real server.
"""

from __future__ import annotations

import uuid
import warnings
from collections.abc import Sequence

import numpy as np
from qdrant_client import QdrantClient, models

from rag_lab.types import Chunk
from rag_lab.vectorstore.base import FILTER_FIELDS, Filters, VectorHit, chunk_payload, normalise_filters

DEFAULT_COLLECTION = "rag_chunks"
HNSW_M = 16                  # links per point: more = better recall, more memory
HNSW_EF_CONSTRUCT = 128      # how carefully the index is built: more = better recall, slower build
SEARCH_HNSW_EF = 128         # how widely one search looks: more = better recall, slower search
BATCH_SIZE = 128
_NAMESPACE = uuid.UUID("6f1c2d8e-5b0a-4c53-9a77-3d2f4e1b8c90")   # fixed, so ids are the same on every run


def point_id(chunk_id: str) -> str:
    """Qdrant ids must be integers or UUIDs, so ``mars::0`` becomes a UUID derived from it.
    The readable chunk id is kept in the payload."""
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


class QdrantStore:
    def __init__(self, client: QdrantClient, collection: str = DEFAULT_COLLECTION) -> None:
        self.client = client
        self.collection = collection
        self.label = f"qdrant:{collection}"

    # ------------------------------------------------ collection
    def _exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def _ensure_collection(self, dimension: int) -> None:
        """Create the collection on first use; refuse to mix vector sizes in an existing one."""
        if self._exists():
            info = self.client.get_collection(self.collection)
            size = getattr(info.config.params.vectors, "size", None)
            if size != dimension:
                raise ValueError(
                    f"collection {self.collection!r} stores {size}-number vectors but the embedding model "
                    f"makes {dimension}. Use a new QDRANT_COLLECTION, or delete the old one."
                )
            self._ensure_payload_indexes(set(info.payload_schema or {}))      # a field added later (source_type) gets its index too
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
            hnsw_config=models.HnswConfigDiff(m=HNSW_M, ef_construct=HNSW_EF_CONSTRUCT),
        )
        self._ensure_payload_indexes(set())

    def _ensure_payload_indexes(self, existing: set[str]) -> None:
        with warnings.catch_warnings():     # local mode says "no effect here"; a server uses these indexes
            warnings.simplefilter("ignore", UserWarning)
            for field in FILTER_FIELDS:
                if field not in existing:
                    self.client.create_payload_index(self.collection, field, models.PayloadSchemaType.KEYWORD)

    # ------------------------------------------------ the VectorStore interface
    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count if self._exists() else 0

    def fingerprints(self) -> dict[str, str]:
        found: dict[str, str] = {}
        if not self._exists():
            return found
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, limit=256, offset=offset, with_payload=["chunk_id", "fingerprint"], with_vectors=False
            )
            for p in points:
                found[p.payload["chunk_id"]] = p.payload["fingerprint"]
            if offset is None:
                return found

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray, fingerprints: Sequence[str]) -> None:
        if not (len(chunks) == len(vectors) == len(fingerprints)):
            raise ValueError("chunks, vectors and fingerprints must have the same length")
        if len(chunks) == 0:
            return
        self._ensure_collection(int(vectors.shape[1]))
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = range(start, min(start + BATCH_SIZE, len(chunks)))
            self.client.upsert(
                self.collection,
                points=[
                    models.PointStruct(
                        id=point_id(chunks[i].chunk_id),
                        vector=np.asarray(vectors[i], dtype=np.float32).tolist(),
                        payload=chunk_payload(chunks[i], fingerprints[i]),
                    )
                    for i in batch
                ],
                wait=True,
            )

    def delete(self, chunk_ids: Sequence[str]) -> None:
        if chunk_ids and self._exists():
            self.client.delete(
                self.collection, points_selector=models.PointIdsList(points=[point_id(c) for c in chunk_ids]), wait=True
            )

    def search(self, vector: np.ndarray, k: int, filters: Filters | None = None) -> list[VectorHit]:
        if k < 1:
            raise ValueError("k must be at least 1")
        wanted = normalise_filters(filters)
        if not self._exists():
            return []
        condition = (
            models.Filter(must=[models.FieldCondition(key=n, match=models.MatchAny(any=v)) for n, v in wanted.items()])
            if wanted
            else None
        )
        with warnings.catch_warnings():     # local mode is exact and ignores hnsw_ef; a server uses it
            warnings.simplefilter("ignore", UserWarning)
            response = self.client.query_points(
                self.collection,
                query=np.asarray(vector, dtype=np.float32).tolist(),
                query_filter=condition,
                limit=k,
                with_payload=["chunk_id"],
                search_params=models.SearchParams(hnsw_ef=SEARCH_HNSW_EF),
            )
        return [VectorHit(p.payload["chunk_id"], float(p.score)) for p in response.points]
