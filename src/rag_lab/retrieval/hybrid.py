"""Step 6b: hybrid search = keyword (BM25) + semantic (embeddings), merged with RRF.

Keyword search is exact (finds rare words and codes but misses synonyms). Semantic search
understands meaning (finds paraphrases but can blur exact terms). Each makes its own ranking
of the chunks; ``reciprocal_rank_fusion`` (step 6a) merges the two rankings into one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from rag_lab.embeddings.embedder import Embedder
from rag_lab.embeddings.index import embed_chunks, nearest
from rag_lab.retrieval.bm25 import DEFAULT_B, DEFAULT_K1
from rag_lab.retrieval.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from rag_lab.retrieval.search import KeywordIndex
from rag_lab.types import Chunk
from rag_lab.vectorstore.base import chunk_matches, normalise_filters

# (query vector, how many, filters) -> (chunk id, cosine) pairs, best first. A vector store provides this.
SemanticSearch = Callable[[np.ndarray, int, Mapping | None], Sequence[tuple[str, float]]]


@dataclass(frozen=True)
class HybridHit:
    """One merged result. ``keyword_rank`` / ``semantic_rank`` are the positions (1 = best)
    each search gave this chunk, or ``None`` if that search did not return it."""

    rank: int
    score: float
    chunk: Chunk
    keyword_rank: int | None
    semantic_rank: int | None
    semantic_score: float | None = None      # cosine similarity from the semantic search, if it returned this chunk


class HybridIndex:
    """Hybrid search over a fixed list of chunks (chunk ids must be unique)."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: Embedder,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
        rrf_k: int = DEFAULT_RRF_K,
        matrix: np.ndarray | None = None,
        semantic_search: SemanticSearch | None = None,
    ) -> None:
        """``matrix`` is optional: the chunk embeddings if you already have them (row ``i``
        for ``chunks[i]``). Passing it skips the slow embedding step, which is what lets
        the tuner build hundreds of indexes cheaply.

        ``semantic_search`` replaces the matrix entirely: it is a function that returns the
        closest ``(chunk id, cosine)`` pairs, which is how a vector database (Qdrant) plugs in."""
        if len({c.chunk_id for c in chunks}) != len(chunks):
            raise ValueError("chunk ids must be unique")
        self.chunks = list(chunks)
        self.embedder = embedder
        self.rrf_k = rrf_k
        self._by_id = {c.chunk_id: c for c in self.chunks}
        self._keyword = KeywordIndex(self.chunks, k1=k1, b=b)          # raises if there are no chunks
        if semantic_search is not None:
            self._semantic = semantic_search
        else:
            if matrix is None:
                matrix = embed_chunks(embedder, self.chunks)
            elif matrix.ndim != 2 or matrix.shape[0] != len(self.chunks):
                raise ValueError("matrix must have one row per chunk")
            self._matrix = matrix
            self._semantic = self._search_matrix

    def _search_matrix(self, vector: np.ndarray, n: int, filters: Mapping | None = None) -> list[tuple[str, float]]:
        """The matrix version of semantic search (used when no vector store is supplied)."""
        wanted = normalise_filters(filters)
        rows = [i for i, c in enumerate(self.chunks) if chunk_matches(c, wanted)]
        if not rows:
            return []
        return [(self.chunks[rows[i]].chunk_id, score) for i, score in nearest(vector, self._matrix[rows], k=n)]

    def search(self, query: str, k: int = 5, candidates: int = 20, filters: Mapping | None = None) -> list[HybridHit]:
        """The ``k`` best chunks for ``query``, best first.

        Each search first proposes its own top ``candidates`` chunks (never fewer than ``k``);
        those two lists are then merged. Keyword search proposes nothing when no query word
        occurs anywhere, while semantic search always proposes its closest chunks.
        ``filters`` (for example ``{"source": "a.md"}``) restrict both searches to matching chunks.
        """
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if k < 1:
            raise ValueError("k must be at least 1")
        candidates = max(candidates, k)

        wanted = normalise_filters(filters)
        if wanted:      # keyword search has no database to filter in, so search everything, then filter
            hits = [h for h in self._keyword.search(query, k=len(self.chunks)) if chunk_matches(h.chunk, wanted)]
            keyword_ids = [h.chunk.chunk_id for h in hits[:candidates]]
        else:
            keyword_ids = [h.chunk.chunk_id for h in self._keyword.search(query, k=candidates)]
        query_vector = self.embedder.embed_text(query, normalize=True)
        semantic_pairs = list(self._semantic(query_vector, candidates, wanted or None))
        semantic_ids = [cid for cid, _ in semantic_pairs]
        semantic_score = dict(semantic_pairs)

        keyword_rank = {cid: r for r, cid in enumerate(keyword_ids, start=1)}
        semantic_rank = {cid: r for r, cid in enumerate(semantic_ids, start=1)}
        fused = reciprocal_rank_fusion([keyword_ids, semantic_ids], k=self.rrf_k, limit=k)
        return [
            HybridHit(
                rank=r,
                score=score,
                chunk=self._by_id[cid],
                keyword_rank=keyword_rank.get(cid),
                semantic_rank=semantic_rank.get(cid),
                semantic_score=semantic_score.get(cid),
            )
            for r, (cid, score) in enumerate(fused, start=1)
        ]
