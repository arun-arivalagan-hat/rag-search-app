"""Step 9a: one search function for the three methods the frontend offers.

The page has a Method switch (Vector, BM25, Hybrid). ``SearchService.search`` takes the
method name and always returns the same shape, so the HTTP layer does not care which search
ran. All three searches share the same chunks and the same vector store, which are prepared
once when the service is created (embedding is the slow part; Qdrant remembers it between launches).

Every search runs in up to three stages:

    1. first stage   the chosen method (vector / bm25 / hybrid) proposes candidates, fast
    2. rerank        a cross-encoder scores how well each candidate answers the question
                     (mode "sort" also re-sorts by that score; mode "gate" only uses it in stage 3)
    3. cutoff        candidates that do not look relevant are dropped (so "hi" returns nothing)
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
from dataclasses import dataclass, replace
from typing import Any

from rag_lab.chunking import add_overlap, chunk_recursive
from rag_lab.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, Settings
from rag_lab.embeddings.embedder import Embedder
from rag_lab.ingestion import clean_corpus, load_corpus
from rag_lab.retrieval import HybridIndex, KeywordIndex
from rag_lab.retrieval.relevance import RelevanceRules, bar_fractions
from rag_lab.retrieval.rerank import CrossEncoderReranker, rerank_chunks
from rag_lab.sources import DocumentCache
from rag_lab.types import Chunk, Document
from rag_lab.vectorstore import MemoryStore, SyncReport, VectorStore, make_vector_store, normalise_filters, sync_store
from rag_lab.vectorstore.base import chunk_matches

METHODS = ("vector", "bm25", "hybrid")
log = logging.getLogger("rag_lab.api")


@dataclass(frozen=True)
class SearchResult:
    """One ranked hit. ``relative`` is where the score sits between the worst and best shown (0 to 1)."""
    rank: int                # 1 = best
    score: float             # BM25 ~ 10, cosine ~ 0.5, RRF ~ 0.03; after reranking, the reranker score (can be negative)
    relative: float          # 0..1, for drawing the score bar
    chunk: Chunk


@dataclass(frozen=True)
class SearchOutcome:
    """The results plus what the refinement stages did, so the page can explain an empty list."""
    results: list[SearchResult]
    rerank_mode: str         # "off", "gate" (cross-encoder helped the cutoff) or "sort" (it also re-sorted)
    below_cutoff: int        # candidates dropped because they did not look relevant


@dataclass(frozen=True)
class SourceSummary:
    """What one source contributes to the index (shown as a chip on the page)."""
    name: str                  # "local" for the sample documents, otherwise the name in sources.json
    type: str                  # local | filesystem | web | github
    documents: int
    chunks: int
    last_fetched: str | None   # newest fetched_at of its documents; None for local files


SOURCE_ORDER = {"local": 0, "filesystem": 1, "web": 2, "github": 3}


class SearchService:
    """Vector, BM25 and hybrid search over one fixed list of chunks.

    The vectors live in ``store`` (Qdrant or the in-memory matrix). At creation the store is
    synced with the chunks: only new or changed chunks are embedded, so a second launch with
    Qdrant skips the slow embedding step. ``self.sync`` records what the sync did.
    """

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: Any,
        store: VectorStore | None = None,
        reranker: CrossEncoderReranker | None = None,
        rules: RelevanceRules = RelevanceRules(),
    ) -> None:
        self.chunks = list(chunks)
        self.embedder = embedder
        self.reranker = reranker
        self.rules = rules
        self.store: VectorStore = store if store is not None else MemoryStore()
        self._by_id = {c.chunk_id: c for c in self.chunks}
        self.sync: SyncReport = sync_store(self.store, self.chunks, embedder)
        self._keyword = KeywordIndex(self.chunks)                       # raises if there are no chunks
        self._hybrid = HybridIndex(self.chunks, embedder, semantic_search=self._semantic_ids)

    def sources(self) -> list[SourceSummary]:
        """Documents and chunks per source, local files first, then folder, web, GitHub."""
        docs: dict[tuple[str, str], set[str]] = {}
        chunks: dict[tuple[str, str], int] = {}
        newest: dict[tuple[str, str], str] = {}
        for chunk in self.chunks:
            meta = chunk.metadata
            key = (str(meta.get("source_name") or "local"), str(meta.get("source_type") or "local"))
            docs.setdefault(key, set()).add(chunk.doc_id)
            chunks[key] = chunks.get(key, 0) + 1
            fetched = meta.get("fetched_at")
            if isinstance(fetched, str) and fetched > newest.get(key, ""):
                newest[key] = fetched
        summaries = [SourceSummary(n, t, len(docs[(n, t)]), chunks[(n, t)], newest.get((n, t))) for n, t in docs]
        return sorted(summaries, key=lambda x: (SOURCE_ORDER.get(x.type, 9), x.name))

    def _semantic_ids(self, vector: Any, n: int, filters: Any = None) -> list[tuple[str, float]]:
        """``(chunk id, cosine)`` pairs nearest to ``vector``, asked from the vector store."""
        # Ignore ids this process does not know: another process sharing the same Qdrant may have stored
        # newer chunks. Skipping them is correct (this process cannot show text it never loaded) and cannot crash.
        return [(h.chunk_id, h.score) for h in self.store.search(vector, n, filters) if h.chunk_id in self._by_id]

    def search(self, question: str, method: str = "hybrid", k: int = 5, filters: Any = None) -> list[SearchResult]:
        """The ``k`` best chunks for ``question``, best first (see ``search_detailed``)."""
        return self.search_detailed(question, method, k, filters).results

    def search_detailed(self, question: str, method: str = "hybrid", k: int = 5, filters: Any = None) -> SearchOutcome:
        """Run the three stages and report what they did.

        BM25 returns fewer (or none) when few chunks share a word with the question. ``filters``
        limits the search to chunks whose ``doc_id`` / ``source`` / ``file_type`` / ``topic`` /
        ``level`` match, for example ``{"topic": "space"}``. With the cutoff on, the list can
        be empty: that means nothing in the documents looks relevant to the question.
        """
        if method not in METHODS:
            raise ValueError(f"method must be one of {list(METHODS)}, got {method!r}")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        if k < 1:
            raise ValueError("k must be at least 1")
        wanted = normalise_filters(filters)                 # also rejects unknown filter names

        # stage 1: fast candidates. Each is (chunk, first-stage score, cosine or None).
        mode = self.rules.rerank_mode if self.reranker is not None else "off"
        depth = max(self.rules.candidates, k) if mode != "off" else k
        candidates = self._first_stage(question, method, depth, wanted)

        # stage 2: the cross-encoder scores every candidate; in "sort" mode its score also sets the order
        rerank_scores: dict[str, float] = {}
        if mode != "off" and candidates:
            scored = rerank_chunks(self.reranker, question, [c for c, _, _ in candidates])
            rerank_scores = {chunk.chunk_id: score for chunk, score in scored}
            if mode == "sort":
                by_id = {c.chunk_id: (score, cos) for c, score, cos in candidates}
                candidates = [(chunk, score, by_id[chunk.chunk_id][1]) for chunk, score in scored]

        # stage 3: drop what does not look relevant (a result with no comparable score, like BM25 alone, is kept)
        kept = candidates
        if self.rules.cutoff:
            kept = [t for t in candidates if self.rules.keeps(t[2], rerank_scores.get(t[0].chunk_id)) is not False]
        below_cutoff = len(candidates) - len(kept)
        kept = kept[:k]

        scores = [score for _, score, _ in kept]
        if mode == "sort":      # reranker scores can be negative, so the bar is measured from the cutoff
            fractions = bar_fractions(scores, self.rules.min_rerank_score if self.rules.cutoff else None)
        else:
            fractions = [max(x, 0.0) / scores[0] if scores[0] > 0 else 0.0 for x in scores]
        results = [
            SearchResult(rank=r, score=score, relative=frac, chunk=chunk)
            for r, ((chunk, score, _), frac) in enumerate(zip(kept, fractions), start=1)
        ]
        return SearchOutcome(results=results, rerank_mode=mode, below_cutoff=below_cutoff)

    def _first_stage(self, question: str, method: str, depth: int, wanted: dict) -> list[tuple[Chunk, float, float | None]]:
        """The chosen method's top ``depth`` as ``(chunk, score, cosine)``; cosine is None when it has none."""
        if method == "vector":
            vector = self.embedder.embed_text(question, normalize=True)
            hits = [h for h in self.store.search(vector, depth, wanted or None) if h.chunk_id in self._by_id]     # see _semantic_ids
            return [(self._by_id[h.chunk_id], h.score, h.score) for h in hits]
        if method == "bm25":
            if wanted:      # no database here: search everything, keep the matching chunks
                hits = [h for h in self._keyword.search(question, k=len(self.chunks)) if chunk_matches(h.chunk, wanted)]
                return [(h.chunk, h.score, None) for h in hits[:depth]]
            return [(h.chunk, h.score, None) for h in self._keyword.search(question, k=depth)]
        hits = self._hybrid.search(question, k=depth, filters=wanted or None)
        return [(h.chunk, h.score, h.semantic_score) for h in hits]


def collect_documents(settings: Settings) -> list[Document]:
    """The sample documents plus every cached external source, ready to clean and chunk.

    External sources are read from the cache (written by ``scripts/sync_sources.py``), never from
    the MCP servers: starting the app needs no Node, Docker, network or tokens.
    """
    local = [
        replace(d, metadata={**d.metadata, "source_type": "local", "source_name": "local"})
        for d in load_corpus(settings.sample_docs_dir)
    ]
    external = DocumentCache(settings.sources_cache_dir).load_all()
    documents = local + external
    ids = [d.doc_id for d in documents]
    if len(set(ids)) != len(ids):
        clash = sorted({i for i in ids if ids.count(i) > 1})[:3]
        raise ValueError(f"document ids must be unique across sources; repeated: {clash}")
    if external:
        log.info("documents: %d local + %d from external sources", len(local), len(external))
    return documents


def build_service(settings: Settings) -> SearchService:
    """Load the documents (local and cached external), chunk them with the project defaults and index them."""
    docs = [c.retrieval_document for c in clean_corpus(collect_documents(settings))]
    chunks = [c for d in docs for c in add_overlap(d, chunk_recursive(d, DEFAULT_CHUNK_SIZE), DEFAULT_CHUNK_OVERLAP)]
    reranker = CrossEncoderReranker(settings.rerank_model) if settings.rerank_mode != "off" else None
    rules = RelevanceRules(
        cutoff=settings.cutoff_enabled,
        rerank_mode=settings.rerank_mode,
        candidates=settings.rerank_candidates,
        min_rerank_score=settings.min_rerank_score,
        min_cosine=settings.min_cosine,
        min_cosine_alone=settings.min_cosine_alone,
    )
    return SearchService(chunks, Embedder(settings.embedding_model), make_vector_store(settings), reranker, rules)
