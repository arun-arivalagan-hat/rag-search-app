"""Step 12a: rerank search results with a cross-encoder.

Search (BM25, vectors) is fast because it scores the question and each chunk SEPARATELY: the
question becomes a vector, each chunk was turned into a vector earlier, and comparing two vectors
is cheap. The price is accuracy, because the question and the chunk never "see" each other.

A cross-encoder reads the question and one chunk TOGETHER and scores how well that chunk
answers that question. It is much more accurate but far too slow to run on every chunk, so the
standard pattern is two stages:

    stage 1  fast search picks ~20 candidates      (recall: do not lose the right chunk)
    stage 2  the cross-encoder re-sorts those 20   (precision: put the best one first)

The score is a raw "logit": higher means more relevant, and it can be negative. Only the ORDER
and the gap between relevant and irrelevant matter, not the absolute number (see step 12b).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from rag_lab.config import DEFAULT_RERANK_MODEL
from rag_lab.types import Chunk


def _load_cross_encoder(model_name: str) -> Any:
    from sentence_transformers import CrossEncoder      # imported here so importing this module stays fast

    return CrossEncoder(model_name)


class CrossEncoderReranker:
    """Scores (question, chunk text) pairs. ``loader`` exists so tests can pass a fake model."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANK_MODEL,
        loader: Callable[[str], Any] = _load_cross_encoder,
        batch_size: int = 32,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.model_name = model_name
        self.batch_size = batch_size
        self._loader = loader
        self._model: Any = None

    @property
    def model(self) -> Any:
        """The cross-encoder, loaded on first use (about 90 MB, a few seconds)."""
        if self._model is None:
            self._model = self._loader(self.model_name)
        return self._model

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """One relevance score per text, in the same order. Higher = more relevant."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if len(texts) == 0:
            return []
        scores = self.model.predict(
            [(query, t) for t in texts], batch_size=self.batch_size, show_progress_bar=False
        )
        return [float(s) for s in scores]


def rerank_chunks(reranker: CrossEncoderReranker, query: str, chunks: Sequence[Chunk]) -> list[tuple[Chunk, float]]:
    """``(chunk, score)`` pairs, best first. Chunks with equal scores keep their original order."""
    scores = reranker.score(query, [c.text for c in chunks])
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])        # sorted() is stable
    return [(chunks[i], scores[i]) for i in order]
