"""Step 12b: the relevance cutoff, the rule that says "nothing here answers the question".

Without it, search ALWAYS returns the k closest chunks, even for "hi", because "closest" is
relative: something is always nearest. A cutoff turns that into a yes/no: results scoring below
a threshold are dropped, and an empty result means "your documents do not cover this".

Which score can be cut?  Only scores that mean the same thing for every question:

* reranker score (cross-encoder logit): trained to say "does this chunk answer this question",
  so one threshold works across questions.
* cosine similarity (vector search): rough, but it matches meaning, which the reranker can miss.
* BM25 and RRF scores: they depend on the question length and the corpus, so a fixed
  threshold means nothing. BM25 already returns nothing when no question word occurs at all.

The thresholds were chosen from measurements, not guesses: see
``scripts/calibrate_relevance.py`` for the numbers behind them. The two signals fail on
DIFFERENT questions (the reranker misses paraphrases, cosine misses exact terms like
"Ariane 5"), so with the reranker on a result is kept when EITHER signal is confident.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from rag_lab.config import (
    DEFAULT_MIN_COSINE,
    DEFAULT_MIN_COSINE_ALONE,
    DEFAULT_MIN_RERANK_SCORE,
    DEFAULT_RERANK_CANDIDATES,
    RERANK_MODES,
)


@dataclass(frozen=True)
class RelevanceRules:
    """How a search is refined after the fast first stage.

    ``rerank_mode``: ``off`` = no cross-encoder; ``gate`` = the cross-encoder scores the
    candidates only to help decide what to cut (the order is untouched); ``sort`` = it also
    re-sorts the results by its score.
    """

    cutoff: bool = False                                    # drop results that do not look relevant
    rerank_mode: str = "off"
    candidates: int = DEFAULT_RERANK_CANDIDATES             # how many first-stage hits the cross-encoder scores
    min_rerank_score: float = DEFAULT_MIN_RERANK_SCORE      # reranker logit at or above this = relevant
    min_cosine: float = DEFAULT_MIN_COSINE                  # cosine at or above this = relevant (with the reranker)
    min_cosine_alone: float = DEFAULT_MIN_COSINE_ALONE      # same, when the reranker is off

    def __post_init__(self) -> None:
        if self.rerank_mode not in RERANK_MODES:
            raise ValueError(f"rerank_mode must be one of {list(RERANK_MODES)}, got {self.rerank_mode!r}")
        if self.candidates < 1:
            raise ValueError("candidates must be at least 1")
        if not (-1.0 <= self.min_cosine <= 1.0 and -1.0 <= self.min_cosine_alone <= 1.0):
            raise ValueError("cosine thresholds must be between -1 and 1")

    def keeps(self, cosine: float | None, rerank_score: float | None) -> bool | None:
        """Is a result relevant enough to show? ``None`` means "no signal to judge by, keep it"
        (BM25 on its own has no comparable score)."""
        if rerank_score is not None:
            return (cosine is not None and cosine >= self.min_cosine) or rerank_score >= self.min_rerank_score
        if cosine is not None:
            return cosine >= self.min_cosine_alone
        return None


def bar_fractions(scores: Sequence[float], floor: float | None = None) -> list[float]:
    """Where each score sits between ``floor`` (0.0) and the best score (1.0), for the score bar.

    Reranker scores can be negative, so "score / best" would break. The floor is the cutoff
    when there is one, otherwise the lowest score shown.
    """
    if not scores:
        return []
    best = max(scores)
    low = min(scores) if floor is None else min(floor, min(scores))
    if best <= low:
        return [1.0 for _ in scores]
    return [(s - low) / (best - low) for s in scores]
