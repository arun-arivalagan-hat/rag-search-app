import numpy as np
import pytest
from fastapi.testclient import TestClient

from rag_lab.api.app import create_app
from rag_lab.api.service import SearchService
from rag_lab.config import Settings
from rag_lab.llm import build_answer
from rag_lab.prompts import build_prompt
from rag_lab.retrieval.relevance import RelevanceRules, bar_fractions
from rag_lab.retrieval.rerank import CrossEncoderReranker, rerank_chunks
from rag_lab.types import Chunk
from rag_lab.vectorstore import MemoryStore


# ------------------------------------------------ fakes
class TopicEmbedder:
    """Vectors from topic words (moon, vitamin, sun, rocket) plus a small constant, so a question
    about none of them is far from every chunk (cosine about 0.1)."""

    def _vector(self, text):
        words = text.casefold().split()
        v = np.array([words.count(w) for w in ("moon", "vitamin", "sun", "rocket")] + [0.1], dtype=np.float32)
        return v / np.linalg.norm(v)

    def embed_texts(self, texts, normalize=True):
        return np.array([self._vector(t) for t in texts], dtype=np.float32)

    def embed_text(self, text, normalize=True):
        return self._vector(text)


class WordReranker:
    """+5 when the chunk contains a question word, -10 when it does not. Records what it was asked."""

    def __init__(self):
        self.asked = []

    def score(self, query, texts):
        self.asked.append(list(texts))
        words = set(query.casefold().split())
        return [5.0 if words & set(t.casefold().split()) else -10.0 for t in texts]


TEXTS = ["the moon landing in 1969", "vitamin c and health", "sun and moon and stars", "ariane rocket launch site"]


def make_chunks():
    return [Chunk(chunk_id=f"d::{i}", doc_id="d", text=t, start_char=0, end_char=len(t), metadata={"source": "s.md"}) for i, t in enumerate(TEXTS)]


def service(mode="off", cutoff=True, reranker=None, **rules):
    reranker = reranker if mode == "off" else (reranker or WordReranker())
    r = RelevanceRules(cutoff=cutoff, rerank_mode=mode, min_cosine=0.5, min_cosine_alone=0.5, min_rerank_score=0.0, **rules)
    return SearchService(make_chunks(), TopicEmbedder(), MemoryStore(), reranker if mode != "off" else None, r)


# ------------------------------------------------ the cutoff on its own (reranker off)
def test_without_a_cutoff_junk_still_returns_k_results():
    svc = service(cutoff=False)
    assert len(svc.search("zzz qqq", "vector", 3)) == 3          # the "hi" problem


def test_cutoff_refuses_a_question_nothing_matches():
    out = service().search_detailed("zzz qqq", "vector", 3)
    assert out.results == [] and out.below_cutoff == 3 and out.rerank_mode == "off"


def test_cutoff_keeps_what_is_close():
    out = service().search_detailed("moon", "vector", 4)
    assert [r.chunk.chunk_id for r in out.results] == ["d::0", "d::2"] and out.below_cutoff == 2


def test_cutoff_applies_to_hybrid_through_the_semantic_score():
    assert service().search("zzz qqq", "hybrid", 3) == []
    assert service().search("moon", "hybrid", 3)


def test_bm25_has_no_comparable_score_so_it_is_not_cut_on_its_own():
    assert service().search("moon", "bm25", 3)          # BM25 already returns nothing when no word matches
    assert service().search("zzz qqq", "bm25", 3) == []


def test_results_never_exceed_k_after_the_cutoff():
    assert len(service().search("moon", "vector", 1)) == 1


# ------------------------------------------------ rerank "gate": a second opinion, the order is untouched
def test_gate_keeps_a_result_the_reranker_likes_even_if_its_cosine_is_low():
    svc = service("gate")
    # "ariane" has no topic word, so its cosine is tiny, but the reranker sees the exact word
    out = svc.search_detailed("ariane", "vector", 4)
    assert [r.chunk.chunk_id for r in out.results] == ["d::3"] and out.rerank_mode == "gate"
    assert service("off").search("ariane", "vector", 4) == []          # without the reranker it is lost


def test_gate_keeps_a_result_with_high_cosine_even_if_the_reranker_dislikes_it():
    class Hater(WordReranker):
        def score(self, query, texts):
            return [-10.0 for _ in texts]

    assert service("gate", reranker=Hater()).search("moon", "vector", 4)           # cosine rescues it


def test_gate_drops_a_result_both_signals_reject():
    out = service("gate").search_detailed("zzz qqq", "hybrid", 3)
    assert out.results == [] and out.below_cutoff > 0


def test_gate_does_not_change_the_order_or_the_scores():
    plain = service("off", cutoff=False).search("moon", "vector", 4)
    gated = service("gate", cutoff=False).search("moon", "vector", 4)
    assert [r.chunk.chunk_id for r in plain] == [r.chunk.chunk_id for r in gated]
    assert [r.score for r in plain] == [r.score for r in gated]


def test_the_reranker_only_sees_the_candidate_count_not_the_whole_corpus():
    reranker = WordReranker()
    service("gate", reranker=reranker, candidates=2).search("moon", "vector", 1)
    assert len(reranker.asked[0]) == 2


def test_bm25_hits_are_judged_by_the_reranker_when_there_is_one():
    class Picky(WordReranker):
        def score(self, query, texts):
            return [5.0 if "launch" in t else -10.0 for t in texts]

    out = service("gate", reranker=Picky()).search_detailed("moon", "bm25", 4)
    assert out.results == [] and out.below_cutoff == 2          # two BM25 hits, the reranker rejected both


# ------------------------------------------------ rerank "sort": the reranker sets the order
def test_sort_orders_by_the_reranker_and_reports_its_score():
    class Scores(WordReranker):
        def score(self, query, texts):
            return [{"the moon landing in 1969": 1.0, "sun and moon and stars": 4.0}.get(t, -9.0) for t in texts]

    out = service("sort", reranker=Scores()).search_detailed("moon", "vector", 4)
    assert [r.chunk.chunk_id for r in out.results] == ["d::2", "d::0"]
    assert [r.score for r in out.results] == [4.0, 1.0]
    assert out.results[0].relative == 1.0 and 0.0 <= out.results[1].relative < 1.0
    assert out.rerank_mode == "sort"


def test_sort_without_cutoff_keeps_everything_but_reorders():
    out = service("sort", cutoff=False).search_detailed("zzz qqq", "vector", 3)
    assert len(out.results) == 3 and out.below_cutoff == 0


def test_search_returns_the_same_results_as_search_detailed():
    svc = service("gate")
    assert svc.search("moon", "hybrid", 3) == svc.search_detailed("moon", "hybrid", 3).results


def test_no_reranker_given_means_off_even_if_the_rules_ask_for_gate():
    svc = SearchService(make_chunks(), TopicEmbedder(), MemoryStore(), None, RelevanceRules(cutoff=True, rerank_mode="gate", min_cosine_alone=0.5))
    assert svc.search_detailed("moon", "vector", 3).rerank_mode == "off"


# ------------------------------------------------ rules and helpers
def test_keeps_decides_by_either_signal_when_the_reranker_ran():
    rules = RelevanceRules(min_cosine=0.4, min_rerank_score=-2.0, min_cosine_alone=0.3)
    assert rules.keeps(0.5, -9.0) is True          # cosine is enough
    assert rules.keeps(0.1, 1.0) is True           # the reranker is enough
    assert rules.keeps(0.1, -9.0) is False
    assert rules.keeps(None, -1.0) is True and rules.keeps(None, -5.0) is False


def test_keeps_uses_the_gentler_cosine_threshold_when_there_is_no_reranker_score():
    rules = RelevanceRules(min_cosine=0.4, min_cosine_alone=0.3)
    assert rules.keeps(0.35, None) is True and rules.keeps(0.2, None) is False
    assert rules.keeps(None, None) is None


def test_rules_reject_nonsense():
    with pytest.raises(ValueError):
        RelevanceRules(rerank_mode="loud")
    with pytest.raises(ValueError):
        RelevanceRules(candidates=0)
    with pytest.raises(ValueError):
        RelevanceRules(min_cosine=2.0)


def test_bar_fractions_handle_negative_scores():
    assert bar_fractions([2.0, -1.0, -4.0]) == [1.0, pytest.approx(0.5), 0.0]
    assert bar_fractions([2.0, -1.0], floor=-4.0) == [1.0, pytest.approx(0.5)]
    assert bar_fractions([3.0]) == [1.0] and bar_fractions([]) == []


# ------------------------------------------------ the cross-encoder wrapper
class FakeModel:
    def __init__(self):
        self.calls = []

    def predict(self, pairs, batch_size, show_progress_bar):
        self.calls.append((list(pairs), batch_size, show_progress_bar))
        return np.array([float(len(t)) for _, t in pairs])


def test_reranker_scores_each_pair_and_loads_the_model_lazily():
    model, loads = FakeModel(), []
    reranker = CrossEncoderReranker("m", loader=lambda name: loads.append(name) or model, batch_size=8)
    assert loads == []
    assert reranker.score("q", ["aa", "b"]) == [2.0, 1.0]
    reranker.score("q", ["c"])
    assert loads == ["m"] and model.calls[0] == ([("q", "aa"), ("q", "b")], 8, False)


def test_reranker_empty_input_does_not_load_the_model():
    reranker = CrossEncoderReranker(loader=lambda name: pytest.fail("should not load"))
    assert reranker.score("q", []) == []


def test_reranker_rejects_a_blank_question_and_a_bad_batch_size():
    reranker = CrossEncoderReranker(loader=lambda name: FakeModel())
    with pytest.raises(ValueError):
        reranker.score("  ", ["a"])
    with pytest.raises(ValueError):
        CrossEncoderReranker(batch_size=0)


def test_rerank_chunks_sorts_best_first_and_keeps_ties_in_order():
    reranker = CrossEncoderReranker(loader=lambda name: FakeModel())
    chunks = [
        Chunk(chunk_id=f"c{i}", doc_id="d", text=t, start_char=0, end_char=len(t))
        for i, t in enumerate(["aaa", "b", "ccc", "dd"])
    ]
    assert [c.chunk_id for c, _ in rerank_chunks(reranker, "q", chunks)] == ["c0", "c2", "c3", "c1"]      # 3, 3, 2, 1


# ------------------------------------------------ settings
def settings(**env):
    return Settings.from_env({"RAG_DATA_DIR": "/tmp/x", **env})


def test_default_refinement_settings():
    s = settings()
    assert (s.rerank_mode, s.cutoff_enabled, s.rerank_candidates) == ("gate", True, 20)
    assert (s.min_rerank_score, s.min_cosine, s.min_cosine_alone) == (-2.5, 0.37, 0.30)


def test_refinement_settings_come_from_the_environment():
    s = settings(RERANK_MODE="Sort", RELEVANCE_CUTOFF="off", RERANK_CANDIDATES="5", MIN_RERANK_SCORE="-1.5", MIN_COSINE="0.4", MIN_COSINE_ALONE="0.2")
    assert (s.rerank_mode, s.cutoff_enabled, s.rerank_candidates) == ("sort", False, 5)
    assert (s.min_rerank_score, s.min_cosine, s.min_cosine_alone) == (-1.5, 0.4, 0.2)


@pytest.mark.parametrize("env", [{"RERANK_MODE": "loud"}, {"RELEVANCE_CUTOFF": "maybe"}, {"RERANK_CANDIDATES": "0"}, {"MIN_COSINE": "high"}])
def test_bad_refinement_settings_are_rejected(env):
    with pytest.raises(ValueError):
        settings(**env)


# ------------------------------------------------ API
def generator_that_must_not_run(question, chunks):
    raise AssertionError("the model must not be called when nothing is relevant")


def test_search_reports_how_it_was_refined():
    client = TestClient(create_app(service("gate")))
    body = client.post("/api/search", json={"question": "zzz qqq", "method": "hybrid"}).json()
    assert body["results"] == [] and body["rerank_mode"] == "gate" and body["below_cutoff"] > 0


def test_answer_with_nothing_relevant_skips_the_model_and_says_so():
    client = TestClient(create_app(service("gate"), generator_that_must_not_run, "fake"))
    body = client.post("/api/answer", json={"question": "zzz qqq"}).json()
    assert body["results"] == [] and body["answer"]["unknown"] is True
    assert body["answer"]["called_model"] is False and body["answer"]["input_tokens"] == 0


def test_answer_with_relevant_results_still_calls_the_model():
    def gen(question, chunks):
        return build_answer(build_prompt(question, chunks), "On the moon [1].", refused=False, truncated=False, model="m", input_tokens=1, output_tokens=1)

    client = TestClient(create_app(service("gate"), gen, "fake"))
    body = client.post("/api/answer", json={"question": "moon", "method": "vector"}).json()
    assert body["answer"]["called_model"] is True and body["results"]
