"""Step 12 measurements: pick the relevance cutoff from data, and check that reranking helps.

    python scripts/calibrate_relevance.py

Part 1  For real questions (should be answered) and junk questions (should not), print the best
        reranker score and the best cosine each one gets. A good threshold sits in the gap
        between the two groups.
Part 2  Compare hybrid search with and without the reranker, at document level and answer level.
Part 3  Apply the shipped thresholds in each mode: are real questions still answered, junk refused,
        and do the labelled questions still find their documents?

Uses the in-memory store, so it never touches your Qdrant data.
"""

from __future__ import annotations

import statistics

from rag_lab.api.service import SearchService
from rag_lab.chunking import add_overlap, chunk_recursive
from rag_lab.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, get_settings
from rag_lab.embeddings.embedder import Embedder
from rag_lab.evaluation.answers import evaluate_answers, load_answers
from rag_lab.evaluation.qrels import load_qrels
from rag_lab.evaluation.runner import evaluate, summarise
from rag_lab.ingestion import clean_corpus, load_corpus
from rag_lab.retrieval.relevance import RelevanceRules
from rag_lab.retrieval.rerank import CrossEncoderReranker
from rag_lab.vectorstore import MemoryStore

# Questions the documents DO answer, phrased by meaning instead of by the documents' words.
MEANING = [
    "Why do I feel groggy and forgetful after staying up all night?",
    "How do computers know where to send a message across the world?",
    "Why can't I fall asleep after drinking coffee late?",
    "How do two devices make sure no information gets lost on its way?",
    "How can I keep my pulse low and blood circulation efficient?",
    "Who was the first person to walk on the lunar surface?",
    "Which nutrients dissolve in oils and get stored in the body?",
    "Is there evidence that the red planet once had flowing water?",
]
# Nothing in the documents covers these.
JUNK = [
    "hi", "hello", "hey there", "asdfgh", "xyzzy", "?", "ok", "thanks", "lorem ipsum dolor sit amet",
    "what is the weather today", "best pizza recipe", "who won the football world cup",
    "tell me a joke", "what is the capital of France", "how do I bake bread",
    "latest news about the stock market", "how do I tie a tie", "who is the president of Brazil",
    "translate good morning into Spanish", "what time is it", "recommend a good movie",
    "how tall is mount everest", "how do I train a puppy", "what is bitcoin",
]
# Plausible topics that the documents do NOT cover: the hardest junk for any cutoff.
NEAR_MISS = [
    "how do I center a div in CSS",
    "what is the best programming language for beginners",
    "how does a car engine work",
    "how do vaccines work",
    "what is the speed of light",
    "how far is Jupiter from the sun",
    "how to lose weight quickly",
]


def spread(values: list[float]) -> str:
    return f"min {min(values):7.2f}   median {statistics.median(values):7.2f}   max {max(values):7.2f}"


def main() -> None:
    settings = get_settings()
    docs = [c.retrieval_document for c in clean_corpus(load_corpus(settings.sample_docs_dir))]
    chunks = [c for d in docs for c in add_overlap(d, chunk_recursive(d, DEFAULT_CHUNK_SIZE), DEFAULT_CHUNK_OVERLAP)]
    embedder = Embedder(settings.embedding_model)
    reranker = CrossEncoderReranker(settings.rerank_model)
    plain = SearchService(chunks, embedder, MemoryStore())
    refined = SearchService(chunks, embedder, MemoryStore(), reranker, RelevanceRules(cutoff=False, rerank_mode="sort"))

    labelled = load_qrels(settings.eval_dir / "qrels.json") + load_qrels(settings.eval_dir / "qrels_hard.json")
    real = [q.query for q in labelled] + MEANING
    groups = {"real": real, "junk": JUNK, "near-miss": NEAR_MISS}

    # ---------------------------------------------------------------- part 1
    best_rerank: dict[str, list[float]] = {}
    best_cosine: dict[str, list[float]] = {}
    for name, queries in groups.items():
        best_rerank[name] = [refined.search(q, "hybrid", 1)[0].score for q in queries]
        best_cosine[name] = [plain.store.search(embedder.embed_text(q), 1)[0].score for q in queries]
    print("PART 1: the best score each question gets (a good threshold sits between real and junk)\n")
    print("Reranker score of the top result (higher = more relevant)")
    for name in groups:
        print(f"   {name:10} ({len(groups[name]):2} questions)  {spread(best_rerank[name])}")
    print("\nCosine similarity of the top vector hit")
    for name in groups:
        print(f"   {name:10} ({len(groups[name]):2} questions)  {spread(best_cosine[name])}")

    print("\nThreshold sweep: share of questions KEPT (answered) at each reranker threshold")
    print(f"   {'threshold':>9} {'real':>7} {'junk':>7} {'near-miss':>10}")
    for t in range(-12, 3):
        row = [sum(s >= t for s in best_rerank[g]) / len(best_rerank[g]) for g in groups]
        print(f"   {t:9.1f} {row[0]:7.0%} {row[1]:7.0%} {row[2]:10.0%}")
    print("\nThreshold sweep for cosine (used only when the reranker is off)")
    print(f"   {'threshold':>9} {'real':>7} {'junk':>7} {'near-miss':>10}")
    for t in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        row = [sum(s >= t for s in best_cosine[g]) / len(best_cosine[g]) for g in groups]
        print(f"   {t:9.2f} {row[0]:7.0%} {row[1]:7.0%} {row[2]:10.0%}")

    weakest = sorted(zip(best_rerank["real"], real))[:4]
    strongest_junk = sorted(zip(best_rerank["junk"] + best_rerank["near-miss"], JUNK + NEAR_MISS), reverse=True)[:4]
    print("\nWeakest REAL questions (these must stay above the threshold)")
    for s, q in weakest:
        print(f"   {s:7.2f}  {q[:70]}")
    print("Strongest JUNK questions (these must stay below it)")
    for s, q in strongest_junk:
        print(f"   {s:7.2f}  {q[:70]}")

    # ---------------------------------------------------------------- part 2
    answers = load_answers(settings.eval_dir / "answers.json")
    print("\nPART 2: does reranking improve search? (hybrid search, answer-level = the chunk contains the answer)")
    print(f"   {'query set':16} {'search':14} {'doc Hit@1':>10} {'doc MRR':>8} {'ans Hit@1':>10} {'ans Hit@3':>10} {'ans MRR':>8}")
    for file in ("qrels.json", "qrels_hard.json"):
        queries = load_qrels(settings.eval_dir / file)
        for label, svc in (("hybrid", plain), ("hybrid+rerank sort", refined)):
            docs_of = lambda q, depth, s=svc: [r.chunk.doc_id for r in s.search(q, "hybrid", min(depth, 20))]
            texts_of = lambda q, depth, s=svc: [r.chunk.text for r in s.search(q, "hybrid", min(depth, 20))]
            d = summarise(evaluate(docs_of, queries, k=1))["all"]
            a1 = evaluate_answers(texts_of, queries, answers, k=1)
            a3 = evaluate_answers(texts_of, queries, answers, k=3)
            mean = lambda xs: sum(xs) / len(xs)
            print(f"   {file:16} {label:14} {d['hit']:10.3f} {d['mrr']:8.3f} {mean([r.hit for r in a1]):10.3f} "
                  f"{mean([r.hit for r in a3]):10.3f} {mean([r.rr for r in a3]):8.3f}")

    # ---------------------------------------------------------------- part 3
    def rules(mode: str) -> RelevanceRules:
        return RelevanceRules(
            cutoff=True, rerank_mode=mode, min_rerank_score=settings.min_rerank_score,
            min_cosine=settings.min_cosine, min_cosine_alone=settings.min_cosine_alone,
        )

    print(f"\nPART 3: the shipped thresholds: reranker >= {settings.min_rerank_score} OR cosine >= {settings.min_cosine} "
          f"(cosine alone >= {settings.min_cosine_alone} when the reranker is off)")
    print(f"   {'configuration':28} {'real answered':>14} {'junk refused':>13} {'near-miss refused':>18}")
    for label, mode, method in (
        ("hybrid, rerank gate (default)", "gate", "hybrid"), ("hybrid, rerank sort", "sort", "hybrid"),
        ("vector, rerank gate", "gate", "vector"), ("hybrid, reranker off", "off", "hybrid"),
        ("vector, reranker off", "off", "vector"), ("bm25, rerank gate", "gate", "bm25"),
    ):
        svc = SearchService(chunks, embedder, MemoryStore(), reranker if mode != "off" else None, rules(mode))
        answered = {g: sum(bool(svc.search(q, method, 3)) for q in qs) for g, qs in groups.items()}
        print(f"   {label:28} {answered['real']:>8}/{len(real):<5} {len(JUNK) - answered['junk']:>7}/{len(JUNK):<5} "
              f"{len(NEAR_MISS) - answered['near-miss']:>12}/{len(NEAR_MISS)}")

    # does the cutoff hurt retrieval quality on the labelled questions?
    print("\nDoes the cutoff remove right answers? Hit@3 over the 33 labelled questions (document level)")
    gate = SearchService(chunks, embedder, MemoryStore(), reranker, rules("gate"))
    for method in ("vector", "hybrid"):
        for label, svc in (("no cutoff", plain), ("with cutoff", gate)):
            retriever = lambda q, depth, s_=svc, m=method: [r.chunk.doc_id for r in s_.search(q, m, depth)]
            d = summarise(evaluate(retriever, labelled, k=3))["all"]
            print(f"   {method:7} {label:12} Hit@3 {d['hit']:.3f}   MRR {d['mrr']:.3f}")


if __name__ == "__main__":
    main()
