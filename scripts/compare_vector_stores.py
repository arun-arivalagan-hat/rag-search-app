"""Step 11 check: does Qdrant give the same search quality as the NumPy matrix, and how much faster is the second launch?

    python scripts/compare_vector_stores.py
    python scripts/compare_vector_stores.py --url http://localhost:6333     # a real Qdrant server (uses HNSW)

Uses a throw-away collection so your real data is never touched.
"""

from __future__ import annotations

import argparse
import tempfile
import time
import uuid

from qdrant_client import QdrantClient

from rag_lab.api.service import SearchService
from rag_lab.chunking import add_overlap, chunk_recursive
from rag_lab.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, get_settings
from rag_lab.embeddings.embedder import Embedder
from rag_lab.evaluation.qrels import load_qrels
from rag_lab.evaluation.runner import evaluate, summarise
from rag_lab.ingestion import clean_corpus, load_corpus
from rag_lab.vectorstore import MemoryStore
from rag_lab.vectorstore.qdrant import QdrantStore

K = 3


def timed(make_service):
    started = time.perf_counter()
    service = make_service()
    return service, time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", help="Qdrant server address; omit to use Qdrant inside this process")
    args = parser.parse_args()

    settings = get_settings()
    docs = [c.retrieval_document for c in clean_corpus(load_corpus(settings.sample_docs_dir))]
    chunks = [c for d in docs for c in add_overlap(d, chunk_recursive(d, DEFAULT_CHUNK_SIZE), DEFAULT_CHUNK_OVERLAP)]
    embedder = Embedder(settings.embedding_model)
    embedder.embed_text("warm up")            # load the model first so it is not counted in the timings
    collection = f"compare_{uuid.uuid4().hex[:8]}"
    folder = tempfile.mkdtemp(prefix="qdrant_compare_")

    def open_client():
        return QdrantClient(url=args.url) if args.url else QdrantClient(path=folder)

    # ---- startup time: memory, Qdrant first launch, Qdrant second launch
    memory, t_memory = timed(lambda: SearchService(chunks, embedder, MemoryStore()))
    client = open_client()
    qdrant, t_first = timed(lambda: SearchService(chunks, embedder, QdrantStore(client, collection)))
    first_report = qdrant.sync
    if not args.url:
        client.close()
        client = open_client()                 # a "restart": reopen the saved folder
    qdrant, t_second = timed(lambda: SearchService(chunks, embedder, QdrantStore(client, collection)))
    print(f"{len(chunks)} chunks, store: {'server ' + args.url if args.url else 'local folder'}\n")
    print("Startup time (chunks are embedded, vectors stored)")
    print(f"   memory           {t_memory:6.2f}s   embeds every chunk, every launch")
    print(f"   qdrant, 1st run  {t_first:6.2f}s   embedded {first_report.embedded}, stored them")
    print(f"   qdrant, 2nd run  {t_second:6.2f}s   embedded {qdrant.sync.embedded}, reused {qdrant.sync.unchanged}\n")

    # ---- search quality on the labelled questions
    print(f"Search quality (Hit@{K}, MRR) on the labelled questions")
    print(f"   {'query set':12} {'method':8} {'memory':>16} {'qdrant':>16}")
    worst = 0.0
    for qrels_file in ("qrels.json", "qrels_hard.json"):
        queries = load_qrels(settings.eval_dir / qrels_file)
        for method in ("vector", "hybrid"):
            row = []
            for service in (memory, qdrant):
                def retriever(q, depth, svc=service, m=method):
                    return [r.chunk.doc_id for r in svc.search(q, m, depth)]
                s = summarise(evaluate(retriever, queries, k=K))["all"]
                row.append((s["hit"], s["mrr"]))
            worst = max(worst, abs(row[0][0] - row[1][0]), abs(row[0][1] - row[1][1]))
            fmt = lambda v: f"{v[0]:.3f} / {v[1]:.3f}"
            print(f"   {qrels_file:12} {method:8} {fmt(row[0]):>16} {fmt(row[1]):>16}")
    print(f"\nLargest difference between the two stores: {worst:.3f}")
    print("Identical or nearly identical = the move to Qdrant did not hurt search quality.")

    client.delete_collection(collection) if args.url else client.close()


if __name__ == "__main__":
    main()
