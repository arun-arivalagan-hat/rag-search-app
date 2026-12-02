import uuid

import numpy as np
import pytest
from qdrant_client import QdrantClient

from rag_lab.api.service import SearchService
from rag_lab.config import Settings
from rag_lab.retrieval import HybridIndex
from rag_lab.types import Chunk
from rag_lab.vectorstore import MemoryStore, fingerprint, make_vector_store, normalise_filters, sync_store
from rag_lab.vectorstore.qdrant import QdrantStore, point_id


def unit(*numbers):
    v = np.array(numbers, dtype=np.float32)
    return v / np.linalg.norm(v)


def chunk(chunk_id, doc, text="some text", **meta):
    return Chunk(chunk_id=chunk_id, doc_id=doc, text=text, start_char=0, end_char=len(text), metadata=meta)


CHUNKS = [
    chunk("a::0", "a", source="a.md", topic="space"),
    chunk("a::1", "a", source="a.md", topic="space"),
    chunk("b::0", "b", source="b.md", topic="health"),
]
VECTORS = np.array([unit(1, 0, 0), unit(1, 1, 0), unit(0, 0, 1)])
FPS = ["f0", "f1", "f2"]


@pytest.fixture(params=["memory", "qdrant"])
def store(request):
    return MemoryStore() if request.param == "memory" else QdrantStore(QdrantClient(":memory:"), "test")


@pytest.fixture
def filled(store):
    store.upsert(CHUNKS, VECTORS, FPS)
    return store


# ------------------------------------------------ behaviour both stores share
def test_empty_store(store):
    assert store.count() == 0 and store.fingerprints() == {} and store.search(unit(1, 0, 0), 3) == []


def test_upsert_then_count_and_fingerprints(filled):
    assert filled.count() == 3
    assert filled.fingerprints() == {"a::0": "f0", "a::1": "f1", "b::0": "f2"}


def test_search_orders_by_similarity_and_scores_are_cosine(filled):
    hits = filled.search(unit(1, 0, 0), 3)
    assert [h.chunk_id for h in hits] == ["a::0", "a::1", "b::0"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert hits[1].score == pytest.approx(1 / np.sqrt(2), abs=1e-5)
    assert hits[2].score == pytest.approx(0.0, abs=1e-5)


def test_search_respects_k(filled):
    assert [h.chunk_id for h in filled.search(unit(1, 0, 0), 1)] == ["a::0"]


def test_k_larger_than_the_store_returns_everything(filled):
    assert len(filled.search(unit(1, 0, 0), 50)) == 3


def test_upserting_the_same_chunk_overwrites_it(filled):
    filled.upsert([CHUNKS[0]], np.array([unit(0, 0, 1)]), ["new"])
    assert filled.count() == 3 and filled.fingerprints()["a::0"] == "new"
    assert filled.search(unit(0, 0, 1), 1)[0].score == pytest.approx(1.0, abs=1e-5)


def test_delete_removes_points_and_ignores_unknown_ids(filled):
    filled.delete(["a::1", "does-not-exist"])
    assert filled.count() == 2 and "a::1" not in filled.fingerprints()
    filled.delete([])                      # nothing to do, must not fail


def test_delete_on_an_empty_store_is_harmless(store):
    store.delete(["x"])


def test_filter_by_one_value(filled):
    assert {h.chunk_id for h in filled.search(unit(1, 0, 0), 5, {"source": "a.md"})} == {"a::0", "a::1"}


def test_filter_by_a_list_means_any_of_them(filled):
    assert len(filled.search(unit(1, 0, 0), 5, {"doc_id": ["a", "b"]})) == 3


def test_two_filters_must_both_match(filled):
    assert [h.chunk_id for h in filled.search(unit(1, 0, 0), 5, {"topic": "health", "doc_id": "b"})] == ["b::0"]
    assert filled.search(unit(1, 0, 0), 5, {"topic": "health", "doc_id": "a"}) == []


def test_filter_with_no_match_returns_nothing(filled):
    assert filled.search(unit(1, 0, 0), 5, {"source": "zzz.md"}) == []


def test_unknown_filter_name_is_rejected(filled):
    with pytest.raises(ValueError, match="cannot filter"):
        filled.search(unit(1, 0, 0), 5, {"password": "x"})


def test_k_must_be_positive(filled):
    with pytest.raises(ValueError):
        filled.search(unit(1, 0, 0), 0)


def test_lengths_must_match(store):
    with pytest.raises(ValueError):
        store.upsert(CHUNKS, VECTORS[:2], FPS)


def test_both_stores_give_the_same_ranking():
    rng = np.random.default_rng(0)
    chunks = [chunk(f"d::{i}", "d", source="s.md") for i in range(40)]
    vectors = rng.normal(size=(40, 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    memory, qdrant = MemoryStore(), QdrantStore(QdrantClient(":memory:"), "parity")
    for s in (memory, qdrant):
        s.upsert(chunks, vectors, [str(i) for i in range(40)])
    for _ in range(5):
        q = rng.normal(size=8).astype(np.float32)
        q /= np.linalg.norm(q)
        a, b = memory.search(q, 10), qdrant.search(q, 10)
        assert [h.chunk_id for h in a] == [h.chunk_id for h in b]
        assert [h.score for h in a] == pytest.approx([h.score for h in b], abs=1e-4)


# ------------------------------------------------ Qdrant specifics
def test_point_ids_are_stable_valid_uuids():
    assert point_id("mars::0") == point_id("mars::0") != point_id("mars::1")
    assert str(uuid.UUID(point_id("mars::0"))) == point_id("mars::0")


def test_collection_is_created_with_cosine_distance_and_payload_indexes():
    client = QdrantClient(":memory:")
    QdrantStore(client, "c").upsert(CHUNKS, VECTORS, FPS)
    params = client.get_collection("c").config.params.vectors
    assert params.size == 3 and params.distance.value == "Cosine"


def test_a_collection_refuses_vectors_of_another_size():
    s = QdrantStore(QdrantClient(":memory:"), "c")
    s.upsert(CHUNKS, VECTORS, FPS)
    with pytest.raises(ValueError, match="QDRANT_COLLECTION"):
        s.upsert([CHUNKS[0]], np.array([unit(1, 0, 0, 0)]), ["x"])


def test_payload_keeps_the_readable_chunk_id_and_text():
    client = QdrantClient(":memory:")
    QdrantStore(client, "c").upsert(CHUNKS, VECTORS, FPS)
    point = client.retrieve("c", [point_id("a::0")])[0]
    assert point.payload["chunk_id"] == "a::0" and point.payload["text"] == "some text" and point.payload["source"] == "a.md"


def test_vectors_survive_closing_and_reopening_the_database(tmp_path):
    first = QdrantClient(path=str(tmp_path))
    QdrantStore(first, "c").upsert(CHUNKS, VECTORS, FPS)
    first.close()
    again = QdrantStore(QdrantClient(path=str(tmp_path)), "c")
    assert again.count() == 3 and again.fingerprints()["b::0"] == "f2"


def test_many_points_are_written_in_batches():
    many = [chunk(f"m::{i}", "m") for i in range(300)]
    vectors = np.tile(unit(1, 0, 0), (300, 1))
    s = QdrantStore(QdrantClient(":memory:"), "c")
    s.upsert(many, vectors, ["x"] * 300)
    assert s.count() == 300 and len(s.fingerprints()) == 300      # fingerprints() pages through 256 at a time


# ------------------------------------------------ helpers
def test_fingerprint_changes_with_the_text_or_the_model():
    assert fingerprint("a", "m1") == fingerprint("a", "m1")
    assert len({fingerprint("a", "m1"), fingerprint("b", "m1"), fingerprint("a", "m2")}) == 3


def test_normalise_filters():
    assert normalise_filters({"source": "a.md", "doc_id": ["x", "y"]}) == {"source": ["a.md"], "doc_id": ["x", "y"]}
    assert normalise_filters(None) == {}
    with pytest.raises(ValueError):
        normalise_filters({"source": []})


# ------------------------------------------------ sync: embed only what changed
class CountingEmbedder:
    def __init__(self, model_name="fake"):
        self.model_name = model_name
        self.texts_embedded = 0

    def embed_texts(self, texts, normalize=True):
        self.texts_embedded += len(texts)
        return np.array([unit(len(t), 1, 1) for t in texts], dtype=np.float32)

    def embed_text(self, text, normalize=True):
        return unit(len(text), 1, 1)


def texts_chunks(*texts):
    return [chunk(f"d::{i}", "d", t) for i, t in enumerate(texts)]


def test_first_sync_embeds_everything(store):
    emb = CountingEmbedder()
    report = sync_store(store, texts_chunks("one", "two", "three"), emb)
    assert (report.added, report.updated, report.removed, report.unchanged) == (3, 0, 0, 0)
    assert emb.texts_embedded == 3 and store.count() == 3


def test_second_sync_embeds_nothing(store):
    emb = CountingEmbedder()
    chunks = texts_chunks("one", "two", "three")
    sync_store(store, chunks, emb)
    report = sync_store(store, chunks, emb)
    assert report.unchanged == 3 and report.embedded == 0 and emb.texts_embedded == 3


def test_a_changed_chunk_is_embedded_again_and_a_removed_one_deleted(store):
    emb = CountingEmbedder()
    sync_store(store, texts_chunks("one", "two", "three"), emb)
    report = sync_store(store, texts_chunks("one", "TWO CHANGED"), emb)
    assert (report.added, report.updated, report.removed, report.unchanged) == (0, 1, 1, 1)
    assert store.count() == 2 and emb.texts_embedded == 4


def test_a_new_embedding_model_re_embeds_everything(store):
    chunks = texts_chunks("one", "two")
    sync_store(store, chunks, CountingEmbedder("model-a"))
    other = CountingEmbedder("model-b")
    assert sync_store(store, chunks, other).updated == 2 and other.texts_embedded == 2


def test_duplicate_chunk_ids_are_rejected(store):
    with pytest.raises(ValueError):
        sync_store(store, [chunk("x", "d"), chunk("x", "d")], CountingEmbedder())


# ------------------------------------------------ the search service on a store
def test_second_launch_with_a_saved_qdrant_embeds_nothing(tmp_path):
    chunks = texts_chunks("alpha beta", "gamma delta", "epsilon")

    def launch(emb):
        client = QdrantClient(path=str(tmp_path))
        service = SearchService(chunks, emb, QdrantStore(client, "c"))
        client.close()
        return service

    first, second = CountingEmbedder(), CountingEmbedder()
    assert launch(first).sync.embedded == 3 and first.texts_embedded == 3
    assert launch(second).sync.embedded == 0 and second.texts_embedded == 0


def test_service_gives_the_same_results_on_both_stores():
    chunks = texts_chunks("alpha beta", "gamma delta", "epsilon zeta eta")
    memory = SearchService(chunks, CountingEmbedder(), MemoryStore())
    qdrant = SearchService(chunks, CountingEmbedder(), QdrantStore(QdrantClient(":memory:"), "c"))
    for method in ("vector", "bm25", "hybrid"):
        assert [r.chunk.chunk_id for r in memory.search("gamma", method, 3)] == [r.chunk.chunk_id for r in qdrant.search("gamma", method, 3)]


# ------------------------------------------------ hybrid search with a store plugged in
def test_hybrid_can_take_its_semantic_ranking_from_a_function():
    chunks = texts_chunks("moon landing", "vitamin c", "sun and stars")
    seen = {}

    def semantic(vector, n, filters):
        seen["n"], seen["filters"] = n, filters
        return [("d::2", 0.9), ("d::1", 0.4)]

    hits = HybridIndex(chunks, CountingEmbedder(), semantic_search=semantic).search("moon", k=3, filters={"doc_id": "d"})
    assert seen == {"n": 20, "filters": {"doc_id": ["d"]}}
    assert hits[0].chunk.chunk_id in {"d::0", "d::2"} and hits[0].semantic_rank in (None, 1)
    assert {h.chunk.chunk_id: h.semantic_score for h in hits}["d::2"] == 0.9


def test_hybrid_matrix_version_applies_filters_to_both_searches():
    chunks = [chunk("x::0", "x", "moon landing", source="x.md"), chunk("y::0", "y", "moon rocks", source="y.md")]
    hits = HybridIndex(chunks, CountingEmbedder()).search("moon", k=5, filters={"source": "y.md"})
    assert [h.chunk.chunk_id for h in hits] == ["y::0"]


# ------------------------------------------------ settings and factory
def settings(tmp_path, **env):
    return Settings.from_env({"RAG_DATA_DIR": str(tmp_path), **env})


def test_default_store_is_qdrant_running_inside_the_app(tmp_path):
    s = settings(tmp_path)
    assert (s.vector_store, s.qdrant_url, s.qdrant_collection, s.qdrant_api_key) == ("qdrant", None, "rag_chunks", None)


def test_store_settings_come_from_the_environment(tmp_path):
    s = settings(tmp_path, VECTOR_STORE="Memory", QDRANT_URL="http://q:6333", QDRANT_COLLECTION="c2", QDRANT_API_KEY="k")
    assert (s.vector_store, s.qdrant_url, s.qdrant_collection, s.qdrant_api_key) == ("memory", "http://q:6333", "c2", "k")


def test_empty_qdrant_url_means_not_set(tmp_path):
    assert settings(tmp_path, QDRANT_URL="  ").qdrant_url is None


def test_unknown_store_name_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="VECTOR_STORE"):
        settings(tmp_path, VECTOR_STORE="pinecone")


def test_factory_builds_a_memory_store(tmp_path):
    assert isinstance(make_vector_store(settings(tmp_path, VECTOR_STORE="memory")), MemoryStore)


def test_factory_builds_local_qdrant_in_the_data_folder(tmp_path):
    store = make_vector_store(settings(tmp_path))
    assert isinstance(store, QdrantStore) and store.label == "qdrant:rag_chunks"
    assert (tmp_path / "qdrant").is_dir()
    store.client.close()


def test_search_ignores_vectors_of_chunks_this_process_never_loaded():
    """Two app processes can share one Qdrant; one may have stored newer chunks. That must not crash the other."""
    chunks = texts_chunks("alpha beta", "gamma delta")
    store = MemoryStore()
    service = SearchService(chunks, CountingEmbedder(), store)
    newer = chunk("newer::0", "newer", "alpha beta alpha")                     # stored by "another process"
    store.upsert([newer], np.array([unit(len("alpha beta alpha"), 1, 1)]), ["x"])
    for method in ("vector", "hybrid"):
        found = [r.chunk.chunk_id for r in service.search("alpha beta alpha", method, 5)]
        assert "newer::0" not in found and found
