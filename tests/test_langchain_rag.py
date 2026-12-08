"""Offline tests for rag_lab.langchain_rag: fake embeddings and a fake chat model, so no API key is needed."""

from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag_lab.langchain_rag import RAGConfig, RAGPipeline
from rag_lab.langchain_rag.chunking import Chunker
from rag_lab.langchain_rag.loaders import DocumentLoader

SAMPLE_DOCS = Path(__file__).resolve().parents[1] / "data" / "sample_docs"


@pytest.fixture
def corpus(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "space_moon.md").write_text("# The Moon\n\nThe Moon orbits the Earth.\n\nIt has no atmosphere.")
    (folder / "health_sleep.txt").write_text("Adults need seven to nine hours of sleep.")
    (folder / "notes.json").write_text("{}")   # an unsupported type: must be skipped
    return folder


@pytest.fixture
def pipeline(corpus, tmp_path):
    config = RAGConfig(corpus_dir=corpus, persist_dir=tmp_path / "chroma", chunk_size=80, chunk_overlap=10)
    return RAGPipeline(config, embeddings=DeterministicFakeEmbedding(size=16), llm=FakeListChatModel(responses=["fake answer"]))


def test_loader_reads_text_and_skips_other_files(corpus):
    docs = DocumentLoader().load_folder(corpus, progress=False)
    assert {d.metadata["source"] for d in docs} == {"space_moon.md", "health_sleep.txt"}
    assert {d.metadata["topic"] for d in docs} == {"space", "health"}


def test_loader_reads_a_pdf_one_document_per_page():
    docs = DocumentLoader().load_file(SAMPLE_DOCS / "space_black_holes.pdf")
    assert [d.metadata["page"] for d in docs] == list(range(1, len(docs) + 1))
    assert all(d.metadata["source"] == "space_black_holes.pdf" for d in docs)


def test_chunk_ids_are_unique_and_stable(corpus):
    docs = DocumentLoader().load_folder(corpus, progress=False)
    chunker = Chunker(chunk_size=40, chunk_overlap=5)
    chunks, ids = chunker.split(docs)
    assert len(ids) == len(chunks) > 2
    assert len(set(ids)) == len(ids)
    assert chunker.split(docs)[1] == ids


def test_ingest_is_idempotent_and_force_rebuilds(pipeline):
    first = pipeline.ingest(progress=False)
    assert first > 0
    assert pipeline.ingest(progress=False) == first             # second run adds nothing
    assert pipeline.ingest(force=True, progress=False) == first  # wiped and rebuilt, same chunks


def test_ask_returns_answer_sources_and_prompt(pipeline):
    pipeline.ingest(progress=False)
    result = pipeline.ask("How long should adults sleep?", k=2)
    assert result.answer == "fake answer"
    assert len(result.hits) == 2
    assert all(0.0 <= hit.distance <= 2.0 for hit in result.hits)
    assert "How long should adults sleep?" in result.prompt
    assert all(f"[{hit.source}]" in result.prompt for hit in result.hits)


def test_metadata_filter_limits_the_search(pipeline):
    pipeline.ingest(progress=False)
    hits = pipeline.search("anything", k=5, filter={"topic": "health"})
    assert hits and {hit.source for hit in hits} == {"health_sleep.txt"}
