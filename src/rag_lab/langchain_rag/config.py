"""Every setting of the LangChain RAG pipeline in one place."""

from dataclasses import dataclass
from pathlib import Path

# src/rag_lab/langchain_rag/config.py -> the repo root is four parents up.
REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class RAGConfig:
    # where the files are and where the vector database is saved
    corpus_dir: Path = REPO_ROOT / "data" / "sample_docs"
    persist_dir: Path = REPO_ROOT / "data" / "chroma_langchain"
    collection: str = "rag_demo"

    # models
    embedding_model: str = "models/gemini-embedding-001"
    llm_model: str = "gemini-3.5-flash-lite"

    # chunking
    chunk_size: int = 600
    chunk_overlap: int = 100

    # retrieval and embedding
    top_k: int = 4
    embed_batch_size: int = 8   # chunks sent to the embedding API per request
