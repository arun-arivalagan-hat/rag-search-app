"""Ingestion, step 3 and retrieval: the Chroma vector database behind one small class."""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from tqdm import tqdm

from rag_lab.langchain_rag.schemas import Hit


class ChromaStore:
    """Stores chunk vectors on disk and finds the nearest ones to a question (cosine distance)."""

    def __init__(self, embeddings: Embeddings, persist_dir: Path, collection: str) -> None:
        self._embeddings = embeddings
        self._persist_dir = str(persist_dir)
        self._collection = collection
        self._db = self._open()

    def _open(self) -> Chroma:
        return Chroma(
            collection_name=self._collection,
            embedding_function=self._embeddings,
            persist_directory=self._persist_dir,
            collection_metadata={"hnsw:space": "cosine"},   # only applies when the collection is created
        )

    def count(self) -> int:
        return len(self._db.get(include=[])["ids"])

    def add(self, chunks: list[Document], ids: list[str], batch_size: int = 8, progress: bool = True) -> None:
        """Embed and store chunks in batches. Existing ids are updated, not duplicated."""
        starts = range(0, len(chunks), batch_size)
        if progress:
            starts = tqdm(starts, desc="Embedding + storing", unit="batch")
        for start in starts:
            self._db.add_documents(chunks[start:start + batch_size], ids=ids[start:start + batch_size])

    def search(self, query: str, k: int, filter: dict | None = None) -> list[Hit]:
        pairs = self._db.similarity_search_with_score(query, k=k, filter=filter)
        return [Hit(document=doc, distance=distance) for doc, distance in pairs]

    def reset(self) -> None:
        """Delete everything in the collection (the next ingest re-embeds all chunks)."""
        self._db.delete_collection()
        self._db = self._open()
