"""Step 11e: pick the vector store from the settings (``VECTOR_STORE``)."""

from __future__ import annotations

from rag_lab.config import Settings
from rag_lab.vectorstore.base import VectorStore
from rag_lab.vectorstore.memory import MemoryStore


def make_vector_store(settings: Settings) -> VectorStore:
    """``memory``: the NumPy matrix. ``qdrant``: a Qdrant server if ``QDRANT_URL`` is set,
    otherwise Qdrant running inside this process and saving to ``data/qdrant``."""
    if settings.vector_store == "memory":
        return MemoryStore()
    from qdrant_client import QdrantClient      # imported here so "memory" works without the package

    from rag_lab.vectorstore.qdrant import QdrantStore

    if settings.qdrant_url:
        client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=30)
    else:
        path = settings.data_dir / "qdrant"
        path.mkdir(parents=True, exist_ok=True)
        client = QdrantClient(path=str(path))
    return QdrantStore(client, settings.qdrant_collection)
