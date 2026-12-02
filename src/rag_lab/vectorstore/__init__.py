"""Step 11: where the chunk vectors live.

    base.py     the VectorStore interface, payloads, fingerprints, filters
    memory.py   the original NumPy matrix (nothing saved; re-embeds every launch)
    qdrant.py   Qdrant: saved to disk, HNSW index, payload filters
    sync.py     embed only new or changed chunks, delete removed ones
    factory.py  choose the store from settings (VECTOR_STORE=memory|qdrant)
"""

from rag_lab.vectorstore.base import FILTER_FIELDS, VectorHit, VectorStore, fingerprint, normalise_filters
from rag_lab.vectorstore.factory import make_vector_store
from rag_lab.vectorstore.memory import MemoryStore
from rag_lab.vectorstore.sync import SyncReport, sync_store

__all__ = [
    "FILTER_FIELDS",
    "MemoryStore",
    "SyncReport",
    "VectorHit",
    "VectorStore",
    "fingerprint",
    "make_vector_store",
    "normalise_filters",
    "sync_store",
]
