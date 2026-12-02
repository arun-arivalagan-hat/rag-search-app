"""Environment-based configuration.

Every tunable (model names, paths, the OpenRouter key) comes from an environment
variable with a sensible default. Precedence, highest first:

    1. real environment variables
    2. a ``.env`` file (never overrides real env vars)
    3. defaults below

Nothing is read at import time: call :func:`get_settings` (or
:meth:`Settings.from_env`) so tests can inject their own environment.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# src/rag_lab/config.py -> repo root is three parents up.
_REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# Answers are written through OpenRouter: one key that reaches many models. Model ids look like
# "google/gemini-3.5-flash-lite"; the public list is https://openrouter.ai/api/v1/models
# (a listed model can still be refused for your account, so a real answer is the only proof).
DEFAULT_OPENROUTER_MODEL = "google/gemini-3.5-flash-lite"

# Vector storage: "qdrant" keeps vectors on disk between launches, "memory" rebuilds a NumPy matrix every launch.
VECTOR_STORES = ("qdrant", "memory")
DEFAULT_VECTOR_STORE = "qdrant"
DEFAULT_QDRANT_COLLECTION = "rag_chunks"

# Search refinement (step 12). The thresholds come from scripts/calibrate_relevance.py; re-run it if you change the models.
RERANK_MODES = ("off", "gate", "sort")
DEFAULT_RERANK_MODE = "gate"         # off: no cross-encoder | gate: second opinion for the cutoff | sort: also re-sort
DEFAULT_RERANK_CANDIDATES = 20       # first-stage hits the cross-encoder looks at
DEFAULT_CUTOFF_ENABLED = True
DEFAULT_MIN_RERANK_SCORE = -2.5      # keep a result if its reranker score is at least this ...
DEFAULT_MIN_COSINE = 0.37            # ... OR its cosine similarity is at least this (the two signals fail on different questions)
DEFAULT_MIN_COSINE_ALONE = 0.30      # cosine threshold when the reranker is off (gentler, because nothing can rescue a miss)

# Chunking defaults, chosen by comparing sizes on the labelled queries (step 7f).
DEFAULT_CHUNK_SIZE = 300      # characters per chunk (recursive chunking)
DEFAULT_CHUNK_OVERLAP = 50    # characters repeated from the previous chunk


@dataclass(frozen=True)
class Settings:
    """Immutable bag of settings. Frozen so it can be shared safely."""

    # Local models
    embedding_model: str
    rerank_model: str
    # Paths
    data_dir: Path
    # Answer generation (OpenRouter)
    openrouter_api_key: str | None = None
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL
    # Where the chunk vectors are stored
    vector_store: str = DEFAULT_VECTOR_STORE            # "qdrant" | "memory"
    qdrant_url: str | None = None                       # None: Qdrant runs in this process, saved to data/qdrant
    qdrant_api_key: str | None = None
    qdrant_collection: str = DEFAULT_QDRANT_COLLECTION
    # Search refinement: rerank the first-stage hits, then drop what does not look relevant
    rerank_mode: str = DEFAULT_RERANK_MODE              # "off" | "gate" | "sort"
    rerank_candidates: int = DEFAULT_RERANK_CANDIDATES
    cutoff_enabled: bool = DEFAULT_CUTOFF_ENABLED
    min_rerank_score: float = DEFAULT_MIN_RERANK_SCORE
    min_cosine: float = DEFAULT_MIN_COSINE
    min_cosine_alone: float = DEFAULT_MIN_COSINE_ALONE

    @property
    def sample_docs_dir(self) -> Path:
        """Folder that holds the sample documents."""
        return self.data_dir / "sample_docs"

    @property
    def eval_dir(self) -> Path:
        """Folder that holds the labelled evaluation questions."""
        return self.data_dir / "eval"

    @property
    def index_dir(self) -> Path:
        """Folder reserved for saved indexes."""
        return self.data_dir / "indexes"

    @property
    def sources_config(self) -> Path:
        """The list of external (MCP) sources to sync. Optional: no file means no external sources."""
        return self.data_dir / "sources.json"

    @property
    def sources_cache_dir(self) -> Path:
        """Where synced external documents rest between a sync and a server start."""
        return self.data_dir / "sources_cache"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from ``env`` (defaults to ``os.environ``).

        Passing an explicit mapping skips ``.env`` loading, which keeps tests
        hermetic.
        """
        if env is None:
            load_dotenv(override=False)
            env = os.environ

        def get(name: str, default: str) -> str:
            """Read one setting; an empty value counts as not set, so the default is used."""
            value = env.get(name, "").strip()
            return value or default  # empty string counts as "unset"

        data_dir = Path(get("RAG_DATA_DIR", str(_REPO_ROOT / "data"))).expanduser()
        if not data_dir.is_absolute():
            data_dir = (Path.cwd() / data_dir).resolve()

        vector_store = get("VECTOR_STORE", DEFAULT_VECTOR_STORE).lower()
        if vector_store not in VECTOR_STORES:
            raise ValueError(f"VECTOR_STORE must be one of {list(VECTOR_STORES)}, got {vector_store!r}")

        def flag(name: str, default: bool) -> bool:
            value = get(name, "on" if default else "off").lower()
            if value not in ("on", "off", "true", "false", "1", "0", "yes", "no"):
                raise ValueError(f"{name} must be on or off, got {value!r}")
            return value in ("on", "true", "1", "yes")

        def number(name: str, default: float, cast: type = float):
            try:
                return cast(get(name, str(default)))
            except ValueError:
                raise ValueError(f"{name} must be a number") from None

        rerank_mode = get("RERANK_MODE", DEFAULT_RERANK_MODE).lower()
        if rerank_mode not in RERANK_MODES:
            raise ValueError(f"RERANK_MODE must be one of {list(RERANK_MODES)}, got {rerank_mode!r}")
        rerank_candidates = number("RERANK_CANDIDATES", DEFAULT_RERANK_CANDIDATES, int)
        if rerank_candidates < 1:
            raise ValueError("RERANK_CANDIDATES must be at least 1")

        return cls(
            embedding_model=get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            rerank_model=get("RERANK_MODEL", DEFAULT_RERANK_MODEL),
            data_dir=data_dir,
            openrouter_api_key=_openrouter_key(env),
            openrouter_model=get("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL),
            vector_store=vector_store,
            qdrant_url=get("QDRANT_URL", "") or None,
            qdrant_api_key=get("QDRANT_API_KEY", "") or None,
            qdrant_collection=get("QDRANT_COLLECTION", DEFAULT_QDRANT_COLLECTION),
            rerank_mode=rerank_mode,
            rerank_candidates=rerank_candidates,
            cutoff_enabled=flag("RELEVANCE_CUTOFF", DEFAULT_CUTOFF_ENABLED),
            min_rerank_score=number("MIN_RERANK_SCORE", DEFAULT_MIN_RERANK_SCORE),
            min_cosine=number("MIN_COSINE", DEFAULT_MIN_COSINE),
            min_cosine_alone=number("MIN_COSINE_ALONE", DEFAULT_MIN_COSINE_ALONE),
        )

    def require_openrouter_key(self) -> str:
        """Return the OpenRouter key or fail with an actionable message."""
        if not self.openrouter_api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set. Put it in .env (see .env.example).")
        return self.openrouter_api_key


def _openrouter_key(env: Mapping[str, str]) -> str | None:
    """OPENROUTER_API_KEY, or the spelling OPEN_ROUTER_API_KEY (both are accepted)."""
    for name in ("OPENROUTER_API_KEY", "OPEN_ROUTER_API_KEY"):
        value = env.get(name, "").strip()
        if value:
            return value
    return None


def get_settings() -> Settings:
    """Convenience wrapper: settings from the real environment."""
    return Settings.from_env()
