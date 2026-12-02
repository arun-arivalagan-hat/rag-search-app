"""Step 13h: the document cache: where synced documents rest between a sync and a server start.

    sync (slow, talks to MCP, needs tokens)  ──writes──►  data/sources_cache/<name>.json
    server start (fast, offline, no tokens)  ◄──reads───  data/sources_cache/<name>.json

Keeping the two apart is the important design choice: starting the app never depends on Node,
Docker, the network or a GitHub token, and a failed sync never removes what the last good sync saved.
One file per source, replaced atomically (written to a temp file, then renamed), so a crash in the
middle of a sync cannot leave a half-written file.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path

from rag_lab.sources.base import NAME_PATTERN
from rag_lab.types import Document

log = logging.getLogger("rag_lab.sources")


class CacheError(RuntimeError):
    """A cache file exists but cannot be read."""


class DocumentCache:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def _path(self, name: str) -> Path:
        if not NAME_PATTERN.match(name):                  # also blocks "../" tricks
            raise ValueError(f"invalid source name {name!r}")
        return self.directory / f"{name}.json"

    def save(self, name: str, source_type: str, documents: list[Document]) -> Path:
        path = self._path(name)
        self.directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "source_name": name,
            "source_type": source_type,
            "synced_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
            "documents": [{"doc_id": d.doc_id, "text": d.text, "metadata": dict(d.metadata)} for d in documents],
        }
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(temp, path)
        return path

    def load(self, name: str) -> list[Document]:
        """The cached documents of one source; an empty list if it was never synced."""
        path = self._path(name)
        if not path.exists():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return [Document(doc_id=d["doc_id"], text=d["text"], metadata=d.get("metadata", {})) for d in raw["documents"]]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise CacheError(f"{path.name} is unreadable ({type(exc).__name__}); run the sync again") from exc

    def names(self) -> list[str]:
        return sorted(p.stem for p in self.directory.glob("*.json")) if self.directory.is_dir() else []

    def load_all(self) -> list[Document]:
        """Every cached document, for the server. A damaged file is skipped with a warning, never fatal."""
        documents: list[Document] = []
        for name in self.names():
            try:
                documents.extend(self.load(name))
            except (CacheError, ValueError) as exc:
                log.warning("skipping cached source '%s': %s", name, exc)
        return documents
