"""Step 13c: documents from a folder, read through the MCP filesystem server.

The server is started read-only and can only see ``root``. We ask it for the folder tree, pick the
files whose extension is allowed, and read each one. PDFs are not supported here: this server
returns binary files as base64, not text.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, ClassVar

from rag_lab.sources.base import (
    SourceError,
    SourceResult,
    ToolCaller,
    doc_id_for,
    has_extension,
    make_document,
    title_from,
    trim,
)

log = logging.getLogger("rag_lab.sources")


def walk_tree(nodes: list[dict[str, Any]], prefix: str = "") -> Iterator[str]:
    """Relative file paths from ``directory_tree`` output (``[{"name", "type", "children"?}, ...]``)."""
    for node in nodes:
        if node.get("type") == "file":
            yield f"{prefix}{node['name']}"
        elif node.get("type") == "directory":
            yield from walk_tree(node.get("children", []), f"{prefix}{node['name']}/")


@dataclass(frozen=True)
class FilesystemSource:
    name: str
    root: str                                   # absolute folder the server may read
    include: tuple[str, ...] = (".md", ".txt")
    max_files: int = 200
    max_chars: int = 200_000                    # per file; longer files are cut and marked truncated
    topic: str | None = None
    source_type: ClassVar[str] = "filesystem"

    def __post_init__(self) -> None:
        if not PurePosixPath(self.root).is_absolute():
            raise ValueError(f"{self.name}: root must be an absolute path, got {self.root!r}")
        if self.max_files < 1 or self.max_chars < 1:
            raise ValueError(f"{self.name}: max_files and max_chars must be at least 1")
        if not self.include:
            raise ValueError(f"{self.name}: include needs at least one extension")

    async def load(self, caller: ToolCaller) -> SourceResult:
        reply = (await caller.call("directory_tree", {"path": self.root})).require_ok("directory_tree")
        try:
            tree = json.loads(reply.text)
        except json.JSONDecodeError as exc:
            raise SourceError("directory_tree did not return JSON") from exc
        wanted = sorted(p for p in walk_tree(tree) if has_extension(p, self.include))
        if len(wanted) > self.max_files:
            log.warning("%s: %d matching files, reading the first %d", self.name, len(wanted), self.max_files)
            wanted = wanted[: self.max_files]

        documents, failed = [], []
        for rel in wanted:
            try:
                text = (await caller.call("read_text_file", {"path": f"{self.root.rstrip('/')}/{rel}"})).require_ok(rel).text
            except SourceError as exc:
                log.warning("%s: could not read %s (%s)", self.name, rel, exc)
                failed.append(doc_id_for(self.name, rel))
                continue
            if not text.strip():
                continue                                    # an empty file has nothing to search
            text, cut = trim(text, self.max_chars)
            markdown = rel.casefold().endswith((".md", ".markdown"))
            documents.append(
                make_document(
                    source_name=self.name, source_type=self.source_type, item_id=rel, text=text, origin=rel,
                    title=title_from(text, PurePosixPath(rel).stem), file_type="markdown" if markdown else "text",
                    topic=self.topic, truncated=cut,
                )
            )
        return SourceResult(documents, failed)
