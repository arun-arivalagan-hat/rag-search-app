"""Step 13a: the small contracts that keep external sources loosely coupled.

Three ideas, each in its own place, so each can change without touching the others:

    DocumentSource   WHAT to fetch and how to turn it into ``Document`` objects.
                     It talks to a ``ToolCaller`` and knows nothing about processes or the MCP library.
    ToolCaller       HOW a tool is called: "call tool X with these arguments, get text back".
                     The real one speaks MCP (``mcp_client.py``); tests use a fake one.
    Document         the project's own type. Once a source has produced Documents, the
                     rest of the app (clean, chunk, embed, search) cannot tell where they came from.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, ClassVar, Protocol

from rag_lab.types import Document


class SourceError(RuntimeError):
    """A source could not be read (server missing, tool failed, bad reply). Safe to show: it never contains secrets."""


@dataclass(frozen=True)
class ToolResult:
    """What a tool returned, reduced to plain text so sources do not depend on the MCP library."""

    texts: tuple[str, ...] = ()            # text blocks, in order
    resources: tuple[str, ...] = ()        # text inside embedded resources (the GitHub server returns file contents this way)
    is_error: bool = False

    @property
    def text(self) -> str:
        return "\n".join(self.texts)

    def require_ok(self, what: str) -> ToolResult:
        """Return self, or raise ``SourceError`` naming ``what`` if the tool reported an error."""
        if self.is_error:
            raise SourceError(f"{what}: {(self.text or 'the tool reported an error')[:200]}")
        return self


class ToolCaller(Protocol):
    async def call(self, tool: str, arguments: dict[str, Any]) -> ToolResult:
        """Call one tool on the connected server."""


@dataclass(frozen=True)
class SourceResult:
    documents: list[Document]
    failed: list[str]      # ids (or id prefixes) that could not be read this time; their previous copy is kept


class DocumentSource(Protocol):
    name: str
    source_type: ClassVar[str]

    async def load(self, caller: ToolCaller) -> SourceResult:
        """Fetch everything this source is configured for and return it as Documents."""


# ------------------------------------------------ shared helpers
_SLUG_UNSAFE = re.compile(r"[^a-z0-9._/-]+")
_H1 = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)
NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")


def slug(text: str) -> str:
    """A safe, stable id fragment: lower case, only a-z 0-9 . _ / -."""
    return _SLUG_UNSAFE.sub("-", text.strip().casefold()).strip("-")


def doc_id_for(source_name: str, item: str) -> str:
    """The id of the document made from ``item`` (a path or address). One place, so a source can name
    an item it failed to read exactly the way the document would have been named."""
    return f"{source_name}:{slug(item)}"


def title_from(text: str, fallback: str) -> str:
    """The first Markdown heading, else ``fallback``."""
    match = _H1.search(text)
    return (match.group(1) if match else fallback)[:200]


def has_extension(path: str, allowed: Sequence[str]) -> bool:
    return path.casefold().endswith(tuple(a.casefold() for a in allowed))


def make_document(
    *,
    source_name: str,
    source_type: str,
    item_id: str,
    text: str,
    origin: str,
    title: str,
    url: str | None = None,
    file_type: str = "text",
    topic: str | None = None,
    truncated: bool = False,
    fetched_at: datetime | None = None,
) -> Document:
    """Build the ``Document`` every source returns, with the same metadata keys everywhere.

    ``doc_id`` is ``"{source_name}:{item}"``, stable between syncs, so the vector store can tell
    an updated document from a new one. ``source`` is the human-readable origin the result card shows.
    """
    when = (fetched_at or datetime.now(UTC)).replace(microsecond=0).isoformat()
    metadata: dict[str, Any] = {
        "source": origin,
        "source_type": source_type,
        "source_name": source_name,
        "title": title,
        "file_type": file_type,
        "fetched_at": when,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "char_count": len(text),
        "truncated": truncated,
    }
    if url:
        metadata["url"] = url
    if topic:
        metadata["topic"] = topic
    return Document(doc_id=doc_id_for(source_name, item_id), text=text, metadata=metadata)


def trim(text: str, max_chars: int) -> tuple[str, bool]:
    """Cut ``text`` to ``max_chars``; also says whether anything was cut."""
    return (text[:max_chars], True) if len(text) > max_chars else (text, False)
