"""Step 13d: web pages turned into text, through the MCP fetch server.

The fetch server downloads a page (respecting robots.txt), converts it to Markdown, and returns it
in pieces. Every piece starts with ``Contents of <url>:`` and a cut-off piece ends with an
``<error>Content truncated ... start_index N ...</error>`` line telling us where to continue.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import ClassVar
from urllib.parse import urlparse

from rag_lab.sources.base import SourceError, SourceResult, ToolCaller, doc_id_for, make_document, title_from, trim

log = logging.getLogger("rag_lab.sources")

_PREFIX = re.compile(r"\AContents of \S+?:\n")
_TRUNCATED = re.compile(r"\n*<error>Content truncated\. Call the fetch tool with a start_index of (\d+) to get more content\.</error>\s*\Z")
PIECE_CHARS = 20_000            # characters asked per call
MAX_PIECES = 20                 # safety stop: one page can never loop forever


@dataclass(frozen=True)
class WebSource:
    name: str
    urls: tuple[str, ...]
    max_chars: int = 100_000                    # per page
    topic: str | None = None
    source_type: ClassVar[str] = "web"

    def __post_init__(self) -> None:
        if not self.urls:
            raise ValueError(f"{self.name}: urls needs at least one address")
        for url in self.urls:
            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise ValueError(f"{self.name}: only http(s) addresses are allowed, got {url!r}")
        if self.max_chars < 1:
            raise ValueError(f"{self.name}: max_chars must be at least 1")

    async def _page(self, caller: ToolCaller, url: str) -> str:
        """The whole page as Markdown, following the "truncated" hints."""
        parts: list[str] = []
        start = 0
        for _ in range(MAX_PIECES):
            reply = (await caller.call("fetch", {"url": url, "max_length": PIECE_CHARS, "start_index": start})).require_ok(url)
            piece = _PREFIX.sub("", reply.text, count=1)
            more = _TRUNCATED.search(piece)
            parts.append(_TRUNCATED.sub("", piece))
            if not more or sum(map(len, parts)) >= self.max_chars:
                break
            nxt = int(more.group(1))
            if nxt <= start:
                raise SourceError(f"{url}: the server did not move forward")
            start = nxt
        return "".join(parts)

    async def load(self, caller: ToolCaller) -> SourceResult:
        documents, failed = [], []
        for url in self.urls:
            item = url.split("://", 1)[1]
            try:
                text = await self._page(caller, url)
            except SourceError as exc:
                log.warning("%s: could not fetch %s (%s)", self.name, url, exc)
                failed.append(doc_id_for(self.name, item))
                continue
            if not text.strip():
                continue
            text, cut = trim(text, self.max_chars)
            documents.append(
                make_document(
                    source_name=self.name, source_type=self.source_type, item_id=item, text=text, origin=url,
                    title=title_from(text, item), url=url, file_type="markdown", topic=self.topic, truncated=cut,
                )
            )
        return SourceResult(documents, failed)
