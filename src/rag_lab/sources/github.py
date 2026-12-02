"""Step 13e: files from GitHub repositories, through GitHub's official MCP server.

The server runs read-only and with only the "repos" tools. For each configured repository we list
the chosen paths (a folder is walked down to ``max_depth``) and read the documentation files in it.

``get_file_contents`` answers two ways: for a folder, a JSON list of entries; for a file, the
file text as an embedded resource. ``parse_contents`` is the one place that knows those shapes.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, ClassVar

from rag_lab.sources.base import (
    SourceError,
    SourceResult,
    ToolCaller,
    ToolResult,
    doc_id_for,
    has_extension,
    make_document,
    title_from,
    trim,
)

log = logging.getLogger("rag_lab.sources")


@dataclass(frozen=True)
class RepoSpec:
    repo: str                                       # "owner/name"
    paths: tuple[str, ...] = ("README.md", "docs")  # files or folders inside the repo
    ref: str | None = None                          # branch, tag or commit; None = the default branch

    def __post_init__(self) -> None:
        owner, _, name = self.repo.partition("/")
        if not owner or not name or "/" in name:
            raise ValueError(f"repo must look like 'owner/name', got {self.repo!r}")
        if not self.paths:
            raise ValueError(f"{self.repo}: paths needs at least one entry")


_SIMILAR_PATHS = re.compile(r"matching files: \[(.*?)\]")


def parse_contents(result: ToolResult) -> tuple[str, Any]:
    """``("dir", [entries])`` for a folder or ``("file", text)`` for a file."""
    if result.resources:
        return "file", result.resources[0]
    if result.text.startswith("Resolved potential matches"):
        # For a path that does not exist but resembles real ones, the server answers with a guess
        # instead of an error. Turn that into a clear message that names the guess.
        hint = _SIMILAR_PATHS.search(result.text)
        similar = hint.group(1).replace('"', "") if hint else "none"
        raise SourceError(f"no such path in the repository (similar paths: {similar})")
    try:
        data = json.loads(result.text)
    except json.JSONDecodeError:
        raise SourceError("get_file_contents returned neither a file nor a folder listing") from None
    entries = data.get("entries") if isinstance(data, dict) else data
    if not isinstance(entries, list):
        raise SourceError("get_file_contents returned an unexpected folder listing")
    return "dir", entries


@dataclass(frozen=True)
class GithubSource:
    name: str
    repos: tuple[RepoSpec, ...]
    include: tuple[str, ...] = (".md", ".mdx", ".txt", ".rst")
    max_files: int = 100                            # per repository
    max_chars: int = 200_000
    max_depth: int = 3                              # how many folder levels to walk down
    topic: str | None = None
    source_type: ClassVar[str] = "github"

    def __post_init__(self) -> None:
        if not self.repos:
            raise ValueError(f"{self.name}: repos needs at least one repository")
        if self.max_files < 1 or self.max_chars < 1 or self.max_depth < 0:
            raise ValueError(f"{self.name}: max_files and max_chars must be at least 1, max_depth at least 0")

    async def _read(self, caller: ToolCaller, repo: RepoSpec, path: str) -> tuple[str, Any]:
        owner, name = repo.repo.split("/")
        args: dict[str, Any] = {"owner": owner, "repo": name, "path": path}
        if repo.ref:
            args["ref"] = repo.ref
        return parse_contents((await caller.call("get_file_contents", args)).require_ok(f"{repo.repo}/{path}"))

    async def _collect(self, caller: ToolCaller, repo: RepoSpec, path: str, depth: int, files: list[str], failed: list[str]) -> None:
        """Add the document files under ``path`` to ``files``; folders are walked down to ``max_depth``."""
        try:
            kind, payload = await self._read(caller, repo, path)
        except SourceError as exc:
            log.warning("%s: could not read %s/%s (%s)", self.name, repo.repo, path, exc)
            failed.append(doc_id_for(self.name, f"{repo.repo}/{path}"))
            return
        if kind == "file":
            if has_extension(path, self.include):
                files.append(path)
            return
        if depth >= self.max_depth:
            return
        for entry in sorted(payload, key=lambda e: str(e.get("path", ""))):
            child = str(entry.get("path") or "")
            if not child:
                continue
            if entry.get("type") == "dir":
                await self._collect(caller, repo, child, depth + 1, files, failed)
            elif entry.get("type") == "file" and has_extension(child, self.include):
                files.append(child)

    async def load(self, caller: ToolCaller) -> SourceResult:
        documents, failed = [], []
        for repo in self.repos:
            files: list[str] = []
            for path in repo.paths:
                await self._collect(caller, repo, path.strip("/"), 0, files, failed)
            files = list(dict.fromkeys(files))          # the same file reached twice is read once
            if len(files) > self.max_files:
                log.warning("%s: %s has %d matching files, reading the first %d", self.name, repo.repo, len(files), self.max_files)
                files = files[: self.max_files]
            for path in files:
                try:
                    kind, text = await self._read(caller, repo, path)
                    if kind != "file":
                        raise SourceError(f"{path} is not a file")
                except SourceError as exc:
                    log.warning("%s: could not read %s/%s (%s)", self.name, repo.repo, path, exc)
                    failed.append(doc_id_for(self.name, f"{repo.repo}/{path}"))
                    continue
                if not text.strip():
                    continue
                text, cut = trim(text, self.max_chars)
                markdown = path.casefold().endswith((".md", ".mdx", ".markdown"))
                documents.append(
                    make_document(
                        source_name=self.name, source_type=self.source_type, item_id=f"{repo.repo}/{path}", text=text,
                        origin=f"{repo.repo}/{path}", title=title_from(text, PurePosixPath(path).stem),
                        url=f"https://github.com/{repo.repo}/blob/{repo.ref or 'HEAD'}/{path}",
                        file_type="markdown" if markdown else "text", topic=self.topic, truncated=cut,
                    )
                )
        return SourceResult(documents, failed)
