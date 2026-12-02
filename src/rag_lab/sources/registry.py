"""Step 13g: the one place that knows which source types exist and which server runs each.

To add a new kind of source: write a ``DocumentSource`` class, add a builder here and a launcher
here. Nothing else in the project changes.

Server versions are pinned on purpose. ``npx`` and ``uvx`` would otherwise download "whatever is
newest" every run, and the GitHub image is pinned by digest. Update these deliberately, then re-run
``python scripts/sync_sources.py --dry-run`` to check the new version still behaves.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_lab.sources.base import DocumentSource, SourceError
from rag_lab.sources.config import ConfigError, SourceSpec, read_specs
from rag_lab.sources.filesystem import FilesystemSource
from rag_lab.sources.github import GithubSource, RepoSpec
from rag_lab.sources.mcp_client import ServerLaunch
from rag_lab.sources.web import WebSource

FILESYSTEM_SERVER = "@modelcontextprotocol/server-filesystem@2.4.1"       # npm, run with npx
FETCH_SERVER = "mcp-server-fetch==2026.11.27"                               # PyPI, run with uvx
GITHUB_IMAGE = "ghcr.io/github/github-mcp-server@sha256:f8ee4dedc7d5c8cb32854ab91cc92a31c55a8a5510708cf8742e9f9427588ca6"
DEFAULT_TOKEN_ENV = "GITHUB_TOKEN"


@dataclass(frozen=True)
class ConfiguredSource:
    spec: SourceSpec
    source: DocumentSource

    @property
    def name(self) -> str:
        return self.spec.name


def _take(spec: SourceSpec, allowed: set[str]) -> dict[str, Any]:
    unknown = set(spec.options) - allowed
    if unknown:
        raise ConfigError(f"source '{spec.name}': unknown option(s) {sorted(unknown)}; allowed: {sorted(allowed)}")
    return dict(spec.options)


def _tuple(spec: SourceSpec, key: str, value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ConfigError(f"source '{spec.name}': {key} must be a list of strings")
    return tuple(value)


def _filesystem(spec: SourceSpec, base: Path) -> FilesystemSource:
    o = _take(spec, {"root", "include", "max_files", "max_chars", "topic"})
    if "root" not in o:
        raise ConfigError(f"source '{spec.name}': root is required")
    root = (base / Path(str(o["root"])).expanduser()).resolve()      # a relative root starts at the sources file's folder; the server compares real paths
    if not root.is_dir():
        raise ConfigError(f"source '{spec.name}': {root} is not a folder")
    if "include" in o:
        o["include"] = _tuple(spec, "include", o["include"])
    return _make(spec, FilesystemSource, {**o, "root": str(root)})


def _web(spec: SourceSpec, base: Path) -> WebSource:
    o = _take(spec, {"urls", "max_chars", "topic"})
    return _make(spec, WebSource, {**o, "urls": _tuple(spec, "urls", o.get("urls"))})


def _github(spec: SourceSpec, base: Path) -> GithubSource:
    o = _take(spec, {"repos", "include", "max_files", "max_chars", "max_depth", "topic", "token_env"})
    o.pop("token_env", None)                                # used by the launcher, not by the source
    repos = []
    for item in o.get("repos") or []:
        if isinstance(item, str):
            item = {"repo": item}
        if not isinstance(item, dict) or set(item) - {"repo", "paths", "ref"}:
            raise ConfigError(f"source '{spec.name}': each repo is 'owner/name' or an object with repo, paths, ref")
        extra = {"paths": _tuple(spec, "paths", item["paths"])} if "paths" in item else {}      # else RepoSpec's default
        try:
            repos.append(RepoSpec(item.get("repo", ""), ref=item.get("ref"), **extra))
        except ValueError as exc:
            raise ConfigError(f"source '{spec.name}': {exc}") from exc
    if "include" in o:
        o["include"] = _tuple(spec, "include", o["include"])
    return _make(spec, GithubSource, {**o, "repos": tuple(repos)})


def _make(spec: SourceSpec, cls: type, options: dict[str, Any]) -> Any:
    try:
        return cls(name=spec.name, **options)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"source '{spec.name}': {exc}") from exc


BUILDERS: dict[str, Callable[[SourceSpec, Path], DocumentSource]] = {
    "filesystem": _filesystem,
    "web": _web,
    "github": _github,
}


def build_source(spec: SourceSpec, base: Path | None = None) -> DocumentSource:
    """Build the source for one entry. ``base`` is where a relative folder path starts (default: the current folder)."""
    try:
        builder = BUILDERS[spec.type]
    except KeyError:
        raise ConfigError(f"source '{spec.name}': unknown type {spec.type!r}; choose one of {sorted(BUILDERS)}") from None
    return builder(spec, base or Path.cwd())


def load_sources(path: Path) -> list[ConfiguredSource]:
    """Read the sources file and build every source, failing early on the first mistake."""
    return [ConfiguredSource(spec, build_source(spec, path.parent)) for spec in read_specs(path)]


# ------------------------------------------------ which server runs each source
def launch_for(configured: ConfiguredSource, environ: Mapping[str, str] | None = None) -> ServerLaunch:
    """The command that starts the MCP server for this source."""
    environ = os.environ if environ is None else environ
    source = configured.source
    if isinstance(source, FilesystemSource):
        return ServerLaunch("npx", ("-y", FILESYSTEM_SERVER, "--read-only", source.root))
    if isinstance(source, WebSource):
        return ServerLaunch("uvx", (FETCH_SERVER,))
    if isinstance(source, GithubSource):
        token_env = str(configured.spec.options.get("token_env") or DEFAULT_TOKEN_ENV)
        token = environ.get(token_env, "").strip()
        if not token:
            raise SourceError(f"{token_env} is not set. Put a GitHub token with read access in .env (see .env.example).")
        return ServerLaunch(
            "docker",
            # "-e NAME" without a value tells docker to copy NAME from its own environment,
            # so the token is never written on the command line.
            ("run", "-i", "--rm", "-e", "GITHUB_PERSONAL_ACCESS_TOKEN", "-e", "GITHUB_READ_ONLY=1", "-e", "GITHUB_TOOLSETS=repos", GITHUB_IMAGE),
            {"GITHUB_PERSONAL_ACCESS_TOKEN": token},
        )
    raise SourceError(f"no server is known for source type {source.source_type!r}")
