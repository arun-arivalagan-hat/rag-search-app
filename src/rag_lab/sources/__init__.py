"""Step 13: documents from outside the repository, fetched through MCP servers.

    base.py        the contracts: DocumentSource, ToolCaller, ToolResult, and Document-building helpers
    mcp_client.py  the real ToolCaller (the only file that imports the MCP library)
    filesystem.py  a folder, via the filesystem server
    web.py         web pages, via the fetch server
    github.py      repository files, via GitHub's server
    config.py      read data/sources.json
    registry.py    source types, pinned server versions, how each server is started
    cache.py       synced documents rest here (data/sources_cache/) so starting the app is offline and fast
    sync.py        fetch every source, isolate failures, never lose the last good copy

Flow:  ``python scripts/sync_sources.py``  ->  MCP servers  ->  Documents  ->  cache
       server start                         ->  cache       ->  the normal clean / chunk / embed / search pipeline
"""

from rag_lab.sources.base import DocumentSource, SourceError, SourceResult, ToolCaller, ToolResult
from rag_lab.sources.cache import CacheError, DocumentCache
from rag_lab.sources.config import ConfigError, SourceSpec, read_specs
from rag_lab.sources.registry import ConfiguredSource, build_source, launch_for, load_sources
from rag_lab.sources.sync import SourceReport, sync_one, sync_sources

__all__ = [
    "CacheError",
    "ConfigError",
    "ConfiguredSource",
    "DocumentCache",
    "DocumentSource",
    "SourceError",
    "SourceReport",
    "SourceResult",
    "SourceSpec",
    "ToolCaller",
    "ToolResult",
    "build_source",
    "launch_for",
    "load_sources",
    "read_specs",
    "sync_one",
    "sync_sources",
]
