"""Step 13b: the real ``ToolCaller``: talk to an MCP server over its standard input and output.

This is the ONLY file in the project that imports the MCP library. Everything else uses the
``ToolCaller`` protocol from ``base.py``, so a new SDK version, or a different transport, changes
this one file.

How it works: we start the server as a child process (``npx``, ``uvx`` or ``docker``), the two
programs exchange JSON messages through the pipe, we call ``initialize`` once, and then each
``call_tool`` is one request and one reply. Secrets travel in ``ServerLaunch.env``, never in the
command line (which other programs on the machine can read).
"""

from __future__ import annotations

import sys
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, TextIO

from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client

from rag_lab.sources.base import SourceError, ToolResult

DEFAULT_CALL_TIMEOUT_S = 60.0


@dataclass(frozen=True)
class ServerLaunch:
    """How to start one MCP server."""

    command: str
    args: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)      # extra environment, where secrets go

    def __repr__(self) -> str:                                  # never print env: it can hold a token
        return f"ServerLaunch(command={self.command!r}, args={self.args!r}, env=<{len(self.env)} hidden>)"


def to_tool_result(result: Any) -> ToolResult:
    """Reduce the SDK's reply to plain text: text blocks, and the text of embedded resources."""
    if not isinstance(result, types.CallToolResult):
        raise SourceError("the server asked for extra input, which this client does not support")
    texts, resources = [], []
    for block in result.content:
        kind = getattr(block, "type", None)
        if kind == "text":
            texts.append(block.text)
        elif kind == "resource" and getattr(block.resource, "text", None) is not None:
            resources.append(block.resource.text)
    return ToolResult(tuple(texts), tuple(resources), bool(result.is_error))


class McpToolCaller:
    def __init__(self, session: ClientSession, timeout_s: float = DEFAULT_CALL_TIMEOUT_S) -> None:
        self._session = session
        self._timeout_s = timeout_s

    async def call(self, tool: str, arguments: dict[str, Any]) -> ToolResult:
        try:
            result = await self._session.call_tool(tool, arguments, read_timeout_seconds=self._timeout_s)
        except Exception as exc:                                # timeout, broken pipe, protocol error
            raise SourceError(f"{tool} failed: {type(exc).__name__}: {str(exc)[:150]}") from exc
        return to_tool_result(result)


def leaves(exc: BaseException) -> Iterator[BaseException]:
    """The real errors inside (possibly nested) exception groups, which the MCP library's task groups produce."""
    if isinstance(exc, BaseExceptionGroup):
        for inner in exc.exceptions:
            yield from leaves(inner)
    else:
        yield exc


def describe(exc: BaseException) -> str:
    """One readable sentence for an error, unwrapping groups and explaining the common start-up failure."""
    first = next(leaves(exc))
    if isinstance(first, FileNotFoundError) and first.filename:
        return f"could not start '{first.filename}': is it installed and on your PATH?"
    return f"{type(first).__name__}: {str(first)[:200]}"


@asynccontextmanager
async def open_mcp(
    launch: ServerLaunch, timeout_s: float = DEFAULT_CALL_TIMEOUT_S, errlog: TextIO | None = None
) -> AsyncIterator[McpToolCaller]:
    """Start the server, connect, and yield a caller. The server is stopped when the block ends.

    ``errlog`` receives the server's own messages (its stderr); the default is this program's stderr.
    """
    params = StdioServerParameters(command=launch.command, args=list(launch.args), env=dict(launch.env) or None)
    try:
        async with stdio_client(params, errlog=errlog or sys.stderr) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield McpToolCaller(session, timeout_s)
    except Exception as exc:
        # The library wraps errors in groups; hand back a plain SourceError (our own errors pass through unchanged).
        for inner in leaves(exc):
            if isinstance(inner, SourceError):
                raise inner from None
        raise SourceError(f"MCP server '{launch.command}': {describe(exc)}") from exc
