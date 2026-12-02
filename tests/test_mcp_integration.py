"""Tests against the REAL MCP servers. They need Node (npx), uv (uvx) and, for the web test, internet,
so they are skipped unless you ask for them:

    RUN_MCP_INTEGRATION=1 pytest tests/test_mcp_integration.py -v
    RUN_MCP_INTEGRATION=1 GITHUB_TOKEN=... GITHUB_TEST_REPO=owner/name pytest tests/test_mcp_integration.py -v
"""

import asyncio
import os
import shutil

import pytest

from rag_lab.sources import ConfiguredSource, SourceSpec, build_source, launch_for
from rag_lab.sources.mcp_client import open_mcp

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.environ.get("RUN_MCP_INTEGRATION") != "1", reason="set RUN_MCP_INTEGRATION=1 to run against real MCP servers"),
]


def load_real(spec: SourceSpec):
    configured = ConfiguredSource(spec, build_source(spec))

    async def go():
        async with open_mcp(launch_for(configured), timeout_s=90) as caller:
            return await configured.source.load(caller)

    return asyncio.run(go())


@pytest.mark.skipif(shutil.which("npx") is None, reason="npx (Node) is not installed")
def test_real_filesystem_server_reads_markdown_and_text_but_not_other_files(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "note.md").write_text("# Garden\n\nTomatoes need sun.\n", encoding="utf-8")
    (tmp_path / "sub" / "boat.txt").write_text("sailing notes: café", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG\r\n")
    result = load_real(SourceSpec("local-notes", "filesystem", {"root": str(tmp_path)}))
    docs = {d.doc_id: d for d in result.documents}
    assert set(docs) == {"local-notes:note.md", "local-notes:sub/boat.txt"} and result.failed == []
    assert docs["local-notes:note.md"].metadata["title"] == "Garden" and "Tomatoes need sun." in docs["local-notes:note.md"].text
    assert "café" in docs["local-notes:sub/boat.txt"].text


@pytest.mark.skipif(shutil.which("npx") is None, reason="npx (Node) is not installed")
def test_real_filesystem_server_is_read_only_and_cannot_leave_its_folder(tmp_path):
    outside = tmp_path / "outside"
    inside = tmp_path / "inside"
    outside.mkdir(), inside.mkdir()
    (outside / "secret.md").write_text("do not read", encoding="utf-8")
    (inside / "ok.md").write_text("fine", encoding="utf-8")
    configured = ConfiguredSource(SourceSpec("fs", "filesystem", {"root": str(inside)}), build_source(SourceSpec("fs", "filesystem", {"root": str(inside)})))

    async def go():
        async with open_mcp(launch_for(configured), timeout_s=90) as caller:
            tools = {t.name for t in (await caller._session.list_tools()).tools}
            escaped = await caller.call("read_text_file", {"path": str(outside / "secret.md")})
            return tools, escaped

    tools, escaped = asyncio.run(go())
    assert "write_file" not in tools and "edit_file" not in tools                  # --read-only removed the write tools
    assert escaped.is_error and "do not read" not in escaped.text                 # outside the allowed folder


@pytest.mark.skipif(shutil.which("uvx") is None, reason="uvx (uv) is not installed")
def test_real_fetch_server_returns_a_page_as_markdown():
    result = load_real(SourceSpec("web", "web", {"urls": ["https://example.com"]}))
    assert [d.doc_id for d in result.documents] == ["web:example.com"] and result.failed == []
    assert "Example Domain" in result.documents[0].text and not result.documents[0].text.startswith("Contents of")


@pytest.mark.skipif(shutil.which("uvx") is None, reason="uvx (uv) is not installed")
def test_real_fetch_server_reports_an_unreachable_site_as_a_failed_item():
    result = load_real(SourceSpec("web", "web", {"urls": ["https://this-domain-does-not-exist-xyz.invalid/page"]}))
    assert result.documents == [] and len(result.failed) == 1


@pytest.mark.skipif(
    not (os.environ.get("GITHUB_TOKEN") and os.environ.get("GITHUB_TEST_REPO")) or shutil.which("docker") is None,
    reason="needs GITHUB_TOKEN, GITHUB_TEST_REPO=owner/name and Docker",
)
def test_real_github_server_reads_a_readme():
    result = load_real(SourceSpec("gh", "github", {"repos": [{"repo": os.environ["GITHUB_TEST_REPO"], "paths": ["README.md"]}]}))
    assert result.failed == [] and len(result.documents) == 1 and len(result.documents[0].text) > 20
