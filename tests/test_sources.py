import asyncio
import json
import logging
from contextlib import asynccontextmanager

import pytest

from rag_lab.api import service as service_module
from rag_lab.config import Settings
from rag_lab.sources import (
    CacheError,
    ConfigError,
    ConfiguredSource,
    DocumentCache,
    SourceError,
    SourceResult,
    SourceSpec,
    ToolResult,
    build_source,
    launch_for,
    load_sources,
    read_specs,
    sync_one,
    sync_sources,
)
from rag_lab.sources.base import doc_id_for, make_document, slug, title_from, trim
from rag_lab.sources.filesystem import FilesystemSource, walk_tree
from rag_lab.sources.github import GithubSource, RepoSpec, parse_contents
from rag_lab.sources.mcp_client import ServerLaunch, describe, leaves, open_mcp, to_tool_result
from rag_lab.sources.registry import DEFAULT_TOKEN_ENV, FETCH_SERVER, FILESYSTEM_SERVER, GITHUB_IMAGE
from rag_lab.sources.web import WebSource
from rag_lab.types import Document


def run(coro):
    return asyncio.run(coro)


def ok(*texts, resources=()):
    return ToolResult(tuple(texts), tuple(resources))


def err(text="boom"):
    return ToolResult((text,), (), True)


class FakeCaller:
    """A scripted ToolCaller: ``handlers[tool](arguments)`` returns the ToolResult. Records every call."""

    def __init__(self, **handlers):
        self.handlers, self.calls = handlers, []

    async def call(self, tool, arguments):
        self.calls.append((tool, dict(arguments)))
        return self.handlers[tool](arguments)


# ------------------------------------------------ shared helpers
def test_slug_is_safe_and_stable():
    assert slug("Owner/Repo/Docs/My File.md") == "owner/repo/docs/my-file.md"
    assert slug("  ../../etc/passwd ") == "../../etc/passwd"      # harmless: an id is never used as a file path (cache files use the validated source name)
    assert slug("a b") == slug("A  B") == "a-b"


def test_title_from_heading_or_fallback():
    assert title_from("intro\n# Real Title\nbody", "x") == "Real Title"
    assert title_from("no heading", "fallback") == "fallback"


def test_make_document_uses_the_same_keys_for_every_source():
    d = make_document(source_name="notes", source_type="filesystem", item_id="A/B.md", text="hello", origin="A/B.md",
                      title="T", url="http://u", file_type="markdown", topic="space")
    assert d.doc_id == "notes:a/b.md" == doc_id_for("notes", "A/B.md")
    meta = dict(d.metadata)
    assert {"source", "source_type", "source_name", "title", "file_type", "fetched_at", "sha256", "char_count", "truncated", "url", "topic"} <= set(meta)
    assert meta["source"] == "A/B.md" and meta["char_count"] == 5 and meta["truncated"] is False


def test_make_document_omits_url_and_topic_when_absent():
    meta = dict(make_document(source_name="n", source_type="web", item_id="x", text="t", origin="x", title="T").metadata)
    assert "url" not in meta and "topic" not in meta


def test_trim_reports_whether_it_cut():
    assert trim("abcdef", 3) == ("abc", True) and trim("abc", 3) == ("abc", False)


def test_require_ok_raises_with_the_tool_message():
    assert ok("fine").require_ok("x").text == "fine"
    with pytest.raises(SourceError, match="thing: boom"):
        err().require_ok("thing")


# ------------------------------------------------ filesystem
TREE = [
    {"name": "a.md", "type": "file"},
    {"name": "notes", "type": "directory", "children": [{"name": "b.txt", "type": "file"}, {"name": "c.pdf", "type": "file"}]},
    {"name": "empty.md", "type": "file"},
]
FILES = {"/r/a.md": "# Alpha\nfirst", "/r/notes/b.txt": "second", "/r/empty.md": "  \n"}


def fs_caller(files=FILES, tree=TREE, failing=()):
    def read(args):
        return err("denied") if args["path"] in failing else ok(files[args["path"]])
    return FakeCaller(directory_tree=lambda a: ok(json.dumps(tree)), read_text_file=read)


def test_walk_tree_gives_relative_paths():
    assert list(walk_tree(TREE)) == ["a.md", "notes/b.txt", "notes/c.pdf", "empty.md"]


def test_filesystem_reads_allowed_files_only_with_absolute_paths():
    caller = fs_caller()
    result = run(FilesystemSource("n", "/r", topic="t").load(caller))
    assert [d.doc_id for d in result.documents] == ["n:a.md", "n:notes/b.txt"]          # pdf not allowed, empty skipped
    assert [c[1]["path"] for c in caller.calls if c[0] == "read_text_file"] == ["/r/a.md", "/r/empty.md", "/r/notes/b.txt"]
    first = result.documents[0]
    assert first.metadata["title"] == "Alpha" and first.metadata["file_type"] == "markdown" and first.metadata["topic"] == "t"
    assert result.documents[1].metadata["title"] == "b" and result.documents[1].metadata["file_type"] == "text"
    assert result.failed == []


def test_filesystem_one_unreadable_file_does_not_stop_the_rest():
    result = run(FilesystemSource("n", "/r").load(fs_caller(failing={"/r/a.md"})))
    assert [d.doc_id for d in result.documents] == ["n:notes/b.txt"] and result.failed == ["n:a.md"]


def test_filesystem_limits_files_and_characters():
    many = {"/r/a.md": "x" * 50, "/r/notes/b.txt": "y"}
    result = run(FilesystemSource("n", "/r", max_files=1, max_chars=10).load(fs_caller(files=many)))
    assert len(result.documents) == 1 and len(result.documents[0].text) == 10 and result.documents[0].metadata["truncated"] is True


def test_filesystem_bad_tree_replies_are_source_errors():
    with pytest.raises(SourceError):
        run(FilesystemSource("n", "/r").load(FakeCaller(directory_tree=lambda a: ok("not json"))))
    with pytest.raises(SourceError):
        run(FilesystemSource("n", "/r").load(FakeCaller(directory_tree=lambda a: err("no access"))))


def test_filesystem_validates_its_options():
    for kwargs in ({"root": "relative/path"}, {"root": "/r", "max_files": 0}, {"root": "/r", "include": ()}):
        with pytest.raises(ValueError):
            FilesystemSource("n", **kwargs)


# ------------------------------------------------ web
def page(url, body, more_from=None):
    text = f"Contents of {url}:\n{body}"
    if more_from is not None:
        text += f"\n\n<error>Content truncated. Call the fetch tool with a start_index of {more_from} to get more content.</error>"
    return ok(text)


def test_web_strips_the_prefix_and_names_the_page():
    caller = FakeCaller(fetch=lambda a: page(a["url"], "# Example Domain\nSome text"))
    doc = run(WebSource("w", ("https://example.com/x?a=1",)).load(caller)).documents[0]
    assert doc.text == "# Example Domain\nSome text" and doc.doc_id == "w:example.com/x-a-1"
    assert doc.metadata["url"] == "https://example.com/x?a=1" and doc.metadata["title"] == "Example Domain"
    assert doc.metadata["source_type"] == "web" and doc.metadata["file_type"] == "markdown"


def test_web_follows_the_truncated_hint_and_joins_the_pieces_exactly():
    pieces = {0: page("u", "AAAA", more_from=4), 4: page("u", "BBBB", more_from=8), 8: page("u", "CC")}
    caller = FakeCaller(fetch=lambda a: pieces[a["start_index"]])
    doc = run(WebSource("w", ("https://u.example",)).load(caller)).documents[0]
    assert doc.text == "AAAABBBBCC" and [c[1]["start_index"] for c in caller.calls] == [0, 4, 8]
    assert "truncated" not in doc.text


def test_web_stops_following_once_it_has_enough_characters():
    caller = FakeCaller(fetch=lambda a: page("u", "x" * 100, more_from=a["start_index"] + 100))
    doc = run(WebSource("w", ("https://u.example",), max_chars=150).load(caller)).documents[0]
    assert len(doc.text) == 150 and doc.metadata["truncated"] is True and len(caller.calls) == 2


def test_web_a_server_that_does_not_advance_cannot_loop_forever():
    caller = FakeCaller(fetch=lambda a: page("u", "x", more_from=0))
    result = run(WebSource("w", ("https://u.example",)).load(caller))
    assert result.documents == [] and result.failed == ["w:u.example"]


def test_web_one_failed_page_is_recorded_and_the_others_are_kept():
    def fetch(a):
        return err("robots.txt says no") if "bad" in a["url"] else page(a["url"], "fine")
    result = run(WebSource("w", ("https://bad.example/p", "https://good.example/p")).load(FakeCaller(fetch=fetch)))
    assert [d.doc_id for d in result.documents] == ["w:good.example/p"] and result.failed == ["w:bad.example/p"]


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://x.example", "javascript:alert(1)", "example.com", "http://"])
def test_web_only_accepts_http_addresses(url):
    with pytest.raises(ValueError):
        WebSource("w", (url,))


# ------------------------------------------------ github
def gh_caller(contents, failing=()):
    def handler(args):
        key = args["path"]
        if key in failing or key not in contents:
            return err("Not Found")
        value = contents[key]
        return ok(json.dumps(value)) if isinstance(value, list) else ok("successfully downloaded text file (SHA: abc)", resources=[value])
    return FakeCaller(get_file_contents=handler)


REPO = {
    "README.md": "# Project\nhello",
    "docs": [
        {"name": "guide.md", "path": "docs/guide.md", "type": "file"},
        {"name": "logo.png", "path": "docs/logo.png", "type": "file"},
        {"name": "more", "path": "docs/more", "type": "dir"},
    ],
    "docs/guide.md": "# Guide\nsteps",
    "docs/more": [{"name": "deep.md", "path": "docs/more/deep.md", "type": "file"}],
    "docs/more/deep.md": "deep text",
}


def test_github_reads_files_and_walks_folders_with_a_filter():
    caller = gh_caller(REPO)
    result = run(GithubSource("g", (RepoSpec("octo/cat", ref="main"),)).load(caller))
    assert [d.doc_id for d in result.documents] == ["g:octo/cat/readme.md", "g:octo/cat/docs/guide.md", "g:octo/cat/docs/more/deep.md"]
    assert all(c[1]["owner"] == "octo" and c[1]["repo"] == "cat" and c[1]["ref"] == "main" for c in caller.calls)
    readme = result.documents[0]
    assert readme.metadata["url"] == "https://github.com/octo/cat/blob/main/README.md" and readme.metadata["title"] == "Project"
    assert readme.metadata["source"] == "octo/cat/README.md" and result.failed == []


def test_github_without_a_ref_asks_for_the_default_branch():
    caller = gh_caller(REPO)
    doc = run(GithubSource("g", (RepoSpec("octo/cat", paths=("README.md",)),)).load(caller)).documents[0]
    assert "ref" not in caller.calls[0][1] and doc.metadata["url"].endswith("/blob/HEAD/README.md")


def test_github_max_depth_stops_the_walk():
    result = run(GithubSource("g", (RepoSpec("o/r", paths=("docs",)),), max_depth=0).load(gh_caller(REPO)))
    assert result.documents == []


def test_github_a_missing_path_is_recorded_and_the_rest_still_loads():
    result = run(GithubSource("g", (RepoSpec("o/r", paths=("README.md", "nope")),)).load(gh_caller(REPO)))
    assert [d.metadata["title"] for d in result.documents] == ["Project"] and result.failed == ["g:o/r/nope"]


def test_github_a_file_listed_twice_is_read_once():
    caller = gh_caller(REPO)
    run(GithubSource("g", (RepoSpec("o/r", paths=("README.md", "README.md")),)).load(caller))
    assert [c[1]["path"] for c in caller.calls].count("README.md") == 3      # listed twice, then read once


# Shapes copied from the real GitHub MCP server (trimmed): a folder listing, and the reply for a path that only resembles real ones.
REAL_LISTING = (
    '[{"type":"file","size":466,"name":".env.example","path":".env.example","sha":"95b3","url":"https://api.github.com/x",'
    '"html_url":"https://github.com/o/r/blob/main/.env.example"},'
    '{"type":"dir","size":0,"name":"data","path":"data","sha":"1f2e","html_url":"https://github.com/o/r/tree/main/data"}]'
)
REAL_NEAR_MISS = (
    'Resolved potential matches in the repository tree (resolved refs: {"Ref":"refs/heads/main","SHA":"c6ff"}, '
    'matching files: ["data/sample_docs/"]).'
)


def test_parse_contents_reads_the_real_folder_listing_shape():
    kind, entries = parse_contents(ok(REAL_LISTING))
    assert kind == "dir" and [(e["type"], e["path"]) for e in entries] == [("file", ".env.example"), ("dir", "data")]


def test_a_path_that_only_resembles_real_ones_is_an_error_that_names_the_guess():
    with pytest.raises(SourceError, match=r"no such path.*data/sample_docs/"):
        parse_contents(ok(REAL_NEAR_MISS))


def test_github_reports_a_near_miss_path_as_failed_and_keeps_going():
    caller = gh_caller({"README.md": "# T\nbody"})
    base = caller.handlers["get_file_contents"]
    caller.handlers["get_file_contents"] = lambda a: ok(REAL_NEAR_MISS) if a["path"] == "docs" else base(a)
    result = run(GithubSource("g", (RepoSpec("o/r", paths=("README.md", "docs")),)).load(caller))
    assert [d.metadata["title"] for d in result.documents] == ["T"] and result.failed == ["g:o/r/docs"]


def test_parse_contents_understands_both_shapes_and_rejects_the_rest():
    assert parse_contents(ok("note", resources=["body"])) == ("file", "body")
    assert parse_contents(ok('[{"type": "file", "path": "a"}]'))[0] == "dir"
    assert parse_contents(ok('{"entries": [{"path": "a"}]}')) == ("dir", [{"path": "a"}])
    for bad in (ok("not json"), ok("{}"), ok('"text"')):
        with pytest.raises(SourceError):
            parse_contents(bad)


@pytest.mark.parametrize("bad", ["owner", "owner/", "/name", "a/b/c"])
def test_github_repo_names_are_validated(bad):
    with pytest.raises(ValueError):
        RepoSpec(bad)


# ------------------------------------------------ config and registry
def write_config(tmp_path, data):
    path = tmp_path / "sources.json"
    path.write_text(json.dumps(data) if not isinstance(data, str) else data)
    return path


def test_missing_config_means_no_sources(tmp_path):
    assert read_specs(tmp_path / "nope.json") == [] and load_sources(tmp_path / "nope.json") == []


@pytest.mark.parametrize(
    "data, message",
    [
        ("{not json", "not valid JSON"),
        ({"things": []}, "must look like"),
        ({"sources": [5]}, "must be an object"),
        ({"sources": [{"type": "web"}]}, "name"),
        ({"sources": [{"name": "Bad Name", "type": "web"}]}, "name"),
        ({"sources": [{"name": "../x", "type": "web"}]}, "name"),
        ({"sources": [{"name": "a"}]}, "type is required"),
        ({"sources": [{"name": "a", "type": "web"}, {"name": "a", "type": "web"}]}, "used twice"),
    ],
)
def test_bad_config_files_say_what_is_wrong(tmp_path, data, message):
    with pytest.raises(ConfigError, match=message):
        read_specs(write_config(tmp_path, data))


def test_all_three_source_types_are_built(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    path = write_config(tmp_path, {"sources": [
        {"name": "fs", "type": "filesystem", "root": str(folder), "include": [".md"], "topic": "t"},
        {"name": "web", "type": "web", "urls": ["https://example.com"], "max_chars": 500},
        {"name": "gh", "type": "github", "repos": ["o/r", {"repo": "o/r2", "paths": ["docs"], "ref": "dev"}], "token_env": "MY_TOKEN"},
    ]})
    fs, web, gh = [c.source for c in load_sources(path)]
    assert isinstance(fs, FilesystemSource) and fs.include == (".md",) and fs.root == str(folder.resolve())
    assert isinstance(web, WebSource) and web.max_chars == 500
    assert isinstance(gh, GithubSource) and gh.repos[0].paths == ("README.md", "docs") and gh.repos[1].ref == "dev"


@pytest.mark.parametrize(
    "spec, message",
    [
        (SourceSpec("a", "ftp", {}), "unknown type"),
        (SourceSpec("a", "web", {"urls": ["https://x.example"], "colour": 1}), "unknown option"),
        (SourceSpec("a", "web", {}), "list of strings"),
        (SourceSpec("a", "web", {"urls": ["file:///etc/passwd"]}), "http"),
        (SourceSpec("a", "filesystem", {}), "root is required"),
        (SourceSpec("a", "filesystem", {"root": "/definitely/not/a/folder"}), "not a folder"),
        (SourceSpec("a", "github", {"repos": ["noslash"]}), "owner/name"),
        (SourceSpec("a", "github", {"repos": []}), "at least one"),
        (SourceSpec("a", "github", {"repos": [{"repo": "o/r", "branch": "x"}]}), "each repo"),
        (SourceSpec("a", "github", {"repos": ["o/r"], "include": "md"}), "list of strings"),
    ],
)
def test_bad_source_options_are_config_errors(spec, message):
    with pytest.raises(ConfigError, match=message):
        build_source(spec)


def configured(spec):
    return ConfiguredSource(spec, build_source(spec))


def test_filesystem_server_is_pinned_read_only_and_limited_to_the_folder(tmp_path):
    launch = launch_for(configured(SourceSpec("fs", "filesystem", {"root": str(tmp_path)})), {})
    assert launch.command == "npx" and FILESYSTEM_SERVER in launch.args and "--read-only" in launch.args
    assert launch.args[-1] == str(tmp_path.resolve()) and "@" in FILESYSTEM_SERVER.split("/")[-1]


def test_fetch_server_is_pinned():
    launch = launch_for(configured(SourceSpec("w", "web", {"urls": ["https://example.com"]})), {})
    assert launch.command == "uvx" and launch.args == (FETCH_SERVER,) and "==" in FETCH_SERVER


def test_github_token_goes_in_the_environment_never_on_the_command_line():
    spec = SourceSpec("g", "github", {"repos": ["o/r"]})
    launch = launch_for(configured(spec), {DEFAULT_TOKEN_ENV: "ghp_secret123"})
    assert launch.env == {"GITHUB_PERSONAL_ACCESS_TOKEN": "ghp_secret123"}
    assert "ghp_secret123" not in " ".join(launch.args) and "ghp_secret123" not in repr(launch)
    assert "GITHUB_READ_ONLY=1" in launch.args and "GITHUB_TOOLSETS=repos" in launch.args and GITHUB_IMAGE in launch.args
    assert "@sha256:" in GITHUB_IMAGE


def test_github_token_variable_name_can_be_chosen_and_must_be_set():
    spec = SourceSpec("g", "github", {"repos": ["o/r"], "token_env": "WORK_TOKEN"})
    assert launch_for(configured(spec), {"WORK_TOKEN": "t"}).env["GITHUB_PERSONAL_ACCESS_TOKEN"] == "t"
    with pytest.raises(SourceError, match="WORK_TOKEN is not set"):
        launch_for(configured(spec), {DEFAULT_TOKEN_ENV: "other"})
    with pytest.raises(SourceError, match="GITHUB_TOKEN is not set"):
        launch_for(configured(SourceSpec("g", "github", {"repos": ["o/r"]})), {"GITHUB_TOKEN": "   "})


# ------------------------------------------------ cache
def doc(doc_id, text="t", **meta):
    return Document(doc_id=doc_id, text=text, metadata=meta)


def test_cache_round_trips_unicode_and_metadata(tmp_path):
    cache = DocumentCache(tmp_path / "c")
    cache.save("notes", "filesystem", [doc("notes:a", "café 中文", title="T", n=3, flag=True)])
    loaded = cache.load("notes")
    assert loaded[0].text == "café 中文" and dict(loaded[0].metadata) == {"title": "T", "n": 3, "flag": True}
    assert cache.names() == ["notes"] and not list((tmp_path / "c").glob("*.tmp"))


def test_cache_save_replaces_the_previous_copy(tmp_path):
    cache = DocumentCache(tmp_path)
    cache.save("a", "web", [doc("a:1"), doc("a:2")])
    cache.save("a", "web", [doc("a:3")])
    assert [d.doc_id for d in cache.load("a")] == ["a:3"]


def test_cache_unknown_source_is_empty_and_a_bad_name_is_refused(tmp_path):
    cache = DocumentCache(tmp_path)
    assert cache.load("never-synced") == [] and cache.names() == []
    for bad in ("../escape", "a/b", "UPPER", ""):
        with pytest.raises(ValueError):
            cache.save(bad, "web", [])


def test_a_damaged_cache_file_is_an_error_for_load_but_only_a_warning_for_load_all(tmp_path, caplog):
    cache = DocumentCache(tmp_path)
    cache.save("good", "web", [doc("good:1")])
    (tmp_path / "broken.json").write_text("{half a file")
    (tmp_path / "wrong.json").write_text('{"documents": [{"nope": 1}]}')
    with pytest.raises(CacheError):
        cache.load("broken")
    with caplog.at_level(logging.WARNING, logger="rag_lab.sources"):
        assert [d.doc_id for d in cache.load_all()] == ["good:1"]
    assert "broken" in caplog.text and "wrong" in caplog.text


# ------------------------------------------------ sync
class StubSource:
    source_type = "web"

    def __init__(self, name, docs=(), failed=(), error=None, delay=0.0):
        self.name, self.docs, self.failed, self.error, self.delay = name, list(docs), list(failed), error, delay

    async def load(self, caller):
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return SourceResult(self.docs, self.failed)


def stub(name, **kw):
    return ConfiguredSource(SourceSpec(name, "web", {}), StubSource(name, **kw))


@asynccontextmanager
async def fake_connection(configured):
    yield FakeCaller()


def sync(tmp_path, sources, **kw):
    cache = DocumentCache(tmp_path)
    return cache, run(sync_sources(sources, kw.pop("open_caller", fake_connection), cache, **kw))


def test_sources_are_independent_one_failure_does_not_stop_the_others(tmp_path):
    cache = DocumentCache(tmp_path)
    cache.save("bad", "web", [doc("bad:old")])
    _, out = sync(tmp_path, [stub("bad", error=SourceError("server down")), stub("good", docs=[doc("good:1")])])
    reports = {r.name: r for r, _ in out}
    assert not reports["bad"].ok and "server down" in reports["bad"].error and reports["good"].ok and reports["good"].documents == 1
    assert [d.doc_id for d in cache.load("bad")] == ["bad:old"]            # the last good copy survives
    assert [d.doc_id for d in cache.load("good")] == ["good:1"]


def test_a_connection_that_cannot_open_is_a_failure_not_a_crash(tmp_path):
    @asynccontextmanager
    async def broken(configured):
        raise SourceError("could not start 'npx'")
        yield

    _, out = sync(tmp_path, [stub("a", docs=[doc("a:1")])], open_caller=broken)
    assert not out[0][0].ok and "npx" in out[0][0].error


def test_items_that_failed_this_time_keep_their_previous_copy(tmp_path):
    cache = DocumentCache(tmp_path)
    cache.save("s", "web", [doc("s:keep", "old keep"), doc("s:refresh", "old"), doc("s:gone", "old"),
                            doc("s:dir/a", "old a"), doc("s:dir/b", "old b"), doc("s:other", "old")])
    fresh = [doc("s:refresh", "NEW")]
    _, out = sync(tmp_path, [stub("s", docs=fresh, failed=["s:keep", "s:dir"])])
    report = out[0][0]
    ids = {d.doc_id: d.text for d in cache.load("s")}
    assert ids == {"s:refresh": "NEW", "s:keep": "old keep", "s:dir/a": "old a", "s:dir/b": "old b"}      # "gone" and "other" vanished upstream
    assert (report.documents, report.failed_items, report.kept_from_cache) == (4, 2, 3)


def test_an_item_that_failed_is_not_kept_twice_when_it_also_loaded(tmp_path):
    cache = DocumentCache(tmp_path)
    cache.save("s", "web", [doc("s:a", "old")])
    sync(tmp_path, [stub("s", docs=[doc("s:a", "new")], failed=["s:a"])])
    assert [d.text for d in cache.load("s")] == ["new"]


def test_dry_run_reports_but_writes_nothing(tmp_path):
    cache, out = sync(tmp_path, [stub("s", docs=[doc("s:1")])], dry_run=True)
    assert out[0][0].ok and out[0][0].documents == 1 and len(out[0][1]) == 1 and cache.names() == []


def test_only_selects_sources_and_unknown_names_are_rejected(tmp_path):
    cache, out = sync(tmp_path, [stub("a", docs=[doc("a:1")]), stub("b", docs=[doc("b:1")])], only=["b"])
    assert [r.name for r, _ in out] == ["b"] and cache.names() == ["b"]
    with pytest.raises(ValueError, match="unknown source"):
        sync(tmp_path, [stub("a")], only=["zzz"])


def test_a_source_that_takes_too_long_is_a_failure(tmp_path):
    _, out = sync(tmp_path, [stub("slow", delay=5)], timeout_s=0.05)
    assert not out[0][0].ok and out[0][0].error


def test_a_damaged_old_cache_is_replaced_by_a_good_sync(tmp_path):
    (tmp_path / "s.json").write_text("{broken")
    cache, out = sync(tmp_path, [stub("s", docs=[doc("s:1")])])
    assert out[0][0].ok and [d.doc_id for d in cache.load("s")] == ["s:1"]


def test_sync_one_reports_counts_and_timing(tmp_path):
    report, docs = run(sync_one(stub("s", docs=[doc("s:1"), doc("s:2")]), fake_connection, DocumentCache(tmp_path)))
    assert (report.ok, report.documents, report.source_type) == (True, 2, "web") and report.seconds >= 0 and len(docs) == 2


# ------------------------------------------------ the MCP transport helpers
def test_to_tool_result_reads_text_and_embedded_resources():
    from mcp import types

    result = types.CallToolResult(
        content=[
            types.TextContent(type="text", text="note"),
            types.EmbeddedResource(type="resource", resource=types.TextResourceContents(uri="file:///x.md", text="body")),
        ],
        is_error=False,
    )
    assert to_tool_result(result) == ToolResult(("note",), ("body",), False)
    assert to_tool_result(types.CallToolResult(content=[], is_error=True)).is_error is True


def test_to_tool_result_refuses_replies_that_need_extra_input():
    with pytest.raises(SourceError):
        to_tool_result(object())


def test_leaves_and_describe_unwrap_exception_groups():
    inner = FileNotFoundError(2, "No such file or directory", "npx")
    group = ExceptionGroup("outer", [ExceptionGroup("inner", [inner])])
    assert list(leaves(group)) == [inner]
    assert "npx" in describe(group) and "PATH" in describe(group)
    assert describe(ValueError("odd")).startswith("ValueError")


def test_a_server_command_that_does_not_exist_becomes_a_clear_source_error():
    async def attempt():
        async with open_mcp(ServerLaunch("definitely-not-a-real-command-xyz")):
            pass

    with pytest.raises(SourceError, match="definitely-not-a-real-command-xyz"):
        run(attempt())


def test_open_mcp_accepts_a_log_file_for_the_servers_own_messages(tmp_path):
    """The sync script passes ``errlog=``; this keeps that argument from silently disappearing again."""
    async def attempt():
        with open(tmp_path / "servers.log", "w", encoding="utf-8") as log_file:
            async with open_mcp(ServerLaunch("definitely-not-a-real-command-xyz"), errlog=log_file):
                pass

    with pytest.raises(SourceError, match="definitely-not-a-real-command-xyz"):
        run(attempt())


def test_server_launch_never_prints_its_environment():
    assert "secret" not in repr(ServerLaunch("docker", ("run",), {"TOKEN": "secret"}))


# ------------------------------------------------ the app reads the cache, never the servers
def settings_for(tmp_path):
    return Settings.from_env({"RAG_DATA_DIR": str(tmp_path), "VECTOR_STORE": "memory"})


def test_collect_documents_merges_local_and_cached_external_documents(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module, "load_corpus", lambda folder: [doc("space_mars", "mars text", source="mars.md")])
    DocumentCache(tmp_path / "sources_cache").save("notes", "filesystem", [doc("notes:a.md", "note text", source_type="filesystem")])
    docs = service_module.collect_documents(settings_for(tmp_path))
    by_id = {d.doc_id: dict(d.metadata) for d in docs}
    assert set(by_id) == {"space_mars", "notes:a.md"}
    assert by_id["space_mars"]["source_type"] == "local" and by_id["space_mars"]["source_name"] == "local"
    assert by_id["notes:a.md"]["source_type"] == "filesystem"


def test_collect_documents_with_no_cache_is_just_the_local_documents(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module, "load_corpus", lambda folder: [doc("a", "x")])
    assert [d.doc_id for d in service_module.collect_documents(settings_for(tmp_path))] == ["a"]


def test_collect_documents_rejects_clashing_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module, "load_corpus", lambda folder: [doc("same", "x")])
    DocumentCache(tmp_path / "sources_cache").save("s", "web", [doc("same", "y")])
    with pytest.raises(ValueError, match="unique"):
        service_module.collect_documents(settings_for(tmp_path))


def test_collect_documents_survives_a_damaged_cache_file(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module, "load_corpus", lambda folder: [doc("a", "x")])
    cache_dir = tmp_path / "sources_cache"
    cache_dir.mkdir()
    (cache_dir / "broken.json").write_text("{nope")
    assert [d.doc_id for d in service_module.collect_documents(settings_for(tmp_path))] == ["a"]
