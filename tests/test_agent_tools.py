import html
import json

import numpy as np
import pytest

from rag_lab.agent import Evidence, ToolBox, ToolOutput
from rag_lab.api.service import SearchService
from rag_lab.retrieval.relevance import RelevanceRules
from rag_lab.types import Chunk

MOON = {"moon", "lunar"}
CUTOFF_ON = RelevanceRules(cutoff=True)         # the app's real setting: irrelevant passages are dropped


class FakeEmbedder:
    """Offline stand-in: counts of moon words, 'vitamin' and 'coffee' plus a tiny constant, normalised."""

    def _vector(self, text):
        words = text.casefold().split()
        v = np.array([sum(w in MOON for w in words), words.count("vitamin"), words.count("coffee"), 0.1], dtype=np.float32)
        return v / np.linalg.norm(v)

    def embed_texts(self, texts, normalize=True):
        return np.array([self._vector(t) for t in texts], dtype=np.float32)

    def embed_text(self, text, normalize=True):
        return self._vector(text)


def chunk(chunk_id, text, source_name, source_type, title, topic, **extra):
    doc_id = chunk_id.split("::")[0]
    meta = {"source_name": source_name, "source_type": source_type, "title": title, "topic": topic, **extra}
    return Chunk(chunk_id=chunk_id, doc_id=doc_id, text=text, start_char=0, end_char=len(text), metadata=meta)


@pytest.fixture
def service():
    chunks = [
        chunk("apollo::0", "the moon landing in 1969", "local", "local", "Apollo", "space"),
        chunk("apollo::1", "lunar astronauts walked on the moon", "local", "local", "Apollo", "space"),
        chunk("notes:coffee::0", "brew coffee with hot water for a bitter coffee fix", "my-notes", "filesystem", "Coffee Brewing", "hobbies"),
        chunk("repo:readme::0", "run pytest to test the lunar module and the moon rover", "my-repo", "github", "README",
              "project", url="https://github.com/o/r/blob/main/README.md"),
        chunk("web:mcp::0", "vitamin vitamin protocol standard", "web-docs", "web", "MCP Intro", "mcp"),
    ]
    return SearchService(chunks, FakeEmbedder(), rules=CUTOFF_ON)


@pytest.fixture
def box(service):
    return ToolBox(service)


def payload(output: ToolOutput):
    return json.loads(output.content)


# ------------------------------------------------------------ the menu
def test_menu_has_three_tools_in_chat_completions_format(box):
    tools = box.definitions()
    assert [t["function"]["name"] for t in tools] == ["list_sources", "search_source", "search_all"]
    for t in tools:
        assert t["type"] == "function"
        assert t["function"]["description"]
        assert t["function"]["parameters"]["type"] == "object"
    json.dumps(tools)                                        # must be sendable as JSON


def test_source_argument_is_a_closed_list_of_the_real_source_names(box):
    schema = box.definitions()[1]["function"]["parameters"]
    assert schema["properties"]["source"]["enum"] == box.source_names
    assert set(box.source_names) == {"local", "my-notes", "my-repo", "web-docs"}
    assert schema["required"] == ["query", "source"]
    assert schema["additionalProperties"] is False


def test_search_source_description_tells_the_model_what_each_source_holds(box):
    description = box.definitions()[1]["function"]["description"]
    for name in box.source_names:
        assert name in description
    assert "hobbies" in description and "Coffee Brewing" in description


def test_list_sources_takes_no_arguments(box):
    assert box.definitions()[0]["function"]["parameters"]["properties"] == {}


# ------------------------------------------------------------ list_sources
def test_list_sources_returns_counts_topics_and_titles(box):
    out = box.run("list_sources", "")
    assert not out.is_error
    by_name = {s["name"]: s for s in payload(out)["sources"]}
    assert by_name["local"]["documents"] == 1 and by_name["local"]["chunks"] == 2
    assert by_name["my-notes"]["type"] == "filesystem" and by_name["my-notes"]["topics"] == ["hobbies"]
    assert by_name["my-repo"]["example_titles"] == ["README"]


def test_list_sources_accepts_empty_object_and_dict(box):
    assert not box.run("list_sources", "{}").is_error
    assert not box.run("list_sources", {}).is_error
    assert not box.run("list_sources", None).is_error


# ------------------------------------------------------------ searching
def test_search_source_only_returns_that_source(box):
    out = box.run("search_source", json.dumps({"query": "moon", "source": "my-repo"}))
    assert not out.is_error
    data = payload(out)
    assert data["searched"] == "source 'my-repo'"
    assert [p["source"] for p in data["passages"]] == ["my-repo"]
    assert [e.source_name for e in out.evidence] == ["my-repo"]


def test_search_all_can_return_several_sources(box):
    out = box.run("search_all", {"query": "moon"})
    sources = {p["source"] for p in payload(out)["passages"]}
    assert {"local", "my-repo"} <= sources
    assert payload(out)["searched"] == "any source"


def test_passages_are_numbered_from_one_in_rank_order(box):
    out = box.run("search_all", {"query": "moon"})
    assert [p["number"] for p in payload(out)["passages"]] == list(range(1, len(out.evidence) + 1))
    assert [e.number for e in box.evidence] == list(range(1, len(box.evidence) + 1))


def test_a_passage_keeps_its_number_when_it_comes_back_and_new_ones_continue_the_count(box):
    first = box.run("search_source", {"query": "moon", "source": "local"})
    again = box.run("search_all", {"query": "moon"})
    first_numbers = {e.chunk_id: e.number for e in first.evidence}
    for ev in again.evidence:
        if ev.chunk_id in first_numbers:
            assert ev.number == first_numbers[ev.chunk_id]
    assert len({e.number for e in box.evidence}) == len(box.evidence)       # no number used twice
    assert max(e.number for e in again.evidence) == len(box.evidence)


def test_evidence_carries_title_url_and_full_text(box):
    box.run("search_source", {"query": "pytest moon", "source": "my-repo"})
    ev = box.evidence[0]
    assert isinstance(ev, Evidence)
    assert (ev.title, ev.doc_id, ev.source_name) == ("README", "repo:readme", "my-repo")
    assert ev.url == "https://github.com/o/r/blob/main/README.md"
    assert ev.text.startswith("run pytest")


def test_scores_are_kept_for_the_trace_but_not_shown_to_the_model(box):
    out = box.run("search_all", {"query": "moon"})
    assert len(out.scores) == len(out.evidence) > 0
    assert "score" not in out.content


def test_nothing_relevant_is_a_normal_result_not_an_error(box):
    out = box.run("search_all", {"query": "hello there"})
    assert not out.is_error
    assert out.content.startswith("NO RELEVANT RESULTS")
    assert out.evidence == () and box.evidence == []


def test_nothing_relevant_in_one_source_suggests_what_to_try(box):
    out = box.run("search_source", {"query": "moon", "source": "web-docs"})
    assert out.content.startswith("NO RELEVANT RESULTS in source 'web-docs'")
    assert "search_all" in out.content


def test_passage_text_is_trimmed_and_escaped(service):
    long_text = "moon " + "<b>x</b> " * 200
    svc = SearchService([chunk("d::0", long_text, "local", "local", "T", "space")], FakeEmbedder(), rules=CUTOFF_ON)
    out = ToolBox(svc, snippet_chars=60).run("search_all", {"query": "moon"})
    text = payload(out)["passages"][0]["text"]
    assert len(html.unescape(text)) <= 60 + len(" ...") and text.endswith("...")        # cut to 60 characters of source text
    assert "<b>" not in text and "&lt;b&gt;" in text                                  # markup is neutralised
    assert svc.chunks[0].text == long_text and out.evidence[0].text == long_text         # the stored copy is whole


def test_k_limits_the_number_of_passages(service):
    out = ToolBox(service, k=1).run("search_all", {"query": "moon"})
    assert len(payload(out)["passages"]) == 1


# ------------------------------------------------------------ mistakes come back as helpful errors
def assert_error(out, *words):
    assert out.is_error and out.content.startswith("error:")
    for w in words:
        assert w in out.content
    assert out.evidence == ()


def test_unknown_tool_lists_the_real_ones(box):
    assert_error(box.run("delete_everything", {}), "unknown tool", "search_all", "search_source")


def test_unknown_source_lists_the_valid_names(box):
    out = box.run("search_source", {"query": "moon", "source": "github"})
    assert_error(out, "unknown source", "my-repo", "my-notes")


@pytest.mark.parametrize("raw", ["{not json", "[1, 2]", "42", '"text"'])
def test_bad_json_or_wrong_shape(box, raw):
    assert_error(box.run("search_all", raw), "JSON")


def test_missing_and_empty_and_oversized_query(box):
    assert_error(box.run("search_all", {}), "query")
    assert_error(box.run("search_all", {"query": "   "}), "empty")
    assert_error(box.run("search_all", {"query": "x" * 301}), "too long")


def test_invented_extra_field_is_rejected(box):
    assert_error(box.run("search_all", {"query": "moon", "limit": 1000}), "limit")


def test_missing_source_is_rejected(box):
    assert_error(box.run("search_source", {"query": "moon"}), "source")


def test_wrong_type_is_rejected(box):
    assert_error(box.run("search_all", {"query": 5}), "query")


def test_a_failed_search_hides_internal_details(service, caplog):
    def boom(*a, **k):
        raise RuntimeError("secret connection string")

    service.search = boom
    out = ToolBox(service).run("search_all", {"query": "moon"})
    assert out.is_error and "secret" not in out.content and "failed" in out.content
    assert "secret connection string" in caplog.text                       # the real cause is logged for the developer


def test_run_never_raises_for_odd_input(box):
    for name in ("search_all", "search_source", "list_sources", "nope", ""):
        for raw in (None, "", "{}", "null", "[]", "{\"query\": null}", {"query": ["a"]}, "\x00", b"bytes"):
            out = box.run(name, raw)
            assert isinstance(out, ToolOutput)


def test_error_results_keep_the_parsed_arguments_for_the_trace(box):
    out = box.run("search_source", {"query": "moon", "source": "github"})
    assert out.arguments == {"query": "moon", "source": "github"} and out.tool == "search_source"


# ------------------------------------------------------------ construction
def test_bad_settings_are_rejected(service):
    with pytest.raises(ValueError):
        ToolBox(service, k=0)
    with pytest.raises(ValueError):
        ToolBox(service, snippet_chars=5)
