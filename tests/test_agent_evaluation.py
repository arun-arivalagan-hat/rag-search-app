import pytest

from rag_lab.agent import AgentLimits, ToolBox, run_agent
from rag_lab.agent.evaluation import RoutingCheck, load_checks, score_check, score_nothing, summarise
from rag_lab.config import Settings
from rag_lab.llm.answer import NO_SOURCES_TEXT

from conftest import ScriptedModel, final_reply, tool_reply


def run(toolbox, replies):
    return run_agent("q", ScriptedModel(replies), toolbox, AgentLimits())


def test_found_when_the_expected_source_is_in_the_evidence(toolbox):
    result = run(toolbox, [tool_reply("search_source", {"query": "moon", "source": "my-repo"}), final_reply("ok [1]")])
    score = score_check(RoutingCheck("my-repo", "q"), result)
    assert score.ok and score.first == "right" and score.searches == 1 and score.llm_calls == 2 and score.tokens == 43


def test_not_found_when_the_evidence_comes_from_another_source(toolbox):
    result = run(toolbox, [tool_reply("search_source", {"query": "moon", "source": "local"}), final_reply("ok [1]")])
    score = score_check(RoutingCheck("my-repo", "q"), result)
    assert not score.ok and score.first == "wrong"


def test_the_expected_phrase_must_be_in_the_evidence(toolbox):
    result = run(toolbox, [tool_reply("search_source", {"query": "moon", "source": "my-repo"}), final_reply("ok [1]")])
    assert score_check(RoutingCheck("my-repo", "q", "run pytest"), result).ok
    assert not score_check(RoutingCheck("my-repo", "q", "docker compose"), result).ok


def test_searching_everything_first_is_counted_separately(toolbox):
    result = run(toolbox, [tool_reply("search_all", {"query": "moon"}), final_reply("ok [1]")])
    assert score_check(RoutingCheck("my-repo", "q"), result).first == "all"


def test_a_first_pick_that_failed_is_still_the_first_pick(toolbox):
    result = run(toolbox, [tool_reply("search_source", {"query": "moon", "source": "nope"}),
                           tool_reply("search_source", {"query": "moon", "source": "my-repo"}, "b"), final_reply("ok [1]")])
    score = score_check(RoutingCheck("my-repo", "q"), result)
    assert score.first == "wrong" and score.ok


def test_no_search_at_all(toolbox):
    result = run(toolbox, [final_reply("from memory")])
    assert score_check(RoutingCheck("my-repo", "q"), result).first == "none"


def test_a_question_that_must_find_nothing(toolbox):
    good = run(toolbox, [tool_reply("search_all", {"query": "hello there"}), final_reply(NO_SOURCES_TEXT)])
    assert score_nothing("hi", good).ok
    bad = run(toolbox, [tool_reply("search_all", {"query": "moon"}), final_reply("The moon landing was in 1969 [1].")])
    assert not score_nothing("hi", bad).ok


def test_summarise_averages_and_handles_empty(agent_service):
    # a ToolBox belongs to ONE question (it keeps the passages it showed), so each run gets a fresh one
    right = score_check(RoutingCheck("my-repo", "q"), run(ToolBox(agent_service), [tool_reply("search_source", {"query": "moon", "source": "my-repo"}), final_reply("ok [1]")]))
    wrong = score_check(RoutingCheck("my-repo", "q"), run(ToolBox(agent_service), [tool_reply("search_source", {"query": "moon", "source": "local"}), final_reply("ok [1]")]))
    s = summarise([right, wrong])
    assert s["runs"] == 2 and s["ok"] == 0.5 and s["first_right"] == 0.5 and s["first_wrong"] == 0.5 and s["llm_calls"] == 2
    assert summarise([])["runs"] == 0 and summarise([])["ok"] == 0.0


def test_the_real_check_file_loads():
    checks, nothing = load_checks(Settings.from_env({}).eval_dir / "source_checks.json")
    assert len(checks) >= 8 and {c.source_name for c in checks} >= {"local", "my-notes", "web-docs", "my-repo"}
    assert "hi" in nothing
    assert any(c.expect_phrase for c in checks)
