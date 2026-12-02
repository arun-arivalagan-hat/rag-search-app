import pytest

from rag_lab.agent import AgentLimits, run_agent
from rag_lab.agent.prompt import WRAP_UP_MESSAGE
from rag_lab.llm.answer import NO_SOURCES_TEXT

from conftest import ScriptedModel, final_reply, several_tools, tool_reply

Q = "how do I run the tests?"


def moon_search(call_id="c1", source="my-repo", query="moon"):
    return tool_reply("search_source", {"query": query, "source": source}, call_id)


def run(model, toolbox, **limits):
    return run_agent(Q, model, toolbox, AgentLimits(**limits))


# ------------------------------------------------------------ the normal path
def test_search_then_answer(toolbox):
    model = ScriptedModel([moon_search(), final_reply("Run pytest [1].")])
    result = run(model, toolbox)
    assert result.stopped == "answered"
    assert result.answer.text == "Run pytest [1]."
    assert [c.number for c in result.answer.cited] == [1] and result.answer.cited[0].doc_id == "repo:readme"
    assert (result.llm_calls, result.tool_calls) == (2, 1)
    assert [s.kind for s in result.steps] == ["tool", "answer"]
    assert result.steps[0].tool == "search_source" and result.steps[0].arguments == {"query": "moon", "source": "my-repo"}
    assert result.steps[0].passages == 1 and not result.steps[0].is_error
    assert [e.number for e in result.evidence] == [1]


def test_the_first_round_must_search_then_the_model_decides(toolbox):
    model = ScriptedModel([moon_search(), final_reply("Run pytest [1].")])
    run(model, toolbox)
    assert [choice for _, choice in model.calls] == ["required", "auto"]


def test_requiring_a_first_search_can_be_turned_off(toolbox):
    model = ScriptedModel([final_reply("hi")])
    run(model, toolbox, require_search_first=False)
    assert model.calls[0][1] == "auto"


def test_the_next_call_carries_the_request_and_its_result_back(toolbox):
    model = ScriptedModel([moon_search("abc"), final_reply("Run pytest [1].")])
    run(model, toolbox)
    sent, _ = model.calls[1]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "tool"]
    assert sent[1]["content"] == Q
    assert sent[2]["tool_calls"][0]["id"] == "abc" and sent[2]["tool_calls"][0]["function"]["name"] == "search_source"
    assert sent[3]["tool_call_id"] == "abc" and "README" in sent[3]["content"]


def test_tokens_add_up_across_calls(toolbox):
    model = ScriptedModel([tool_reply("search_all", {"query": "moon"}, input_tokens=100, output_tokens=7),
                           final_reply("ok [1]", input_tokens=300, output_tokens=11)])
    result = run(model, toolbox)
    assert (result.answer.input_tokens, result.answer.output_tokens) == (400, 18)
    assert result.answer.model == "fake-model" and result.answer.called_model


def test_citations_across_several_searches_use_one_numbering(toolbox):
    model = ScriptedModel([moon_search("a", "my-repo"), tool_reply("search_source", {"query": "coffee", "source": "my-notes"}, "b"),
                           final_reply("Test with pytest [1]. Brew with hot water [2].")])
    result = run(model, toolbox)
    assert [(c.number, c.doc_id) for c in result.answer.cited] == [(1, "repo:readme"), (2, "notes:coffee")]
    assert result.answer.invalid_citations == ()


def test_a_citation_to_a_passage_that_was_never_shown_is_flagged(toolbox):
    model = ScriptedModel([moon_search(), final_reply("Run pytest [1][7].")])
    result = run(model, toolbox)
    assert result.answer.invalid_citations == (7,)


def test_a_cut_off_answer_is_flagged(toolbox):
    model = ScriptedModel([moon_search(), final_reply("Run pyt", finish="length")])
    assert run(model, toolbox).answer.truncated


def test_a_refusal_is_flagged(toolbox):
    model = ScriptedModel([moon_search(), final_reply("", finish="content_filter", refused=True)])
    result = run(model, toolbox)
    assert result.answer.refused and result.answer.text


# ------------------------------------------------------------ recovering and refusing
def test_a_wrong_source_name_is_corrected_on_the_next_round(toolbox):
    model = ScriptedModel([moon_search("a", source="github"), moon_search("b", source="my-repo"), final_reply("Run pytest [1].")])
    result = run(model, toolbox)
    assert result.stopped == "answered" and result.answer.cited
    assert [s.is_error for s in result.steps if s.kind == "tool"] == [True, False]
    assert "unknown source" in model.calls[1][0][-1]["content"]          # the model was told what was wrong


def test_an_answer_without_any_evidence_is_never_returned(toolbox):
    model = ScriptedModel([final_reply("Tomatoes need sun.")])
    result = run(model, toolbox)
    assert result.answer.text == NO_SOURCES_TEXT and result.answer.unknown and not result.answer.cited
    assert result.evidence == ()


def test_nothing_found_then_an_honest_unknown(toolbox):
    model = ScriptedModel([tool_reply("search_all", {"query": "hello there"}), final_reply(NO_SOURCES_TEXT)])
    result = run(model, toolbox)
    assert result.answer.unknown and result.steps[0].summary == "no relevant results" and not result.steps[0].is_error


def test_the_same_search_twice_is_refused_not_run_again(toolbox):
    model = ScriptedModel([moon_search("a"), moon_search("b", query="  MOON "), final_reply("Run pytest [1].")])
    result = run(model, toolbox)
    tool_steps = [s for s in result.steps if s.kind == "tool"]
    assert [s.is_error for s in tool_steps] == [False, True]
    assert "already ran" in model.calls[2][0][-1]["content"]
    assert [e.number for e in result.evidence] == [1]


# ------------------------------------------------------------ limits
def test_a_model_that_never_stops_is_cut_off_and_still_answers_from_what_it_found(toolbox):
    queries = ["moon", "lunar", "moon rover", "pytest moon"]
    model = ScriptedModel([tool_reply("search_all", {"query": q}, f"c{i}") for i, q in enumerate(queries[:3])] + [final_reply("Run pytest [1].")])
    result = run(model, toolbox, max_steps=3)
    assert result.stopped == "step_limit" and result.llm_calls == 4
    last_messages, choice = model.calls[-1]
    assert choice == "none" and last_messages[-1] == {"role": "user", "content": WRAP_UP_MESSAGE}
    assert result.steps[-1].kind == "wrap-up" and result.answer.cited


def test_hitting_the_step_limit_with_nothing_found_does_not_call_the_model_again(toolbox):
    model = ScriptedModel([tool_reply("search_all", {"query": f"hello {i}"}, f"c{i}") for i in range(2)])
    result = run(model, toolbox, max_steps=2)
    assert result.stopped == "step_limit" and result.llm_calls == 2
    assert result.answer.unknown and result.steps[-1].kind == "wrap-up" and result.answer.called_model


def test_the_token_budget_stops_the_loop(toolbox):
    model = ScriptedModel([tool_reply("search_all", {"query": "moon"}, input_tokens=500, output_tokens=0), final_reply("Run pytest [1].")])
    result = run(model, toolbox, max_total_tokens=400)
    assert result.stopped == "token_budget" and result.llm_calls == 2
    assert model.calls[-1][1] == "none"


def test_the_timeout_stops_the_loop(toolbox):
    ticks = iter(range(0, 1000, 40))                                      # each clock reading is 40 s later
    model = ScriptedModel([tool_reply("search_all", {"query": "moon"}), final_reply("Run pytest [1].")])
    result = run_agent(Q, model, toolbox, AgentLimits(timeout_s=60), clock=lambda: next(ticks))
    assert result.stopped == "timeout"


def test_repeated_failed_rounds_end_the_loop(toolbox):
    bad = [moon_search(f"c{i}", source=f"nope{i}") for i in range(5)]
    model = ScriptedModel(bad)
    result = run(model, toolbox, max_steps=5, max_consecutive_errors=3)
    assert result.stopped == "errors" and result.llm_calls == 3 and result.answer.unknown


def test_a_good_round_resets_the_error_count(toolbox):
    model = ScriptedModel([moon_search("a", source="x"), moon_search("b", source="y"), moon_search("c"),
                           moon_search("d", source="z"), moon_search("e", source="w"), final_reply("Run pytest [1].")])
    result = run(model, toolbox, max_steps=6, max_consecutive_errors=3)
    assert result.stopped == "answered"


def test_extra_requests_in_one_round_are_answered_with_an_error_and_not_run(toolbox):
    model = ScriptedModel([
        several_tools(("search_all", {"query": "moon"}, "a"), ("search_all", {"query": "coffee"}, "b"), ("search_all", {"query": "vitamin"}, "c")),
        final_reply("Run pytest [1]."),
    ])
    result = run(model, toolbox, max_calls_per_step=2)
    assert result.tool_calls == 2
    sent = model.calls[1][0]
    tool_messages = [m for m in sent if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["a", "b", "c"]               # every request gets a reply
    assert "too many tool requests" in tool_messages[2]["content"]


def test_two_requests_in_one_round_both_run(toolbox):
    model = ScriptedModel([several_tools(("search_source", {"query": "moon", "source": "my-repo"}, "a"),
                                         ("search_source", {"query": "coffee", "source": "my-notes"}, "b")),
                           final_reply("Run pytest [1]. Brew coffee [2].")])
    result = run(model, toolbox)
    assert result.tool_calls == 2 and len(result.evidence) == 2
    assert [c.number for c in result.answer.cited] == [1, 2]


def test_missing_or_repeated_request_ids_are_repaired(toolbox):
    model = ScriptedModel([several_tools(("search_all", {"query": "moon"}, ""), ("search_all", {"query": "coffee"}, "")),
                           final_reply("ok [1]")])
    run(model, toolbox)
    sent = model.calls[1][0]
    ids = [m["tool_call_id"] for m in sent if m["role"] == "tool"]
    assert len(set(ids)) == 2 and all(ids)
    assert [c["id"] for c in sent[2]["tool_calls"]] == ids


# ------------------------------------------------------------ misuse and failures
def test_a_model_failure_is_not_swallowed(toolbox):
    model = ScriptedModel([RuntimeError("no credit")])
    with pytest.raises(RuntimeError, match="no credit"):
        run(model, toolbox)


def test_a_blank_question_is_rejected_before_any_model_call(toolbox):
    model = ScriptedModel([])
    with pytest.raises(ValueError):
        run_agent("   ", model, toolbox)
    assert model.calls == []


@pytest.mark.parametrize("bad", [{"max_steps": 0}, {"max_steps": 99}, {"max_calls_per_step": 0},
                                 {"max_total_tokens": 0}, {"timeout_s": 0}, {"max_consecutive_errors": 0}])
def test_bad_limits_are_rejected(bad):
    with pytest.raises(ValueError):
        AgentLimits(**bad)


def test_the_trace_records_time_and_tokens(toolbox):
    model = ScriptedModel([tool_reply("search_all", {"query": "moon"}, input_tokens=33, output_tokens=21), final_reply("ok [1]", input_tokens=50, output_tokens=9)])
    result = run(model, toolbox)
    assert (result.steps[0].input_tokens, result.steps[0].output_tokens) == (33, 21)
    assert (result.steps[1].input_tokens, result.steps[1].output_tokens) == (50, 9)
    assert result.seconds >= 0 and all(s.seconds >= 0 for s in result.steps)
