import json

import pytest

from rag_lab.agent import OpenRouterAgentModel, make_agent_model
from rag_lab.agent.model import parse_reply
from rag_lab.config import Settings
from rag_lab.llm.openrouter import OpenRouterError

TOOLS = [{"type": "function", "function": {"name": "search_all", "description": "d", "parameters": {"type": "object", "properties": {}}}}]
MESSAGES = [{"role": "user", "content": "hi"}]


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body


class FakeHttp:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def post(self, path, json):
        self.calls.append((path, json))
        return FakeResponse(*self.replies[min(len(self.calls) - 1, len(self.replies) - 1)])


def reply_body(message, finish="stop", usage=(40, 6)):
    return 200, {"model": "google/fake", "choices": [{"message": message, "finish_reason": finish}],
                 "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]}}


def call(http, **kw):
    return OpenRouterAgentModel(http, "google/fake", sleep=lambda s: None, **kw)(MESSAGES, TOOLS, "auto")


def test_request_carries_messages_tools_and_choice_but_no_temperature():
    http = FakeHttp(reply_body({"role": "assistant", "content": "hello"}))
    OpenRouterAgentModel(http, "google/fake", max_tokens=321)(MESSAGES, TOOLS, "required")
    (path, payload), = http.calls
    assert path == "/chat/completions"
    assert payload == {"model": "google/fake", "max_tokens": 321, "messages": MESSAGES, "tools": TOOLS, "tool_choice": "required"}


def test_a_plain_answer_is_parsed():
    r = call(FakeHttp(reply_body({"role": "assistant", "content": "Run pytest [1]."})))
    assert r.content == "Run pytest [1]." and r.tool_calls == () and r.finish_reason == "stop"
    assert (r.input_tokens, r.output_tokens, r.model, r.refused) == (40, 6, "google/fake", False)


def test_tool_requests_are_parsed_with_their_raw_argument_text():
    message = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "search_source", "arguments": '{"query":"x","source":"my-repo"}'}},
        {"id": "call_2", "type": "function", "function": {"name": "search_all", "arguments": '{"query":"y"}'}},
    ]}
    r = call(FakeHttp(reply_body(message, finish="tool_calls")))
    assert [(c.id, c.name) for c in r.tool_calls] == [("call_1", "search_source"), ("call_2", "search_all")]
    assert json.loads(r.tool_calls[0].arguments) == {"query": "x", "source": "my-repo"}
    assert r.finish_reason == "tool_calls" and r.content is None


def test_arguments_sent_as_an_object_become_json_text():
    message = {"tool_calls": [{"id": "c", "function": {"name": "search_all", "arguments": {"query": "x"}}}]}
    assert json.loads(parse_reply(reply_body(message)[1], "m").tool_calls[0].arguments) == {"query": "x"}


def test_missing_arguments_become_an_empty_object():
    message = {"tool_calls": [{"id": "c", "function": {"name": "list_sources"}}]}
    assert json.loads(parse_reply(reply_body(message)[1], "m").tool_calls[0].arguments) == {}


def test_odd_tool_call_entries_do_not_crash_the_parser():
    message = {"tool_calls": [None, {}, {"function": None}]}
    calls = parse_reply(reply_body(message)[1], "m").tool_calls
    assert len(calls) == 3 and all(c.name == "" for c in calls)


def test_content_filter_and_refusal_are_flagged():
    assert call(FakeHttp(reply_body({"content": ""}, finish="content_filter"))).refused
    assert call(FakeHttp(reply_body({"content": None, "refusal": "no"}))).refused


def test_length_finish_reason_is_kept():
    assert call(FakeHttp(reply_body({"content": "cut"}, finish="length"))).finish_reason == "length"


def test_missing_usage_counts_as_zero():
    body = {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]}
    r = parse_reply(body, "default-model")
    assert (r.input_tokens, r.output_tokens, r.model) == (0, 0, "default-model")


def test_temporary_errors_are_retried_then_succeed():
    http = FakeHttp((503, {"error": {"message": "busy"}}), reply_body({"content": "ok"}))
    assert call(http).content == "ok" and len(http.calls) == 2


def test_real_errors_are_raised_without_the_request_in_the_message():
    http = FakeHttp((402, {"error": {"message": "insufficient credits"}}))
    with pytest.raises(OpenRouterError) as err:
        call(http)
    assert err.value.status == 402 and "credits" in str(err.value) and "hi" not in str(err.value)


def test_a_bad_tool_choice_is_rejected_before_any_request():
    http = FakeHttp()
    with pytest.raises(ValueError):
        OpenRouterAgentModel(http, "m")(MESSAGES, TOOLS, "sometimes")
    assert http.calls == []


def test_bad_max_tokens_is_rejected():
    with pytest.raises(ValueError):
        OpenRouterAgentModel(FakeHttp(), "m", max_tokens=0)


def test_make_agent_model_needs_a_key_and_says_what_to_set():
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        make_agent_model(Settings.from_env({}))


def test_make_agent_model_labels_the_model():
    label, model = make_agent_model(Settings.from_env({"OPENROUTER_API_KEY": "sk-test", "OPENROUTER_MODEL": "google/fake"}))
    assert label == "openrouter:google/fake" and isinstance(model, OpenRouterAgentModel)
