import pytest
from fastapi.testclient import TestClient

from rag_lab.agent import AgentLimits
from rag_lab.api.app import MAX_QUESTION_CHARS, create_app
from rag_lab.llm.answer import NO_SOURCES_TEXT

from conftest import ScriptedModel, final_reply, tool_reply


def client_for(service, replies, **kw):
    model = ScriptedModel(replies)
    return TestClient(create_app(service=service, agent_model=model, **kw)), model


def test_agent_answers_with_citations_evidence_and_a_trace(agent_service):
    client, _ = client_for(agent_service, [tool_reply("search_source", {"query": "moon", "source": "my-repo"}), final_reply("Run pytest [1].")])
    r = client.post("/api/agent", json={"question": "how do I run the tests?"})
    assert r.status_code == 200
    body = r.json()
    assert body["stopped"] == "answered" and body["llm_calls"] == 2 and body["tool_calls"] == 1
    assert body["answer"]["text"] == "Run pytest [1]." and body["answer"]["called_model"]
    assert body["answer"]["citations"] == [{"number": 1, "chunk_id": "repo:readme::0", "doc_id": "repo:readme"}]
    assert (body["answer"]["input_tokens"], body["answer"]["output_tokens"]) == (30, 13)
    [card] = body["results"]
    assert (card["rank"], card["doc_id"], card["source_name"], card["source_type"]) == (1, "repo:readme", "my-repo", "github")
    assert card["url"] == "https://github.com/o/r/blob/main/README.md" and card["text"].startswith("run pytest")
    assert [s["kind"] for s in body["steps"]] == ["tool", "answer"]
    assert body["steps"][0]["tool"] == "search_source" and body["steps"][0]["arguments"] == {"query": "moon", "source": "my-repo"}


def test_cards_are_numbered_by_citation_number_across_searches(agent_service):
    client, _ = client_for(agent_service, [tool_reply("search_source", {"query": "moon", "source": "my-repo"}, "a"),
                                           tool_reply("search_source", {"query": "coffee", "source": "my-notes"}, "b"),
                                           final_reply("Test with pytest [1]. Brew with hot water [2].")])
    body = client.post("/api/agent", json={"question": "tests and coffee"}).json()
    assert [(c["rank"], c["source_name"]) for c in body["results"]] == [(1, "my-repo"), (2, "my-notes")]
    assert [c["number"] for c in body["answer"]["citations"]] == [1, 2]


def test_nothing_found_is_an_honest_unknown_with_no_cards(agent_service):
    client, _ = client_for(agent_service, [tool_reply("search_all", {"query": "hello there"}), final_reply(NO_SOURCES_TEXT)])
    body = client.post("/api/agent", json={"question": "hi"}).json()
    assert body["answer"]["unknown"] and body["results"] == [] and body["answer"]["citations"] == []


def test_max_steps_is_passed_to_the_loop(agent_service):
    client, model = client_for(agent_service, [tool_reply("search_all", {"query": f"hello {i}"}, f"c{i}") for i in range(5)])
    body = client.post("/api/agent", json={"question": "hi", "max_steps": 2}).json()
    assert body["stopped"] == "step_limit" and body["llm_calls"] == 2 and len(model.calls) == 2


def test_agent_not_configured_gives_503(agent_service):
    client = TestClient(create_app(service=agent_service))
    r = client.post("/api/agent", json={"question": "hi"})
    assert r.status_code == 503 and "OPENROUTER_API_KEY" in r.json()["detail"]


def test_a_model_failure_gives_a_generic_502_and_is_logged(agent_service, caplog):
    client, _ = client_for(agent_service, [RuntimeError("secret key sk-123 rejected")])
    r = client.post("/api/agent", json={"question": "hi"})
    assert r.status_code == 502 and "sk-123" not in r.text and "failed" in r.json()["detail"]
    assert "sk-123" in caplog.text


@pytest.mark.parametrize("body", [
    {"question": ""}, {"question": "   "}, {"question": "x" * (MAX_QUESTION_CHARS + 1)}, {},
    {"question": "hi", "max_steps": 0}, {"question": "hi", "max_steps": 99},
])
def test_bad_requests_are_rejected(agent_service, body):
    client, model = client_for(agent_service, [])
    assert client.post("/api/agent", json=body).status_code == 422
    assert model.calls == []


def test_default_max_steps_matches_the_loop_default(agent_service):
    client, model = client_for(agent_service, [tool_reply("search_all", {"query": f"hello {i}"}, f"c{i}") for i in range(9)])
    client.post("/api/agent", json={"question": "hi"})
    assert len(model.calls) == AgentLimits().max_steps


def test_existing_endpoints_are_unchanged(agent_service):
    client, _ = client_for(agent_service, [])
    assert client.get("/api/health").status_code == 200
    assert client.post("/api/search", json={"question": "moon"}).status_code == 200
