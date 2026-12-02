"""Shared fakes for the agent tests: a small offline search service and a scripted model."""

import json

import numpy as np
import pytest

from rag_lab.agent import ModelReply, ToolBox, ToolCall
from rag_lab.api.service import SearchService
from rag_lab.retrieval.relevance import RelevanceRules
from rag_lab.types import Chunk

MOON = {"moon", "lunar"}


class AgentFakeEmbedder:
    """Offline stand-in: counts of moon words, 'vitamin' and 'coffee' plus a tiny constant, normalised."""

    def _vector(self, text):
        words = text.casefold().split()
        v = np.array([sum(w in MOON for w in words), words.count("vitamin"), words.count("coffee"), 0.1], dtype=np.float32)
        return v / np.linalg.norm(v)

    def embed_texts(self, texts, normalize=True):
        return np.array([self._vector(t) for t in texts], dtype=np.float32)

    def embed_text(self, text, normalize=True):
        return self._vector(text)


def _chunk(chunk_id, text, source_name, source_type, title, topic, **extra):
    meta = {"source_name": source_name, "source_type": source_type, "title": title, "topic": topic, "source": f"{title}.md", **extra}
    return Chunk(chunk_id=chunk_id, doc_id=chunk_id.split("::")[0], text=text, start_char=0, end_char=len(text), metadata=meta)


@pytest.fixture
def agent_service():
    """Five chunks in four sources. 'moon' finds local + my-repo, 'coffee' finds my-notes, 'vitamin' finds web-docs."""
    chunks = [
        _chunk("apollo::0", "the moon landing in 1969", "local", "local", "Apollo", "space"),
        _chunk("apollo::1", "lunar astronauts walked on the moon", "local", "local", "Apollo", "space"),
        _chunk("notes:coffee::0", "brew coffee with hot water for a bitter coffee fix", "my-notes", "filesystem", "Coffee Brewing", "hobbies"),
        _chunk("repo:readme::0", "run pytest to test the lunar module and the moon rover", "my-repo", "github", "README", "project",
               url="https://github.com/o/r/blob/main/README.md"),
        _chunk("web:mcp::0", "vitamin vitamin protocol standard", "web-docs", "web", "MCP Intro", "mcp"),
    ]
    return SearchService(chunks, AgentFakeEmbedder(), rules=RelevanceRules(cutoff=True))


@pytest.fixture
def toolbox(agent_service):
    return ToolBox(agent_service)


class ScriptedModel:
    """Plays back prepared replies, one per call, and records what the loop sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []                     # (messages as sent, tool_choice)

    def __call__(self, messages, tools, tool_choice):
        self.calls.append(([dict(m) for m in messages], tool_choice))
        if not self.replies:
            raise AssertionError("the loop asked the model more often than the test scripted")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def tool_reply(name, arguments, call_id="c1", input_tokens=10, output_tokens=5):
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return ModelReply(None, (ToolCall(call_id, name, raw),), "tool_calls", "fake-model", input_tokens, output_tokens)


def several_tools(*calls, input_tokens=10, output_tokens=5):
    """One round with several tool requests: each call is (name, arguments, id)."""
    tool_calls = tuple(ToolCall(cid, name, json.dumps(args)) for name, args, cid in calls)
    return ModelReply(None, tool_calls, "tool_calls", "fake-model", input_tokens, output_tokens)


def final_reply(text, finish="stop", input_tokens=20, output_tokens=8, refused=False):
    return ModelReply(text, (), finish, "fake-model", input_tokens, output_tokens, refused)


@pytest.fixture
def scripted():
    return ScriptedModel
