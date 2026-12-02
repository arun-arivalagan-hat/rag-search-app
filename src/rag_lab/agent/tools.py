"""Step 14a: the agent's tools.

An agent is an LLM that asks for tools. This file has two jobs:

1. SHOW the menu. ``ToolBox.definitions()`` gives the model each tool's name, a description that
   says WHEN to use it, and a JSON Schema of its inputs. The model chooses by reading these.
2. RUN requests safely. The model's request is untrusted text. ``ToolBox.run`` checks the tool
   name against an allow-list, parses and validates the arguments, runs the search, and returns a
   short text result. It never raises: a mistake comes back as ``error: ...`` text that says what is
   allowed, so the model can correct itself on its next step.

The tools wrap search code that already exists (``SearchService``): ``search_source`` does what a
source chip on the page does, ``search_all`` does a normal search, ``list_sources`` is ``/api/sources``.
All tools are read-only.

One ``ToolBox`` is made per question. It numbers every passage it returns ([1], [2], ...), keeping
the same number if the same passage comes back twice, so the final answer's citations stay valid
across several tool calls.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass
from html import escape
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from rag_lab.api.service import SearchService
from rag_lab.types import Chunk

log = logging.getLogger("rag_lab.agent")

DEFAULT_K = 3                  # passages returned per search: few and short keep every later model call cheap
DEFAULT_SNIPPET_CHARS = 400    # each passage is cut to this length (the cut is marked with "...")
MAX_QUERY_CHARS = 300


# ---------------------------------------------------------------- tool inputs
class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")          # an invented field is an error, not silently ignored


class NoArgs(_Args):
    pass


class SearchAllArgs(_Args):
    query: str = Field(description="Short search words that describe what to find, not the whole question.")

    @field_validator("query")
    @classmethod
    def _clean(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be empty")
        if len(value) > MAX_QUERY_CHARS:
            raise ValueError(f"query is too long (max {MAX_QUERY_CHARS} characters)")
        return value


class SearchSourceArgs(SearchAllArgs):
    source: str = Field(description="The exact name of the source to search (one of the listed names).")


# ---------------------------------------------------------------- what the tools return
@dataclass(frozen=True)
class Evidence:
    """One passage shown to the model, with the number the answer will cite it by."""
    number: int
    chunk: Chunk
    score: float            # the search score when it was first shown (for the page; a model never sees it)

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id

    @property
    def doc_id(self) -> str:
        return self.chunk.doc_id

    @property
    def text(self) -> str:                      # the full chunk text (the model sees a trimmed copy)
        return self.chunk.text

    @property
    def source_name(self) -> str:
        return _source_name(self.chunk)

    @property
    def title(self) -> str:
        return str(self.chunk.metadata.get("title") or self.chunk.doc_id)

    @property
    def url(self) -> str | None:
        url = self.chunk.metadata.get("url")
        return str(url) if url else None


@dataclass(frozen=True)
class ToolOutput:
    """What running one tool request produced."""
    tool: str
    arguments: dict[str, Any]       # what the model asked for, as far as it could be parsed
    content: str                    # the text sent back to the model
    is_error: bool
    evidence: tuple[Evidence, ...] = ()
    scores: tuple[float, ...] = ()  # search scores, for the trace only (raw scores mean little to a model)


def _source_name(chunk: Chunk) -> str:
    return str(chunk.metadata.get("source_name") or "local")


def describe_sources(service: SearchService) -> list[dict[str, Any]]:
    """What each source holds, taken from the indexed chunks: type, counts, topics and a few titles."""
    topics: dict[str, Counter] = {}
    titles: dict[str, list[str]] = {}
    for chunk in service.chunks:
        name = _source_name(chunk)
        topic = chunk.metadata.get("topic")
        if topic:
            topics.setdefault(name, Counter())[str(topic)] += 1
        title = str(chunk.metadata.get("title") or "")
        if title and title not in titles.setdefault(name, []):
            titles[name].append(title)
    return [
        {
            "name": s.name,
            "type": s.type,
            "documents": s.documents,
            "chunks": s.chunks,
            "topics": [t for t, _ in topics.get(s.name, Counter()).most_common(5)],
            "example_titles": titles.get(s.name, [])[:4],
        }
        for s in service.sources()
    ]


# ---------------------------------------------------------------- the tool box
class ToolBox:
    """The agent's tools for one question."""

    def __init__(self, service: SearchService, *, k: int = DEFAULT_K, snippet_chars: int = DEFAULT_SNIPPET_CHARS) -> None:
        if k < 1:
            raise ValueError("k must be at least 1")
        if snippet_chars < 20:
            raise ValueError("snippet_chars must be at least 20")
        self.service = service
        self.k = k
        self.snippet_chars = snippet_chars
        self.sources = describe_sources(service)
        self.source_names = [s["name"] for s in self.sources]
        self._numbers: dict[str, int] = {}              # chunk_id -> citation number
        self.evidence: list[Evidence] = []              # every passage shown so far, in number order
        self._tools = {
            "list_sources": (NoArgs, self._list_sources),
            "search_source": (SearchSourceArgs, self._search_source),
            "search_all": (SearchAllArgs, self._search_all),
        }

    # ---- the menu the model sees
    def definitions(self) -> list[dict[str, Any]]:
        """The tools in the common chat-completions format (``tools=[...]``)."""
        listing = "; ".join(self._one_line(s) for s in self.sources)
        source_schema = SearchSourceArgs.model_json_schema()
        source_schema["properties"]["source"]["enum"] = self.source_names      # a closed list: no invented names
        return [
            self._definition(
                "list_sources",
                "Show every source with what it contains (type, document count, topics, example titles). "
                "Call this first only if you are unsure which source fits the question.",
                NoArgs.model_json_schema(),
            ),
            self._definition(
                "search_source",
                "Search ONE source for passages that answer the question. Use this when the question names or "
                "clearly belongs to one source. Sources: " + listing + ". Returns up to "
                f"{self.k} numbered passages, best first, or NO RELEVANT RESULTS.",
                source_schema,
            ),
            self._definition(
                "search_all",
                "Search every source at once. Use this when you are unsure where the answer lives, or when a "
                f"search of one source found nothing. Returns up to {self.k} numbered passages, best first, or "
                "NO RELEVANT RESULTS.",
                SearchAllArgs.model_json_schema(),
            ),
        ]

    @staticmethod
    def _definition(name: str, description: str, schema: dict[str, Any]) -> dict[str, Any]:
        schema = {k: v for k, v in schema.items() if k != "title"}
        return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}

    @staticmethod
    def _one_line(source: dict[str, Any]) -> str:
        bits = [f"{source['type']}, {source['documents']} document(s)"]
        if source["topics"]:
            bits.append("topics: " + ", ".join(source["topics"]))
        if source["example_titles"]:
            bits.append("e.g. " + " | ".join(source["example_titles"][:3]))
        return f"{source['name']} ({'; '.join(bits)})"

    # ---- running a request
    def run(self, name: str, raw_arguments: str | dict[str, Any] | None) -> ToolOutput:
        """Check and run one tool request. Never raises; a problem is returned as an ``error: ...`` result."""
        arguments: dict[str, Any] = {}
        try:
            if name not in self._tools:
                raise _Refusal(f"unknown tool {name!r}. Available tools: {sorted(self._tools)}")
            arguments = self._parse(raw_arguments)
            args_model, handler = self._tools[name]
            try:
                args = args_model.model_validate(arguments)
            except ValidationError as exc:
                raise _Refusal(self._explain(exc)) from None
            return handler(args)
        except _Refusal as refusal:
            return ToolOutput(name, arguments, f"error: {refusal}", True)
        except Exception:                                       # a bug or a store failure: log it, keep the details out of the model's view
            log.exception("tool %s failed", name)
            return ToolOutput(name, arguments, "error: the search failed. Try again or use a different tool.", True)

    @staticmethod
    def _parse(raw: str | dict[str, Any] | None) -> dict[str, Any]:
        if raw is None or raw == "":
            return {}
        if isinstance(raw, dict):
            return dict(raw)
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            raise _Refusal("the arguments are not valid JSON. Send a JSON object, for example {\"query\": \"...\"}") from None
        if not isinstance(value, dict):
            raise _Refusal("the arguments must be a JSON object, for example {\"query\": \"...\"}")
        return value

    @staticmethod
    def _explain(exc: ValidationError) -> str:
        parts = []
        for err in exc.errors()[:3]:
            where = ".".join(str(p) for p in err["loc"]) or "arguments"
            parts.append(f"{where}: {err['msg']}")
        return "invalid arguments (" + "; ".join(parts) + ")"

    # ---- the three tools
    def _list_sources(self, _: NoArgs) -> ToolOutput:
        return ToolOutput("list_sources", {}, json.dumps({"sources": self.sources}, ensure_ascii=False), False)

    def _search_source(self, args: SearchSourceArgs) -> ToolOutput:
        if args.source not in self.source_names:
            raise _Refusal(f"unknown source {args.source!r}. Valid sources: {self.source_names}")
        return self._search("search_source", args.query, args.source, {"source_name": args.source})

    def _search_all(self, args: SearchAllArgs) -> ToolOutput:
        return self._search("search_all", args.query, None, None)

    def _search(self, tool: str, query: str, source: str | None, filters: dict[str, str] | None) -> ToolOutput:
        arguments = {"query": query, **({"source": source} if source else {})}
        results = self.service.search(query, "hybrid", self.k, filters)
        where = f"source '{source}'" if source else "any source"
        if not results:
            return ToolOutput(
                tool, arguments,
                f"NO RELEVANT RESULTS in {where} for this query. Try different search words, another source, or search_all.",
                False,
            )
        shown = [self._number(r.chunk, r.score) for r in results]
        passages = [
            {
                "number": ev.number,
                "source": ev.source_name,
                "title": ev.title,
                "text": self._trim(ev.text),
            }
            for ev in shown
        ]
        content = json.dumps({"searched": where, "passages": passages}, ensure_ascii=False)
        return ToolOutput(tool, arguments, content, False, tuple(shown), tuple(r.score for r in results))

    def _number(self, chunk: Chunk, score: float) -> Evidence:
        number = self._numbers.get(chunk.chunk_id)
        if number is None:
            number = len(self.evidence) + 1
            self._numbers[chunk.chunk_id] = number
            self.evidence.append(Evidence(number=number, chunk=chunk, score=score))
        return self.evidence[number - 1]

    def _trim(self, text: str) -> str:
        """Escaped (fetched text is data, never markup) and cut to the snippet length."""
        cut = text if len(text) <= self.snippet_chars else text[: self.snippet_chars].rstrip() + " ..."
        return escape(cut, quote=False)


class _Refusal(Exception):
    """A request the toolbox will not run. The message is shown to the model, so it must be safe and helpful."""
