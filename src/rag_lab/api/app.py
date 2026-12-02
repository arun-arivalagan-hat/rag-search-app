"""Step 9b: the HTTP API the frontend talks to.

    GET  /api/health    is the server up, how many chunks and vectors are stored, is answering configured
    GET  /api/sources   which sources the index holds (local files, folder, web, GitHub) and how much each adds
    POST /api/search    ranked passages for a question (free, fast, no model call)
    POST /api/answer    the same passages plus a written answer with citations (calls the LLM)
    POST /api/agent     an agent chooses the source(s), searches, and answers with citations plus a step trace
                        (several LLM calls, so it costs more than /api/answer)

Search and answer are separate on purpose: search costs nothing, answering costs money, so the
page can show results first and the developer can test it with no API key.

Safety choices: the question is length-limited, ``k`` is capped, errors from the LLM provider are
logged on the server and replaced by a generic message (they can contain request details),
API keys never leave the server, and CORS is off unless origins are listed explicitly.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from rag_lab.agent import AgentLimits, AgentResult, ToolBox, make_agent_model, run_agent
from rag_lab.agent.loop import DEFAULT_MAX_STEPS, MAX_STEPS_CEILING, AgentModel
from rag_lab.agent.tools import Evidence
from rag_lab.api.service import SearchOutcome, SearchResult, SearchService, build_service
from rag_lab.config import get_settings
from rag_lab.llm import Answer, make_generator, no_sources_answer
from rag_lab.sources import ConfigError, load_sources
from rag_lab.types import Chunk
from rag_lab.vectorstore import FILTER_FIELDS

log = logging.getLogger("rag_lab.api")

MAX_QUESTION_CHARS = 500
MAX_K = 20
MAX_FILTER_VALUES = 20
MAX_FILTER_VALUE_CHARS = 200
Generator = Callable[[str, Sequence[Chunk]], Answer]


# ------------------------------------------------ request and response shapes
class SearchRequest(BaseModel):
    """What the browser sends: the question, which search method, and how many results (k)."""
    question: str = Field(max_length=MAX_QUESTION_CHARS)
    method: Literal["vector", "bm25", "hybrid"] = "hybrid"
    k: int = Field(default=5, ge=1, le=MAX_K)
    # Optional: search only chunks that match, e.g. {"topic": "space"} or {"source": ["a.md", "b.md"]}
    filters: dict[str, str | list[str]] | None = None

    @field_validator("filters")
    @classmethod
    def _known_filters(cls, value: dict | None) -> dict | None:
        for name, wanted in (value or {}).items():
            values = [wanted] if isinstance(wanted, str) else wanted
            if name not in FILTER_FIELDS:
                raise ValueError(f"cannot filter on {name!r}; allowed: {list(FILTER_FIELDS)}")
            if not values or len(values) > MAX_FILTER_VALUES or any(len(v) > MAX_FILTER_VALUE_CHARS for v in values):
                raise ValueError(f"filter {name!r} needs 1 to {MAX_FILTER_VALUES} values of at most {MAX_FILTER_VALUE_CHARS} characters")
        return value

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class ResultOut(BaseModel):
    """One search result as the page needs it: rank, score, passage text and where it came from."""
    rank: int
    score: float
    relative_score: float            # 0..1, ready for the score bar
    chunk_id: str
    doc_id: str
    title: str
    source: str                      # file name
    file_type: str | None
    page: int | None                 # not tracked per chunk yet, so null for now
    source_type: str | None = None   # local | filesystem | web | github: which kind of source (and MCP server) it came from
    source_name: str | None = None   # the name you gave the source in data/sources.json ("local" for the sample documents)
    url: str | None = None           # a link back to the original page, for web and GitHub sources
    text: str


class SearchResponse(BaseModel):
    """Reply of /api/search: the results and how long the search took."""
    question: str
    method: str
    k: int
    took_ms: float
    rerank_mode: str = "off"         # off | gate | sort (see config.RERANK_MODES)
    below_cutoff: int = 0            # candidates dropped as not relevant; results == [] with a high number means "nothing relevant"
    results: list[ResultOut]


class CitationOut(BaseModel):
    """Links an [n] marker in the answer text to the passage it points at."""
    number: int                      # the [n] in the answer text
    chunk_id: str
    doc_id: str


class AnswerOut(BaseModel):
    """The written answer, its flags (unknown, refused, truncated) and token usage."""
    text: str
    citations: list[CitationOut]
    unknown: bool                    # the sources did not contain the answer
    refused: bool
    truncated: bool
    called_model: bool
    model: str | None
    input_tokens: int
    output_tokens: int


class AnswerResponse(SearchResponse):
    """Reply of /api/answer: the search results plus the written answer."""
    answer: AnswerOut


class SourceOut(BaseModel):
    """One source as a chip on the page."""
    name: str
    type: str                        # local | filesystem | web | github
    documents: int
    chunks: int
    last_fetched: str | None         # when its content was last fetched (external sources only)
    synced: bool                     # False: listed in sources.json but nothing has been synced yet


class SourcesResponse(BaseModel):
    total_documents: int
    total_chunks: int
    sources: list[SourceOut]


class AgentRequest(BaseModel):
    """What the browser sends in agent mode: only the question. The agent picks the source and the search itself."""
    question: str = Field(max_length=MAX_QUESTION_CHARS)
    max_steps: int = Field(default=DEFAULT_MAX_STEPS, ge=1, le=MAX_STEPS_CEILING)

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class StepOut(BaseModel):
    """One line of the agent's trace."""
    number: int
    kind: str                        # tool | answer | wrap-up
    tool: str | None
    arguments: dict
    summary: str
    is_error: bool
    passages: int
    seconds: float
    input_tokens: int
    output_tokens: int


class AgentResponse(BaseModel):
    """Reply of /api/agent: the answer, the passages it was built from (numbered as cited), and the trace."""
    question: str
    took_ms: float
    stopped: str                     # answered | step_limit | token_budget | timeout | errors
    llm_calls: int
    tool_calls: int
    results: list[ResultOut]         # rank = the [n] number used in the answer
    steps: list[StepOut]
    answer: AnswerOut


def _result_out(result: SearchResult) -> ResultOut:
    meta = result.chunk.metadata
    return ResultOut(
        rank=result.rank,
        score=result.score,
        relative_score=result.relative,
        chunk_id=result.chunk.chunk_id,
        doc_id=result.chunk.doc_id,
        title=str(meta.get("title") or result.chunk.doc_id),
        source=str(meta.get("source") or result.chunk.doc_id),
        file_type=meta.get("file_type"),
        page=meta.get("page"),
        source_type=meta.get("source_type"),
        source_name=meta.get("source_name"),
        url=meta.get("url"),
        text=result.chunk.text,
    )


def _evidence_out(evidence: Evidence, top: float) -> ResultOut:
    """A passage the agent used, as a result card. ``rank`` is its citation number."""
    return _result_out(SearchResult(
        rank=evidence.number, score=evidence.score,
        relative=(max(evidence.score, 0.0) / top) if top > 0 else 0.0, chunk=evidence.chunk,
    ))


def _answer_out(reply: Answer) -> AnswerOut:
    return AnswerOut(
        text=reply.text,
        citations=[CitationOut(number=s.number, chunk_id=s.chunk_id, doc_id=s.doc_id) for s in reply.cited],
        unknown=reply.unknown, refused=reply.refused, truncated=reply.truncated,
        called_model=reply.called_model, model=reply.model,
        input_tokens=reply.input_tokens, output_tokens=reply.output_tokens,
    )


def _agent_response(question: str, result: AgentResult) -> AgentResponse:
    top = max((e.score for e in result.evidence), default=0.0)
    return AgentResponse(
        question=question, took_ms=round(result.seconds * 1000, 1), stopped=result.stopped,
        llm_calls=result.llm_calls, tool_calls=result.tool_calls,
        results=[_evidence_out(e, top) for e in result.evidence],
        steps=[StepOut(number=x.number, kind=x.kind, tool=x.tool, arguments=x.arguments, summary=x.summary,
                       is_error=x.is_error, passages=x.passages, seconds=round(x.seconds, 2),
                       input_tokens=x.input_tokens, output_tokens=x.output_tokens) for x in result.steps],
        answer=_answer_out(result.answer),
    )


# ------------------------------------------------ the app
def create_app(
    service: SearchService | None = None,
    generator: Generator | None = None,
    generator_label: str | None = None,
    static_dir: Path | None = None,
    cors_origins: Sequence[str] = (),
    configured_sources: Sequence[tuple[str, str]] = (),
    agent_model: AgentModel | None = None,
) -> FastAPI:
    """Build the API. In tests, pass a ready ``service`` and ``generator``. With no ``service``,
    the real corpus is indexed once at startup and the generator is chosen from the settings.
    ``configured_sources`` are ``(name, type)`` pairs from sources.json, so a source that was never synced can still be listed.
    ``agent_model`` is the model the agent loop calls (a scripted fake in tests)."""

    state: dict = {"service": service, "generator": generator, "label": generator_label, "configured": list(configured_sources),
                   "agent": agent_model}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if state["service"] is None:
            settings = get_settings()
            state["service"] = build_service(settings)
            try:
                state["configured"] = [(c.name, c.source.source_type) for c in load_sources(settings.sources_config)]
            except ConfigError as exc:                     # a broken sources.json must not stop search
                log.warning("could not read %s: %s", settings.sources_config.name, exc)
            log.info("vector store %s ready: %s", state["service"].store.label, state["service"].sync)
            try:
                state["label"], state["generator"] = make_generator(settings)
                state["agent"] = make_agent_model(settings)[1]
            except Exception as exc:                       # missing key or SDK problem: search still works
                log.warning("answer generation is not available: %s", exc)
        yield

    app = FastAPI(title="RAG Search Lab", lifespan=lifespan)
    if cors_origins:
        app.add_middleware(
            CORSMiddleware, allow_origins=list(cors_origins), allow_methods=["GET", "POST"], allow_headers=["Content-Type"]
        )

    def run_search(body: SearchRequest) -> tuple[SearchOutcome, float]:
        """Run one search and measure how long it took, in milliseconds."""
        started = time.perf_counter()
        outcome = state["service"].search_detailed(body.question, body.method, body.k, body.filters)
        return outcome, (time.perf_counter() - started) * 1000

    @app.get("/api/health")
    def health() -> dict:
        """Is the server up, how many chunks are indexed, and is answering configured?"""
        return {
            "status": "ok",
            "chunks": len(state["service"].chunks),
            "answers_available": state["generator"] is not None,
            "model": state["label"],
            "vector_store": getattr(state["service"], "store", None) and state["service"].store.label,
            "vectors": state["service"].store.count() if getattr(state["service"], "store", None) else None,
        }

    @app.get("/api/sources", response_model=SourcesResponse)
    def sources() -> SourcesResponse:
        """Which sources the index holds and how much each contributes, for the Source chips."""
        summaries = state["service"].sources()
        listed = [
            SourceOut(name=x.name, type=x.type, documents=x.documents, chunks=x.chunks, last_fetched=x.last_fetched, synced=True)
            for x in summaries
        ]
        have = {x.name for x in summaries}
        for name, kind in state["configured"]:
            if name not in have:                          # configured, but never synced: show it, greyed out
                listed.append(SourceOut(name=name, type=kind, documents=0, chunks=0, last_fetched=None, synced=False))
        return SourcesResponse(
            total_documents=sum(x.documents for x in listed), total_chunks=sum(x.chunks for x in listed), sources=listed
        )

    @app.post("/api/search", response_model=SearchResponse)
    def search(body: SearchRequest) -> SearchResponse:
        """Free and fast: return the best passages. No model call is made."""
        outcome, took = run_search(body)
        return SearchResponse(
            question=body.question, method=body.method, k=body.k, took_ms=round(took, 1),
            rerank_mode=outcome.rerank_mode, below_cutoff=outcome.below_cutoff,
            results=[_result_out(r) for r in outcome.results],
        )

    @app.post("/api/answer", response_model=AnswerResponse)
    def answer(body: SearchRequest) -> AnswerResponse:
        """Search, then ask the model to write an answer from the passages. This costs tokens."""
        if state["generator"] is None:
            raise HTTPException(503, "Answers are not configured. Set OPENROUTER_API_KEY in .env.")
        outcome, took = run_search(body)
        results = outcome.results
        if not results:
            reply = no_sources_answer()         # nothing relevant was found: say so, and do not pay for a model call
        else:
            try:
                reply = state["generator"](body.question, [r.chunk for r in results])
            except Exception:
                log.exception("answer generation failed")          # details stay in the server log
                raise HTTPException(502, "The answer service failed. Please try again.") from None
        return AnswerResponse(
            question=body.question, method=body.method, k=body.k, took_ms=round(took, 1),
            rerank_mode=outcome.rerank_mode, below_cutoff=outcome.below_cutoff,
            results=[_result_out(r) for r in results],
            answer=_answer_out(reply),
        )

    @app.post("/api/agent", response_model=AgentResponse)
    def agent(body: AgentRequest) -> AgentResponse:
        """An agent decides which source to search (and retries if needed), then answers with citations. Costs several model calls."""
        if state["agent"] is None:
            raise HTTPException(503, "The agent is not configured. Set OPENROUTER_API_KEY in .env.")
        try:
            result = run_agent(body.question, state["agent"], ToolBox(state["service"]), AgentLimits(max_steps=body.max_steps))
        except Exception:
            log.exception("agent run failed")                      # details stay in the server log
            raise HTTPException(502, "The agent failed. Please try again.") from None
        log.info("agent: %s, %d model call(s), %d tool call(s), %.1fs", result.stopped, result.llm_calls, result.tool_calls, result.seconds)
        return _agent_response(body.question, result)

    if static_dir is not None and static_dir.is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="frontend")   # last: API routes win
    return app
