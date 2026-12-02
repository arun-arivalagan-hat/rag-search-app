# RAG Search Lab

A learning-oriented build of a production-style Retrieval-Augmented Generation system.
Core algorithms (cosine similarity, BM25, RRF, MMR, metrics) are implemented by hand first,
then compared with the standard libraries.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # add OPENROUTER_API_KEY to get written answers
python scripts/generate_sample_pdf.py   # only if the PDF is missing
pytest
```

## Progress

| Module | Status |
|---|---|
| 0  Scaffold, config, types, sample corpus, qrels | done |
| 1  Ingestion (TXT / Markdown / PDF loaders, manifest metadata, PDF page ranges) | done, approved |
| 2  Cleaning (offset map, Unicode, whitespace, PDF reflow, hyphenation, Markdown markup, pipeline) | done, approved |
| 3  Chunking (fixed, sentence, recursive, overlap) | done, approved |
| 4  Embeddings (vector maths by hand, cosine similarity, all-MiniLM-L6-v2 embedder, nearest-chunk search) | done, approved |
| 5  Keyword search (tokenizer, TF / IDF, BM25 by hand, top-k search) | done, approved |
| 6+ | pending approval |

## Project structure

```
Rag-Research-lab/
├── README.md
├── pyproject.toml          # dependencies and project settings
├── .env / .env.example     # API keys and settings (.env is not pushed to GitHub)
├── .gitignore
├── data/                   # sample_docs/ (the corpus), eval/ (labelled questions), indexes/
├── frontend/src/           # the search page: index.html, scss/, css/, js/app.js
├── scripts/                # demos and tuning runs
├── tests/                  # unit and integration tests
├── logs/                   # rag_lab.log (server errors and warnings, not pushed)
└── src/rag_lab/
    ├── config.py           # settings and shared constants
    ├── ingestion/          # load PDF / TXT / Markdown and clean the text
    ├── chunking/           # split text into small chunks
    ├── embeddings/         # chunks to vectors, cosine similarity, nearest-chunk search
    ├── retrieval/          # BM25 keyword search, hybrid search, RRF
    ├── vectorstore/        # where vectors live: Qdrant (saved to disk) or the in-memory matrix
    ├── sources/            # external documents (folders, web pages, GitHub) fetched through MCP servers
    ├── prompts/            # build the prompt: system rules, numbered sources, escaping
    ├── llm/                # call the model through OpenRouter, parse citations
    ├── agent/              # the agent: tools, loop, model client, routing evaluation
    ├── evaluation/         # metrics, runner, tuning
    ├── api/                # FastAPI backend (service, app, main)
    └── utils/              # logging setup
```

## Vector storage (Qdrant)

Chunk vectors are stored in Qdrant. Each chunk is a **point** (id + 384-number vector + **payload** with its text and metadata)
in the `rag_chunks` **collection**. The first launch embeds every chunk; later launches embed only new or changed chunks.

| Setting (`.env`) | Meaning |
|---|---|
| `VECTOR_STORE=qdrant` (default) or `memory` | `memory` is the original NumPy matrix, rebuilt every launch |
| `QDRANT_URL` empty (default) | Qdrant runs inside the app and saves to `data/qdrant` (no Docker). Exact search, no HNSW index. |
| `QDRANT_URL=http://localhost:6333` | Use a Qdrant server (HNSW index, payload indexes): `docker run -d -p 127.0.0.1:6333:6333 -v "$(pwd)/data/qdrant_server:/qdrant/storage" qdrant/qdrant` |

## External sources (MCP)

Documents can come from outside the repository through **MCP servers** (a standard way for a program to use tools). Three are built in:

| Source type | MCP server (version pinned) | Fetches | You need |
|---|---|---|---|
| `filesystem` | `@modelcontextprotocol/server-filesystem`, run read-only | `.md` / `.txt` files in one folder | Node (`npx`) |
| `web` | `mcp-server-fetch` (respects robots.txt) | web pages as Markdown | `uv` (`uvx`), internet |
| `github` | `github-mcp-server` image, read-only, "repos" tools only | README / docs files of repositories | Docker, a GitHub token in `.env` (`GITHUB_TOKEN`) |

```
python scripts/sync_sources.py --dry-run    # fetch and list, write nothing (check a new source with this)
python scripts/sync_sources.py              # fetch and save to data/sources_cache/
```
Then restart the API. Copy `data/sources.example.json` to `data/sources.json` and edit it (it holds no secrets; a token is named by an
environment variable). The split is deliberate: **sync** talks to the servers (slow, needs tokens), **the API** only reads the cache
(`data/sources_cache/`), so starting the app needs no Node, Docker, network or token, and a failed sync never removes the last good copy.
A source that fails does not stop the others; items that fail keep their previous copy. Every document carries `source_type`
(`local`, `filesystem`, `web`, `github`) and `source_name`, so search can be limited with `filters`, for example `{"source_type": "web"}`.
Adding a new kind of source means one new class plus an entry in `sources/registry.py`; nothing else changes.
Fetched content is untrusted text (a web page could say "ignore your instructions"): it goes through the same escaping and "sources are data" rule as every other chunk.
New content changes the score distribution, so re-run `python scripts/calibrate_relevance.py` after adding sources.
`RUN_MCP_INTEGRATION=1 pytest tests/test_mcp_integration.py` tests against the real servers.

## Reranking and the relevance cutoff

Search runs in three stages: **1.** hybrid/vector/BM25 proposes ~20 candidates, **2.** a cross-encoder (`RERANK_MODEL`) reads the
question and each candidate together and scores how well it answers, **3.** candidates that do not look relevant are dropped.
A question the documents do not cover (for example "hi") now returns an empty list, and `/api/answer` skips the paid model call.

| `RERANK_MODE` | What the cross-encoder does |
|---|---|
| `gate` (default) | second opinion for the cutoff only; the result order is unchanged |
| `sort` | also re-sorts the results by its score (the score shown is then the reranker score, which can be negative) |
| `off` | not used; the cutoff uses cosine alone (gentler threshold, misses some exact-term questions) |

A result is kept if its **reranker score >= -2.5 OR its cosine >= 0.37**. The two signals fail on different questions
(the reranker misses paraphrases, cosine misses exact terms like "Ariane 5"), so either one is enough. Measured on 41 real and
31 junk questions: all real questions answered, 23 of 24 clearly off-topic questions refused, and Hit@3 on the labelled questions unchanged.
`python scripts/calibrate_relevance.py` reproduces the numbers; re-run it if you change the models or documents.
On this small corpus, re-sorting did not beat plain hybrid order at answer level, which is why `gate` is the default.
Turn the cutoff off with `RELEVANCE_CUTOFF=off`.

Search can be limited with `filters` (`doc_id`, `source`, `file_type`, `topic`, `level`), for example `{"topic": "space"}`.
If you change the embedding model, chunk size or text, the affected chunks are re-embedded automatically. Check quality with
`python scripts/compare_vector_stores.py` (memory vs Qdrant, same questions). Only one process can open the local folder at a time.


Demos: `python scripts/demo_ingestion.py`, `python scripts/demo_cleaning.py`, `python scripts/demo_chunking.py`, `python scripts/demo_embeddings.py`

See `data/sample_docs/` (10 documents, 3 topics) and `data/eval/qrels.json` (14 labelled queries).

## Agent mode (agentic RAG)

Standard mode runs one fixed search and then one answer. **Agent mode** lets the model decide: it picks which
source to search, reads what came back, and searches again (another source, different words) if that was not enough.
In the page, choose **Mode: Agent (auto)**; the API is `POST /api/agent` with `{"question": "...", "max_steps": 5}`.

```
question -> model sees the tool menu -> asks for a tool -> our code checks and runs it -> result goes back -> repeat -> answer
```

| Tool | What it does |
|---|---|
| `list_sources` | the sources, what each holds (type, documents, topics, example titles) |
| `search_source(query, source)` | search one source (the same filter as a Source chip) |
| `search_all(query)` | search everything |

All tools are read-only and wrap the search that already exists (hybrid search, rerank, cutoff). The menu is built from the
real sources, so a new source appears in it by itself, and `source` is a closed list of real names.

**Safety limits** (in `agent/loop.py`): at most 5 model rounds (8 is the ceiling), 4 tool requests per round, an exact repeat
search is refused, three failed rounds in a row end the run, a token budget (40,000) and a 90 s time limit. A model request is
untrusted: unknown tools, bad JSON and wrong source names come back as `error: ...` messages that say what is allowed. Passages
are escaped and trimmed, and an answer is only built from passages the tools returned (no evidence means "I don't know").
When a limit ends the run, the model gets one last call with tools off, so it answers from what it found.

The response has the answer, the passages it used (numbered like the `[n]` citations) and a **step trace** shown in the page.

```bash
python scripts/demo_agent.py "How much sunlight do tomato plants need?"      # prints every step (real model, a few cents at most)
python scripts/evaluate_agent.py --runs 3                                    # routing accuracy on data/eval/source_checks.json
```

Measured on the 8 labelled questions plus 2 that must find nothing (2 runs each, `google/gemini-3.5-flash-lite`, 95 chunks):
the agent found the right passage in 16 of 16 runs and said "I don't know" in 4 of 4 junk runs. Its first search went to the right
source in 69% of runs, to the wrong source in 0%, and to "all sources" otherwise. **Plain search also found all 8**, so on this small
corpus the agent does not find more. It costs more: about 2.2 model calls and 1,700 tokens per question. It should pay off with many
sources and questions that need several searches. Results vary between runs; re-measure after changing sources or the model.
