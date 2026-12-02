# Learning and Implementation Record: RAG Search Lab

A factual record of what was studied, built, tested, decided and left open in this project. It covers **2026-11-24 to 2026-12-01**, plus earlier work that only git history shows.

---

## 0. How to read this record

### Evidence sources
| Source | Covers |
|---|---|
| Conversation transcript (249 messages, 3 context compactions) | 2026-11-24 to 2026-12-01 |
| Git history (27 commits, last `c6ffea1`) | Everything committed, including work done before the transcript starts |
| The working tree (files on disk) | Uncommitted work (Qdrant, reranking, cutoff, MCP, source UI, `inspect_corpus.py`) |

**Gap:** Modules 0 to 2 (scaffold, ingestion, cleaning) and the frontend HTML/SCSS were finished **before** the available transcript starts. For these, only git commits and the code are evidence. The discussions, explanations and errors from that period are **not recoverable**.

### Status labels
| Label | Meaning |
|---|---|
| **BUILT** | Code exists in the project, with tests, and was run. Unless stated otherwise, the code was written by Claude Code at the learner's direction. The learner chose scope, reviewed explanations, ran demos and typed every git commit. |
| **BUILT (by learner)** | Written by the learner. The saved project rule says frontend HTML/SCSS is written by the learner, with guidance only. |
| **EXPERIMENT** | A one-off run or probe whose output was observed. Not part of the codebase. |
| **STUDIED** | A concept explained in depth, often with real project output. No separate test of understanding was done (the learner asked for no quizzes). |
| **DISCUSSED** | Covered at overview level: options, comparisons or plans only. |
| **NOT DONE** | Planned, offered or started, but not finished. |
| **UNCLEAR** | The evidence is incomplete. |

---

## 1. Snapshot

| Area | Status | Commit state |
|---|---|---|
| Module 0: scaffold, config, types, sample corpus (10 docs), 14 labelled queries | BUILT (pre-transcript) | Committed |
| Module 1: ingestion (TXT, Markdown, PDF loaders, manifest metadata) | BUILT (pre-transcript) | Committed |
| Module 2: cleaning (offset map, Unicode, whitespace, PDF reflow, hyphenation) | BUILT (pre-transcript) | Committed |
| Frontend page: HTML + SCSS (layout, result card, states) | BUILT (by learner, pre-transcript) | Committed |
| Module 3: chunking (fixed, sentence, recursive, overlap) | BUILT | Committed |
| Module 4: embeddings (vector maths, cosine, MiniLM embedder, nearest search) | BUILT | Committed |
| Linear algebra (7 topics) | STUDIED | n/a |
| Module 5: keyword search (tokenizer, TF/IDF, BM25, top-k) | BUILT | Committed |
| Module 6: hybrid search (RRF, `HybridIndex`) | BUILT | Committed |
| Module 7: evaluation (metrics, runner, hard set, tuning, answer-level check) | BUILT | Committed |
| Module 8: generation (prompt builder, OpenRouter call, citations) | BUILT | Committed |
| Module 9: FastAPI backend | BUILT | Committed |
| Module 10: frontend JavaScript connected to the API | BUILT (Claude-written at learner's explicit request) | Committed |
| Folder restructure, file logging, docstrings and package maps | BUILT | Committed |
| Module 11: Qdrant vector store with incremental sync | BUILT | **Uncommitted** |
| Module 12: cross-encoder reranking and calibrated relevance cutoff | BUILT | **Uncommitted** |
| Module 13: MCP ingestion (filesystem, web fetch, GitHub) + source UI | BUILT | **Uncommitted** |
| `scripts/inspect_corpus.py` (words and chunks per source) | BUILT | **Uncommitted** |
| Module 14: agentic RAG (tools, loop, OpenRouter tool calling, `/api/agent`, Agent mode in the page, routing evaluation) | BUILT, verified with the real model | **Uncommitted** |
| MCP protocol concepts and internals | STUDIED (with real wire capture) | n/a |
| Agents, agentic AI, agentic RAG, frameworks | STUDIED / DISCUSSED | n/a |
| AI environment properties and search algorithms | STUDIED (learner's own external material) | n/a |
| Level 2, LLM fundamentals: topic 1 + neural-network background | STUDIED (in progress) | n/a |

**Last full test run:** 1269 passed, 5 skipped (on 2026-12-02, after the agent was added).

---

## 2. The project

### 2.1 Purpose and stack
**RAG Search Lab** is a learning-oriented RAG (retrieval-augmented generation) system. It is built mostly from scratch: BM25, cosine similarity, chunking and fusion are hand-written and cross-checked against libraries.

| Layer | Technology |
|---|---|
| Language | Python 3.12, `.venv`, pytest |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Vector store | Qdrant (local mode or Docker server), or an in-memory NumPy matrix |
| LLM | OpenRouter, default model `google/gemini-3.5-flash-lite` |
| Backend | FastAPI + uvicorn |
| Frontend | Plain HTML, SCSS (compiled with `sass`), ES-module JavaScript |
| External sources | MCP servers: filesystem, fetch, GitHub |

### 2.2 The final pipeline
```
INGEST    local files (data/sample_docs) + MCP cache (data/sources_cache/*.json)
CLEAN     Unicode, whitespace, PDF reflow, hyphenation (offset map back to the source)
CHUNK     recursive, 300 characters, 50 overlap
EMBED     MiniLM → 384-number vectors (normalised)
STORE     Qdrant collection "rag_chunks" (cosine), incremental sync by fingerprint
SEARCH    BM25 / vector / hybrid (RRF, k = 60), optional source filter
RERANK    cross-encoder (mode: gate | sort | off)
CUTOFF    keep if cosine ≥ 0.37 OR reranker ≥ −2.5  → empty list = "not covered"
PROMPT    numbered, escaped sources, citation rule, "I don't know" rule
LLM       OpenRouter chat completion (no temperature sent)
ANSWER    parse [n] citations, flags (unknown, refused, truncated)
API       FastAPI: /api/health, /api/search, /api/answer, /api/sources
UI        result cards with source badges and links, answer with citation chips, source chips
```

### 2.3 Repository structure (current)
```
src/rag_lab/
  config.py, types.py
  ingestion/   loaders, cleaning, offsets, pipeline
  chunking/    base, fixed, sentences, recursive, overlap
  embeddings/  vectors, similarity, embedder, index
  retrieval/   tokenize, stats, bm25, search, fusion, hybrid, rerank, relevance
  vectorstore/ base, memory, qdrant, sync, factory
  evaluation/  metrics, runner, qrels, tuning, answers
  prompts/     builder
  llm/         openrouter, answer, factory
  sources/     base, mcp_client, filesystem, web, github, config, registry, cache, sync
  api/         service, app, main
  utils/       logging_setup
scripts/  demos, tuning, comparisons, calibration, sync, verification, inspection
tests/    41 test files
data/     sample_docs, eval (qrels, qrels_hard, answers, source_checks), demo_notes,
          sources.json, sources_cache/ (ignored), qdrant/ and qdrant_server/ (ignored)
frontend/src/  index.html, scss/, css/, js/app.js
```

---

## 3. Implementation record, module by module

### Module 0 to 2: scaffold, ingestion, cleaning (pre-transcript)
**Evidence:** git commits `7003a03`, `9a11fdb`, `10a662a`, `258bfa2`, `a7fd39a`, and the README table, which marks Modules 1 and 2 "done, approved".

| Built | Details from commits and README |
|---|---|
| Scaffold | `config.py`, `types.py` (`Document`, `Chunk`), 10-document sample corpus on space, computing and health, 14 labelled queries (`data/eval/qrels.json`) |
| Offset map | Traces cleaned text back to the original source positions |
| Loaders | TXT, Markdown and PDF (`pypdf`), manifest metadata, PDF page ranges |
| Cleaning | Unicode normalisation, whitespace, PDF line reflow, hyphenation repair, Markdown markup |
| Pipeline | `clean_corpus` |

UNCLEAR: what was explained and which errors happened during these modules. That conversation isn't available.

### Frontend HTML/SCSS (pre-transcript, built by learner)
**Evidence:** commit `9e117d1` "add search page with SCSS styles, result card and states", and the saved rule that the learner writes the HTML/SCSS.
Files: `index.html`, SCSS partials (`_variables`, `_theme`, `_base`, `_layout`, `_header`, `_search`, `_card`, `_result-card`, `_answer`, `_states`, `_icons`), compiled `css/main.css`. Includes empty state, loading skeleton, error message, and `<template>` elements for result, answer and no-results.

### Module 3: chunking
| Step | Built | Key details |
|---|---|---|
| 3a/3b | Fixed-size and sentence chunkers (existed before the transcript) | `chunk_fixed_size`, `chunk_sentences` (greedy packing, heading handling, abbreviation rules) |
| 3c | **Recursive chunker** `chunking/recursive.py` | `LEVELS = ("paragraph", "line", "sentence", "word", "character")`. Tries the biggest natural boundary first, falls back level by level, greedy `_pack` merge, never exceeds `max_chars` |
| 3d | **Overlap** `chunking/overlap.py` | `add_overlap(document, chunks, overlap)`: snaps to word boundaries, never starts before the previous chunk, records `overlap_chars` in metadata |
| Demo | `scripts/demo_chunking.py` | Compares four strategies: chunk count, average length, longest chunk, mid-word cuts, boundary samples, offset integrity |

**Concepts studied:** why chunk at all (embedding limits, focused retrieval), the trade-off between size and context, characters vs tokens, why overlap helps and what it costs (duplicated text, more chunks).

**Errors fixed:**
- 30 test failures: the test wrapped an existing `Document` inside another `Document`. The test was fixed, not the code.
- One overlap test expected two chunks, but the correct behaviour gives three. The expectation was fixed.
- `can't open file ... scripts/demo_chunking.py`: the terminal was in the wrong folder. Fix: `cd` to the project root.

### Module 4: embeddings
| Step | Built | Key details |
|---|---|---|
| 4a | `embeddings/vectors.py` | `dot_product`, `vector_norm`, `normalize` in pure Python. Errors on length mismatch and on the zero vector. 8 tests |
| 4b | `embeddings/similarity.py` | `cosine_similarity(a, b)`, clamped to [-1, 1], cross-checked against scikit-learn. 11 tests. Deleted once on the learner's "undo", then recreated |
| 4c | `embeddings/embedder.py` | `Embedder(model_name, loader, batch_size=32)`: lazy loading, injectable loader (fake model in tests), `embed_texts(texts, normalize=True)`, float32, input validation. One test is marked `integration` |
| 4d | `embeddings/index.py` + `scripts/demo_embeddings.py` | `embed_chunks`, `nearest(query_vector, matrix, k)` via `matrix @ query` and a stable argsort |

**Facts learned about the model:** `all-MiniLM-L6-v2` has 6 layers, hidden size 384, about 22.7M parameters, `max_seq_length` 256, mean pooling, normalised output.

**Research report** (researched only, no code changes). Each finding was labelled Confirmed, Inferred or Assumed:
| Issue | Finding | Action |
|---|---|---|
| `FutureWarning`: `get_sentence_embedding_dimension` renamed | Confirmed in the installed sentence-transformers 6.3.0 source. The exact release of the rename is unverified | `Embedder.dimension` prefers the new name and falls back to the old one. A test covers the old name |
| "NOTE: Redirects are currently not supported in MacOs" | Confirmed from the torch source: cosmetic on macOS | Ignore |
| Silent truncation at 256 tokens | **Proven by experiment:** a 422-token text with two different endings gave cosine **1.0000**. Everything past token 256 is ignored | Keep chunks below the limit. Counting tokens instead of characters was recommended, not built |

**Production-gaps assessment** (written on 2026-11-25): re-embedding on every run (about 13 s for 43 chunks), no persistence, brute-force search, about 1.5 KB of RAM per vector, truncation, characters not tokens, unmeasured quality, no incremental updates, unstable chunk ids, text-only PDFs, no API, auth, logging or rate limits, prompt-injection risk. Several were later fixed (see Modules 7, 9, 11, 12).

### Linear algebra (study pause)
The learner paused the project to study the maths behind embeddings. All 7 topics were explained once, each linked to project code:

| # | Topic | Project link |
|---|---|---|
| 1 | Scalars | `cosine_similarity` returns one number between −1 and 1 |
| 2 | Vectors, adding, scaling | An embedding is a vector of 384 numbers |
| 3 | Dot product | `dot_product` |
| 4 | Norm and unit vectors | `vector_norm`, `normalize` |
| 5 | Angle and cosine similarity | Why direction means "similar meaning" |
| 6 | Matrices | The (43, 384) matrix of chunk embeddings |
| 7 | Matrix × vector | `matrix @ query` scores every chunk at once |

### Module 5: keyword search
| Step | Built | Key details |
|---|---|---|
| 5a | `retrieval/tokenize.py` | Case-folded words, keeps joiners inside words (`.` and apostrophes, including the curly one built with `chr(0x2019)`). 23 test cases |
| 5b | `retrieval/stats.py` | `term_frequencies`, `document_frequencies`, `idf = ln(1 + (N − n + 0.5)/(n + 0.5))` (the Lucene form), `idf_table`. 14 tests |
| 5c | `retrieval/bm25.py` | `BM25(corpus_tokens, k1=1.5, b=0.75)`, `score`, `scores`, `idf_of`. 22 tests, including a cross-check against `rank_bm25` |
| 5d | `retrieval/search.py` | `KeywordIndex(chunks).search(query, k)` |

**BM25 formula:** `Σ idf · tf·(k1+1) / (tf + k1·(1 − b + b·len/avglen))`. `k1` controls saturation, and `b` controls length fairness.

**Real outputs observed:**
- Hand check: query "landing" scored 0.9286 on the tiny corpus, matching the hand calculation.
- Saturation: 1, 2, 3, 5 and 10 repeats scored 0.214, 0.305, 0.356, 0.411 and 0.464, against plain TF×IDF 0.214, 0.427, 0.641, 1.068 and 2.136.
- Length fairness: one "moon" in a short chunk scored 0.701, in a long chunk 0.306.
- The hand-written BM25 and `rank_bm25` picked the same top chunk on all 5 real keyword queries. Scores differ slightly because `rank_bm25` uses a different IDF formula.

**Concepts studied:** tokenization, TF, DF, IDF, logarithms, smoothing, bag of words, stop words, BM25 vs plain keyword matching, saturation, length normalisation.

### Module 6: hybrid search
| Built | Details |
|---|---|
| `retrieval/fusion.py` | `reciprocal_rank_fusion(rankings, k=60, limit=None)`: score = Σ 1/(k + rank). 11 tests |
| `retrieval/hybrid.py` | `HybridIndex(chunks, embedder, k1, b, rrf_k)`: runs keyword and semantic search (20 candidates each by default), fuses them with RRF, returns `HybridHit(rank, score, chunk, keyword_rank, semantic_rank)`. Later gained an optional precomputed `matrix`, a pluggable `semantic_search`, `semantic_score` and `filters` |

**Concepts studied:** why fuse two rankings, why RRF uses ranks rather than raw scores (the scores are on different scales), the role of the constant `k = 60`, what "candidates per search" means. Reranking and MMR were explained conceptually at this point. MMR was **never built**.

**Vector DB discussion:** why the project didn't need one yet (43 to 68 chunks in memory), and when one becomes necessary (persistence, scale, filtering, incremental updates).

### Module 7: evaluation
| Step | Built | Details |
|---|---|---|
| 7a | `evaluation/metrics.py` | Hit@k, Precision@k, Recall@k, reciprocal rank, MRR. 19 tests |
| 7b | `evaluation/runner.py` + `scripts/demo_evaluation.py` | `evaluate(retriever, queries, k=3, depth=20)` scores documents, not chunks. `summarise` averages per query type |
| 7c | `data/eval/qrels_hard.json` (19 queries) | Exact identifiers, paraphrases with look-alike distractors, multi-answer queries. All labels checked against the documents |
| 7d | `evaluation/tuning.py` + `scripts/tune_hybrid.py` | `grid`, `CachingEmbedder`, `marginal_means`. 300 combinations, with a tuning set and a separate check set |
| 7e | `evaluation/answers.py`, `data/eval/answers.json`, `scripts/compare_chunking.py`, `scripts/tune_chunking.py` | Answer-level check: a chunk counts only if it contains the exact answer phrase. All 33 phrases verified to appear in their documents |

**Results (real runs):**

*Original 14 queries, k = 3, chunk size 500:*
| Search | Hit@3 | Recall@3 | MRR |
|---|---|---|---|
| keyword | 0.857 | 0.857 | 0.885 |
| semantic | 1.000 | 1.000 | 1.000 |
| hybrid | 1.000 | 1.000 | 0.964 |

*Hard 19 queries:*
| Search | Hit@3 | Recall@3 | MRR |
|---|---|---|---|
| keyword | 1.000 | 0.974 | 0.974 |
| semantic | 1.000 | 1.000 | 0.947 |
| hybrid | 1.000 | 0.974 | 1.000 |

*Tuning (k1 × b × rrf_k × candidates = 300 combinations):* the defaults (`k1=1.5, b=0.75, rrf_k=60, candidates=20`) already matched the best tuning-set MRR (0.964), and 246 of 300 tied. MRR moved only 0.952 to 0.964. **Decision: keep the defaults.**

*Chunking strategy × size (hybrid, 33 queries, overlap 50):* recursive had the best answer MRR at every size (0.876 to 0.904, against fixed 0.806 to 0.854 and sentence 0.837 to 0.884). Recursive at 300: document MRR 1.000, answer Hit@3 0.970, answer MRR 0.900. **Decision: recursive, 300 characters, 50 overlap.** These became the shared constants `DEFAULT_CHUNK_SIZE = 300` and `DEFAULT_CHUNK_OVERLAP = 50` in `config.py`.

*After switching to 300 (68 chunks instead of 43):* hybrid MRR reached 1.000 on both sets.

**Concepts studied:** document-level vs answer-level evaluation, held-out check sets, overfitting to a small test set, why a small corpus saturates the metrics, author bias in self-written labels.

### Module 8: generation
| Built | Details |
|---|---|
| `prompts/builder.py` (first `generation/prompt.py`) | `build_prompt(question, chunks, max_context_chars)`: numbered sources, citation rule `[n]`, "I don't know based on the provided sources." rule, HTML-escaped chunk text (prompt-injection defence), drops whole chunks over the budget, `SourceRef` list |
| `llm/answer.py` | `Answer` (text, cited, invalid_citations, unknown, refused, truncated, tokens), `extract_citations`, `no_sources_answer` |
| `llm/openrouter.py` | `post_chat` retries 429/500/502/503/504 with growing pauses, raises at once on real errors, never logs the request. Sends **no temperature** |
| `llm/factory.py` | `make_generator(settings)`: an `httpx.Client` with a Bearer header, timeouts, label `openrouter:<model>` |
| `scripts/demo_generation.py` | Dry run by default, `--live` makes a real call |

**Provider history:** built first for Claude (the learner had a Claude Team account but no API key), then Gemini was added (the learner added a key), then **all Claude and Gemini code was removed** at the learner's request. OpenRouter is the only provider. A backup of the removed code was kept in a temporary folder.

**Live verification:** one real OpenRouter answer cited the correct source `[2]`, used 256 tokens in and 10 out, for about $0.0001.

**Facts learned:** current Claude models reject `temperature`, `top_p` and `top_k`. Gemini model names retire (404 "no longer available to new users"). 503 overloads are handled by retries. OpenRouter's reply format: `choices[0].message.content`, `finish_reason`, `usage`.

**Concepts studied:** LLM temperature through logits, softmax and sampling (the learner stated it was understood), prompt structure, grounding, citations, refusing when sources are empty.

### Module 9: FastAPI backend
| Built | Details |
|---|---|
| `api/service.py` | `SearchService`: search by method, k and filters. Later gained three stages (first stage, rerank, cutoff), `SearchOutcome`, `sources()`, `collect_documents()` |
| `api/app.py` | `create_app(...)`: `GET /api/health`, `POST /api/search` (free), `POST /api/answer` (paid), later `GET /api/sources`. Pydantic request limits (question ≤ 500 characters, k 1 to 20, method vector, bm25 or hybrid). 503 "Answers are not configured", 502 generic message on provider failure (details logged). CORS off unless `ALLOWED_ORIGINS`. Static mount serves the frontend |
| `api/main.py` | `app = create_app(static_dir=..., cors_origins=...)`, `load_dotenv`, `configure_logging` |

Run with: `uvicorn rag_lab.api.main:app --host 127.0.0.1 --port 8000`. 37 API tests at first.

**Concepts studied:** API setup, separating free and paid endpoints, error status codes, why bind to 127.0.0.1, CORS.

### Module 10: frontend JavaScript (Claude-written at the learner's explicit request)
`frontend/src/js/app.js`: reads the form, `POST /api/search`, renders result cards by cloning `<template>`, then `POST /api/answer` and renders the answer with citation chips that highlight their card. Uses `textContent` only (XSS-safe), disables buttons while busy, and sets timeouts of 15 s (search) and 60 s (answer).

**Bugs diagnosed:**
- "Nothing happens when clicking": the page was opened as `file://`, so the browser blocked the ES-module script. Fix: open `http://127.0.0.1:8000`. Reproduced in a real Chrome.
- "Why does 'hi' return results?": vector search always returns the nearest chunks. Junk top-1 cosine was about 0.11 to 0.16, against about 0.49 to 0.64 for real questions. This led to the relevance cutoff in Module 12.

The learner wrote phase-by-phase progress updates about the JS integration for their lead.

### Restructure, logging and documentation
- Folders renamed to match a standard RAG repository layout (learner's choice: "rename folders to match"): `generation/` became `llm/`, `generation/prompt.py` became `prompts/builder.py`, and `utils/logging_setup.py` was added (console plus `logs/rag_lab.log`, rolling over at about 1 MB). 945 tests passed afterwards.
- `.gitignore` now covers `.DS_Store` and `logs/*`.
- Developer comments: package maps in each `__init__.py`, a pipeline map in the root `__init__.py`, and missing docstrings added (commit `c6ffea1`).
- README sections added: project structure, OpenRouter setup.

### Module 11: Qdrant vector store (uncommitted)
**Concepts studied first** (named by the learner): ANN, HNSW, collection, index, payload, point.

| Built | Details |
|---|---|
| `vectorstore/base.py` | `VectorStore` protocol. `FILTER_FIELDS = (doc_id, source, file_type, topic, level, source_type, source_name)` |
| `vectorstore/memory.py` | The original NumPy matrix behind the same interface |
| `vectorstore/qdrant.py` | Collection `rag_chunks`, cosine distance, HNSW `m=16`, `ef_construct=128`, keyword payload indexes (added to existing collections too), UUID5 point ids from `chunk_id`, batches of 128 |
| `vectorstore/sync.py` | Fingerprint = sha256(model + text). Embeds only new or changed chunks and deletes stale ones |
| `vectorstore/factory.py` | Chooses the store from settings (`VECTOR_STORE`, `QDRANT_URL`) |
| `scripts/compare_vector_stores.py` | Memory vs Qdrant parity check |

**Verified:**
- 0.000 score difference between the memory store and Qdrant on four runs (vector and hybrid, both query sets).
- Second launch: 0 chunks embedded, 68 reused.
- Filtered search returns only the matching topic.
- Docker server: Qdrant 1.20.2, container `qdrant`, `--restart unless-stopped`, data in `data/qdrant_server/`. Corrected to bind `127.0.0.1:6333` only (the first run exposed the port on all interfaces).

**Local mode vs server mode:** without `QDRANT_URL`, Qdrant runs inside the app (exact search, no HNSW). With `QDRANT_URL=http://localhost:6333`, the Docker server uses HNSW.

### Module 12: reranking and relevance cutoff (uncommitted)
| Built | Details |
|---|---|
| `retrieval/rerank.py` | `CrossEncoderReranker(model_name, loader, batch_size).score(query, texts)` returns raw logits (they can be negative) |
| `retrieval/relevance.py` | `RelevanceRules(...).keeps(cosine, rerank_score)`, `bar_fractions` |
| `scripts/calibrate_relevance.py` | Measures 41 real and 31 junk/near-miss questions against the thresholds |

**Rule:** keep a result if **cosine ≥ 0.37 OR reranker ≥ −2.5**. With the reranker off, cosine alone ≥ 0.30. Thresholds were chosen on a plateau (cosine 0.36 to 0.39 gave identical results).

**Why OR:** exact terms ("Ariane 5 French Guiana") have weak cosine (0.18) but a strong reranker score (6.1). Paraphrases have a weak reranker score (−9.0) but good cosine.

**Why BM25 and RRF scores aren't thresholded:** their scale depends on the question and the corpus, so a fixed cutoff means nothing.

| Configuration | Real answered | Junk refused | Near-miss refused |
|---|---|---|---|
| hybrid, `gate` (default) | 41/41 | 23/24 | 6/7 |
| hybrid, reranker off | 39/41 | 21/24 | 4/7 |
| BM25 | 32/41 | 23/24 | 7/7 |

**Reranker ordering:** re-sorting made answer Hit@1 slightly worse (0.857 → 0.714 and 0.842 → 0.789). So `RERANK_MODE` has three values: `gate` (default: helps the cutoff only, order unchanged), `sort`, and `off`.

**Effect:** "hi" now returns nothing with every method. `/api/answer` skips the paid model call when nothing is relevant. Hit@3 stayed at 1.000. 1053 tests passed (up from 1018).

**Known limits:** "what time is it" (−2.2) still passes. The thresholds come from 72 questions and must be re-calibrated when the corpus changes. Code-block chunks (README setup commands) fall below the cutoff. The first query after launch takes about 2.5 s while the models load.

**Concepts studied:** what happens before reranking (first-stage retrieval), why a cross-encoder is more accurate but slower, why a reranker helps or doesn't, how the cutoff works, why the thresholds are hard-coded (calibrated constants, not dynamic).

### Module 13: MCP ingestion from three sources (uncommitted)
**Design goals set by the learner:** smooth, learning- and production-level, not tightly coupled.

| Built | Details |
|---|---|
| `sources/base.py` | `ToolCaller` protocol, `ToolResult(texts, resources, is_error)`, `SourceError`, `SourceResult`, `make_document`, slug and id helpers |
| `sources/mcp_client.py` | The **only** file that imports `mcp`. `ServerLaunch` (token in `env`, hidden in repr), `open_mcp` (`stdio_client` → `ClientSession` → `initialize`), `McpToolCaller.call` (timeout, readable errors), `to_tool_result`, unwrapping of exception groups |
| `sources/filesystem.py` | `directory_tree`, then `read_text_file` for `.md` and `.txt` |
| `sources/web.py` | The `fetch` tool, reassembling long pages in pieces (`PIECE_CHARS=20000`, `MAX_PIECES=20`), stripping the prefix and truncation notes, `http(s)` only |
| `sources/github.py` | `get_file_contents`, folder walking with depth limits, clear error for near-miss paths |
| `sources/config.py`, `registry.py` | Reads `data/sources.json`. One registry maps type → pinned server command |
| `sources/cache.py`, `sync.py` | `DocumentCache` with atomic writes. Per-source failure isolation. Failed items keep their previous copy |
| `scripts/sync_sources.py` | `--only`, `--dry-run`, `--list`. Server stderr goes to `logs/mcp_servers.log` |
| `scripts/verify_sources.py` + `data/eval/source_checks.json` | Asks a running app test questions per source and prints PASS/FAIL |

**Pinned servers:**
| Source | Server | Safety |
|---|---|---|
| `filesystem` | `npx @modelcontextprotocol/server-filesystem@2.4.1 --read-only <folder>` | Read-only, confined to one folder (verified that reading outside fails) |
| `web` | `uvx mcp-server-fetch==2026.11.27` | `http(s)` only, size caps |
| `github` | `docker run ghcr.io/github/github-mcp-server@sha256:…` | `GITHUB_READ_ONLY=1`, `GITHUB_TOOLSETS=repos` (13 tools instead of 27), token through the environment only, fine-grained read-only token |

**Configured sources** (`data/sources.json`): `my-notes` (filesystem, `data/demo_notes`, 3 notes on tomatoes, sailing and coffee), `web-docs` (the MCP getting-started page), `my-repo` (the learner's `rag-search-app` repository, `README.md` only).

**Two-phase design:** SYNC (the script talks to MCP servers and writes `data/sources_cache/*.json`) and SERVE (the app reads only the cache and never talks to MCP while serving).

**UI work** (Claude-written): source badge on each result card ("Folder · my-notes", "Web · web-docs", "GitHub · my-repo"), clickable links validated by `safeHttpUrl`, source chips with document counts from `GET /api/sources` that send `filters.source_name`, an empty-state message naming the selected source, and a "Search all sources instead" button.

**Verified:**
- Filesystem and web against the real servers.
- GitHub live with the learner's own token (README and a folder walk).
- `verify_sources.py` all PASS on a preview server (port 8001).
- 1144 passed / 5 skipped after the build, then 1155 / 5 after the UI work.

**Errors fixed:**
- MCP SDK 2.3.0 uses snake_case (`input_schema`, `is_error`). Fixed in `mcp_client.py` only.
- An `errlog` change silently reverted (probably an editor buffer overwrote it), causing `TypeError ... errlog`. Re-applied, and a guard test was added.
- A GitHub near-miss path produced a misleading message. Now raises a `SourceError` naming the similar paths.
- Wikipedia fetch failed, so the MCP intro page was used instead.

**Known limits:** PDFs aren't supported through the filesystem server (it returns base64). The GitHub source currently indexes `README.md` only. The web source fetches only the listed URLs. JavaScript-heavy pages may come back thin. No issues or pull requests are indexed.

### Module 14: agentic RAG (uncommitted)
| Built | Details |
|---|---|
| `agent/tools.py` | `ToolBox` (one per question): `list_sources`, `search_source`, `search_all`. The menu is generated from the real sources (closed `source` list, descriptions with topics and titles). `run()` never raises: allow-list, JSON parsing, Pydantic validation (`extra="forbid"`), helpful `error: ...` text, results trimmed to 3 passages of 400 characters and HTML-escaped, passages numbered across the whole question so `[n]` citations stay valid. Read-only |
| `agent/prompt.py` | System prompt: search first, choose the source, retry on NO RELEVANT RESULTS, no repeats, cite `[n]`, the fixed "I don't know" sentence, passages are data. A wrap-up message for forced answers |
| `agent/loop.py` | `run_agent(question, model, toolbox, limits)`. Limits: 5 steps (ceiling 8), 4 tool requests per round, token budget 40,000, 90 s, 3 failed rounds in a row. Exact repeats refused. First round uses `tool_choice="required"`. When a limit ends the run: one last call with `tool_choice="none"`. No evidence means the honest unknown answer, whatever the model wrote. Returns the `Answer`, the evidence, a step trace and why it stopped |
| `agent/model.py` | `OpenRouterAgentModel` (sends `tools` and `tool_choice`, parses `tool_calls`, reuses `post_chat` retries), `make_agent_model`. `llm/factory.py` gained `make_http_client` shared with the answer path |
| `api/app.py` | `POST /api/agent` (`AgentRequest`: question, `max_steps` 1 to 8) returning answer, evidence cards numbered by citation, steps, stop reason. 503 when not configured, 502 generic on failure (details logged) |
| Frontend | A Mode row (Standard / Agent (auto)); in agent mode the Method and Source rows are `inert`; cards labelled `[n]` without scores; a "Agent steps" panel with a summary line (model calls, searches, tokens, seconds, stop reason). Checked in jsdom including an unsafe `javascript:` URL, a `<img onerror>` passage, the empty case, 503 and 502 |
| `agent/evaluation.py`, `scripts/evaluate_agent.py`, `scripts/demo_agent.py` | Routing measurement (found, first pick, honest unknown, steps, tokens) and a step-by-step demo |
| Tests | 99 new tests: tools 30, loop 31, model client 15, `/api/agent` 14, evaluation 9. They use a scripted fake model; `tests/conftest.py` holds the shared fakes. (The full suite rose from the 1155 recorded earlier to 1269; the other 15 are not itemised here.) |

**Live results (real model `google/gemini-3.5-flash-lite`, memory store, 95 chunks):**
- Tool calling works with `tool_choice` `required`, `auto` and `none` on this model.
- Demo questions routed correctly (tomatoes to `my-notes`, "What is RAG Search Lab?" to `my-repo`, USB-C to `web-docs`), a two-source question made two searches in one round, and "hi" ended in "I don't know".
- `evaluate_agent.py --runs 2`: found the right passage 16/16; first search on the right source 69%, wrong source 0% (the rest used `search_all`); 4/4 junk runs answered "I don't know". **Plain search also found all 8 expected passages**, so no accuracy gain on this corpus. Cost: about 2.2 model calls, 1.2 searches and 1,665 tokens per question, 2.6 s.
- Real HTTP check on a separate preview server (port 8002, stopped afterwards): `/api/agent` answered a two-part question with two citations; blank question gave 422.

**Known limits:** the `local` question needed about 4 model calls (the model searched everything first). `evaluate_agent.py` ran 2 runs per question, so the percentages are coarse and vary run to run. A `ToolBox` belongs to one question (reusing it keeps old passages). Parallel tool requests in one round show the same step number twice in the trace. Query rewriting, conversation memory and live MCP fetching are not built. The earlier finding about README code blocks still applies (a "run the tests" question can return nothing).

### Corpus inspection script (uncommitted)
`scripts/inspect_corpus.py` (and `--chunks`) prints documents, words, characters and chunks per source, using the app's own cleaning and chunking.

**Real output (2026-11-30):**
| Source | Documents | Words | Chunks |
|---|---|---|---|
| local | 10 | 2318 | 68 |
| filesystem:my-notes | 3 | 151 | 3 |
| web:web-docs | 1 | 460 | 13 |
| github:my-repo | 1 | 375 | 11 |
| **All** | **15** | **3304** | **95** |

---

## 4. Experiments and live checks (outside the test suite)

| Date | Experiment | Result |
|---|---|---|
| 11-24 | 256-token truncation probe | Cosine 1.0000 with different endings past token 256: truncation confirmed |
| 11-24 | Semantic sanity check | Moon sentences cosine 0.531, vitamins about 0 |
| 11-25 | BM25 demo (hand check, saturation, length, library cross-check) | See Module 5 |
| 11-26 | Live LLM calls (Gemini, then OpenRouter) | Retired Gemini model 404, 503 on overloaded models, then a working OpenRouter answer |
| 11-26 | Frontend in jsdom and real Chrome | Confirmed the `file://` cause and that rendering works |
| 11-30 | Qdrant Docker server parity | 0.000 difference, incremental reuse confirmed |
| 11-30 | Relevance calibration (72 questions) | Thresholds −2.5 / 0.37 |
| 11-30 | MCP real servers (filesystem, fetch, GitHub) | Documents synced and searchable |
| 11-30 | MCP Python SDK session against the filesystem server | Handshake: `secure-filesystem-server 2.4.1`, protocol `2025-11-25`, capabilities resources + tools, 10 tools listed. A deliberately wrong path returned `is_error: True` (paths are relative to the allowed folder) |
| 11-30 | **Raw JSON-RPC wire capture** (no SDK) | Saw the real `initialize` → `notifications/initialized` → `tools/call read_text_file` exchange as JSON lines over stdin/stdout |
| 11-30 | Agent tool-calling demo (scratch, not in project) | **Failed:** OpenRouter 402 (no credit) on the paid model, 429 (rate limit) on a free model. No agent output was observed. A follow-up tool-only check was stopped by the learner |
| 11-30 | Live state of the learner's server | Port 8000 server still running old code: 68 chunks, Qdrant 68 points, no `source_name` / `source_type` payload index. Needs a restart |

---

## 5. Process and professional practices used

| Practice | How it was applied |
|---|---|
| Lead updates | Short status updates and rephrased sentences after almost every step, mixing plain and technical terms |
| Git workflow | Grouped `feat(...)` / `docs(...)` / `test(...)` commits typed by the learner. Learned to escape a stuck `dquote>` (Ctrl+C) and use `git commit -m "..." -m "Co-Authored-By: ..."`. Learned `git reset --soft HEAD~1` vs `git reset HEAD~1` vs `--hard` (never `--hard` here) |
| Research reports | Findings labelled Confirmed, Inferred or Assumed, with sources and open questions |
| Testing | Fake models and clients for offline tests, an `integration` marker, cross-checks against scikit-learn and `rank_bm25`, a source-hygiene test that forbids invisible or look-alike characters, real-server MCP tests gated by `RUN_MCP_INTEGRATION=1` |
| Honest evaluation | A held-out check set, answer-level scoring, explicit limits (small corpus, author bias) |
| Security habits | Keys only in `.env` (never in chat), read-only servers, pinned versions and digests, localhost binding, output escaping, `textContent` rendering, a fine-grained GitHub token instead of the broad `gh` login |

---

## 6. Theory studied (no separate build)

### 6.1 RAG and production architecture (DISCUSSED)
- Full project execution flow (startup phase vs request phase) and the vector-DB flow, with diagrams.
- How LangChain, LangGraph, LlamaIndex, MCP, agents, agentic RAG and GraphRAG could extend the project.
- Security, rules, memory and other standard patterns for GenAI/RAG projects.
- A production roadmap. The learner's own plan: relevance cutoff and page numbers, reranking, conversation memory, security (login, rate limits, guardrails), reliability and cost controls, monitoring and CI checks, vector DB, auth, MCP and agentic RAG. **Done from that list:** cutoff, reranking, vector DB, MCP. The rest is not done.
- Semantic demo questions that match by meaning, not by shared words.

### 6.2 MCP (STUDIED, with real output)
| Topic | Covered |
|---|---|
| Why MCP exists | The N×M integration problem, the "USB-C for AI" analogy |
| Roles | Host, client, server. In this project: the sync job is the MCP client, the three tools are servers. The frontend and the running backend are not MCP clients |
| Primitives | Tools, resources, prompts. Client features: sampling, roots, elicitation |
| Transports | stdio (used here) vs Streamable HTTP |
| Messages | JSON-RPC 2.0: requests with `id`, responses, notifications. Tool errors come back as `isError: true` results |
| Lifecycle | `initialize`, capability negotiation, `notifications/initialized`, `tools/list`, `tools/call`, shutdown |
| Inside the project | `stdio_client` → `ClientSession` → `call_tool`, line by line through `mcp_client.py` |
| Storage | All sources live in **one** Qdrant collection, separated by the `source_name` payload field. A source chip is a payload filter |
| Security | Prompt injection, tool poisoning, over-permission, confused deputy, supply chain, token theft |
| Client/server roles across the whole app | Browser → FastAPI (HTTP), FastAPI → OpenRouter and Qdrant (HTTP), sync job → MCP servers (stdio) |

### 6.3 Agents and agentic AI (STUDIED / DISCUSSED; nothing built)
- The stack beneath agents: LLM, API call, context window, RAG, tool calling, agent loop, multi-agent.
- An agent is tool calling in a loop where the LLM chooses the next step. Its parts: goal, instructions, LLM, tools, loop, memory, knowledge, guardrails, interface, tracing and evaluation.
- Terms: agentic AI (the style) vs AI agent (the program) vs agentic RAG (an agent controlling retrieval). The planned build counts as both agentic AI and agentic RAG, as a single agent and read-only.
- How an agent decides: the LLM reads the question, tool descriptions, rules and history. The levers are descriptions, schemas (enums), returned evidence (scores), guardrails and model choice. Decisions are non-deterministic, so routing must be measured.
- Patterns: ReAct, router, plan-and-execute, reflection, human-in-the-loop, corrective RAG, self-RAG, sub-question decomposition.
- The planned flow: `/api/agent`, tools `search_source` / `search_all` / `list_sources` (optionally `fetch_url`), step limit, trace. Source chips could stay as a manual override (recommended) or be removed.
- Libraries compared: LangChain, LangGraph, LangSmith, LlamaIndex, CrewAI, AutoGen, PydanticAI, OpenAI and Claude agent SDKs, smolagents, Haystack, Semantic Kernel, Instructor, Pydantic, litellm, Mem0, Letta, Langfuse, Phoenix, Ragas, DeepEval, promptfoo, DSPy, Guardrails AI. Recommendation: build by hand first, then LangGraph.
- n8n: a visual workflow automation tool with AI Agent, vector store and MCP nodes. Suits scheduling (such as nightly syncs), not learning agent internals.
- Learning and project roadmaps (levels L0 to L8, phases 0 to 6). **Only the plan exists.**

### 6.4 AI agent environments and search algorithms (learner's own study material)
The learner pasted and studied external lesson material:
- Six environment properties: fully vs partially observable, deterministic vs stochastic, episodic vs sequential, static vs dynamic (and semi-dynamic), discrete vs continuous, single- vs multi-agent.
- Problem-solving agents: initial and goal state, state space, actions, transition model, path cost. Search algorithms: BFS, DFS, UCS, Greedy best-first, A* (`f(n) = g(n) + h(n)`, admissible heuristics).
- The material included quizzes. The learner recorded 5 of 6 correct on the search quiz.
- Mapped to the planned agent: partially observable, stochastic, sequential, static (cache) or dynamic (live fetch), discrete, single-agent. The step limit plays the role of a depth limit, and the rerank score plays the role of a heuristic.
- NOT DONE: the material's suggestion to implement BFS, DFS, UCS and A* in JavaScript.

### 6.5 Level 2, LLM fundamentals (in progress)
| Topic | Status |
|---|---|
| 1. What an LLM does: next-token prediction, weights, training vs inference, hallucination, knowledge cutoff | STUDIED |
| Why LLMs came about: rules → statistics → word2vec → RNN/LSTM → Transformer (2017) → BERT/GPT → GPT-3 → ChatGPT, plus instruction tuning and RLHF | STUDIED |
| Transformer architecture: tokenizer, embeddings, positional information, self-attention (Q/K/V, multi-head, causal mask), feed-forward, residuals, layer norm, output softmax | STUDIED |
| Network families: ANN, FFN/MLP, CNN, RNN/LSTM/GRU, encoder, decoder, encoder-decoder, BERT | STUDIED |
| Neuron maths: weights, bias, activation functions (ReLU, GELU, sigmoid, tanh, softmax), backpropagation with worked numbers, gradient descent, chain rule | STUDIED |
| FFN in depth: expand, activate, shrink, worked example, about 2/3 of a block's parameters, SwiGLU, mixture of experts | STUDIED |
| Project link: MiniLM and the reranker are BERT-style encoders, Gemini is a decoder-only LLM | STUDIED |
| 2. Tokens, context window, cost | NOT DONE |
| 3. Prompts and roles | NOT DONE as a Level 2 lesson (used in practice in Module 8) |
| 4. Temperature and settings | Studied earlier (11-26) through logits, softmax and sampling, not revisited in Level 2 |
| 5. Stateless calls | NOT DONE as a lesson (covered in passing) |
| 6. Prompt techniques | NOT DONE |
| 7. Model sizes and choosing a model | NOT DONE |

---

## 7. Command reference (used in this project)

```bash
# tests and demos
pytest                                    # full suite
python scripts/demo_chunking.py
python scripts/demo_embeddings.py
python scripts/demo_evaluation.py [hard]
python scripts/tune_hybrid.py
python scripts/compare_chunking.py
python scripts/demo_generation.py [--live]
python scripts/calibrate_relevance.py
python scripts/compare_vector_stores.py
python scripts/inspect_corpus.py [--chunks]

# server and frontend
uvicorn rag_lab.api.main:app --host 127.0.0.1 --port 8000      # then open http://127.0.0.1:8000
curl -s localhost:8000/api/health
cd frontend && npx sass src/scss/main.scss src/css/main.css

# Qdrant (Docker)
docker run -d --name qdrant --restart unless-stopped -p 127.0.0.1:6333:6333 \
  -v "$(pwd)/data/qdrant_server:/qdrant/storage" qdrant/qdrant
docker ps                      # is it running?
docker logs qdrant --tail 20   # recent log lines
docker stop qdrant             # stop (data stays)
docker start qdrant            # start again
# dashboard: http://localhost:6333/dashboard

# MCP sources
python scripts/sync_sources.py --list            # show configured sources
python scripts/sync_sources.py --dry-run         # fetch and report, write nothing
python scripts/sync_sources.py --only my-repo    # one source only
python scripts/sync_sources.py                   # fetch all and save to data/sources_cache/
python scripts/verify_sources.py

# git
git commit -m "feat(...): ..." -m "Co-Authored-By: ..."
git reset --soft HEAD~1    # undo the last commit, keep the changes staged
```

## 8. Configuration reference (`.env`)
| Setting | Meaning |
|---|---|
| `OPENROUTER_API_KEY` (or `OPEN_ROUTER_API_KEY`), `OPENROUTER_MODEL` | The answer model |
| `EMBEDDING_MODEL`, `RERANK_MODEL`, `RAG_DATA_DIR` | Models and data path |
| `VECTOR_STORE` (`qdrant` or `memory`), `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION` | Vector storage |
| `RERANK_MODE` (`gate`, `sort`, `off`), `RERANK_CANDIDATES` | Reranker |
| `RELEVANCE_CUTOFF`, `MIN_RERANK_SCORE` (−2.5), `MIN_COSINE` (0.37), `MIN_COSINE_ALONE` (0.30) | Cutoff |
| `ALLOWED_ORIGINS` | CORS (off by default) |
| `GITHUB_TOKEN` | GitHub MCP source |

---

## 9. Decisions log
| Decision | Reason |
|---|---|
| Hybrid search as the default method | Most consistent across both query sets |
| Keep BM25/RRF defaults (k1 1.5, b 0.75, rrf_k 60, 20 candidates) | 300-combination tuning found nothing better |
| Recursive chunking, 300 characters, 50 overlap | Best answer-level scores. Size 300 beat 500 on 2 of 3 scores |
| OpenRouter only; Claude and Gemini code removed | Learner's request; one provider, many models |
| No temperature sent | Some current models reject it |
| Separate free `/api/search` and paid `/api/answer` | Cost control |
| Qdrant with incremental fingerprint sync | Persistence, filters, no re-embedding on every launch |
| Reranker in `gate` mode by default | Re-sorting lowered Hit@1. As a cutoff signal it rescued 2 real questions |
| Cutoff rule: cosine ≥ 0.37 OR reranker ≥ −2.5 | Two signals fail on different question types |
| MCP in two phases (sync, then serve from cache) | The app runs without Node, Docker, network or token. A failed sync can't break search |
| Only `mcp_client.py` imports the MCP library | Loose coupling, offline tests, SDK changes isolated |
| Build the first agent by hand, then compare with LangGraph | Learning value (planned, not started) |

---

## 10. Current state and open items

### Uncommitted work (everything after commit `c6ffea1`)
Qdrant vector store, reranking and cutoff, MCP sources, source UI (badges, links, chips), README sections, `.env.example`, `.gitignore`, `pyproject.toml` (`qdrant-client`, `mcp`, `httpx`), `scripts/inspect_corpus.py`, and this file.

### Needs action
| Item | Detail |
|---|---|
| Restart the port-8000 server | It still serves 68 chunks. After a restart it should show 95, and Qdrant should gain the `source_name` / `source_type` indexes |
| OpenRouter credit | Calls worked again on 2026-12-02 (earlier they returned 402) |
| Commit the pending work | Suggested as one combined commit, because the changes share files |
| Preview server on port 8001 | Started by Claude for verification and may still be running: `kill $(lsof -nP -iTCP:8001 -sTCP:LISTEN -t)` |

### Not done (offered or planned)
- Agent follow-ups: query rewriting, live `fetch_url` tool, conversation memory, tracing tool, a larger routing test set, LangGraph rebuild.
- MMR (explained, never built). Page numbers per chunk and the "Show original quote" endpoint (the button exists in the UI with no backend).
- Conversation memory. Login and rate limiting. Fallback and caching. Monitoring and CI quality checks.
- Token-based chunk sizing and a truncation guard.
- More GitHub paths (only `README.md` is indexed), a `urls_from` / llms.txt option for the web source, GitHub issues and PRs, scheduled re-sync.
- Moving the calibration question lists into `data/eval/relevance.json`. Re-calibrating thresholds for the 95-chunk corpus.
- Handling code-block chunks under the cutoff.
- Uninstalling the unused `anthropic` and `google-genai` packages from the venv (optional).

### Unclear or unresolved
- **Pre-transcript modules (0 to 2, frontend HTML/SCSS):** what was explained and which problems occurred is unknown.
- **The "Mandatory Stage Completion Explanation" rule** (12 sections, including a knowledge check) was requested for memory but **never saved**. It conflicts with the saved "no exercises" rule, and the conflict was never resolved.
- **The `/usage` request** (cheaper subagent models, turning off unused skills) was interrupted and never revisited.
- **The README progress table** still shows "6+ | pending approval" and doesn't list Modules 6 to 13.
- **The last JavaScript empty-state change** was checked in jsdom, but the final re-check and test run were interrupted.
- **The test count after `inspect_corpus.py`** is unknown. It's a new script with no tests.
