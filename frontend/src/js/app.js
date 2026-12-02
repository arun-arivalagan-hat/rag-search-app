// Rag Search Lab: connects the page to the backend API.
//
// Flow of one search (Standard mode):
//   click Search -> read the form -> POST /api/search -> draw the result cards
//                -> POST /api/answer -> draw the answer and its citation chips
// Flow in Agent mode: click Search -> POST /api/agent -> draw the passages the agent used (numbered
//   like the citations), the answer, and the list of steps the agent took.
//
// Rules this file follows:
//   * Text from the server is only ever put on the page with .textContent, never innerHTML,
//     so a document containing "<script>" can never run code in the page.
//   * The Search button stays disabled while a request is running, so a double click cannot
//     start two searches (every answer costs money).
//   * Every request has a timeout, and every failure ends in a visible message.

// "" means "the same address that served this page". If the page is served from somewhere else,
// put the backend address here, e.g. "http://127.0.0.1:8000", and start the server with
// ALLOWED_ORIGINS set to the page's address.
const API_BASE = "";
const SEARCH_TIMEOUT_MS = 15_000;
const ANSWER_TIMEOUT_MS = 60_000;
const AGENT_TIMEOUT_MS = 120_000; // an agent makes several model calls
const HIGHLIGHT_MS = 1_800;

const $ = (selector) => document.querySelector(selector);

const els = {
    input: $("#question"),
    searchButton: $(".search-button"),
    methodButtons: [...document.querySelectorAll(".method-button")],
    resultsCount: $("#results-count"),
    error: $(".error-message"),
    errorText: $(".error-message__text"),
    resultsSection: $(".results"),
    resultsEmpty: $(".results .empty-state"),
    skeleton: $(".results .skeleton"),
    answerEmpty: $(".answer .empty-state"),
    resultTemplate: $("#result-template"),
    answerTemplate: $("#answer-template"),
    noResultsTemplate: $("#no-results-template"),
    sourceOptions: $("#source-options"),
    methodOptions: $("#method-options"),
    modeButtons: [...document.querySelectorAll(".mode-button")],
    modeHint: $("#mode-hint"),
    trace: $("#trace"),
    traceSummary: $("#trace-summary"),
    traceList: $("#trace-list"),
    subtitle: $("#subtitle"),
};

// Two containers that this script fills and clears. They are created here, not in the HTML.
const resultsList = document.createElement("div");
resultsList.className = "results-list";
$(".results").append(resultsList);

const answerBody = document.createElement("div");
$(".answer").append(answerBody);

const cards = new Map(); // chunk_id -> result card element, so a citation chip can find its card
let busy = false;
let sourceFilter = null; // null = search everything; otherwise the name of the one source to search
let mode = "standard"; // "standard" = fixed search + answer; "agent" = the model chooses the source and searches

// ---------------------------------------------------------------- talking to the server
class ApiError extends Error {
    constructor(status) {
        super(`HTTP ${status}`);
        this.status = status;
    }
}

async function postJson(path, body, timeoutMs) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
        const response = await fetch(API_BASE + path, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
            signal: controller.signal,
        });
        if (!response.ok) throw new ApiError(response.status);
        return await response.json();
    } finally {
        clearTimeout(timer);
    }
}

/** Turn any failure of the search request into a sentence for the red banner. */
function searchErrorText(error) {
    if (error instanceof ApiError && error.status === 422) {
        return "Please check your question. It must be between 1 and 500 characters.";
    }
    if (error instanceof ApiError) return "The server had a problem. Please try again.";
    if (error.name === "AbortError") return "The server took too long to answer. Please try again.";
    return "Could not reach the server. Check that the backend is running and try again.";
}

/** Same idea for the answer request. The result cards stay on screen when only this fails. */
function answerErrorText(error) {
    if (error instanceof ApiError && error.status === 503) {
        return "Answers are not set up on the server yet (no API key). The passages on the left are still valid.";
    }
    if (error instanceof ApiError && error.status === 502) {
        return "The answer service failed. The passages on the left are still valid. Please try again.";
    }
    if (error.name === "AbortError") return "The answer took too long. The passages on the left are still valid.";
    return "Could not get an answer. The passages on the left are still valid.";
}

/** Same idea for the agent request. */
function agentErrorText(error) {
    if (error instanceof ApiError && error.status === 422) {
        return "Please check your question. It must be between 1 and 500 characters.";
    }
    if (error instanceof ApiError && error.status === 503) {
        return "The agent is not set up on the server yet (no API key). Switch to Standard mode to search without it.";
    }
    if (error instanceof ApiError) return "The agent failed. Please try again.";
    if (error.name === "AbortError") return "The agent took too long. Please try again.";
    return "Could not reach the server. Check that the backend is running and try again.";
}

// ---------------------------------------------------------------- drawing the page
function showError(text) {
    els.errorText.textContent = text;
    els.error.hidden = false;
}

function clearResultsAndAnswer() {
    els.trace.hidden = true;
    els.traceList.replaceChildren();
    resultsList.replaceChildren();
    answerBody.replaceChildren();
    cards.clear();
    els.error.hidden = true;
}

function setLoading(isLoading) {
    busy = isLoading;
    els.searchButton.disabled = isLoading;
    els.skeleton.hidden = !isLoading;
    els.resultsSection.setAttribute("aria-busy", String(isLoading));
    if (isLoading) els.resultsEmpty.hidden = true;
}

// Where a result came from. "server" is the MCP server that fetched it (null for the sample documents).
const SOURCE_KINDS = {
    local: { label: "Local file", chip: "Local files", server: null },
    filesystem: { label: "Folder", chip: "Folder", server: "MCP filesystem server" },
    web: { label: "Web page", chip: "Web", server: "MCP fetch server" },
    github: { label: "GitHub", chip: "GitHub", server: "MCP GitHub server" },
};

/** The address only if it is a plain http(s) link, so a stored "javascript:..." can never become a clickable link. */
function safeHttpUrl(value) {
    try {
        const url = new URL(value);
        return url.protocol === "https:" || url.protocol === "http:" ? url.href : null;
    } catch {
        return null;
    }
}

/** Fill the source badge and the source name; web and GitHub results become links back to the original. */
function fillSource(card, result) {
    const badge = card.querySelector(".source-badge");
    const kind = SOURCE_KINDS[result.source_type];
    if (kind) {
        const named = result.source_type === "local" ? "" : ` · ${result.source_name}`;
        badge.textContent = `${kind.label}${named}`;
        badge.title = kind.server ? `Fetched through the ${kind.server}` : "Loaded from the data folder";
    } else {
        badge.remove(); // an older result without source information
    }

    const source = card.querySelector(".result-card__source");
    const href = result.url ? safeHttpUrl(result.url) : null;
    if (href) {
        const link = document.createElement("a");
        link.className = source.className;
        link.href = href;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = result.source; // textContent, never innerHTML
        source.replaceWith(link);
    } else {
        source.textContent = result.source;
    }
}

/** An agent's passage is labelled "[n]" like the citation in the answer; its raw search score means little, so it is not shown. */
function buildResultCard(result, { agent = false } = {}) {
    const card = els.resultTemplate.content.firstElementChild.cloneNode(true);
    card.tabIndex = -1; // lets a citation chip move focus here
    card.querySelector(".rank-badge").textContent = agent ? `[${result.rank}]` : `#${result.rank}`;
    card.querySelector(".result-card__title").textContent = result.title;
    if (agent) {
        card.querySelector(".result-card__score").remove();
        card.querySelector(".score-bar").remove();
    } else {
        card.querySelector(".result-card__score").textContent = result.score.toFixed(3);
        card.querySelector(".score-bar__fill").style.width = `${Math.round(result.relative_score * 100)}%`;
    }
    card.querySelector(".result-card__snippet").textContent = result.text;
    fillSource(card, result);

    const page = card.querySelector(".result-card__page");
    if (result.page == null) page.remove(); // the server does not track pages per passage yet
    else page.textContent = `Page ${result.page}`;

    // "Show original quote" needs a backend endpoint that does not exist yet, so no dead button.
    card.querySelector(".link-button").remove();
    return card;
}

function renderResults(results, { agent = false } = {}) {
    resultsList.replaceChildren();
    cards.clear();
    if (results.length === 0) {
        const empty = els.noResultsTemplate.content.cloneNode(true);
        if (agent) {
            empty.querySelector(".empty-state__title").textContent = "The agent found no relevant passages.";
        } else if (sourceFilter) {
            // A source chip is active: say so, because the answer may simply be in another source.
            empty.querySelector(".empty-state__title").textContent = `Nothing relevant in "${sourceFilter}".`;
            const retry = document.createElement("button");
            retry.type = "button";
            retry.className = "link-button";
            retry.textContent = "Search all sources instead";
            retry.addEventListener("click", () => {
                selectSource(els.sourceOptions.querySelector("[data-all]"));
                runSearch();
            });
            empty.querySelector(".empty-state").append(retry);
        }
        resultsList.append(empty);
        return;
    }
    for (const result of results) {
        const card = buildResultCard(result, { agent });
        cards.set(result.chunk_id, card);
        resultsList.append(card);
    }
}

function highlightCard(chunkId) {
    const card = cards.get(chunkId);
    if (!card) return;
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    card.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "center" });
    card.focus({ preventScroll: true });
    card.classList.add("result-card--highlight");
    setTimeout(() => card.classList.remove("result-card--highlight"), HIGHLIGHT_MS);
}

function showAnswerMessage(text) {
    els.answerEmpty.hidden = true;
    const message = document.createElement("p");
    message.className = "answer__text";
    message.textContent = text;
    answerBody.replaceChildren(message);
}

function renderAnswer(answer) {
    els.answerEmpty.hidden = true;
    const fragment = els.answerTemplate.content.cloneNode(true);
    fragment.querySelector(".answer__text").textContent = answer.truncated
        ? `${answer.text} (The answer was cut off.)`
        : answer.text;

    const sources = fragment.querySelector(".answer__sources");
    const chipTemplate = sources.querySelector(".citation-chip");
    chipTemplate.remove();
    for (const citation of answer.citations) {
        const chip = chipTemplate.cloneNode(true);
        chip.textContent = `[${citation.number}]`;
        chip.setAttribute("aria-label", `Show source ${citation.number}`);
        chip.addEventListener("click", () => highlightCard(citation.chunk_id));
        sources.append(chip);
    }
    if (answer.citations.length === 0) sources.remove(); // e.g. "I don't know": nothing to cite
    answerBody.replaceChildren(fragment);
}

// ---------------------------------------------------------------- the Source chips
function selectSource(chip) {
    for (const other of els.sourceOptions.querySelectorAll(".source-chip")) {
        other.setAttribute("aria-pressed", String(other === chip));
    }
    sourceFilter = chip.dataset.name || null; // the "All sources" chip has no name
}

function countText(source) {
    if (!source.synced) return "not synced";
    return `${source.documents} ${source.documents === 1 ? "doc" : "docs"}`;
}

/** Draw one chip per source, with its document count; limit the search to a source by clicking its chip. */
function renderSources(data) {
    const synced = data.sources.filter((source) => source.synced).length;
    els.subtitle.textContent = `Search ${data.total_documents} documents from ${synced} ${synced === 1 ? "source" : "sources"}. See every score.`;

    const all = els.sourceOptions.querySelector("[data-all]");
    all.textContent = `All sources \u00b7 ${data.total_documents} docs`;
    for (const old of els.sourceOptions.querySelectorAll(".source-chip:not([data-all])")) old.remove();

    for (const source of data.sources) {
        const kind = SOURCE_KINDS[source.type];
        const named = source.type === "local" ? "" : ` \u00b7 ${source.name}`;
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "source-chip";
        chip.dataset.name = source.name;
        chip.textContent = `${kind ? kind.chip : source.type}${named} \u00b7 ${countText(source)}`;
        const where = kind && kind.server ? `Fetched through the ${kind.server}.` : "Loaded from the data folder.";
        const when = source.last_fetched ? ` Last fetched ${source.last_fetched}.` : "";
        chip.title = source.synced ? `${where}${when}` : "Listed in sources.json but not synced yet. Run: python scripts/sync_sources.py";
        chip.setAttribute("aria-pressed", "false");
        chip.disabled = !source.synced;
        els.sourceOptions.append(chip);
    }
    // keep the choice if the chip still exists, otherwise go back to "All sources"
    const keep = sourceFilter && els.sourceOptions.querySelector(`.source-chip[data-name="${CSS.escape(sourceFilter)}"]:not([disabled])`);
    selectSource(keep || all);
}

async function loadSources() {
    try {
        const response = await fetch(`${API_BASE}/api/sources`);
        if (response.ok) renderSources(await response.json());
    } catch {
        // The health check below already tells the user if the backend is down; the page works without chips.
    }
}

// ---------------------------------------------------------------- Agent mode
const STOP_REASONS = {
    answered: "answered",
    step_limit: "stopped at the step limit",
    token_budget: "stopped at the token budget",
    timeout: "stopped at the time limit",
    errors: "stopped after repeated errors",
};

/** One line of the trace: which tool the agent used, with what, and what came back. */
function traceLine(step) {
    const item = document.createElement("li");
    item.className = step.is_error ? "trace__item trace__item--error" : "trace__item";

    const label = document.createElement("span");
    label.className = "trace__step";
    const what = step.tool || (step.kind === "answer" ? "answer" : "wrap-up");
    label.textContent = `Step ${step.number} \u00b7 ${what}`;

    const parts = [];
    if (step.arguments.source) parts.push(step.arguments.source);
    if (step.arguments.query) parts.push(`"${step.arguments.query}"`);
    const detail = parts.length ? ` \u00b7 ${parts.join(" \u00b7 ")}` : "";

    const result = document.createElement("span");
    result.textContent = `${detail} \u2192 ${step.summary}`;

    const meta = document.createElement("span");
    meta.className = "trace__meta";
    meta.textContent = ` (${step.seconds.toFixed(1)} s)`;

    item.append(label, result, meta);
    return item;
}

function renderTrace(data) {
    const tokens = data.answer.input_tokens + data.answer.output_tokens;
    const searches = `${data.tool_calls} ${data.tool_calls === 1 ? "search" : "searches"}`;
    els.traceSummary.textContent =
        `${data.llm_calls} model ${data.llm_calls === 1 ? "call" : "calls"} \u00b7 ${searches} \u00b7 ` +
        `${tokens} tokens \u00b7 ${(data.took_ms / 1000).toFixed(1)} s \u00b7 ${STOP_REASONS[data.stopped] || data.stopped}`;
    els.traceList.replaceChildren(...data.steps.map(traceLine));
    els.trace.hidden = false;
}

function setMode(next) {
    mode = next;
    for (const button of els.modeButtons) button.setAttribute("aria-pressed", String(button.dataset.mode === next));
    const agent = next === "agent";
    // In agent mode the model picks the source and the search itself, so those rows would do nothing.
    els.methodOptions.inert = agent;
    els.sourceOptions.inert = agent;
    els.modeHint.textContent = agent
        ? "The AI chooses the source, searches, and may search again. Slower and costs more."
        : "Fixed search, then one answer.";
}

async function runAgent() {
    if (busy) return;
    const question = els.input.value.trim();
    if (!question) {
        els.input.focus();
        return;
    }
    clearResultsAndAnswer();
    els.answerEmpty.hidden = false;
    setLoading(true);
    showAnswerMessage("The agent is working\u2026");
    answerBody.firstElementChild.setAttribute("role", "status");
    try {
        const data = await postJson("/api/agent", { question }, AGENT_TIMEOUT_MS);
        els.skeleton.hidden = true;
        renderResults(data.results, { agent: true });
        renderAnswer(data.answer);
        renderTrace(data);
    } catch (error) {
        answerBody.replaceChildren();
        els.answerEmpty.hidden = false;
        els.resultsEmpty.hidden = false;
        showError(agentErrorText(error));
    } finally {
        setLoading(false);
    }
}

// ---------------------------------------------------------------- one search, start to end
function activeMethod() {
    const pressed = els.methodButtons.find((b) => b.getAttribute("aria-pressed") === "true");
    return pressed.textContent.trim().toLowerCase(); // "Vector" | "BM25" | "Hybrid" -> vector | bm25 | hybrid
}

async function loadAnswer(request) {
    showAnswerMessage("Writing the answer…");
    answerBody.firstElementChild.setAttribute("role", "status");
    try {
        const data = await postJson("/api/answer", request, ANSWER_TIMEOUT_MS);
        renderAnswer(data.answer);
    } catch (error) {
        showAnswerMessage(answerErrorText(error));
    }
}

async function runSearch() {
    if (mode === "agent") return runAgent();
    if (busy) return;
    const question = els.input.value.trim();
    if (!question) {
        els.input.focus();
        return;
    }
    const request = { question, method: activeMethod(), k: Number(els.resultsCount.value) };
    if (sourceFilter) request.filters = { source_name: sourceFilter };

    clearResultsAndAnswer();
    els.answerEmpty.hidden = false;
    setLoading(true);
    try {
        const found = await postJson("/api/search", request, SEARCH_TIMEOUT_MS);
        els.skeleton.hidden = true;
        renderResults(found.results);
        if (found.results.length === 0) {
            // The server found nothing relevant: say so instead of asking (and paying) for an answer.
            showAnswerMessage(
                sourceFilter
                    ? `No answer was written because nothing in "${sourceFilter}" looks relevant. Try "All sources".`
                    : "No answer was written because nothing in the documents looks relevant.",
            );
            return;
        }
        await loadAnswer(request);
    } catch (error) {
        els.resultsEmpty.hidden = false; // nothing to show: back to the starting message
        showError(searchErrorText(error));
    } finally {
        setLoading(false);
    }
}

// ---------------------------------------------------------------- wiring
els.searchButton.addEventListener("click", runSearch);
els.input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.isComposing) runSearch();
});
for (const button of els.methodButtons) {
    button.addEventListener("click", () => {
        for (const other of els.methodButtons) other.setAttribute("aria-pressed", String(other === button));
    });
}

for (const button of els.modeButtons) {
    button.addEventListener("click", () => {
        if (!busy) setMode(button.dataset.mode);
    });
}

els.sourceOptions.addEventListener("click", (event) => {
    const chip = event.target.closest(".source-chip");
    if (chip && !chip.disabled) selectSource(chip);
});
loadSources();

// Tell the user straight away if the backend is not running.
fetch(`${API_BASE}/api/health`).catch(() => showError(searchErrorText(new TypeError("offline"))));
