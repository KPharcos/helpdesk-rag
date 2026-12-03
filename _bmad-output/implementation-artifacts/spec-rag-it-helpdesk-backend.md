---
title: 'IT helpdesk RAG backend (FastAPI + LangGraph, Claude or local Ollama)'
type: 'feature'
created: '2026-11-12'
status: 'done'
baseline_revision: 'NO_VCS'
review_loop_iteration: 0
followup_review_recommended: false
context:
  - '{project-root}/Feladatkiiras_Backend_Developer_RAG.pdf'
warnings: [oversized]
deferred:
  - summary: >-
      Project is not yet in a public Git repository, which the task requires.
    evidence: |-
      No git init or remote exists; publishing is outward-facing and left to the user.
    location: >-
      project root
    severity: medium
    resolved: >-
      2026-11-13: published as https://github.com/KPharcos/helpdesk-rag (public, branch main, commit 035d5ec, 55 files). Verified without auth: anonymous clone works; no .env, BMAD files, task PDF or index in the tree; commit author uses the GitHub noreply address.
  - summary: >-
      Free local Ollama mode has never run end-to-end.
    evidence: |-
      Ollama is not installed on the dev machine. Settle by starting Ollama, pulling llama3.1:8b, and running uv run pytest -m integration.
    location: >-
      src/helpdesk_rag/integrations/ollama_llm.py
    severity: medium (unverified)
    resolved: >-
      2026-11-12: verified. Native ollama-cuda 0.40.15 with llama3.1:8b (100% GPU): uv run pytest -m integration -> test_ollama_end_to_end passed; live /ask in LLM_PROVIDER=ollama mode answered with sources in ~1.2s.
  - summary: >-
      Dockerfile and docker-compose have never been built or run; ollama image tag is latest.
    evidence: |-
      Docker is not installed on the dev machine. Settle with docker compose up --build and a /health and /ask check.
    location: >-
      Dockerfile, docker-compose.yml
    severity: medium (unverified)
    resolved: >-
      2026-11-12: verified. docker compose -f docker-compose.yml -f docker-compose.gpu.yml build/up: image built in 53s, ollama healthy, ollama-pull exited 0, app container healthy, index 62 chunks, model 100% GPU in container; /health 200, /ask answered, off-topic no_relevant_context, empty question and top_k=50 -> 422. ollama/ollama then pinned to 0.40.16 in docker-compose.yml (same digest as the tested latest; override via OLLAMA_IMAGE_TAG); stack recreated, healthy, /ask 200.
  - summary: >-
      Claude request with server-side fallbacks beta has never been sent live.
    evidence: |-
      No API key on the dev machine; installed SDK accepts the parameters. Settle with ANTHROPIC_API_KEY set and uv run pytest -m integration.
    location: >-
      src/helpdesk_rag/integrations/anthropic_llm.py
    severity: medium (unverified)
    resolved: >-
      2026-11-13: verified with a real API key. uv run pytest -m integration -> 3 passed (Claude end-to-end, Ollama end-to-end, real embedder gate). Live /ask with LLM_PROVIDER=anthropic (claude-opus-5-5, effort low, server-side fallbacks beta) answered with [chunk_id] citations in 1.8-4.0s, both via local uvicorn and the Docker app container. Refusal fallback path not triggered live.
---

<intent-contract>

## Intent

**Problem:** The take-home task (Hungarian PDF in project root) asks for a reproducible Python backend with a small RAG component: question-answering over a document set via HTTP API, LangGraph flow, a paid cloud LLM plus a fully free local mode, tests, Docker, and a README covering architecture and scaling. The project folder is empty.

**Approach:** Build `helpdesk-rag`: an internal IT helpdesk knowledge-base Q&A service for a fictional company's employees. FastAPI API → service layer → LangGraph graph (validate → retrieve → generate | no_context) → ports for LLM, embeddings and vector store with swappable adapters. Cloud mode uses Claude (`claude-opus-5-5`, official `anthropic` SDK); local mode uses Ollama (`llama3.1:8b`). Embeddings are local in both modes (fastembed `BAAI/bge-small-en-v1.5`), so one index serves both and local mode needs no key. User choices: Claude, IT helpdesk domain, English everywhere, GPU 8 GB VRAM machine.

## Boundaries & Constraints

**Always:** Python 3.12, `uv` with committed `uv.lock`; all provider-specific code only under `integrations/`; LLM provider chosen by `LLM_PROVIDER=anthropic|ollama` env var with no code change; config via pydantic-settings + `.env.example` without secrets; every error response uses one JSON shape `{"error": {"code", "message", "request_id"}}`; every request gets a request id (header `X-Request-ID` echoed/generated) present in logs; default test suite runs offline with fakes (no key, no Ollama, no model download); sample docs are synthetic and non-confidential; all files in English.

**Never:** frontend, auth, user management, chat history, upload API, RAG quality metrics/eval sets; no LangChain LLM wrappers (call `anthropic` SDK and Ollama directly behind our ports); no raw HTTP to Anthropic; no `temperature`/`top_p`/`thinking: disabled`/`budget_tokens` on Claude requests; no global mutable per-request state; no secrets in repo.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Happy path | `POST /ask {"question":"How do I reset my password?"}`, index built | 200 `{"answer", "status":"answered", "sources":[{"doc_id","title","chunk_id","score","snippet"}], "request_id"}` | — |
| Empty / whitespace / >1000 chars / missing / non-JSON body | bad body | 422 `validation_error` | uniform error shape |
| `top_k` outside 1..10 | `{"question":"x","top_k":50}` | 422 `validation_error` | — |
| No relevant chunk | all scores < `MIN_RELEVANCE_SCORE` | 200 `status:"no_relevant_context"`, fixed explanatory answer, `sources:[]`, LLM **not** called | logged as info |
| LLM error / refusal | provider raises or Claude `stop_reason=="refusal"` | 502 `llm_error` | logged with request id |
| LLM timeout | call exceeds `LLM_TIMEOUT_SECONDS` | 504 `llm_timeout` | logged |
| Index missing | no index on disk, `INGEST_ON_STARTUP=false` | `/ask` → 503 `index_not_ready`; `/health` → 200 with `"index_ready": false` | — |

</intent-contract>

## Code Map

Greenfield: project root `/home/pie/Projects/myapp` contains only the task PDF and BMAD tooling (`_bmad/`, `_bmad-output/`, `.claude/` — do not modify; git-ignore them and the PDF). No git repo, no Docker or Ollama installed on the dev machine (Docker/Ollama paths cannot be executed here; write them carefully and document). `uv` 0.13.5 available; system Python is 3.14, so pin 3.12 via `.python-version`. Claude SDK facts: `anthropic.AsyncAnthropic(timeout=..., max_retries=...)`; typed errors `APITimeoutError`, `APIConnectionError`, `RateLimitError`, `APIStatusError`; use `client.beta.messages.create(model="claude-opus-5-5", max_tokens=..., system=..., messages=[...], output_config={"effort": <cfg, default "low">}, betas=["server-side-fallback-2026-07-01"], fallbacks="default")`; read only `block.type == "text"` blocks; check `stop_reason` before content. Verify `ollama`, `fastembed`, `langgraph` APIs via the context7 MCP before writing.

## Tasks & Acceptance

**Execution:**
- `pyproject.toml`, `.python-version`, `uv.lock` -- deps: fastapi, uvicorn, pydantic-settings, langgraph, anthropic, ollama, fastembed, numpy; dev: pytest, pytest-asyncio, httpx; console scripts `helpdesk-rag-ingest`; pytest marker `integration` excluded by default -- reproducible install
- `src/helpdesk_rag/config.py` -- `Settings` (provider, model names, Ollama URL, timeouts, retries, effort, chunk size/overlap, top_k, min score, paths, ingest-on-startup, log level) -- single config surface
- `src/helpdesk_rag/domain.py` -- dataclasses/models `Chunk`, `RetrievedChunk`, `Answer`; error hierarchy `LLMError`, `LLMTimeoutError`, `IndexNotReadyError` -- provider-neutral types
- `src/helpdesk_rag/ports.py` -- Protocols `LLMClient.generate(system, prompt) -> str` (async), `Embedder.embed(texts)`, `VectorStore.search(vector, k)` -- swap points
- `src/helpdesk_rag/integrations/{anthropic_llm,ollama_llm,fastembed_embedder,numpy_store}.py` + `factory.py` -- adapters mapping provider errors/timeouts to domain errors; numpy cosine store persisted as `.npy` + JSON metadata; factory builds from `Settings`
- `src/helpdesk_rag/rag/{chunking,prompts,graph}.py` -- heading-aware markdown chunker with size/overlap; grounded prompt that cites `[chunk_id]` and says "I don't know" outside context; LangGraph `StateGraph` retrieve → route(score threshold) → generate | no_context -- RAG core
- `src/helpdesk_rag/ingest.py` -- CLI: load `data/docs/*.md`, chunk, embed, save index; reused by startup ingest
- `src/helpdesk_rag/service.py` -- `QAService.ask(question, top_k)` runs compiled graph, raises domain errors -- app logic
- `src/helpdesk_rag/api/{app,schemas,errors,middleware}.py` -- app factory with lifespan (build deps once, read-only), `/ask`, `/health`, request-id + logging middleware, exception handlers incl. FastAPI validation override; OpenAPI examples on schemas
- `src/helpdesk_rag/logging_config.py` -- stdlib logging, one line per event with request id
- `data/docs/*.md` -- 8–10 synthetic IT helpdesk articles (password reset, VPN, MFA, Wi-Fi, laptop request, software install, printer, email/phishing, onboarding accounts)
- `tests/` -- fakes (`FakeLLM`, `FakeEmbedder` deterministic hash vectors); tests for every I/O matrix row, chunker, numpy store round-trip, graph routing, health; `tests/integration/` real-Claude and real-Ollama smoke tests marked `integration`, skip when unavailable
- `Dockerfile` (uv, non-root, pre-download embedding model at build), `docker-compose.yml` (app + `ollama` service, optional GPU, named volumes), `.dockerignore`, `.gitignore`, `.env.example`; curl sample requests live in README
- `README.md` -- problem/user/value, features & limits, structure, architecture diagram (text) + data flow + trade-offs (why fastembed, numpy store, Opus 5.5 at low effort, server-side fallbacks), setup/ingest/run/test steps, cloud config, local Ollama guide (install, `ollama pull`, config, VRAM/RAM ~6 GB VRAM or CPU 16 GB, limits), concurrency & scaling section answering all five PDF bullets concretely (implemented vs next steps), known limits, next steps

**Acceptance Criteria:**
- Given a fresh clone with uv, when running `uv sync && uv run pytest`, then all non-integration tests pass with no network access to LLM providers.
- Given `LLM_PROVIDER=ollama` and a running Ollama with the configured model, when ingesting and calling `POST /ask`, then an answer with sources returns without any API key set.
- Given `LLM_PROVIDER` changes between `anthropic` and `ollama`, when the app restarts, then no source change is needed and `/health` reports the active provider and model.
- Given the README, when a reviewer reads it, then every item of PDF section 7 and every bullet of section 5 is answered for this specific design.

## Spec Change Log

## Review Triage Log

### 2026-11-12 — Review pass
- verdicts: 48 findings — high 0, medium 12, low 27, false 5, maybe-false 4
- findings:
  - `[medium]` `[defer]` (intent) Deliverable is a public Git repo; no git init/remote exists — publishing is an outward-facing action left to the user.
  - `[maybe-false]` `[defer]` (intent) Free local Ollama mode never run end-to-end — Ollama not installed here; settle by running `tests/integration` with Ollama up. Medium if broken.
  - `[maybe-false]` `[defer]` (intent) Docker/compose never built or run; `ollama/ollama:latest` unpinned — no Docker here; settle with `docker compose up --build` + `/health`. Medium if broken.
  - `[maybe-false]` `[defer]` (intent) Claude beta params (`fallbacks="default"`, `output_config`) never sent live — installed SDK accepts them; settle with `ANTHROPIC_API_KEY=... uv run pytest -m integration`. Medium if rejected.
  - `[false]` `[reject]` (intent) Required test paths — tests cover them at HTTP level; no defect claimed.
  - `[low]` `[patch]` (intent) Threshold calibration lived only in README prose — added integration test with real embedder + default threshold (grouped with VG gap 2).
  - `[false]` `[reject]` (intent) Scaling section — README covers all five bullets; no defect.
  - `[false]` `[reject]` (intent) English deliverables vs Hungarian PDF — user chose "English everything" in the clarifying round.
  - `[false]` `[reject]` (intent) Lockfile missing — `uv.lock` exists and passes `uv lock --check`; only excluded from the review diff.
  - `[medium]` `[patch]` (intent) Settings default `anthropic` vs compose default `ollama` — grouped with blind 6; fixed there.
  - `[medium]` `[patch]` (blind) Index save not atomic across two files; load crashed on count mismatch; dim unchecked — load validates shape/count/dim → IndexNotReadyError; README reworded; test added.
  - `[low]` `[patch]` (blind) Fixed temp names race between concurrent writers — temp names now pid+uuid.
  - `[low]` `[patch]` (blind) 503 sent Retry-After though process never reloads index — header dropped, message says ingest then restart; README updated.
  - `[low]` `[patch]` (blind) /health called a readiness probe but always 200 (spec requires 200) — README now says liveness; readiness is `index_ready`.
  - `[medium]` `[patch]` (blind) Startup ingest failure (missing/empty docs dir) crashed lifespan — caught OSError/ValueError, store=None, /ask → 503; test added.
  - `[medium]` `[patch]` (blind) `.env` copied from example silently switches Docker to Claude; compose forwarded only 6 settings — optional `env_file`, path settings pinned, notes in .env.example and README.
  - `[low]` `[patch]` (blind) `except TypeError` too broad; no startup credential check — only auth TypeErrors map to LLMError, others re-raise; startup check not added (profile auth can't be detected cheaply).
  - `[low]` `[patch]` (blind) Sources are retrieved excerpts, not cited ones; "I don't know" reported as answered — README now says "excerpts given to the model"; PDF says no citation-check mechanism is required, so status detection was not added.
  - `[low]` `[patch]` (blind) Question and chunk text not escaped inside prompt delimiters — html.escape on both; tests/test_prompts.py added.
  - `[low]` `[patch]` (blind) httpx runtime import only a dev dep; httpx2 undeclared; no lower bounds — fixed in pyproject, relocked.
  - `[medium]` `[patch]` (blind) Ollama port published on all interfaces — bound to 127.0.0.1.
  - `[low]` `[patch]` (blind) Sample docs contradict on the 24/7 line; mailbox section inside phishing article — contradiction fixed and index rebuilt; mailbox placement left (retrieval still finds it, cosmetic).
  - `[low]` `[patch]` (blind) LOG_LEVEL unvalidated — Literal of standard levels, case-insensitive; test added.
  - `[low]` `[patch]` (blind) Tests missing failure paths; concurrency test passed on empty sources — non-empty assert plus new store/startup/prompt tests.
  - `[low]` `[patch]` (blind) `get_settings()` dead code — removed.
  - `[medium]` `[patch]` (verification-gap) Empty ANTHROPIC_API_KEY → None normalisation untested — test asserts env key is used.
  - `[medium]` `[patch]` (verification-gap) Real embedder + default 0.62 gate never tested off-topic — integration test (embedder only) passes.
  - `[low]` `[patch]` (verification-gap) Ingest CLI `main()` flags untested — tests/test_ingest_cli.py added.
  - `[low]` `[patch]` (verification-gap) Snippet truncation unasserted — unit test added.
  - `[medium]` `[defer]` (verification-gap) Docker image/compose not verified by any check — needs Docker/CI (grouped with intent Docker row).
  - `[low]` `[patch]` (verification-gap other) Broad TypeError catch — grouped with blind 7.
  - `[low]` `[patch]` (verification-gap other) README off-topic range overlapped the gate — exact measured numbers stated (off-topic max 0.6195).
  - `[false]` `[reject]` (edge) Request-id regex `$` allows trailing newline — HTTP servers (h11/httptools) reject CR/LF in header values and strip trailing whitespace, so it cannot reach the app.
  - `[medium]` `[patch]` (edge) Startup ingest failure crashes app — grouped with blind 5.
  - `[medium]` `[patch]` (edge) Load count mismatch escapes as ValueError — grouped with blind 1.
  - `[low]` `[patch]` (edge) Concurrent writers share temp names — grouped with blind 2.
  - `[medium]` `[patch]` (edge) Reader between two os.replace calls — grouped with blind 1 (load now detects mismatch; index loads only at startup).
  - `[low]` `[reject]` (edge) All-empty sections give a dim-0 index — needs docs that exist but are all empty; no-docs case already raises; fix adds a guard.
  - `[low]` `[reject]` (edge) `# ` lines inside fenced code split sections — no code fences in sample docs; fix adds parser state.
  - `[low]` `[patch]` (edge) Question tag injection — grouped with blind 9.
  - `[low]` `[reject]` (edge) No request body size limit — prototype; normally enforced by the reverse proxy; fix adds middleware.
  - `[low]` `[reject]` (edge) Outer timeout equals SDK per-attempt timeout — retries still help for fast 429/5xx/connection errors, the common case; fix adds timeout splitting.
  - `[low]` `[patch]` (edge) Retry setting claimed to apply to Ollama — comment, .env.example and README corrected.
  - `[low]` `[patch]` (edge) APIError subclasses outside the caught set gave 500 — final `except anthropic.APIError` → LLMError; test added.
  - `[low]` `[patch]` (edge) LOG_LEVEL typo crashes create_app — grouped with blind 13.
  - `[low]` `[reject]` (edge) Shell env vars leak into offline tests — only when a developer exports these names; fix adds env scrubbing.
  - `[maybe-false]` `[reject]` (edge) Timing test may flake on slow CI — passed in every run here; if real it is only low.
  - `[low]` `[reject]` (edge) Ollama smoke test errors on non-JSON response — needs a non-Ollama server on that port.

### 2026-11-13 — Review pass (follow-up; run started from this `done` spec)
- verdicts: 55 findings — high 0, medium 4, low 42, false 8, maybe-false 1
- findings:
  - `[false]` `[reject]` carried (blind) `_VALID_ID` uses `$`, so an id ending in a newline passes — same claim as the earlier edge row: HTTP parsers cannot deliver a header value ending in a raw newline.
  - `[low]` `[patch]` (blind) Empty `vectors.npy` raises `EOFError`, which `NumpyVectorStore.load` did not catch, so `load_store` crashed startup — reproduced; `EOFError` added to the caught set; test added (mutation killed).
  - `[low]` `[reject]` (blind) Same-shape vectors/metadata pair undetected after a crash between the two `os.replace` calls — window is microseconds and only matters at the next startup; the earlier row already makes load detect count/dim mismatch; a build id needs a format change.
  - `[low]` `[reject]` carried (blind) All-blank docs give an empty index; CLI ends in a traceback on a missing docs dir — earlier reject; the traceback's last line names the directory and a test pins it.
  - `[low]` `[reject]` carried (blind) SDK per-attempt timeout equals the outer `wait_for` timeout — earlier reject; retries still help for fast 429/5xx/connection errors.
  - `[low]` `[patch]` carried (blind) "I don't know" reported as `answered`; truncated reply; citations unchecked — README already says sources are the excerpts given to the model.
  - `[low]` `[reject]` (blind) Beta header and `fallbacks` hard-coded, no off switch — sent live 2026-11-13 and accepted; a toggle is new public config for an unlikely failure.
  - `[false]` `[reject]` (blind) Error mapping drops provider details — `errors.py` logs `LLM error: Claude API returned HTTP <status> (cause: <class>)`, so 401 vs 400 is visible to operators; clients intentionally get a generic body. TypeError match and startup credential check were settled in the earlier row.
  - `[low]` `[reject]` (blind) Compose pulls the model in Claude mode; app port on all interfaces — documented in README section 11 and the compose header (`--no-deps app`); no auth is a listed known limit; deployment choice.
  - `[low]` `[patch]` (blind) `.env.example` `LLM_TIMEOUT_SECONDS=60` overrides compose's 120 for Ollama on CPU — comment in `.env.example` and a sentence in README section 11.
  - `[low]` `[patch]` (blind) README speed table presented as fact, reference machine, section 13 says Docker/Ollama never run — measured 68 tok/s and 5.8 GB VRAM on the RTX 5070 Laptop; CPU/Apple rows labelled estimates; section 13 now says what was run (grouped with intent 9).
  - `[low]` `[patch]` carried (blind) Threshold margin 0.0005 and no calibration script — earlier row stated exact numbers and added the real-embedder test; an eval set is excluded by the intent's Never list.
  - `[low]` `[patch]` (blind) `.env.example` suggests `./.cache/fastembed` but `.cache/` is not ignored; "downloads once" wrong with the default cache — `.cache/` added to `.gitignore` and `.dockerignore`; default cache confirmed as `/tmp/fastembed_cache` (tmpfs here), README and `.env.example` now say so.
  - `[low]` `[reject]` (blind) `.gitignore` names the PDF and `_bmad*`; no ruff/mypy config or CI — those ignore entries were required by the spec; cosmetic.
  - `[low]` `[patch]` carried (blind) `/health` always 200, no `/ready` — README states liveness; the matrix requires 200 with `index_ready`.
  - `[low]` `[reject]` carried (blind) `_isolate_env` clears only 5 variables — earlier reject.
  - `[low]` `[reject]` (blind) Test brittleness — timing margin carried (earlier maybe-false); `laptop-request#4` assertion fails loudly with a clear message if docs change; `tests/__init__.py` and `uv.lock` exist (empty files and the lock are not in the staged diff; the suite imports them).
  - `[low]` `[patch]` (blind) Missing/misdocumented tests — app-level persisted-index tests added (see gap 1); README "each skips" corrected for the embedder gate test; `aclose` and real-embedder concurrency tests not added (3-line shutdown hook; failure only leaves a client warning).
  - `[low]` `[reject]` (blind) Chunking: fenced `#` lines (carried reject), non-recursive glob (matches the spec's `data/docs/*.md`), `###` chunks lack the parent heading (no retrieval harm shown; sample questions retrieve the right chunk).
  - `[low]` `[reject]` (blind) Sample docs: no phone number, missing topics — synthetic corpus; the badge/intranet wording was made consistent earlier; mailbox placement already logged as cosmetic; more topics are scope, not a defect.
  - `[low]` `[patch]` (edge) `np.load` `EOFError` on an empty file — grouped with blind 2.
  - `[low]` `[reject]` (edge) Vectors/metadata identity — grouped with blind 3.
  - `[low]` `[reject]` (edge) Temp files left behind when `np.save`/`write_text` fails — needs a write failure such as a full disk; leftovers are hidden temp files; cleanup adds try/finally for a rare path.
  - `[low]` `[patch]` (edge) Access log writes the percent-decoded path — reproduced with `curl /%0Aforged` (log line split in two); `_log_safe` escapes control characters; test added (mutation killed); verified in the rebuilt container log.
  - `[false]` `[reject]` carried (edge) `_VALID_ID` trailing newline — same as blind 1.
  - `[low]` `[reject]` carried (edge) No request body size limit — earlier reject (reverse proxy concern).
  - `[low]` `[reject]` carried (edge) All-blank docs give an empty index — earlier reject.
  - `[low]` `[reject]` (edge) Startup ingest catches only `OSError`/`ValueError` — an embedder failure also breaks every `/ask` query, so failing fast is right; a broad except would hide bugs; the earlier row chose the narrow catch.
  - `[low]` `[reject]` carried (edge) `#` lines in fenced code split sections — earlier reject.
  - `[low]` `[patch]` (edge) UTF-8 BOM hides the first heading — read with `utf-8-sig`; test added (mutation killed).
  - `[low]` `[reject]` (edge) Prompt size vs `OLLAMA_NUM_CTX` — default 8192 holds 10 x 800 chars (~2.5k tokens); needs `OLLAMA_NUM_CTX=2048` with a high `top_k`; a guard adds code.
  - `[low]` `[reject]` (edge) `max_tokens` truncation only logged — 16000-token cap vs at most 4 excerpts of 800 chars; turning partial text into an error would be worse.
  - `[low]` `[reject]` (edge) Empty `EMBEDDING_CACHE_DIR=` becomes `Path('.')` — needs a deliberately empty line (the example keeps it commented out); the fix adds a validator.
  - `[low]` `[patch]` (edge) Compose `LLM_TIMEOUT_SECONDS` default overridden by `.env` — grouped with blind 10.
  - `[low]` `[patch]` (edge) README quick start copies `.env.example` (anthropic) then suggests Docker as local/free — note added to README section 3 (grouped with gap other 3).
  - `[low]` `[reject]` (edge) `ollama-pull` has no retry — re-running `docker compose up` resumes the pull; an entrypoint loop adds complexity.
  - `[low]` `[reject]` (edge) Dockerfile bakes only the default embedding model — changing `EMBEDDING_MODEL` downloads that model at start and rebuilds the index, the expected result of changing it; the offline claim is about the default image.
  - `[maybe-false]` `[reject]` carried (edge) Timing test may flake on a loaded runner — earlier row; only low if real.
  - `[low]` `[reject]` carried (edge) Ollama smoke test errors on a non-JSON response — earlier reject.
  - `[medium]` `[patch]` (gap) `load_store` has no test — mutation `return None` survived (89 passed); added `test_persisted_index_is_loaded_at_startup` and `test_persisted_index_of_another_embedding_model_is_not_used`; mutation now killed.
  - `[medium]` `[patch]` (gap) `build_llm` settings never checked on the SDK clients — mutations (no `host`/`timeout`/`max_retries`) survived; added Anthropic and Ollama client assertions; both killed.
  - `[medium]` `[patch]` (gap) `MAX_CONCURRENT_LLM_CALLS` and `TOP_K` never tested through `Settings` — added three app-level tests (limit 1 and 4, default `top_k`); hard-coded `Semaphore(8)`, `Semaphore(1)` and `top_k=4` are killed.
  - `[low]` `[patch]` (gap) Default threshold 0.62 only asserted in a deselected test — added `test_env_example_matches_code_defaults` (documented defaults equal code defaults; default 0.62 to 0.9 killed); the integration test still asserts 0.62.
  - `[low]` `[patch]` (gap other) Heading regex strips a trailing `#` from the heading text (`## Learning C#`) — closing run now needs leading whitespace; test added (mutation killed).
  - `[low]` `[reject]` carried (gap other) SDK timeout equals outer timeout — earlier reject.
  - `[low]` `[patch]` (gap other) README quick start vs `.env.example` Docker mode contradiction — note added (grouped with edge 15).
  - `[medium]` `[patch]` carried (intent) Default tests use a fake embedder and threshold 0.3; the real 0.62 gate lives in a deselected integration test — earlier row; the integration test passed on 2026-11-13 and gained a coffee regression.
  - `[false]` `[reject]` (intent) Per-question gate vs per-chunk reading — the matrix row "all scores < MIN_RELEVANCE_SCORE → no_relevant_context" is exactly the per-question gate; the user approved it on 2026-11-13; `test_gate_uses_best_chunk_and_keeps_weaker_ones` covers it.
  - `[false]` `[reject]` (intent) Claude request never built by the real SDK — `test_claude_end_to_end` and live `/ask` ran with a real key on 2026-11-13; `budget_tokens` exists only inside `thinking`, which the test asserts absent.
  - `[low]` `[patch]` (intent) 504 test never shows `LLM_TIMEOUT_SECONDS` reaching the SDK clients — grouped with gap 2.
  - `[false]` `[reject]` (intent) 502 on refusal not run end to end — the adapter test (refusal raises `LLMError`) and the handler test (`LLMError` gives 502) meet at the exception type, and `errors.py` maps by type; a combined test adds no information.
  - `[false]` `[reject]` (intent) Request id in logs asserted on a record attribute only — container logs show `[req=<id>]` on every line, e.g. `INFO helpdesk_rag.access [req=6a68…] POST /ask -> 200`.
  - `[false]` `[reject]` (intent) Index-missing reading — the matrix pairs the state with `INGEST_ON_STARTUP=false`, a startup setting; the index is loaded at startup only (documented); `test_index_missing` covers the row.
  - `[low]` `[patch]` (intent) Fakes bypass `build_llm`/`load_store` — grouped with gaps 1 and 2.
  - `[low]` `[patch]` (intent) Docker files unexercised, README says never executed — Docker was run 2026-11-12; README section 13 corrected (grouped with blind 11); compose `depends_on` in Claude mode is documented in README section 11.

## Design Notes

Graph state is a per-request `TypedDict` (`question`, `top_k`, `retrieved`, `answer`, `status`); the compiled graph, embedder, store and LLM client are built once at startup and only read afterwards, which is the request-isolation story. Embedding (CPU-bound fastembed) runs via `asyncio.to_thread`; LLM calls are async with timeout via `asyncio.wait_for` plus SDK timeout; a module-level `asyncio.Semaphore(MAX_CONCURRENT_LLM_CALLS)` caps provider concurrency; waiting on the semaphore counts toward the LLM timeout. Load shedding (503 when the queue is long) is a README next step, not implemented.

## Verification

**Commands:**
- `uv sync` -- expected: lock resolves, env built on 3.12
- `uv run pytest -q` -- expected: all pass, integration tests deselected
- `uv run helpdesk-rag-ingest` -- expected: index files written under `data/index/` (downloads embedding model once)
- `uv run uvicorn helpdesk_rag.api.app:create_app --factory` then `curl localhost:8000/health` -- expected: 200 JSON

**Manual checks (if no CLI):**
- Dockerfile/compose cannot run here (no Docker): inspect for correct paths, non-root user, model pre-download, and Ollama URL `http://ollama:11434` in compose.

## Auto Run Result

Status: done

**Summary:** Built `helpdesk-rag`, an IT helpdesk knowledge-base Q&A backend: FastAPI API, LangGraph flow (validate → retrieve → generate | no_context), Claude (`claude-opus-5-5`, server-side fallbacks) or local Ollama (`llama3.1:8b`) selected by `LLM_PROVIDER`, local fastembed embeddings in both modes, numpy vector index, 10 synthetic docs, offline tests, Dockerfile + compose, README covering every PDF section.

**Files:** `pyproject.toml`/`uv.lock`/`.python-version` (deps, Python 3.12); `src/helpdesk_rag/` (`config`, `domain`, `ports`, `service`, `ingest`, `logging_config`, `rag/` chunking/prompts/graph, `integrations/` Claude/Ollama/fastembed/numpy store/factory, `api/` app/schemas/errors/middleware); `data/docs/*.md` (10 articles); `tests/` (unit + API + integration); `Dockerfile`, `docker-compose.yml`, `docker-compose.gpu.yml`, `.dockerignore`, `.gitignore`, `.env.example`; `README.md`.

**Review:** 48 findings. Patched 31 rows (0 high, 10 medium, 21 low) — see triage log. Deferred 5 rows as 4 items (public git repo; live Ollama, Docker incl. the verification-gap Docker row, and Claude runs). Rejected 12: 5 false (test paths aligned, scaling documented, English chosen by user, lockfile present, request-id newline unreachable), 6 low judged unlikely with fixes that add complexity (empty-section index, fenced-code headings, body size limit, timeout/retry split, test env leak, smoke-test non-JSON), 1 maybe-false timing flake that could only be low.

**Follow-up review recommended: true.** Patched medium groups: index load validation, startup ingest failure handling, compose env/port changes, empty-key normalisation, threshold gate test. The compose changes (`env_file` with `required: false`, localhost port binding) were never executed because Docker is unavailable here.

**Verification:** `uv sync` OK; `uv lock --check` OK; `uv run pytest -q` → 89 passed, 3 deselected; `uv run pytest -m integration` → 1 passed (real embedder gate), 2 skipped (no key, no Ollama); `uv run helpdesk-rag-ingest` → 62 chunks; live server: `/health` 200, on-topic `/ask` without key → 502 `llm_error`, off-topic → 200 `no_relevant_context`, bad input → 422.

**Residual risks (first pass; the follow-up pass below has the current state):** `MIN_RELEVANCE_SCORE=0.62` margin is thin (closest off-topic question scores 0.6195; lowest on-topic 0.645). Live Claude, Ollama and Docker paths unverified.

**Post-run verification (2026-11-12):** Docker 29.9.3, docker-compose 5.7.0, nvidia-container-toolkit 1.20.1 and ollama-cuda 0.40.15 installed on the dev machine. The local Ollama path and the Docker/compose path (with the GPU override) are now verified end-to-end; see `resolved` on the matching `deferred` items. `uv run pytest -m integration` → 2 passed (Ollama end-to-end, real embedder gate), 1 skipped (no `ANTHROPIC_API_KEY`). `ollama/ollama` image now pinned to `0.40.16` in `docker-compose.yml`.

**Live Claude verification (2026-11-13):** Real `ANTHROPIC_API_KEY` in a git-ignored `.env`. `uv run pytest -m integration` → 3 passed. Live `/ask` in Claude mode answered with citations, both from local uvicorn and the Docker app container. Remaining open item: public Git repo. Observations: (1) retrieval miss — "I spilled coffee on my laptop, what now?" puts the liquid-damage chunk `laptop-request#4` at 0.6065, under `MIN_RELEVANCE_SCORE=0.62`, so only `laptop-request#5` (0.6279) reaches the LLM and Claude correctly says it does not know; the response status is still `answered` because the gate passed. (2) Ops: after a reboot the host `ollama.service` (enabled at boot) took port 11434 first, so the compose `ollama` container failed to start; recreating it after stopping the host service fixed it.

**Post-run change (2026-11-13, user-approved "option 1"):** the relevance threshold now gates the question, not each chunk: if the best chunk scores ≥ `MIN_RELEVANCE_SCORE`, all `top_k` chunks reach the LLM; otherwise none do (I/O matrix "No relevant chunk" row unchanged). Fixes observation (1): "I spilled coffee on my laptop, what now?" now passes `laptop-request#4` (0.6065) to the LLM and Claude answers from it; "How do I book a meeting room?" (best 0.6195) is still `no_relevant_context`. Changed: `src/helpdesk_rag/rag/graph.py` (retrieve node, docstring, log line `gate=pass|fail`), `tests/test_graph.py` (gate test with weaker chunks, threshold-independent concurrency test), `tests/integration/test_providers_smoke.py` (coffee regression), `README.md` (diagram, data flow, trade-off row, sample log). Verification: `uv run pytest -q` → 89 passed; `uv run pytest -m integration` → 3 passed; rebuilt Docker app (Claude mode) answered the coffee question citing `laptop-request#4`. Trade-off: weaker chunks behind a passing best chunk can be off-topic; the grounded prompt is the guard.

### Follow-up review pass (2026-11-13)

**Summary:** Re-ran the four review layers over the whole deliverable after the live Ollama, Docker and Claude verification and the per-question relevance gate. 55 findings; 23 patched (4 carried from the first pass, so 19 new fixes), 32 rejected, none deferred.

**Files changed:** `src/helpdesk_rag/integrations/numpy_store.py` (`EOFError` on an empty index file becomes `IndexNotReadyError`); `src/helpdesk_rag/api/middleware.py` (access log escapes control characters in the path); `src/helpdesk_rag/rag/chunking.py` (a trailing `#` that is part of a heading is kept; files read as `utf-8-sig`); tests in `tests/test_numpy_store.py`, `tests/test_chunking.py`, `tests/test_adapters.py`, `tests/test_api.py` (12 new); `README.md` (Docker/`.env` note in section 3, measured speed table, cache location, section 13 now reflects what was run, test skip wording); `.env.example` (timeout and cache comments); `.gitignore`, `.dockerignore` (`.cache/`).

**Review:** high 0, medium 4, low 42, false 8, maybe-false 1. Patched: 4 medium (3 new test gaps: persisted-index load, settings reaching SDK clients, concurrency/`top_k` via `Settings`; plus one carried) and 19 low. Rejected 32 with the reasons in the triage log: 8 false (trailing-newline request id twice, dropped provider details, gate semantics, Claude request surface, refusal-to-502 chain, request id in logs, index-missing reading), 1 maybe-false (timing flake, carried), 23 low judged unlikely with fixes that add complexity or new config (earlier carried rejects plus: same-shape index swap, temp-file cleanup, startup ingest catch breadth, prompt vs `OLLAMA_NUM_CTX`, `max_tokens` truncation, empty cache dir, pull retry, baked embedding model, compose exposure, hard-coded fallback beta, sample-doc content).

**Follow-up review recommended: false.** This was a follow-up pass and it patched no `high`; no unverified risk can be named.

**Verification:** `uv sync` and `uv lock --check` OK; `uv run pytest -q` 101 passed, 3 deselected (89 before); each new test was shown to fail when its fix or wiring is reverted (11 mutants killed); `uv run helpdesk-rag-ingest` 62 chunks unchanged; `uv run pytest -m integration` 2 passed, 1 skipped (Claude, no key in that shell; it passed earlier the same day with the key); Docker app rebuilt, healthy, `/health` 200, `/ask` 200 (Claude mode), `GET /%0Aforged` logged as `GET /\nforged`. Measured: llama3.1:8b on the RTX 5070 Laptop 68 tokens/s, 5.8 GB VRAM.

**Residual risks:** the only open deliverable item is the public Git repository. `MIN_RELEVANCE_SCORE=0.62` is a fixed cosine value tuned on the sample corpus (off-topic best 0.6195, a question below the gate on the best chunk is still refused). The Claude refusal-fallback path was never triggered live. CPU-only Ollama and Apple Silicon were not run. The step-03 implementation subagent from the first pass could not be re-engaged, so the patches were applied directly.

**Post-review changes and publication (2026-11-13):** `ingest.py` now builds the store through `factory.build_store()` and sees only the `VectorStore` port; `tests/test_architecture.py` fails if core code imports a provider SDK or a concrete adapter (old import shown to fail it). README corrected: request id wording, Opus 5.5 price confirmed ($4/$20 per MTok) with the per-question cost marked as an estimate, Llama citation claim marked unmeasured, app memory measured (about 330 MiB RSS locally, about 555 MiB container), `host.docker.internal` recipe completed for Linux (Ollama on 0.0.0.0 plus a firewall rule; without the rule the container could not connect under ufw; full recipe not run), clone step added. Local-only ignores moved to `.git/info/exclude`. Verification: `uv run pytest -q` 102 passed; `-m integration` 2 passed, 1 skipped (no key in that shell); ingest 62 chunks; `uv lock --check` OK; Docker image rebuilt and healthy; fresh clone installs, passes tests and ingests. Published as https://github.com/KPharcos/helpdesk-rag; every deferred item is now resolved.

**Review-report follow-up (2026-11-13):** the four open points of the `review-report` reader pass were fixed in commit `6d2af24` (pushed): adapters return `LLMReply(text, truncated)` and `/ask` carries a `truncated` flag (Claude `max_tokens`, Ollama `done_reason == "length"`); the Claude adapter logs the serving model when a server-side fallback answered; `LOG_LEVEL=DEBUG` now lets the HTTP client libraries log at DEBUG (and `httpcore2` is quieted otherwise); an HTTP test pins the 422 for a question of only separator characters. Verification: `uv run pytest -q` 109 passed (7 new tests, each shown to fail when its fix is reverted); `uv run pytest -m integration` 3 passed (real Claude, real Ollama, real embedder); Docker app rebuilt, `/ask` returns `"truncated": false`, separator-only question returns 422.
