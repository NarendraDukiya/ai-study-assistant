# AI Study Assistant

Answers questions from textbooks **with page citations**, using **hybrid search (pgvector + Postgres full-text) and a local cross-encoder reranker**, and **measures** every design choice with a 100-question evaluation set.

> Status: milestone 11 done: Vue UI with streaming answers, clickable page citations, a sources panel and an eval dashboard. Next: ship (deploy + demo).

Plan and decisions: [docs/PLAN.md](docs/PLAN.md)

## Architecture

```
PDFs → parse (PyMuPDF) → chunk → embeddings (sentence-transformers) + tsvector → Postgres/pgvector

Vue UI → FastAPI /ask (SSE)
           ├─ guardrail → cache → hybrid retrieve (RRF) → rerank (cross-encoder) → LLM (pluggable)
           └─ citations → book/page · per-step latency, tokens, cost logged
```

## Stack
FastAPI · Pydantic v2 · Postgres + pgvector · sentence-transformers · cross-encoder reranker · Ollama / hosted LLM · Vue 3 + TypeScript + Pinia · Docker Compose · GitHub Actions

## Run locally

```bash
cp .env.example .env
docker compose up -d          # local Postgres + pgvector (or set DATABASE_URL to a Neon database)
uv sync                       # Python deps
uv run python -m api.rag.ingest data/pdfs --book "NCERT Physics Class XI Part I"
uv run uvicorn api.main:app --reload
# open http://localhost:8000/docs  ·  /health/db  ·  /search?q=what+is+escape+velocity
```

Check the golden evaluation set (100 Qs, evidence quotes verified against the PDFs):

```bash
uv run python -m eval.golden
```

Web UI (Vue 3 + TypeScript + Pinia), with the API running on :8000:

```bash
cd web && npm install && npm run dev   # http://localhost:5173  (chat + /evals dashboard)
```

Tests and lint:

```bash
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
```

## API

| Endpoint | What it does |
| --- | --- |
| `GET /search?q=...` | Top chunks for a question (`mode=vector\|keyword\|hybrid`, `rerank=true`) |
| `POST /ask` | Answer with `[S#]` citations mapped to chapter/page, or "I don't know from these books." |
| `POST /ask/stream` | Same, as Server-Sent Events: (`step`… in agent mode) → `sources` → `token`… → `done` |
| `GET /health/db` | Postgres + pgvector check |

Every `/ask` goes through: rate limit (per IP) → answer cache (repeat questions in ~10 ms) →
embed + hybrid retrieval → guardrail (off-topic questions refused without an LLM call) → LLM
(Gemini, with Ollama as optional local/fallback provider) → citation parsing → request log
(per-step timings, tokens, cost, retrieved and cited chunks).

**Agent mode** (`"agent": true`, or the *Agent* toggle in the UI): instead of one LLM call over
one retrieval, the LLM gets the first search's results plus three tools, `search_textbook`,
`get_page` and `list_chapters`. It can search again for any part of the question the sources
don't cover yet. Limits: at most 4 LLM calls (still calling tools after that = refusal) and
1,500 words of passages in total. Every chunk keeps one `S#` label for the whole loop, so
citations work as in plain RAG. The stream adds a `step` event per tool call, and the response
includes the full trace. Compare it with plain RAG on the golden set:

```bash
uv run python -m eval.run_eval --name rag-baseline --provider gemini
uv run python -m eval.run_eval --name agent-v1     --provider gemini --agent
```
Agent runs add evidence recall (source pages covered by everything the LLM was given),
correctness by question type, tool calls per question, the invalid-call rate and the step-limit
rate. (Full comparison pending.)

## Results

Golden set: 100 questions (60 single-page, 20 multi-page, 20 not in the book), NCERT Physics XI Part I.
Run with `uv run python -m eval.run_eval --name <run>`; each run is saved in `eval/results/`.

| Config | Recall@5 | MRR@10 | Correct | Faithful | Refusal acc. | False refusals | p50 / p95 latency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Vector only, 300-word chunks, gemini-3.5-flash-lite | 0.881 | 0.862 | 0.911 | 1.000 | 1.000 | 6.2% | 1.1 s / 6.2 s* |
| Hybrid (vector + full-text, RRF), gemini-3.5-flash-lite | 0.900 | 0.897 | 0.906 | 1.000 | 1.000 | 7.5% | 1.9 s / 27 s* |

**Retrieval only** (no LLM; local Postgres; latency = embed + search (+ rerank) on a laptop CPU):

| Retrieval | Recall@5 | Recall@10 | MRR@10 | Single-page R@5 | Multi-page R@5 | p50 latency |
| --- | --- | --- | --- | --- | --- | --- |
| Keyword (Postgres full-text) | 0.831 | 0.894 | 0.773 | 0.883 | 0.675 | 79 ms† |
| Vector (bge-small-en-v1.5) | 0.881 | 0.940 | 0.862 | 0.950 | 0.675 | 79 ms† |
| **Hybrid (RRF of both)** | **0.900** | 0.942 | 0.903 | 0.967 | 0.700 | 34 ms |
| Hybrid + MiniLM-L6 cross-encoder | 0.894 | 0.950 | 0.876 | 0.967 | 0.675 | 1.7 s |
| Hybrid + bge-reranker-base | 0.900 | 0.956 | 0.908 | 0.967 | 0.700 | 12.9 s |

† measured against Neon (Singapore) instead of local Postgres.

**Chunk size** (hybrid retrieval; recall measured at the same ~1,500-word context budget):

| Chunks | k | Context words | Recall | Single-page | Multi-page |
| --- | --- | --- | --- | --- | --- |
| **150 words, 30 overlap** | **10** | 1,500 | **0.971** | **1.000** | **0.883** |
| 200 words, 40 overlap | 8 | 1,600 | 0.935 | 0.967 | 0.842 |
| 300 words, 50 overlap | 5 | 1,500 | 0.900 | 0.967 | 0.700 |
| 380 words, 60 overlap | 4 | 1,520 | 0.881 | 0.933 | 0.725 |

Default now: **150-word chunks, k = 7** (~1,050 words, recall 0.923), chosen for the local
model. On a laptop CPU, Ollama reads the prompt at ~40 tokens/s, so prompt size is most of the
answer time: 30% less text than 300 × 5 cut uncached answers from ~62–72 s to ~41–49 s.

Same amount of text for the LLM, but smaller chunks spread it over more distinct pages, which is
exactly what multi-page questions need. (Answer-level eval of 150×10 pending: Gemini free-tier
daily quota.)

Rerankers didn't pay off here: 9 of the 13 questions hybrid misses in the top 5 have their pages
in the top 20, but they're multi-page questions, and a cross-encoder ranks each chunk against the
whole question, so the chunk for the second half stays below the cut. Reranking is off by default.

\* p95 inflated by Gemini free-tier 503 retries. Correctness and faithfulness are judged by
gemini-3.5-flash-lite; judge agreement with hand labels is still to be measured.

## Data
Public textbooks only (e.g. NCERT). PDFs go in `data/pdfs/` and are not committed.
