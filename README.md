# AI Study Assistant

Answers questions from textbooks **with page citations**, using **hybrid search (pgvector + Postgres full-text) and a local cross-encoder reranker**, and **measures** every design choice with a 100-question evaluation set.

> Status: milestone 1 (setup) in progress.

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
docker compose up -d          # Postgres + pgvector
uv sync                       # Python deps
uv run uvicorn api.main:app --reload
# open http://localhost:8000/docs  ·  http://localhost:8000/health/db
```

Tests and lint:

```bash
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
```

## Results

_Filled in with real numbers from `eval/run_eval.py` (milestone 6 onward)._

| Config | Recall@5 | MRR | Correct | Faithful | p95 latency | Cost/Q |
| --- | --- | --- | --- | --- | --- | --- |

## Data
Public textbooks only (e.g. NCERT). PDFs go in `data/pdfs/` and are not committed.
