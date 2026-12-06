# AI Study Assistant: Plan

A study assistant that answers questions from textbooks **with citations**, built with
**hybrid search + a local reranker**, and **measured** with an evaluation set, so every design
choice has a number behind it.

Public data only (NCERT textbooks).

---

## 1. Scope

**In scope (v1)**
- Ingest PDFs (starting with NCERT Class 11 Physics Part I).
- Ask a question → get an answer **with citations** (book, chapter, page) you can click.
- Say **"I don't know from these books"** when the answer isn't in the documents.
- Stream the answer; show sources, latency and cost for each question.
- Evaluation dashboard: retrieval and answer scores for each experiment.

**Out of scope for v1:** user accounts, multiple users, images/diagrams in PDFs, voice, mobile app.

---

## 2. Architecture

```
            ┌──────────────── Ingestion (offline script / admin endpoint) ───────────────┐
 PDFs ──► parse pages (PyMuPDF) ──► clean ──► chunk (size/overlap configurable)
                                              │
                                              ├──► embeddings (local model, sentence-transformers) ──► pgvector column
                                              └──► full-text index (Postgres tsvector)               ──► same table
            └────────────────────────────────────────────────────────────────────────────┘

 Vue UI ──► FastAPI /ask (SSE stream)
                 │
                 ├─ 1. guardrail: is the question in scope?          (cheap check)
                 ├─ 2. cache lookup (same/similar question)          (Redis or Postgres)
                 ├─ 3. hybrid retrieve: vector top-20 + keyword top-20 → merge (RRF)
                 ├─ 4. rerank with local cross-encoder → top-5
                 ├─ 5. prompt = question + top-5 chunks (with ids) → LLM (pluggable provider)
                 ├─ 6. answer must cite chunk ids → map to book/page
                 └─ 7. log: latency per step, tokens, cost, retrieved ids  → Postgres

 Agent mode (/ask with "agent": true) replaces step 5 with a bounded tool loop:
   first search (step 3's results) ──► LLM ──► answer with [S#] citations
                                        │  ▲
                        tool calls      ▼  │  results (new chunks get the next S# labels)
              search_textbook · get_page · list_chapters
   limits: 4 LLM calls (then canonical refusal), 1,500 passage words; trace in the response
```

**Pluggable LLM provider:** one interface, three backends:
- local open model via **Ollama** (free, slower on a laptop CPU: a small 3B–8B instruct model)
- a hosted API (OpenAI / Anthropic / Gemini), behind an env var
- a **fallback**: if the primary fails or times out, try the next one

---

## 3. Tech stack

| Layer | Choice | Why |
| --- | --- | --- |
| API | Python, **FastAPI**, Pydantic v2, SSE streaming | Async, typed, streams well |
| DB | **Postgres + pgvector** (HNSW index) + Postgres full-text search | One DB for vectors, keywords, logs |
| Embeddings | local `sentence-transformers`: `BAAI/bge-small-en-v1.5` | Runs on CPU, free, can be fine-tuned later |
| Reranker | local cross-encoder, e.g. `BAAI/bge-reranker-base` or `cross-encoder/ms-marco-MiniLM-L-6-v2` | Big quality gain for little cost |
| LLM | Ollama (local) + one hosted API, pluggable | Cost/latency/quality trade-offs |
| PDF parsing | PyMuPDF | Fast, keeps page numbers |
| Frontend | **Vue 3** (Composition API) + TypeScript + Pinia (Vite) | |
| Infra | Docker Compose locally, Neon (managed Postgres + pgvector); deploy on Azure or Render | Free tiers |
| Quality | pytest, ruff, GitHub Actions CI | |

---

## 4. Repo structure (target)

```
api/
  main.py               # FastAPI app, routers, lifespan (load models once)
  config.py             # settings from env (pydantic-settings)
  routes/ask.py         # /ask (SSE), /sources/{id}
  routes/admin.py       # /ingest, /eval/runs
  rag/
    pdf.py              # parse + clean pages
    ingest.py           # parse → chunk → embed → store
    chunking.py         # strategies: fixed, by heading, sentence-window
    retrieve.py         # vector, keyword, hybrid (RRF)
    rerank.py           # cross-encoder
    prompt.py           # prompt template with chunk ids
    generate.py         # provider interface + Ollama/API/fallback (+ tool calling)
    agent.py            # agent mode: bounded tool loop, stable S# labels, trace
    tools.py            # search_textbook, get_page, list_chapters (Pydantic-validated)
    guardrail.py        # in-scope check
    cache.py
  db/schema.sql
eval/
  golden.jsonl          # 100 hand-written Q/A pairs with source pages
  run_eval.py           # runs a config, writes eval/results/<run>.json
  metrics.py            # recall@k, MRR, faithfulness, correctness, citation accuracy
web/                    # Vue 3 + TypeScript app (Vite)
docker-compose.yml
```

---

## 5. Milestones

| # | Milestone | Done when | Status |
| --- | --- | --- | --- |
| 1 | **Setup:** repo, README, Docker Compose (Postgres + pgvector), FastAPI hello, CI (pytest + ruff) | DB reachable; CI green | ✅ |
| 2 | **Ingestion:** parse PDFs with page numbers, clean text, fixed-size chunking with overlap, store chunks | 1 book → N chunks in DB, each with book/chapter/page | ✅ 343 chunks |
| 3 | **Embeddings + vector search:** local embedding model, pgvector HNSW index, `/search` endpoint | Top-5 chunks for a question in < 300 ms | ✅ p50 92 ms, p95 146 ms |
| 4 | **Answer with citations:** prompt with chunk ids, LLM provider interface (Ollama first), citations mapped to pages, "I don't know" rule | Answers cite real pages; unanswerable Qs get "I don't know" | 🚧 Gemini works; Ollama pending |
| 5 | **Golden set:** **100** questions with expected answer + source page (60 direct, 20 multi-chunk, 20 unanswerable) | `eval/golden.jsonl` committed | ✅ 100 drafted, evidence machine-checked; human review pending |
| 6 | **Eval harness:** `run_eval.py` → recall@5, MRR, answer correctness (LLM-as-judge + hand-check 20), faithfulness, citation accuracy, latency p50/p95, cost/question | One command prints a results table and saves JSON | ✅ baseline: recall@5 0.881, correct 0.911 |
| 7 | **Hybrid search:** Postgres full-text + vector, merged with Reciprocal Rank Fusion | Eval shows hybrid vs vector-only | ✅ recall@5 0.881 → 0.900, MRR 0.862 → 0.903 |
| 8 | **Reranker:** cross-encoder over top-20 → top-5 | Eval shows with/without reranker; latency cost noted | ✅ no gain (0.900 → 0.894 / 0.900), +1.7 s / +12.9 s; off by default |
| 9 | **Experiments:** chunk size, overlap, top-k, 2 LLMs (local vs API) | `RESULTS.md` with the best config and why | 🚧 chunk size done (150×10 best for retrieval); answer-level run + local LLM pending |
| 10 | **Production features:** SSE streaming, cache, in-scope guardrail, per-step latency + token/cost logging, provider fallback, rate limit | Logs show each step's time; cached repeats < 50 ms | ✅ cache hit 3–9 ms; guardrail refusal 24 ms |
| 11 | **Vue UI:** chat view, streaming over SSE, clickable citations, sources panel, eval dashboard, Pinia store | Demo-able end to end | ✅ chat (SSE streaming, citation chips → sources panel), eval dashboard |
| 11b | **Agent mode:** LLM tool calling (search, page, chapters) in a bounded loop, compared with plain RAG on the golden set ([AGENT_PLAN.md](AGENT_PLAN.md)) | Eval shows agent vs RAG with latency and tokens | ✅ correct 0.938 → 0.988 (multi-page 0.800 → 0.950), 1.68 LLM calls, 1.9× tokens; opt-in |
| 12 | **Ship:** deploy, demo GIF, README (diagram, results, design decisions, limits, next steps) | Live link + README understandable in 60 s | |

**Stretch (after v1):** fine-tune the embedding model on the Q/A pairs and show recall@5 going up;
query rewriting; parent-child chunks; table/figure handling; multi-subject routing.

---

## 6. Evaluation design

**Golden set (100 Qs):** written by hand from the book. Each row:
`{"id", "question", "answer", "source_pages": [..], "type": "direct|multi|unanswerable"}`

| Metric | What it measures | How |
| --- | --- | --- |
| **Recall@5** | Did the right page appear in the top 5 chunks? | Retrieved pages (page_start..page_end) vs `source_pages` |
| **MRR** | How high the first correct chunk ranks | 1 / rank of first hit |
| **Answer correctness** | Is the answer right? | LLM-as-judge vs reference + hand-check 20 to measure judge agreement |
| **Faithfulness** | Is every claim supported by the retrieved chunks? | Judge checks claims against chunks |
| **Citation accuracy** | Do cited pages contain the answer? | Cited ids ⊂ relevant ids |
| **Refusal accuracy** | "I don't know" on the 20 unanswerable Qs | Count |
| **Latency p50/p95, cost/question** | Production readiness | From logs |

**Results table (only real numbers):**

| Config | Recall@5 | MRR | Correct | Faithful | p95 latency | Cost/Q |
| --- | --- | --- | --- | --- | --- | --- |
| Vector only, 300-word chunks | | | | | | |
| + Hybrid (RRF) | | | | | | |
| + Reranker | | | | | | |
| Best chunk size | | | | | | |
| Local LLM vs API LLM | | | | | | |

---

## 7. Design questions to answer with data
- Why hybrid search? When does keyword search beat vectors (names, formulas, exact terms)?
- How was chunk size chosen? Show the experiment.
- What does the cross-encoder reranker cost in latency, and what does it buy?
- How is hallucination detected? How reliable is the LLM judge (agreement with hand labels)?
- What happens when the answer isn't in the books?
- How would this scale to 10,000 books / 1,000 users? (index size, HNSW parameters, caching, async workers)
- Local model vs API: measured cost, latency and quality trade-offs.

## 8. Risks
| Risk | Fix |
| --- | --- |
| Local LLM too slow on laptop CPU | Small model for dev, API for demos; provider switch is one env var |
| PDF text is messy (headers, footers, broken lines) | Strip running headers/footers; tests on real page samples |
| Writing 100 golden Qs takes long | 20 per session; start with 30 and grow |
| Deployment cost | Free tiers (Neon, Render) or Azure credits; shut down when not demoing |
| Scope creep | Ship v1 (milestones 1–12) before any stretch goal |

---

## 9. Decisions log
- **Neon for dev DB** (Docker Compose also supported). Neon runs Postgres 18 + pgvector 0.8.
- **Chunk sizes are counted in words** (~1.3 tokens/word). `bge-small` reads at most 512 tokens,
  so chunks above ~380 words get truncated; larger-chunk experiments need a longer-context model.
- **Citations use printed book page numbers**, not PDF page indexes. Chunks may cross a page
  boundary and store `page_start`/`page_end`.
- **Front matter (`keph1ps.pdf`) is skipped**; appendices and answers are ingested.
- **Each chunk is tagged with its `chunk_config`** (e.g. `fixed-300-50`) so several chunkings
  coexist for experiments.
- **One DB round trip per search**: pooled autocommit connections with session settings applied
  once. Cut `/search` from ~300 ms to ~90 ms p50 against Neon Singapore.
- **LLM providers: Ollama (`llama3.2:3b`) then Gemini (`gemini-3.5-flash-lite`)**, tried in order.
  `gemini-2.5-flash` is closed to new API users. Both are called over plain HTTP (httpx), no SDKs.
- **Citations are `[S#]` labels** for the k sources in the prompt, mapped back to chapter/page;
  labels that point at no source are reported as `invalid_citations`.
- **Golden set drafted by LLM from the page text, then human-reviewed** (`reviewed` flag per row).
  Every answerable row carries a verbatim quote per source page; `python -m eval.golden` checks each
  quote is on its page. Unanswerable rows are mostly near-misses (Part II / Class 12 topics), each
  checked absent from the book's text.
- **Hybrid retrieval is the default**: vector top-20 + full-text top-20 (OR of the question's
  terms, `ts_rank_cd`), fused with RRF (k = 60) in Python; both queries go in one round trip via
  psycopg pipeline mode.
- **Reranking is off by default.** Neither MiniLM-L6 nor bge-reranker-base beat hybrid on recall@5;
  the remaining misses are mostly multi-page questions, which need decomposition or larger k.
- **Local Docker Postgres for evals**: the home router's DNS intermittently fails to resolve the Neon
  host, which aborted runs. Local is also faster (34 ms vs 89 ms p50 for hybrid search).
- **Guardrail threshold 0.52 (best vector cosine)**, from the golden set: it refuses clear
  off-topic questions without an LLM call and blocks no answerable question (lowest 0.553).
  Physics topics outside the book still go to the LLM, which refuses them (20/20).
- **Exact-match answer cache in Postgres**, keyed by the normalised question + every setting that
  changes the answer (retrieval, k, model, prompt hash).
- **Gemini free tier: 500 requests/day per model.** Full eval runs cost ~180 requests each; daily
  quota errors now fail fast instead of retrying.
- **Gemini only for now** (`LLM_PROVIDERS=gemini`): llama3.2:3b on this laptop takes 60–96 s per
  answer and ran out of memory next to Docker + the embedding model.
- **CPU-only torch** via the PyTorch CPU index, to keep CI installs small.
