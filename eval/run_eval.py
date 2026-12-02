"""Run the golden set through the pipeline and score it.

    uv run python -m eval.run_eval --name vector-baseline --retrieval-only   # seconds, no LLM
    uv run python -m eval.run_eval --name vector-baseline                    # + answers + judge
    uv run python -m eval.run_eval --name smoke --limit 10                   # first 10 questions

Writes eval/results/<timestamp>_<name>.json (config, summary, one row per question) and prints
a summary table.
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import psycopg
from psycopg_pool import PoolTimeout

from api.config import get_settings
from api.db import get_pool
from api.rag.answer import answer_question
from api.rag.embed import get_embedder
from api.rag.generate import GeminiProvider, LLMError, build_provider
from api.rag.pipeline import retrieve as run_retrieval
from api.rag.retrieve import Hit
from eval.golden import GoldenItem, load_golden
from eval.judge import judge_answer
from eval.metrics import citation_precision, mean, percentile, recall_at_k, reciprocal_rank

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RETRIEVE_K = 10  # retrieved for recall@10 / MRR; the LLM gets the top `k`


def pages(h: Hit) -> tuple[int, int]:
    return (h.page_start, h.page_end)


def run_item(item: GoldenItem, args, embedder, llm, judge) -> dict:
    s = get_settings()
    retrieved: list[Hit] = []

    def retrieve(qvec):
        retrieved.extend(
            run_retrieval(get_pool(), s, item.question, qvec, RETRIEVE_K, args.mode, args.rerank)
        )
        return retrieved[: args.k]

    row: dict = {"id": item.id, "type": item.type, "question": item.question}

    if args.retrieval_only:
        t0 = time.perf_counter()
        retrieve(embedder.embed_query(item.question))
        row["timings_ms"] = {"total": round((time.perf_counter() - t0) * 1000, 1)}
    else:
        try:
            a = answer_question(item.question, embedder, retrieve, llm)
        except LLMError as exc:
            row["error"] = str(exc)[:300]
            return row
        row |= {
            "answer": a.text,
            "refused": a.refused,
            "cited_pages": [c.pages for c in a.citations],
            "invalid_citations": a.invalid_citations,
            "provider": a.provider,
            "model": a.model,
            "input_tokens": a.input_tokens,
            "output_tokens": a.output_tokens,
            "cost_usd": a.cost_usd,
            "timings_ms": a.timings_ms,
        }
        if item.type != "unanswerable":
            cited = [
                (h.page_start, h.page_end)
                for h in a.hits
                if h.chunk_id in {c.chunk_id for c in a.citations}
            ]
            row["citation_precision"] = citation_precision(cited, item.source_pages)
            if not a.refused and judge is not None:
                v = judge_answer(
                    judge, item.question, item.answer, [h.text for h in a.hits], a.text
                )
                row["judge"] = {
                    "correctness": v.correctness,
                    "faithful": v.faithful,
                    "reason": v.reason,
                }

    row["retrieved_pages"] = [list(pages(h)) for h in retrieved]
    row["top1_score"] = round(retrieved[0].score, 4) if retrieved else None
    row["context_words"] = sum(len(h.text.split()) for h in retrieved[: args.k])
    if item.type != "unanswerable":
        chunks = [pages(h) for h in retrieved]
        row["recall@5"] = recall_at_k(chunks, item.source_pages, 5)
        row["recall@10"] = recall_at_k(chunks, item.source_pages, 10)
        row["rr"] = reciprocal_rank(chunks, item.source_pages)
    return row


def summarize(rows: list[dict], retrieval_only: bool) -> dict:
    ans = [r for r in rows if r["type"] != "unanswerable" and "error" not in r]
    una = [r for r in rows if r["type"] == "unanswerable" and "error" not in r]
    by = lambda t: [r for r in ans if r["type"] == t]  # noqa: E731
    total_ms = [r["timings_ms"]["total"] for r in rows if "timings_ms" in r]
    s: dict = {
        "n": len(rows),
        "errors": sum("error" in r for r in rows),
        "recall@5": mean([r["recall@5"] for r in ans]),
        "recall@10": mean([r["recall@10"] for r in ans]),
        "mrr@10": mean([r["rr"] for r in ans]),
        "recall@5_direct": mean([r["recall@5"] for r in by("direct")]),
        "recall@5_multi": mean([r["recall@5"] for r in by("multi")]),
        "top1_score_answerable": mean([r["top1_score"] for r in ans]),
        "top1_score_unanswerable": mean([r["top1_score"] for r in una]),
        "context_words": mean([r.get("context_words") for r in rows if "error" not in r]),
        "latency_p50_ms": percentile(total_ms, 50),
        "latency_p95_ms": percentile(total_ms, 95),
    }
    if retrieval_only:
        return s
    judged = [
        r["judge"] for r in ans if r.get("judge", {}).get("correctness") not in (None, "error")
    ]
    score = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
    # A refused answerable question counts as incorrect for correctness.
    correctness = [score[j["correctness"]] for j in judged] + [0.0 for r in ans if r.get("refused")]
    s |= {
        "correctness": mean(correctness),
        "correct_rate": mean(
            [1.0 if j["correctness"] == "correct" else 0.0 for j in judged]
            + [0.0 for r in ans if r.get("refused")]
        ),
        "faithfulness": mean([1.0 if j["faithful"] else 0.0 for j in judged]),
        "judge_errors": sum(r.get("judge", {}).get("correctness") == "error" for r in ans),
        "citation_precision": mean([r.get("citation_precision") for r in ans]),
        "invalid_citations": sum(len(r.get("invalid_citations", [])) for r in rows),
        "false_refusal_rate": mean([1.0 if r.get("refused") else 0.0 for r in ans]),
        "refusal_accuracy": mean([1.0 if r.get("refused") else 0.0 for r in una]),
        "llm_p50_ms": percentile([r["timings_ms"]["llm"] for r in rows if "timings_ms" in r], 50),
        "cost_per_q_usd": mean([r.get("cost_usd") for r in rows if "cost_usd" in r]),
        "tokens_in_per_q": mean([r.get("input_tokens") for r in rows if "input_tokens" in r]),
    }
    return s


def fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.3f}" if v < 10 else f"{v:.0f}"
    return str(v)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--name", required=True, help="run name, e.g. vector-baseline")
    ap.add_argument("--retrieval-only", action="store_true", help="skip LLM answers and judge")
    ap.add_argument("--provider", choices=["ollama", "gemini"], help="default: fallback chain")
    ap.add_argument("--no-judge", action="store_true", help="answers, but no LLM judge")
    ap.add_argument(
        "--mode", choices=["vector", "keyword", "hybrid"], default=get_settings().retrieval_mode
    )
    ap.add_argument(
        "--rerank", action=argparse.BooleanOptionalAction, default=get_settings().rerank
    )
    ap.add_argument("--k", type=int, default=get_settings().top_k, help="chunks given to the LLM")
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--ids", nargs="*", help="only these ids, e.g. q001 q081")
    args = ap.parse_args()

    s = get_settings()
    items = load_golden()
    if args.ids:
        items = [i for i in items if i.id in set(args.ids)]
    if args.limit:
        items = items[: args.limit]

    llm = judge = None
    if not args.retrieval_only:
        llm = build_provider(s, only=args.provider)
        if not args.no_judge:
            if not s.gemini_api_key:
                raise SystemExit("the judge needs GEMINI_API_KEY (or pass --no-judge)")
            judge = GeminiProvider(s.gemini_api_key, s.gemini_model, s.llm_timeout_s, 0.0)

    embedder = get_embedder()
    pool = get_pool()
    pool.open(wait=True, timeout=60)

    rows = []
    t_start = time.perf_counter()
    for n, item in enumerate(items, start=1):
        try:
            row = run_item(item, args, embedder, llm, judge)
        except (psycopg.OperationalError, PoolTimeout) as exc:
            # Network/DB failure on this question: record it and keep going.
            row = {
                "id": item.id,
                "type": item.type,
                "question": item.question,
                "error": f"db: {exc}"[:300],
            }
        rows.append(row)
        status = (
            row.get("error")
            or row.get("judge", {}).get("correctness")
            or ("refused" if row.get("refused") else f"r@5={row.get('recall@5', '-')}")
        )
        print(f"[{n:3}/{len(items)}] {item.id} {item.type:12} {str(status)[:60]}", flush=True)
    pool.close()

    summary = summarize(rows, args.retrieval_only)
    config = {
        "retrieval": args.mode,
        "rerank": s.reranker_model if args.rerank else None,
        "candidates": s.retrieval_candidates if args.mode == "hybrid" else None,
        "chunk_config": s.chunk_config,
        "k_retrieved": RETRIEVE_K,
        "embedding_model": s.embedding_model,
        "k": args.k,
        "llm": None if args.retrieval_only else [p.name for p in llm.providers],
        "llm_model": rows[0].get("model") if rows else None,
        "judge_model": s.gemini_model if judge else None,
        "golden_items": len(items),
        "duration_s": round(time.perf_counter() - t_start, 1),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{args.name}.json"
    out.write_text(
        json.dumps(
            {"run": args.name, "config": config, "summary": summary, "items": rows},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n== {args.name} ({config['duration_s']} s) ==")
    for k, v in summary.items():
        print(f"  {k:26} {fmt(v)}")
    print(f"saved {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")


if __name__ == "__main__":
    main()
