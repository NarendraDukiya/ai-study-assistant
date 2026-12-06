"""Run the golden set through the pipeline and score it.

    uv run python -m eval.run_eval --name vector-baseline --retrieval-only   # seconds, no LLM
    uv run python -m eval.run_eval --name vector-baseline                    # + answers + judge
    uv run python -m eval.run_eval --name smoke --limit 10                   # first 10 questions
    uv run python -m eval.run_eval --name agent-v1 --provider gemini --agent # agent mode (tools)
    uv run python -m eval.run_eval --name agent-v1 ... --resume eval/results/<file>.json

A free Gemini model allows ~500 requests a day. A run stops (and saves what it has) at the
first daily-quota error; --resume continues it later, re-running only unfinished questions.
--judge-model puts the judge on another model, which has its own quota.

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
from api.rag.agent import answer_with_agent
from api.rag.answer import answer_question
from api.rag.embed import get_embedder
from api.rag.generate import GeminiProvider, LLMError, build_provider
from api.rag.pipeline import retrieve as run_retrieval
from api.rag.retrieve import Hit
from api.rag.tools import Toolbox, fetch_chapters, fetch_page
from eval.golden import GoldenItem, load_golden
from eval.judge import judge_answer
from eval.metrics import citation_precision, mean, percentile, recall_at_k, reciprocal_rank

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RETRIEVE_K = 10  # retrieved for recall@10 / MRR; the LLM gets the top `k`


def pages(h: Hit) -> tuple[int, int]:
    return (h.page_start, h.page_end)


def make_toolbox(args, embedder) -> Toolbox:
    s = get_settings()

    def search(query: str, k: int) -> list[Hit]:
        qvec = embedder.embed_query(query)
        return run_retrieval(get_pool(), s, query, qvec, k, args.mode, args.rerank)

    return Toolbox(
        search=search,
        page=lambda page: fetch_page(get_pool(), s.chunk_config, page),
        chapters=lambda: fetch_chapters(get_pool(), s.chunk_config),
    )


def run_item(item: GoldenItem, args, embedder, llm, judge, toolbox=None) -> dict:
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
            if args.agent:
                a = answer_with_agent(
                    item.question,
                    embedder,
                    retrieve,
                    llm,
                    toolbox,
                    max_steps=s.agent_max_steps,
                    max_tool_words=s.agent_max_tool_words,
                )
            else:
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
            "context_chunks": len(a.hits),
            "context_words": sum(len(h.text.split()) for h in a.hits),
        }
        if args.agent:
            row |= {
                "llm_calls": a.llm_calls,
                "step_limit_hit": a.step_limit_hit,
                # The automatic first search (llm_call 0) is not a tool call the model chose.
                "tool_calls": sum(st.llm_call > 0 for st in a.steps),
                "invalid_tool_calls": sum(st.llm_call > 0 and bool(st.error) for st in a.steps),
                "steps": [
                    {"tool": st.tool, "args": st.args, "labels": st.labels, "error": st.error}
                    for st in a.steps
                ],
            }
        if item.type != "unanswerable":
            # Evidence recall: source pages covered by ALL the text the LLM was given (top-k
            # for plain RAG; everything the agent gathered), so both modes are comparable.
            given = [pages(h) for h in a.hits]
            row["evidence_recall"] = (
                recall_at_k(given, item.source_pages, len(given)) if given else 0.0
            )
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
    row.setdefault("context_words", sum(len(h.text.split()) for h in retrieved[: args.k]))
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

    def correctness_of(rows_: list[dict]) -> float:
        # A refused answerable question counts as incorrect for correctness.
        vals = [
            score[r["judge"]["correctness"]]
            for r in rows_
            if r.get("judge", {}).get("correctness") not in (None, "error")
        ]
        return mean(vals + [0.0 for r in rows_ if r.get("refused")])

    correctness = [score[j["correctness"]] for j in judged] + [0.0 for r in ans if r.get("refused")]
    s |= {
        "correctness": mean(correctness),
        "correctness_direct": correctness_of(by("direct")),
        "correctness_multi": correctness_of(by("multi")),
        "evidence_recall": mean([r.get("evidence_recall") for r in ans]),
        "evidence_recall_direct": mean([r.get("evidence_recall") for r in by("direct")]),
        "evidence_recall_multi": mean([r.get("evidence_recall") for r in by("multi")]),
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
        "tokens_out_per_q": mean([r.get("output_tokens") for r in rows if "output_tokens" in r]),
    }
    agent = [r for r in rows if "llm_calls" in r]
    if agent:
        calls = sum(r["tool_calls"] for r in agent)
        s |= {
            "llm_calls_per_q": mean([r["llm_calls"] for r in agent]),
            "tool_calls_per_q": mean([r["tool_calls"] for r in agent]),
            "tool_calls_per_q_multi": mean(
                [r["tool_calls"] for r in agent if r["type"] == "multi"]
            ),
            "invalid_tool_call_rate": (
                sum(r["invalid_tool_calls"] for r in agent) / calls if calls else 0.0
            ),
            "step_limit_rate": mean([1.0 if r["step_limit_hit"] else 0.0 for r in agent]),
        }
    return s


def finished(row: dict, judged: bool) -> bool:
    """Done for --resume: no error, and judged if the run uses a judge and the row needs one."""
    if "error" in row:
        return False
    return not judged or "judge" not in row or row["judge"].get("correctness") != "error"


def daily_quota_hit(row: dict) -> bool:
    text = row.get("error", "") + row.get("judge", {}).get("reason", "")
    return "PerDay" in text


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
    ap.add_argument("--agent", action="store_true", help="agent mode: the LLM can call tools")
    ap.add_argument("--judge-model", help="Gemini model for the judge (default: GEMINI_MODEL)")
    ap.add_argument("--resume", type=Path, help="earlier result file to continue")
    args = ap.parse_args()
    if args.agent and args.retrieval_only:
        raise SystemExit("--agent needs answers; drop --retrieval-only")

    s = get_settings()
    items = load_golden()
    if args.ids:
        items = [i for i in items if i.id in set(args.ids)]
    if args.limit:
        items = items[: args.limit]

    llm = judge = None
    if not args.retrieval_only:
        only = args.provider or (s.agent_provider if args.agent else None) or None
        llm = build_provider(s, only=only)
        if not args.no_judge:
            if not s.gemini_api_key:
                raise SystemExit("the judge needs GEMINI_API_KEY (or pass --no-judge)")
            judge_model = args.judge_model or s.gemini_model
            judge = GeminiProvider(s.gemini_api_key, judge_model, s.llm_timeout_s, 0.0)

    done: dict[str, dict] = {}
    prev_duration = 0.0
    if args.resume:
        prev = json.loads(args.resume.read_text(encoding="utf-8"))
        prev_duration = prev["config"].get("duration_s", 0.0)
        done = {r["id"]: r for r in prev["items"] if finished(r, judge is not None)}
        print(f"resuming: {len(done)} of {len(prev['items'])} questions already done")

    embedder = get_embedder()
    toolbox = make_toolbox(args, embedder) if args.agent else None
    pool = get_pool()
    pool.open(wait=True, timeout=60)

    rows = []
    t_start = time.perf_counter()
    for n, item in enumerate(items, start=1):
        if item.id in done:
            rows.append(done[item.id])
            continue
        try:
            row = run_item(item, args, embedder, llm, judge, toolbox)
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
        if daily_quota_hit(row):
            print("daily quota used up: stopping. Continue later with --resume <saved file>.")
            rows += [
                {"id": i.id, "type": i.type, "question": i.question, "error": "not run (quota)"}
                for i in items[n:]
            ]
            break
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
        "agent": args.agent,
        "agent_max_steps": s.agent_max_steps if args.agent else None,
        "agent_max_tool_words": s.agent_max_tool_words if args.agent else None,
        "llm": None if args.retrieval_only else [p.name for p in llm.providers],
        "llm_model": rows[0].get("model") if rows else None,
        "judge_model": judge.model if judge else None,
        "golden_items": len(items),
        "duration_s": round(time.perf_counter() - t_start + prev_duration, 1),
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
