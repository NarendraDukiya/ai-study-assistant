"""Retrieval as the API and eval use it: hybrid/vector/keyword search, then optional reranking."""

import logging
import time

import numpy as np
from psycopg_pool import ConnectionPool

from api.config import Settings
from api.rag.retrieve import Hit, Mode, search_pool

log = logging.getLogger(__name__)


def retrieve(
    pool: ConnectionPool,
    settings: Settings,
    text: str,
    query_vec: np.ndarray,
    k: int,
    mode: Mode | None = None,
    rerank: bool | None = None,
    timings: dict[str, float] | None = None,
) -> list[Hit]:
    """Top-k chunks. With reranking, search fetches max(k, rerank_candidates) candidates and the
    cross-encoder picks the best k. Step times (ms) are added to `timings` if given."""
    mode = mode or settings.retrieval_mode
    rerank = settings.rerank if rerank is None else rerank
    n = max(k, settings.rerank_candidates) if rerank else k

    t0 = time.perf_counter()
    hits = search_pool(
        pool, mode, text, query_vec, n, settings.chunk_config, settings.retrieval_candidates
    )
    t1 = time.perf_counter()
    if rerank:
        from api.rag.rerank import get_reranker

        hits = get_reranker().rerank(text, hits, k)
    t2 = time.perf_counter()

    log.debug(
        "retrieve  mode=%s chunks=%s k=%d candidates/method=%d rerank=%s  query=%r"
        "  -> %d hits  search %.0f ms%s",
        mode,
        settings.chunk_config,
        k,
        settings.retrieval_candidates,
        rerank,
        text,
        len(hits),
        (t1 - t0) * 1000,
        f", rerank {(t2 - t1) * 1000:.0f} ms" if rerank else "",
    )
    if timings is not None:
        timings["search"] = round((t1 - t0) * 1000, 1)
        if rerank:
            timings["rerank"] = round((t2 - t1) * 1000, 1)
    return hits
