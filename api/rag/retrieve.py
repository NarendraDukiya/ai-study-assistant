"""Retrieval over stored chunks: vector, keyword (Postgres full-text) and hybrid (RRF)."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import psycopg
from psycopg_pool import ConnectionPool

Mode = Literal["vector", "keyword", "hybrid"]


@dataclass
class Hit:
    chunk_id: int
    score: float  # higher is better; cosine (vector), ts_rank_cd (keyword) or RRF (hybrid)
    book: str
    chapter_no: int | None
    chapter_title: str
    page_start: int
    page_end: int
    text: str
    # Cosine similarity to the question, when the chunk came from vector search. Kept through
    # RRF fusion (whose `score` is a rank-based number), so the guardrail can still use it.
    cosine: float | None = None


_COLS = "d.book, d.chapter_no, d.chapter_title, c.page_start, c.page_end, c.text"

VECTOR_SQL = f"""
SELECT c.id, 1 - (c.embedding <=> %(q)s) AS score, {_COLS}
FROM chunks c
JOIN documents d ON d.id = c.document_id
WHERE c.chunk_config = %(config)s AND c.embedding IS NOT NULL
ORDER BY c.embedding <=> %(q)s
LIMIT %(k)s
"""

# OR the question's terms together: plainto_tsquery ANDs them, and a natural-language question
# rarely has every word in one chunk. ts_rank_cd then rewards chunks matching more terms.
KEYWORD_SQL = f"""
SELECT c.id, ts_rank_cd(c.tsv, q.query) AS score, {_COLS}
FROM chunks c
JOIN documents d ON d.id = c.document_id,
     (SELECT replace(plainto_tsquery('english', %(text)s)::text, ' & ', ' | ')::tsquery AS query) q
WHERE c.chunk_config = %(config)s AND c.tsv @@ q.query
ORDER BY score DESC
LIMIT %(k)s
"""


def vector_search(
    conn: psycopg.Connection, query_vec: np.ndarray, k: int, config: str
) -> list[Hit]:
    """Top-k chunks by cosine similarity, using the HNSW index.

    The chunk_config filter is applied after the index scan, so the connection should have
    `hnsw.iterative_scan` enabled (the API pool sets it) to always get k rows back.
    """
    rows = conn.execute(VECTOR_SQL, {"q": query_vec, "k": k, "config": config}).fetchall()
    return [_vector_hit(row) for row in rows]


def _vector_hit(row) -> Hit:
    h = Hit(*row)
    h.cosine = h.score
    return h


def keyword_search(conn: psycopg.Connection, text: str, k: int, config: str) -> list[Hit]:
    rows = conn.execute(KEYWORD_SQL, {"text": text, "k": k, "config": config}).fetchall()
    return [Hit(*row) for row in rows]


def rrf_fuse(rankings: Sequence[Sequence[Hit]], k: int, rrf_k: int = 60) -> list[Hit]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (rrf_k + rank of d).

    Uses only ranks, so cosine similarities and ts_rank values (different scales) never have to
    be compared. rrf_k = 60 is the constant from the original paper (Cormack et al., 2009).
    """
    scores: dict[int, float] = {}
    first_seen: dict[int, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            seen = first_seen.setdefault(hit.chunk_id, hit)
            if seen.cosine is None and hit.cosine is not None:
                first_seen[hit.chunk_id] = hit
    best = sorted(scores, key=lambda cid: scores[cid], reverse=True)[:k]
    return [replace(first_seen[cid], score=scores[cid]) for cid in best]


def hybrid_search(
    conn: psycopg.Connection,
    text: str,
    query_vec: np.ndarray,
    k: int,
    config: str,
    candidates: int = 20,
    rrf_k: int = 60,
) -> list[Hit]:
    """Vector top-N and keyword top-N, merged with RRF. Both queries go in one round trip."""
    with conn.pipeline():
        vcur = conn.execute(VECTOR_SQL, {"q": query_vec, "k": candidates, "config": config})
        kcur = conn.execute(KEYWORD_SQL, {"text": text, "k": candidates, "config": config})
    vector = [_vector_hit(row) for row in vcur.fetchall()]
    keyword = [Hit(*row) for row in kcur.fetchall()]
    return rrf_fuse([vector, keyword], k, rrf_k)


def search(
    conn: psycopg.Connection,
    mode: Mode,
    text: str,
    query_vec: np.ndarray,
    k: int,
    config: str,
    candidates: int = 20,
) -> list[Hit]:
    if mode == "vector":
        return vector_search(conn, query_vec, k, config)
    if mode == "keyword":
        return keyword_search(conn, text, k, config)
    if mode == "hybrid":
        return hybrid_search(conn, text, query_vec, k, config, candidates)
    raise ValueError(f"unknown retrieval mode: {mode}")


def search_pool(
    pool: ConnectionPool,
    mode: Mode,
    text: str,
    query_vec: np.ndarray,
    k: int,
    config: str,
    candidates: int = 20,
) -> list[Hit]:
    """search() on a pooled connection, held only for the query.

    Retries once on OperationalError: a pooled connection the server already closed (Neon drops
    idle ones) fails on first use, and the pool discards it.
    """
    try:
        with pool.connection() as conn:
            return search(conn, mode, text, query_vec, k, config, candidates)
    except psycopg.OperationalError:
        with pool.connection() as conn:
            return search(conn, mode, text, query_vec, k, config, candidates)
