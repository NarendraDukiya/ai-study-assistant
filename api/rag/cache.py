"""Answer cache and request log, both in Postgres.

Neither may break answering: database errors here are logged and swallowed.
"""

import hashlib
import json
import logging
import re

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from api.config import Settings
from api.debug import no_catch
from api.rag.prompt import SYSTEM_PROMPT

log = logging.getLogger(__name__)


def normalize_question(q: str) -> str:
    q = re.sub(r"\s+", " ", q.strip().lower())
    return q.rstrip("?.! ")


def cache_key(question: str, settings: Settings, **params) -> str:
    """Hash of the question plus every setting that changes the answer."""
    parts = {
        "q": normalize_question(question),
        "chunk_config": settings.chunk_config,
        "embedding_model": settings.embedding_model,
        "guardrail": settings.guardrail_min_cosine,
        "prompt": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:12],
        **params,  # mode, rerank, k, providers/model...
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def cache_get(pool: ConnectionPool, key: str) -> dict | None:
    try:
        with pool.connection() as conn:
            row = conn.execute(
                "UPDATE answer_cache SET hits = hits + 1 WHERE key = %s RETURNING response",
                (key,),
            ).fetchone()
        log.debug("cache %s  key=%s", "HIT" if row else "miss", key[:12])
        return row[0] if row else None
    except Exception as exc:  # noqa: BLE001 - cache must never break answering
        if no_catch():
            raise
        log.warning("cache read failed: %s", exc)
        return None


def cache_put(pool: ConnectionPool, key: str, response: dict) -> None:
    try:
        with pool.connection() as conn:
            conn.execute(
                """INSERT INTO answer_cache (key, response) VALUES (%s, %s)
                   ON CONFLICT (key) DO UPDATE SET response = EXCLUDED.response""",
                (key, Jsonb(response)),
            )
        log.debug("cache stored  key=%s", key[:12])
    except Exception as exc:  # noqa: BLE001
        if no_catch():
            raise
        log.warning("cache write failed: %s", exc)


def log_request(pool: ConnectionPool, endpoint: str, question: str, **fields) -> None:
    cols = ["endpoint", "question", *fields]
    values = [
        endpoint,
        question,
        *(Jsonb(v) if isinstance(v, dict) else v for v in fields.values()),
    ]
    sql = f"INSERT INTO request_log ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))})"
    try:
        with pool.connection() as conn:
            conn.execute(sql, values)
        log.debug("request_log row written  endpoint=%s error=%s", endpoint, fields.get("error"))
    except Exception as exc:  # noqa: BLE001
        if no_catch():
            raise
        log.warning("request log write failed: %s", exc)
