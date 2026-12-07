"""Connection pool shared by the API. Opened in the app lifespan, closed on shutdown.

Each request should cost one network round trip: the DB may be far away (Neon in Singapore is
50-150 ms per round trip from India), so session settings are applied once per connection and
connections run in autocommit mode (no BEGIN/COMMIT around read-only queries).
"""

import logging
from functools import lru_cache
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from api.config import get_settings

SCHEMA = Path(__file__).resolve().parent / "schema.sql"
log = logging.getLogger(__name__)


def apply_schema(conn: psycopg.Connection) -> None:
    """Create/upgrade tables. Every statement is idempotent (IF NOT EXISTS)."""
    conn.execute(SCHEMA.read_text(encoding="utf-8"))


def ensure_schema(pool: ConnectionPool) -> None:
    """At API startup; a DB that is down must not stop the API from starting."""
    try:
        with pool.connection(timeout=10) as conn:
            apply_schema(conn)
    except Exception as exc:  # noqa: BLE001
        from api.debug import no_catch

        if no_catch():
            raise
        log.warning("could not apply schema at startup: %s", exc)


def _configure(conn: psycopg.Connection) -> None:
    register_vector(conn)
    # pgvector >= 0.8: when a WHERE filter drops rows after the HNSW scan, keep scanning until
    # LIMIT rows are found instead of returning fewer.
    conn.execute("SET hnsw.iterative_scan = strict_order")


@lru_cache
def get_pool() -> ConnectionPool:
    return ConnectionPool(
        get_settings().database_url,
        min_size=1,
        max_size=5,
        kwargs={"autocommit": True},
        configure=_configure,
        # Neon suspends idle computes after ~5 min, dropping connections. Recycle idle ones
        # before that rather than health-checking each checkout (an extra round trip).
        max_idle=120,
        open=False,
    )
