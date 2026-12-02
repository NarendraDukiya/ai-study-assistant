import psycopg
from fastapi import APIRouter

from api.config import get_settings

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/health/db")
def health_db() -> dict[str, str]:
    """Checks that Postgres is reachable and the pgvector extension is installed."""
    try:
        with psycopg.connect(get_settings().database_url, connect_timeout=3) as conn:
            row = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
    except psycopg.OperationalError as exc:
        return {"status": "down", "detail": str(exc).splitlines()[0]}
    if row is None:
        return {"status": "error", "detail": "pgvector extension not installed"}
    return {"status": "ok", "pgvector": row[0]}
