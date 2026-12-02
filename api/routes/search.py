import time

from fastapi import APIRouter, Query
from pydantic import BaseModel

from api.config import get_settings
from api.db import get_pool
from api.rag.embed import get_embedder
from api.rag.pipeline import retrieve
from api.rag.prompt import format_chapter, format_pages
from api.rag.retrieve import Mode

router = APIRouter(tags=["search"])


class SearchHit(BaseModel):
    chunk_id: int
    score: float
    book: str
    chapter: str
    pages: str  # "82" or "82-83", printed book pages
    text: str


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHit]
    timings_ms: dict[str, float]


@router.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(..., min_length=2, max_length=500),
    k: int = Query(5, ge=1, le=50),
    mode: Mode | None = None,
    rerank: bool | None = None,
) -> SearchResponse:
    t0 = time.perf_counter()
    qvec = get_embedder().embed_query(q)
    t1 = time.perf_counter()
    steps: dict[str, float] = {}
    hits = retrieve(get_pool(), get_settings(), q, qvec, k, mode, rerank, steps)
    t2 = time.perf_counter()

    return SearchResponse(
        query=q,
        hits=[
            SearchHit(
                chunk_id=h.chunk_id,
                score=round(h.score, 4),
                book=h.book,
                chapter=format_chapter(h),
                pages=format_pages(h.page_start, h.page_end),
                text=h.text,
            )
            for h in hits
        ],
        timings_ms={
            "embed": round((t1 - t0) * 1000, 1),
            **steps,
            "total": round((t2 - t0) * 1000, 1),
        },
    )
