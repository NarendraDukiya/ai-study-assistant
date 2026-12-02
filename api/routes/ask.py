"""/ask (one JSON response) and /ask/stream (Server-Sent Events).

Request flow: rate limit -> answer cache -> embed + retrieve -> guardrail -> LLM -> citations
-> cache + request log. Both endpoints share everything except how the LLM text is delivered.
"""

import json
import time
from collections.abc import Iterator
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from api.config import Settings, get_settings
from api.db import get_pool
from api.rag.answer import Answer, Prepared, finish, prepare
from api.rag.cache import cache_get, cache_key, cache_put, log_request
from api.rag.embed import get_embedder
from api.rag.generate import FallbackProvider, LLMError, LLMResult, build_provider
from api.rag.pipeline import retrieve as run_retrieval
from api.rag.prompt import SYSTEM_PROMPT, format_chapter, format_pages
from api.rag.retrieve import Hit, Mode
from api.ratelimit import rate_limit

router = APIRouter(tags=["ask"])


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    k: int | None = Field(None, ge=1, le=20)  # None = settings.top_k
    provider: Literal["ollama", "gemini"] | None = None  # None = configured fallback chain
    mode: Mode | None = None  # None = settings.retrieval_mode
    rerank: bool | None = None  # None = settings.rerank
    use_cache: bool = True


class CitationOut(BaseModel):
    label: str
    chunk_id: int
    chapter: str
    pages: str


class SourceOut(BaseModel):
    label: str
    chunk_id: int
    score: float
    chapter: str
    pages: str
    text: str


class AskResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    guardrail: str | None
    cached: bool
    citations: list[CitationOut]
    invalid_citations: list[str]
    sources: list[SourceOut]
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    timings_ms: dict[str, float]
    provider_errors: list[str]


def sources_out(hits: list[Hit]) -> list[SourceOut]:
    return [
        SourceOut(
            label=f"S{i}",
            chunk_id=h.chunk_id,
            score=round(h.score, 4),
            chapter=format_chapter(h),
            pages=format_pages(h.page_start, h.page_end),
            text=h.text,
        )
        for i, h in enumerate(hits, start=1)
    ]


def to_response(a: Answer) -> AskResponse:
    return AskResponse(
        question=a.question,
        answer=a.text,
        refused=a.refused,
        guardrail=a.guardrail,
        cached=False,
        citations=[CitationOut(**vars(c)) for c in a.citations],
        invalid_citations=a.invalid_citations,
        sources=sources_out(a.hits),
        provider=a.provider,
        model=a.model,
        input_tokens=a.input_tokens,
        output_tokens=a.output_tokens,
        cost_usd=round(a.cost_usd, 6),
        timings_ms=a.timings_ms,
        provider_errors=a.provider_errors,
    )


class Context:
    """Everything one request needs, resolved from the request and settings."""

    def __init__(self, req: AskRequest, settings: Settings) -> None:
        self.req, self.settings = req, settings
        self.k = req.k or settings.top_k
        self.mode = req.mode or settings.retrieval_mode
        self.rerank = settings.rerank if req.rerank is None else req.rerank
        try:
            self.llm: FallbackProvider = build_provider(settings, only=req.provider)
        except LLMError as exc:
            raise HTTPException(503, str(exc)) from exc
        llm_id = [f"{p.name}:{getattr(p, 'model', '')}" for p in self.llm.providers]
        self.key = cache_key(
            req.question, settings, mode=self.mode, rerank=self.rerank, k=self.k, llm=llm_id
        )

    def cached(self) -> AskResponse | None:
        if not (self.settings.cache_enabled and self.req.use_cache):
            return None
        t0 = time.perf_counter()
        hit = cache_get(get_pool(), self.key)
        if hit is None:
            return None
        resp = AskResponse.model_validate(hit)
        resp.cached = True
        resp.question = self.req.question
        resp.timings_ms = {"cache": round((time.perf_counter() - t0) * 1000, 1)}
        resp.cost_usd = 0.0
        return resp

    def prepare(self) -> Prepared:
        def retrieve(qvec):
            return run_retrieval(
                get_pool(), self.settings, self.req.question, qvec, self.k, self.mode, self.rerank
            )

        return prepare(
            self.req.question, get_embedder(), retrieve, self.settings.guardrail_min_cosine
        )

    def store(self, resp: AskResponse, endpoint: str, a: Answer | None = None) -> None:
        pool = get_pool()
        if a is not None and self.settings.cache_enabled and not a.provider_errors:
            cache_put(pool, self.key, resp.model_dump())
        if self.settings.log_requests:
            log_request(
                pool,
                endpoint,
                self.req.question,
                cached=resp.cached,
                refused=resp.refused,
                guardrail=resp.guardrail,
                provider=resp.provider,
                model=resp.model,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                cost_usd=resp.cost_usd,
                timings_ms=resp.timings_ms,
                retrieved_chunk_ids=[s.chunk_id for s in resp.sources],
                cited_chunk_ids=[c.chunk_id for c in resp.citations],
            )

    def log_error(self, endpoint: str, error: str) -> None:
        if self.settings.log_requests:
            log_request(get_pool(), endpoint, self.req.question, error=error[:1000])


@router.post("/ask", response_model=AskResponse, dependencies=[Depends(rate_limit)])
def ask(req: AskRequest) -> AskResponse:
    ctx = Context(req, get_settings())
    if (resp := ctx.cached()) is not None:
        ctx.store(resp, "/ask")
        return resp

    p = ctx.prepare()
    try:
        if p.blocked:
            a = finish(p, None)
        else:
            t = time.perf_counter()
            result = ctx.llm.generate(SYSTEM_PROMPT, p.user_prompt)
            a = finish(p, result, (time.perf_counter() - t) * 1000)
    except LLMError as exc:
        ctx.log_error("/ask", str(exc))
        raise HTTPException(503, str(exc)) from exc

    resp = to_response(a)
    ctx.store(resp, "/ask", a)
    return resp


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/ask/stream", dependencies=[Depends(rate_limit)])
def ask_stream(req: AskRequest) -> StreamingResponse:
    """Server-Sent Events: `sources` (after retrieval), `token`* (answer text as it is
    generated), then `done` (the full AskResponse, with parsed citations) or `error`."""
    ctx = Context(req, get_settings())

    def events() -> Iterator[str]:
        if (resp := ctx.cached()) is not None:
            yield sse("sources", [s.model_dump() for s in resp.sources])
            yield sse("token", {"text": resp.answer})
            yield sse("done", resp.model_dump())
            ctx.store(resp, "/ask/stream")
            return

        p = ctx.prepare()
        yield sse("sources", [s.model_dump() for s in sources_out(p.hits)])
        if p.blocked:
            a = finish(p, None)
        else:
            t = time.perf_counter()
            result: LLMResult | None = None
            try:
                for item in ctx.llm.stream(SYSTEM_PROMPT, p.user_prompt):
                    if isinstance(item, LLMResult):
                        result = item
                    else:
                        yield sse("token", {"text": item})
            except LLMError as exc:
                ctx.log_error("/ask/stream", str(exc))
                yield sse("error", {"detail": str(exc)})
                return
            a = finish(p, result, (time.perf_counter() - t) * 1000)
        resp = to_response(a)
        yield sse("done", resp.model_dump())  # `answer` here is final (canonical refusal text)
        ctx.store(resp, "/ask/stream", a)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
