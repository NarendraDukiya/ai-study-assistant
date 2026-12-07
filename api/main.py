import contextlib
import json
import logging
import threading
import time
import traceback
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from api.config import get_settings
from api.db import ensure_schema, get_pool
from api.debug import no_catch, request_id, setup_logging, tracing
from api.routes import admin, ask, health, search

setup_logging()
log = logging.getLogger(__name__)


def _warm_ollama(settings) -> None:
    """Background: load the local model so the first question doesn't pay for it."""
    from api.rag.generate import LLMError, OllamaProvider
    from api.rag.prompt import SYSTEM_PROMPT

    p = OllamaProvider(
        settings.ollama_url,
        settings.ollama_model,
        settings.llm_timeout_s,
        settings.llm_temperature,
        settings.ollama_keep_alive,
        settings.ollama_num_ctx,
    )
    try:
        p.warmup(SYSTEM_PROMPT)
        log.info("ollama warm: %s", settings.ollama_model)
    except LLMError as exc:
        if no_catch():
            log.error("ollama warm-up failed:\n%s", traceback.format_exc())
            return  # a background thread: raising would only kill the thread
        log.warning("%s (answers will fall back if Ollama stays down)", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    pool = get_pool()
    pool.open()  # connects in the background; a DB outage doesn't block startup
    if settings.preload_models:
        from api.rag.embed import get_embedder

        get_embedder()  # load once so the first /search isn't slow
        if settings.rerank:
            from api.rag.rerank import get_reranker

            get_reranker()
    ensure_schema(pool)
    if settings.ollama_warmup and "ollama" in settings.llm_providers:
        threading.Thread(target=_warm_ollama, args=(settings,), daemon=True).start()
    yield
    pool.close()


app = FastAPI(title=get_settings().app_name, version="0.1.0", lifespan=lifespan)
app.include_router(health.router)
app.include_router(search.router)
app.include_router(ask.router)
app.include_router(admin.router)


@app.middleware("http")
async def trace_requests(request: Request, call_next):
    """With DEBUG_TRACE: one line in (method, path, query, body) and one out (route, handler,
    status, time), every pipeline log line in between tagged with the same request id."""
    rid = uuid.uuid4().hex[:6]
    token = request_id.set(rid)
    t0 = time.perf_counter()
    try:
        if tracing():
            body = (await request.body()).decode("utf-8", "replace")
            if body:
                with contextlib.suppress(ValueError):  # compact JSON; other bodies as-is
                    body = json.dumps(json.loads(body), ensure_ascii=False)
            log.debug(
                "--> %s %s%s%s",
                request.method,
                request.url.path,
                f"?{request.url.query}" if request.url.query else "",
                f"  body={body[:1000]}" if body else "",
            )
        try:
            response = await call_next(request)
        except Exception:
            log.error(
                "!!! %s %s raised after %.0f ms:\n%s",
                request.method,
                request.url.path,
                (time.perf_counter() - t0) * 1000,
                traceback.format_exc(),
            )
            raise
        if tracing():
            route = request.scope.get("route")
            endpoint = request.scope.get("endpoint")
            handler = f"{endpoint.__module__}.{endpoint.__name__}" if endpoint else "-"
            log.debug(
                "<-- %s %s  route=%s handler=%s status=%s %.0f ms%s",
                request.method,
                request.url.path,
                getattr(route, "path", "-"),
                handler,
                response.status_code,
                (time.perf_counter() - t0) * 1000,
                "  (streaming: body still being sent)"
                if response.headers.get("content-type", "").startswith("text/event-stream")
                else "",
            )
        return response
    finally:
        request_id.reset(token)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "AI Study Assistant API. See /docs"}
