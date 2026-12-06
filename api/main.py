import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.config import get_settings
from api.db import ensure_schema, get_pool
from api.routes import admin, ask, health, search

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


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "AI Study Assistant API. See /docs"}
