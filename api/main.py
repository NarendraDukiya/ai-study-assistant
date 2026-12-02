from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.config import get_settings
from api.db import ensure_schema, get_pool
from api.routes import admin, ask, health, search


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
