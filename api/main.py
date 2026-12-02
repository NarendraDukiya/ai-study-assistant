from fastapi import FastAPI

from api.config import get_settings
from api.routes import health

app = FastAPI(title=get_settings().app_name, version="0.1.0")
app.include_router(health.router)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "AI Study Assistant API. See /docs"}
