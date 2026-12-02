import numpy as np
from fastapi.testclient import TestClient

from api.main import app
from api.rag.retrieve import Hit
from api.routes import search as search_route

client = TestClient(app)  # not used as a context manager, so the lifespan (DB, model) doesn't run


class FakeEmbedder:
    def embed_query(self, text):
        return np.zeros(384, dtype=np.float32)


def test_search_formats_hits(monkeypatch):
    hits = [
        Hit(1, 0.91, "NCERT Physics", 7, "GRAVITATION", 129, 130, "Newton's law ..."),
        Hit(2, 0.80, "NCERT Physics", None, "Appendices", 150, 150, "Greek alphabet ..."),
    ]
    seen = {}

    def fake_retrieve(pool, settings, text, qvec, k, mode, rerank, timings):
        seen.update(k=k, mode=mode, rerank=rerank, text=text)
        timings["search"] = 1.0
        return hits

    monkeypatch.setattr(search_route, "get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(search_route, "get_pool", lambda: None)
    monkeypatch.setattr(search_route, "retrieve", fake_retrieve)

    resp = client.get("/search", params={"q": "law of gravitation", "k": 2})
    assert resp.status_code == 200
    body = resp.json()
    assert seen == {"k": 2, "mode": None, "rerank": None, "text": "law of gravitation"}
    assert [h["chapter"] for h in body["hits"]] == ["7. GRAVITATION", "Appendices"]
    assert [h["pages"] for h in body["hits"]] == ["129-130", "150"]
    assert set(body["timings_ms"]) == {"embed", "search", "total"}


def test_search_validates_query():
    assert client.get("/search", params={"q": "x"}).status_code == 422
    assert client.get("/search", params={"q": "gravity", "k": 0}).status_code == 422
