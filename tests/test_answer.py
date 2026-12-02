import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.config import Settings
from api.main import app
from api.rag.answer import answer_question
from api.rag.generate import FallbackProvider, LLMError, LLMResult, build_provider
from api.rag.prompt import REFUSAL, build_user_prompt, is_refusal, parse_citations
from api.rag.retrieve import Hit
from api.routes import ask as ask_route

HITS = [
    Hit(11, 0.8, "NCERT", 7, "GRAVITATION", 129, 130, "F = G m1 m2 / r^2 ..."),
    Hit(12, 0.7, "NCERT", 7, "GRAVITATION", 136, 136, "escape speed ..."),
]


class FakeEmbedder:
    def embed_query(self, text):
        return np.zeros(384, dtype=np.float32)


class FakeLLM:
    name = "fake"

    def __init__(self, text=None, error=None):
        self.text, self.error, self.calls = text, error, []

    def generate(self, system, user):
        self.calls.append((system, user))
        if self.error:
            raise LLMError(self.error)
        return LLMResult(self.text, "fake", "fake-1", 100, 20, 5.0, 0.001)


def test_user_prompt_numbers_sources_with_pages():
    prompt = build_user_prompt("What is g?", HITS)
    assert "[S1] (7. GRAVITATION, p. 129-130)" in prompt
    assert "[S2] (7. GRAVITATION, p. 136)" in prompt
    assert prompt.endswith("Question: What is g?")


def test_parse_citations_dedupes_and_flags_invalid():
    cits, invalid = parse_citations("A [S2]. B [S1][S2]. C [S9].", HITS)
    assert [(c.label, c.chunk_id, c.pages) for c in cits] == [
        ("S2", 12, "136"),
        ("S1", 11, "129-130"),
    ]
    assert invalid == ["S9"]


@pytest.mark.parametrize(
    "text, expected",
    [
        (REFUSAL, True),
        ("I don’t know from these books.", True),
        ("Sorry, I do not know from these books", True),
        ("Gravity is a force [S1].", False),
    ],
)
def test_is_refusal(text, expected):
    assert is_refusal(text) is expected


def test_answer_question_maps_citations():
    llm = FakeLLM("Every body attracts every other body [S1].")
    a = answer_question("law of gravitation?", FakeEmbedder(), lambda v: HITS, llm)
    assert not a.refused
    assert [c.pages for c in a.citations] == ["129-130"]
    assert set(a.timings_ms) == {"embed", "retrieve", "llm", "total"}
    assert "[S1]" in llm.calls[0][1]


def test_answer_question_refusal_drops_citations():
    a = answer_question("cricket?", FakeEmbedder(), lambda v: HITS, FakeLLM(f"{REFUSAL} [S1]"))
    assert a.refused and a.text == REFUSAL and a.citations == []


def test_fallback_uses_next_provider_and_records_error():
    chain = FallbackProvider([FakeLLM(error="ollama: ConnectError"), FakeLLM("ok [S1]")])
    r = chain.generate("sys", "user")
    assert r.text == "ok [S1]"
    assert r.errors == ["ollama: ConnectError"]


def test_fallback_all_fail():
    chain = FallbackProvider([FakeLLM(error="a"), FakeLLM(error="b")])
    with pytest.raises(LLMError, match="all providers failed: a | b"):
        chain.generate("sys", "user")


def test_build_provider_skips_gemini_without_key():
    s = Settings(llm_providers="ollama,gemini", gemini_api_key="")
    assert [p.name for p in build_provider(s).providers] == ["ollama"]
    with pytest.raises(LLMError):
        build_provider(s, only="gemini")


class FakeStore:
    """Stands in for the Postgres cache + request log."""

    def __init__(self):
        self.cache, self.logs = {}, []

    def patch(self, monkeypatch):
        monkeypatch.setattr(ask_route, "cache_get", lambda pool, key: self.cache.get(key))
        monkeypatch.setattr(
            ask_route, "cache_put", lambda pool, key, r: self.cache.update({key: r})
        )
        monkeypatch.setattr(
            ask_route, "log_request", lambda pool, ep, q, **f: self.logs.append((ep, q, f))
        )


def patch_pipeline(monkeypatch, llm, hits=HITS):
    monkeypatch.setattr(ask_route, "get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(ask_route, "get_pool", lambda: None)
    monkeypatch.setattr(
        ask_route, "run_retrieval", lambda pool, s, text, v, k, mode, rerank: hits[:k]
    )
    monkeypatch.setattr(ask_route, "build_provider", lambda s, only=None: FallbackProvider([llm]))
    store = FakeStore()
    store.patch(monkeypatch)
    return store


def test_ask_endpoint_answers_then_serves_from_cache(monkeypatch):
    llm = FakeLLM("Escape speed is ... [S2].")
    store = patch_pipeline(monkeypatch, llm)
    client = TestClient(app)

    body = client.post("/ask", json={"question": "Escape speed?", "k": 2}).json()
    assert body["citations"] == [
        {"label": "S2", "chunk_id": 12, "chapter": "7. GRAVITATION", "pages": "136"}
    ]
    assert [s["label"] for s in body["sources"]] == ["S1", "S2"]
    assert body["refused"] is False and body["cached"] is False

    # Same question, different case/punctuation: served from cache, no second LLM call.
    again = client.post("/ask", json={"question": "  escape SPEED ", "k": 2}).json()
    assert again["cached"] is True and again["answer"] == body["answer"]
    assert len(llm.calls) == 1
    assert [log[2]["cached"] for log in store.logs] == [False, True]


def test_ask_guardrail_skips_llm(monkeypatch):
    off_topic = [Hit(11, 0.03, "NCERT", 7, "GRAVITATION", 129, 130, "text", cosine=0.45)]
    llm = FakeLLM("should not be called")
    patch_pipeline(monkeypatch, llm, hits=off_topic)
    body = TestClient(app).post("/ask", json={"question": "capital of Australia?"}).json()
    assert body["refused"] is True and body["provider"] == "guardrail"
    assert body["guardrail"].startswith("out of scope")
    assert llm.calls == []


def test_ask_stream_events(monkeypatch):
    class StreamLLM(FakeLLM):
        def stream(self, system, user):
            yield "Escape speed "
            yield "is 11.2 km/s [S2]."
            yield LLMResult("Escape speed is 11.2 km/s [S2].", "fake", "fake-1", 100, 9, 5.0)

    patch_pipeline(monkeypatch, StreamLLM())
    with TestClient(app).stream("POST", "/ask/stream", json={"question": "escape?"}) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        raw = "".join(r.iter_text())
    events = []
    for block in raw.strip().split("\n\n"):
        name_line, data_line = block.split("\n")
        events.append((name_line.removeprefix("event: "), json.loads(data_line[6:])))
    assert [name for name, _ in events] == ["sources", "token", "token", "done"]
    text = "".join(d["text"] for n, d in events if n == "token")
    assert text == "Escape speed is 11.2 km/s [S2]."
    done = events[-1][1]
    assert done["citations"][0]["pages"] == "136" and done["output_tokens"] == 9


def test_fallback_stream_switches_only_before_first_token():
    class Broken(FakeLLM):
        def stream(self, system, user):
            raise LLMError("ollama: down")
            yield  # pragma: no cover

    class Good(FakeLLM):
        def stream(self, system, user):
            yield "hi"
            yield LLMResult("hi", "fake", "m")

    items = list(FallbackProvider([Broken(), Good()]).stream("s", "u"))
    assert items[0] == "hi" and items[-1].errors == ["ollama: down"]


def test_guardrail_check():
    from api.rag.answer import guardrail_check

    h = lambda c: Hit(1, 0.0, "b", 1, "c", 1, 1, "t", cosine=c)  # noqa: E731
    assert guardrail_check([h(0.40), h(0.50)], 0.52).startswith("out of scope")
    assert guardrail_check([h(0.40), h(0.60)], 0.52) is None
    assert guardrail_check([h(None)], 0.52) is None  # keyword-only: no signal
    assert guardrail_check([h(0.1)], 0.0) is None  # disabled
