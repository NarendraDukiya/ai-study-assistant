"""Agent mode: provider tool calling (mocked HTTP), tools, the loop (scripted LLM) and routes."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from api.config import Settings
from api.main import app
from api.rag import generate
from api.rag.agent import AgentStep, StepStarted, answer_with_agent, run_agent_iter
from api.rag.answer import Answer
from api.rag.generate import (
    FallbackProvider,
    GeminiProvider,
    LLMError,
    OllamaProvider,
    ToolCall,
    ToolReply,
)
from api.rag.prompt import REFUSAL
from api.rag.retrieve import Hit
from api.rag.tools import TOOLS, Chapter, Toolbox
from api.routes import ask as ask_route
from tests.test_answer import FakeEmbedder, patch_pipeline


def hit(cid: int, page: int, text: str | None = None, cosine: float = 0.7) -> Hit:
    return Hit(cid, 0.5, "NCERT", 7, "GRAVITATION", page, page, text or f"text {cid}", cosine)


SEED = [hit(1, 129), hit(2, 130), hit(3, 131), hit(4, 132), hit(5, 133), hit(6, 134)]
MORE = [hit(2, 130), hit(7, 136, "escape speed is 11.2 km/s")]


def reply(text="", calls=(), tin=10, tout=5) -> ToolReply:
    return ToolReply(text, list(calls), "fake", "fake-1", tin, tout, 100.0, 0.001)


class ScriptedLLM:
    """Returns the scripted replies in order and records the messages it was sent."""

    name = "fake"

    def __init__(self, *replies: ToolReply | Exception) -> None:
        self.replies, self.seen = list(replies), []

    def generate_with_tools(self, system, messages, tools):
        self.seen.append([dict(m) for m in messages])
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def toolbox(search=None, page=None) -> Toolbox:
    return Toolbox(
        search=search or (lambda q, k: MORE[:k]),
        page=page or (lambda p: [hit(9, p, f"page {p} text")] if p < 500 else []),
        chapters=lambda: [Chapter("NCERT", 7, "GRAVITATION", 127, 150)],
    )


def run(llm, tb=None, question="What is escape speed?", **kw) -> tuple[list, Answer]:
    events = list(
        run_agent_iter(_prepared(question), FallbackProvider([llm]), tb or toolbox(), **kw)
    )
    return events[:-1], events[-1]


def _prepared(question):
    from api.rag.answer import prepare

    return prepare(question, FakeEmbedder(), lambda v: SEED)


# --- M1: providers --------------------------------------------------------------------------


def fake_post(monkeypatch, payload: dict, status: int = 200) -> list[dict]:
    sent: list[dict] = []

    def post(url, json=None, headers=None, timeout=None):
        sent.append(json)
        return httpx.Response(status, json=payload, request=httpx.Request("POST", url))

    monkeypatch.setattr(generate.httpx, "post", post)
    return sent


def test_ollama_parses_tool_calls_and_sends_tool_messages(monkeypatch):
    sent = fake_post(
        monkeypatch,
        {
            "message": {
                "content": "",
                "tool_calls": [
                    {"function": {"name": "search_textbook", "arguments": {"query": "g"}}},
                    {"function": {"name": "get_page", "arguments": '{"page": 74}'}},
                ],
            },
            "prompt_eval_count": 50,
            "eval_count": 7,
        },
    )
    p = OllamaProvider("http://x", "llama3.2:3b", 10, 0.0)
    history = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "", "tool_calls": [ToolCall("list_chapters", {})]},
        {"role": "tool", "name": "list_chapters", "id": "call_0", "content": "- 7. GRAVITATION"},
    ]
    r = p.generate_with_tools("sys", history, TOOLS)
    assert [(c.name, c.args) for c in r.tool_calls] == [
        ("search_textbook", {"query": "g"}),
        ("get_page", {"page": 74}),  # JSON-string arguments are decoded
    ]
    assert (r.input_tokens, r.output_tokens, r.text) == (50, 7, "")
    body = sent[0]
    assert [t["function"]["name"] for t in body["tools"]] == [
        "search_textbook",
        "get_page",
        "list_chapters",
    ]
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["messages"][2]["tool_calls"][0]["function"]["name"] == "list_chapters"
    assert body["messages"][3]["role"] == "tool"


def test_ollama_plain_text_answer_and_empty_reply(monkeypatch):
    fake_post(monkeypatch, {"message": {"content": "Answer [S1]."}})
    p = OllamaProvider("http://x", "m", 10, 0.0)
    r = p.generate_with_tools("sys", [{"role": "user", "content": "Q"}], TOOLS)
    assert r.text == "Answer [S1]." and r.tool_calls == []

    fake_post(monkeypatch, {"message": {"content": "  "}})
    with pytest.raises(LLMError, match="empty"):
        p.generate_with_tools("sys", [{"role": "user", "content": "Q"}], TOOLS)


def test_gemini_parses_function_calls_and_replays_signatures(monkeypatch):
    sent = fake_post(
        monkeypatch,
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "thinking...", "thought": True},
                            {
                                "functionCall": {"name": "search_textbook", "args": {"query": "g"}},
                                "thoughtSignature": "sig-1",
                            },
                        ]
                    }
                }
            ],
            "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 6},
        },
    )
    p = GeminiProvider("key", "gemini-x", 10, 0.0, price_in=1.0, price_out=2.0)
    history = [
        {"role": "user", "content": "Q"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                ToolCall("search_textbook", {"query": "a"}, "call_0", "sig-0"),
                ToolCall("get_page", {"page": 3}, "call_1"),  # e.g. made by Ollama: no signature
            ],
        },
        {"role": "tool", "name": "search_textbook", "id": "call_0", "content": "[S6] ..."},
        {"role": "tool", "name": "get_page", "id": "call_1", "content": "Error: ..."},
    ]
    r = p.generate_with_tools("sys", history, TOOLS)
    assert r.text == ""  # the thought part is not answer text
    assert [(c.name, c.args, c.signature) for c in r.tool_calls] == [
        ("search_textbook", {"query": "g"}, "sig-1")
    ]
    assert r.cost_usd == pytest.approx((40 * 1.0 + 6 * 2.0) / 1e6)

    body = sent[0]
    contents = body["contents"]
    assert [c["role"] for c in contents] == ["user", "model", "user"]  # results merged
    model_parts = contents[1]["parts"]
    assert model_parts[0]["thoughtSignature"] == "sig-0"
    assert model_parts[1]["thoughtSignature"] == GeminiProvider.DUMMY_SIGNATURE
    assert [p["functionResponse"]["name"] for p in contents[2]["parts"]] == [
        "search_textbook",
        "get_page",
    ]
    decls = body["tools"][0]["functionDeclarations"]
    assert "parameters" not in decls[2]  # list_chapters takes no arguments


def test_gemini_empty_reply_is_an_error(monkeypatch):
    fake_post(monkeypatch, {"candidates": [{"content": {"parts": []}, "finishReason": "SAFETY"}]})
    p = GeminiProvider("key", "gemini-x", 10, 0.0)
    with pytest.raises(LLMError, match="SAFETY"):
        p.generate_with_tools("sys", [{"role": "user", "content": "Q"}], TOOLS)


def test_fallback_generate_with_tools_uses_next_provider():
    chain = FallbackProvider(
        [ScriptedLLM(LLMError("ollama: down")), ScriptedLLM(reply("ok [S1]."))]
    )
    r = chain.generate_with_tools("sys", [], TOOLS)
    assert r.text == "ok [S1]." and r.errors == ["ollama: down"]


# --- M2: tools ------------------------------------------------------------------------------


def test_toolbox_validates_args_and_never_raises():
    seen = {}

    def search(q, k):
        seen["k"] = k
        return MORE

    def broken(p):
        raise RuntimeError("db down")

    tb = toolbox(search=search)
    ok = tb.run(ToolCall("search_textbook", {"query": "escape speed"}))
    assert ok.error is None and seen["k"] == 5 and ok.args == {"query": "escape speed", "k": 5}

    assert "k" in tb.run(ToolCall("search_textbook", {"query": "g", "k": 50})).error
    assert "query" in tb.run(ToolCall("search_textbook", {})).error
    assert "unknown tool" in tb.run(ToolCall("open_web", {"url": "x"})).error
    assert "not in the book" in tb.run(ToolCall("get_page", {"page": 900})).error
    assert tb.run(ToolCall("get_page", {"page": "74"})).hits[0].page_start == 74  # coerced
    assert "failed" in toolbox(page=broken).run(ToolCall("get_page", {"page": 1})).error
    assert "7. GRAVITATION (pp. 127-150" in tb.run(ToolCall("list_chapters", {})).text


# --- M3: the loop ---------------------------------------------------------------------------


def test_answers_from_first_search_in_one_llm_call():
    llm = ScriptedLLM(reply("Escape speed is given on page 129 [S1]."))
    events, a = run(llm)
    assert a.llm_calls == 1 and not a.refused
    assert [c.label for c in a.citations] == ["S1"]
    assert len(a.hits) == 5  # the first search passes its top 5 (seed_k)
    assert "Results of a first search" in llm.seen[0][0]["content"]
    assert [type(e) for e in events] == [StepStarted, AgentStep]
    assert a.steps[0].llm_call == 0 and a.steps[0].labels == ["S1", "S2", "S3", "S4", "S5"]
    assert set(a.timings_ms) >= {"embed", "retrieve", "llm", "tools", "total"}


def test_searches_again_for_missing_part_then_answers():
    llm = ScriptedLLM(
        reply(calls=[ToolCall("search_textbook", {"query": "escape speed value"}, "c1")]),
        reply("It is 11.2 km/s [S6], from Newton's law [S1]."),
    )
    events, a = run(llm)
    assert a.llm_calls == 2 and not a.step_limit_hit
    assert [c.label for c in a.citations] == ["S6", "S1"]
    assert a.citations[0].chunk_id == 7
    assert (a.input_tokens, a.output_tokens) == (20, 10)  # summed over both calls
    assert a.cost_usd == pytest.approx(0.002)
    search = a.steps[1]
    assert search.labels == ["S2", "S6"] and search.chunk_ids == [2, 7]
    tool_msg = llm.seen[1][-1]
    assert tool_msg["role"] == "tool" and "[S2] (already shown above)" in tool_msg["content"]
    assert "[S6] (7. GRAVITATION, p. 136)\nescape speed is 11.2 km/s" in tool_msg["content"]
    assert [e.tool for e in events if isinstance(e, StepStarted)] == [
        "search_textbook",
        "search_textbook",
    ]


def test_invalid_tool_call_is_reported_and_recovered_from():
    llm = ScriptedLLM(
        reply(calls=[ToolCall("get_page", {"page": "seventy"}, "c1")]),
        reply(calls=[ToolCall("get_page", {"page": 74}, "c2")]),
        reply("Page 74 says so [S6]."),
    )
    _, a = run(llm)
    assert a.steps[1].error and "page" in a.steps[1].error
    assert llm.seen[1][-1]["content"].startswith("Error: invalid arguments for get_page")
    assert a.steps[2].error is None and a.citations[0].chunk_id == 9 and not a.refused


def test_step_limit_gives_the_canonical_refusal():
    calls = [reply(calls=[ToolCall("list_chapters", {}, f"c{i}")]) for i in range(3)]
    _, a = run(ScriptedLLM(*calls), max_steps=3)
    assert a.step_limit_hit and a.refused and a.text == REFUSAL
    assert a.llm_calls == 3 and a.citations == []


def test_model_refusal_is_canonical():
    _, a = run(ScriptedLLM(reply("I don't know from these books [S1].")))
    assert a.refused and a.text == REFUSAL and a.citations == [] and not a.step_limit_hit


def test_word_budget_caps_passages_and_skips_tools_when_full():
    long = [hit(20 + i, 140 + i, "word " * 100) for i in range(3)]
    llm = ScriptedLLM(
        reply(calls=[ToolCall("search_textbook", {"query": "more"}, "c1")]),
        reply(calls=[ToolCall("search_textbook", {"query": "even more"}, "c2")]),
        reply("Done [S1]."),
    )
    # The seed uses 10 words (5 x "text n"); 210 left fits two of the three 100-word chunks.
    _, a = run(llm, toolbox(search=lambda q, k: long), max_tool_words=210)
    assert len(a.hits) == 7
    assert "1 more passage(s) left out" in llm.seen[1][-1]["content"]
    assert a.steps[2].skipped and "Source limit reached" in llm.seen[2][-1]["content"]


def test_answer_with_agent_respects_the_guardrail():
    off = [hit(1, 129, cosine=0.3)]
    llm = ScriptedLLM()  # must not be called
    a = answer_with_agent(
        "capital of Australia?", FakeEmbedder(), lambda v: off, llm, toolbox(), 0.52
    )
    assert a.refused and a.provider == "guardrail" and llm.seen == []


# --- M4: routes -----------------------------------------------------------------------------


class AgentLLM(ScriptedLLM):
    def generate(self, system, user):  # plain mode must not be used here
        raise AssertionError("plain generate called in agent mode")


def patch_agent(monkeypatch, llm):
    store = patch_pipeline(monkeypatch, llm, hits=SEED)
    monkeypatch.setattr(ask_route, "fetch_page", lambda pool, cfg, page: [hit(9, page)])
    monkeypatch.setattr(ask_route, "fetch_chapters", lambda pool, cfg: [])
    return store


def test_ask_agent_returns_steps_and_does_not_share_cache(monkeypatch):
    llm = AgentLLM(
        reply(calls=[ToolCall("get_page", {"page": 74}, "c1")]),
        reply("Page 74 [S6]."),
    )
    store = patch_agent(monkeypatch, llm)
    client = TestClient(app)
    body = client.post("/ask", json={"question": "What is on page 74?", "agent": True}).json()
    assert body["answer"] == "Page 74 [S6]." and body["citations"][0]["pages"] == "74"
    assert [s["tool"] for s in body["steps"]] == ["search_textbook", "get_page"]
    assert body["steps"][1]["args"] == {"page": 74} and body["step_limit_hit"] is False
    assert len(body["sources"]) == 6

    # Served from the agent cache entry the second time; a plain request is a different key.
    again = client.post("/ask", json={"question": "what is on page 74", "agent": True}).json()
    assert again["cached"] is True and again["steps"] == body["steps"]
    assert len(store.cache) == 1


def test_cache_key_differs_for_agent(monkeypatch):
    s = Settings()
    plain = ask_route.Context(ask_route.AskRequest(question="What is g?"), s).key
    agent = ask_route.Context(ask_route.AskRequest(question="What is g?", agent=True), s).key
    assert plain != agent


def test_ask_stream_agent_events(monkeypatch):
    llm = AgentLLM(
        # The patched retrieval returns SEED[:k]: chunk 6 is the only one not in the first search.
        reply(calls=[ToolCall("search_textbook", {"query": "escape speed", "k": 6}, "c1")]),
        reply("11.2 km/s [S6]."),
    )
    patch_agent(monkeypatch, llm)
    with TestClient(app).stream(
        "POST", "/ask/stream", json={"question": "escape speed?", "agent": True}
    ) as r:
        raw = "".join(r.iter_text())
    events = []
    for block in raw.strip().split("\n\n"):
        name_line, data_line = block.split("\n")
        events.append((name_line.removeprefix("event: "), json.loads(data_line[6:])))
    assert [n for n, _ in events] == ["step", "step", "sources", "token", "done"]
    assert events[1][1] == {"tool": "search_textbook", "args": {"query": "escape speed", "k": 6}}
    assert events[3][1]["text"] == "11.2 km/s [S6]."
    done = events[-1][1]
    assert done["citations"][0]["chunk_id"] == 6 and len(done["steps"]) == 2
    assert done["steps"][1]["labels"] == ["S1", "S2", "S3", "S4", "S5", "S6"]


def test_ask_stream_agent_llm_error_event(monkeypatch):
    patch_agent(monkeypatch, AgentLLM(LLMError("gemini: HTTP 429")))
    with TestClient(app).stream(
        "POST", "/ask/stream", json={"question": "escape speed?", "agent": True}
    ) as r:
        raw = "".join(r.iter_text())
    assert "event: error" in raw and "429" in raw


# --- M6: eval summary -----------------------------------------------------------------------


def test_eval_summary_splits_by_type_and_counts_tool_use():
    from eval.run_eval import summarize

    def row(t, correctness=None, refused=False, ev=1.0, tools=0, bad=0, limit=False):
        r = {
            "type": t,
            "refused": refused,
            "timings_ms": {"total": 1000.0, "llm": 900.0},
            "cost_usd": 0.001,
            "input_tokens": 100,
            "output_tokens": 10,
            "llm_calls": tools + 1,
            "tool_calls": tools,
            "invalid_tool_calls": bad,
            "step_limit_hit": limit,
            "context_words": 750,
            "top1_score": 0.03,
        }
        if t != "unanswerable":
            r |= {"recall@5": ev, "recall@10": ev, "rr": 1.0, "evidence_recall": ev}
        if correctness:
            r["judge"] = {"correctness": correctness, "faithful": True}
        return r

    rows = [
        row("direct", "correct"),
        row("multi", "partial", ev=0.5, tools=2, bad=1),
        row("multi", refused=True, ev=0.0, tools=3, limit=True),
        row("unanswerable", refused=True),
    ]
    s = summarize(rows, retrieval_only=False)
    assert s["correctness_direct"] == 1.0
    assert s["correctness_multi"] == 0.25  # partial 0.5 + refused 0
    assert s["evidence_recall_multi"] == 0.25
    assert s["tool_calls_per_q"] == 5 / 4 and s["tool_calls_per_q_multi"] == 2.5
    assert s["invalid_tool_call_rate"] == 1 / 5
    assert s["step_limit_rate"] == 0.25 and s["refusal_accuracy"] == 1.0
