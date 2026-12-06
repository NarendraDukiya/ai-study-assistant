# Agent Mode (LLM Tool Calling): Plan

Add an **agent mode** in which the LLM **calls tools** (search, page lookup, chapter list) in a loop
until it has enough evidence, instead of answering from one fixed retrieval. Then **measure it
against plain RAG** on the golden set, the same way every other design choice in this project
was measured.

**Why:** multi-page questions are the weak spot. Retrieval recall is 0.883 on multi-page vs 0.971
overall (see `README.md`). An agent can search again for the part it is still missing.

---

## Status (6 Dec 2026)

Done: M1-M6, and M7 except the merge and push (yours). Branch `feat/agent-mode`.
Full results: `README.md` → "Agent mode vs plain RAG"; runs `eval/results/20261206-231624_rag-150x7.json`
and `eval/results/20261206-232705_agent-v1.json` (results are git-ignored, kept locally).

Headline: correctness 0.938 → 0.988 (multi-page 0.800 → 0.950), evidence recall on multi-page
0.742 → 0.833, faithfulness and refusal accuracy 1.000 in both, 1.68 LLM calls and 1.9× input
tokens per question, 0% invalid tool calls, 3% step-limit hits. Default: agent mode off (opt-in).

Ollama check (same question, `llama3.2:3b`): its tool call was valid, but its second query only
found 1 new chunk, and it then refused (80 s). As the risks table expected, a 3B model is a
weak tool user. Try a 7-8B tool model, or set `AGENT_PROVIDER=gemini`.

Deviations from the plan:
- The first search is not an LLM tool call: the question's normal retrieval (needed anyway
  for the guardrail) is given to the LLM as "results of a first search". It saves one LLM
  call per question, and on a CPU that is ~40 s.
- Tool tests use fake backends instead of a test DB (the repo has no test DB; CI has none).
- Gemini 3 signs each function call (`thoughtSignature`); the signature is sent back with the
  call, or Google's documented dummy value for calls made by another provider.

## 0. Before starting

- [x] Commit the current uncommitted work (`README.md`, `api/config.py`, `api/main.py`,
      `api/rag/generate.py`, `tests/test_production.py`) so agent mode starts from a clean tree.
- [x] Create a branch: `git checkout -b feat/agent-mode`.
- [x] Check that both providers support tools with the models in `api/config.py`:
  - Ollama `llama3.2:3b` supports `tools` in `/api/chat`, but a 3B model is weak at choosing tools.
    Expect to also test a larger tool-capable model (e.g. `qwen2.5:7b` / `llama3.1:8b`) if 3B fails.
  - Gemini supports function calling (`tools.functionDeclarations`).

---

## 1. Design

### Flow
```
POST /ask {mode_agent: true}
  │
  ├─ rate limit → cache (key includes "agent") → off-topic guardrail (unchanged, no LLM call)
  │
  └─ agent loop (max AGENT_MAX_STEPS, e.g. 4)
        messages = [system (agent prompt), user question]
        repeat:
          reply = llm.generate_with_tools(messages, TOOLS)
          if reply.tool_calls is empty → final answer → parse citations → done
          for each call: validate args → run tool → append result (chunk ids + text) to messages
        step limit hit → canonical refusal "I don't know from these books"
```

### Tools (`api/rag/tools.py`)
| Tool | Args | Wraps | Returns |
| --- | --- | --- | --- |
| `search_textbook` | `query: str`, `k: int = 5` (max 8) | `api/rag/pipeline.retrieve` (hybrid) | chunks with ids `S1..Sn`, chapter, pages, text |
| `get_page` | `page: int` | new SQL: chunks whose `page_start..page_end` covers `page` | page text with chunk ids |
| `list_chapters` | none | new SQL on `documents` | book, chapter_no, chapter_title, page range |

Rules:
- Every chunk a tool returns gets a **stable label** (`S1, S2, ...` across the whole loop), so
  `parse_citations` in `api/rag/prompt.py` keeps working unchanged on the final answer.
- Validate args with Pydantic; an invalid call returns an error message to the LLM (counted as a
  failed tool call), never an exception to the user.
- Cap total tool-result text (e.g. ~1,500 words) so CPU Ollama prompts stay small.

### Provider changes (`api/rag/generate.py`)
Add to the `LLMProvider` protocol:
```python
def generate_with_tools(self, system: str, messages: list[dict], tools: list[ToolSpec]) -> ToolReply
```
- `ToolSpec`: name, description, JSON schema of args (one definition, converted per provider).
- `ToolReply`: `text`, `tool_calls: list[ToolCall(name, args, id)]`, plus the same token,
  latency and cost fields as `LLMResult`.
- **Ollama:** send `"tools": [...]` to `/api/chat`; read `message.tool_calls`; send results back
  as `{"role": "tool", "content": ...}` messages.
- **Gemini:** send `tools: [{functionDeclarations: [...]}]`; read `functionCall` parts; send results
  back as `functionResponse` parts. Reuse the existing retry and error handling.
- `FallbackProvider.generate_with_tools`: same fallback chain as `generate`.

### Agent loop (`api/rag/agent.py`)
- `run_agent(question, llm, tools, settings) -> Answer` returns the existing `Answer` dataclass, so
  `to_response`, cache and request logging are reused.
- Record a **trace**: for each step, the tool, its args, the result chunk ids and the step's ms and
  tokens. Add `steps: list[AgentStep]` to `Answer` and `AskResponse` (empty for normal mode).
- Sum tokens and cost across all LLM calls in the loop.
- Agent system prompt (`api/rag/prompt.py`, `AGENT_SYSTEM_PROMPT`): search before answering;
  search again for any part of the question not yet covered; cite chunk labels; if the evidence
  isn't there, reply with the exact refusal text.

### Config (`api/config.py`)
```python
agent_max_steps: int = 4
agent_max_tool_words: int = 1500
agent_provider: str = ""  # "" = normal fallback chain; e.g. "gemini" if Ollama 3B can't do tools
```

### API (`api/routes/ask.py`)
- `AskRequest.agent: bool = False`; same `/ask` and `/ask/stream` endpoints.
- Streaming: emit a new SSE event `step` (`{"tool": "search_textbook", "args": {...}}`) before each
  tool runs, then `sources` (all chunks gathered), `token`*, `done` as today.
- Cache key includes `agent=True` so agent and normal answers never mix.

### UI (`web/src`)
- `SettingsBar.vue`: "Agent mode" toggle; `stores/settings.ts` saves it.
- `api/client.ts` / `types.ts`: handle the `step` event and the `steps` field.
- Show steps live under the question ("🔍 Searching: work-energy theorem…", "📄 Reading page 74").

---

## 2. Milestones

### M1. Tool calling in providers
- [x] `ToolSpec`, `ToolCall`, `ToolReply` types; `generate_with_tools` for Ollama, Gemini and Fallback.
- [x] Tests with mocked HTTP (`httpx` mock): tool call parsed, plain-text answer, malformed tool
      call, provider error → fallback.

### M2. Tools
- [x] `search_textbook`, `get_page`, `list_chapters` with Pydantic arg models.
- [x] Tests against the test DB: page lookup covers chunk ranges; bad args → error result.

### M3. Agent loop
- [x] `run_agent` with step limit, word cap, stable `S#` labels, trace and summed cost.
- [x] Tests with a **scripted fake LLM** (no network):
  - search → answer with citations
  - search → search again (multi-page) → answer
  - invalid args → recovers
  - never stops calling tools → step limit → refusal
  - says "I don't know" → refused = true

### M4. API + streaming + cache
- [x] `agent` flag on `/ask` and `/ask/stream`, `step` SSE event, `steps` in response, cache key.
- [x] Route tests for both endpoints (fake LLM injected).

### M5. UI
- [x] Toggle, live steps, `client.test.ts` updated for the `step` event (Vitest).

### M6. Evaluation (the part that produces the resume numbers)
- [x] `eval/run_eval.py --agent` runs the agent instead of single-shot RAG.
- [x] New metrics in the summary, split by question type (direct / multi / unanswerable):
  - answer correctness and faithfulness (existing LLM judge)
  - refusal accuracy on unanswerable questions
  - **evidence recall**: share of `source_pages` covered by chunks the agent actually retrieved
  - avg **tool calls per question**, **% invalid tool calls**, % runs hitting the step limit
  - p50/p95 latency, tokens and **cost per question**
- [x] Runs to compare, same provider/model for both:
  ```
  uv run python -m eval.run_eval --name rag-baseline   --provider gemini
  uv run python -m eval.run_eval --name agent-v1       --provider gemini --agent
  ```
  Optionally also `--provider ollama` to show whether a local model can use tools.
- [x] Add a results table to `README.md`: RAG vs agent, by question type, with latency and cost.
- [x] Decide on the default from the numbers (e.g. agent only for multi-part questions, or off),
      and write the reason in `api/config.py` like the reranker decision.

### M7. Wrap-up
- [x] `ruff check`, `pytest`, `vitest` and CI green.
- [x] Update `docs/PLAN.md` architecture diagram and `README.md` features.
- [ ] Merge the branch and push (you push; it's your repo).

---

## 3. Risks

| Risk | Mitigation |
| --- | --- |
| `llama3.2:3b` picks wrong tools or invents args | Test a 7–8B tool model; `agent_provider` setting to use Gemini for agent mode |
| Latency multiplies (2–4 LLM calls on CPU) | Step cap, word cap, keep system prompt fixed (KV cache), report p95 honestly |
| Free Gemini quota runs out during evals | `--limit` / `--ids` for small runs; existing fallback models |
| Agent answers worse than plain RAG | Still a valid result: report it, keep RAG as default, use agent only where it wins |
| Loops forever | Hard step limit, then the canonical refusal |

---

## 4. Resume bullet (fill in ONLY after M6, with real numbers)

> Added an **agent mode** with **LLM tool calling** (search, page lookup, chapter list) and a
> bounded tool loop; on the golden set it lifted multi-page answer accuracy from **X to Y** at
> **Z× latency / $C per question**, with step limits and refusal guardrails.

Filled in from the 6 Dec runs (100 questions, gemini-3.5-flash-lite, judged by 3.1-flash-lite):
> Built an **LLM tool-calling agent** (search, page lookup, chapter list; bounded 4-step loop)
> and evaluated it against single-shot RAG on a 100-question golden set: answer correctness
> **0.938 → 0.988** (multi-page **0.80 → 0.95**) at **1.7 LLM calls and 1.9× tokens** per
> question, with **0% invalid tool calls** and 100% refusal accuracy kept.

If agent mode does **not** beat plain RAG, write that honestly instead:
> Built and evaluated an **LLM tool-calling agent** against single-shot RAG; kept RAG as the
> default after the agent added **Z× latency** without improving accuracy.

Both versions are strong interview stories, because both are backed by measurements.
