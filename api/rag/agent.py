"""Agent mode: the LLM calls tools (search, page, chapters) in a bounded loop, then answers.

    question -> first search (the same retrieval plain RAG does, so no LLM call is spent on it)
             -> LLM: answer, or call tools -> results go back -> LLM: ... (at most max_steps calls)
             -> answer with [S#] citations, or the canonical refusal if the step limit is hit

Every chunk any tool returns gets one stable label (S1, S2, ... across the whole loop), so the
final answer's citations are parsed exactly like plain RAG's. A cap on the words of passage text
sent back keeps prompts small for a CPU-bound local model.
"""

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

from api.rag.answer import Answer, Prepared, RetrieveFn, finish, prepare
from api.rag.embed import Embedder
from api.rag.generate import LLMProvider, ToolReply
from api.rag.prompt import AGENT_SYSTEM_PROMPT, REFUSAL, format_source, is_refusal, parse_citations
from api.rag.retrieve import Hit
from api.rag.tools import SEARCH_DEFAULT_K, TOOLS, Toolbox, ToolOutcome

log = logging.getLogger(__name__)


@dataclass
class StepStarted:
    """Emitted just before a tool runs (the UI shows it live)."""

    tool: str
    args: dict


@dataclass
class AgentStep:
    """One tool call in the trace."""

    tool: str
    args: dict
    llm_call: int  # which LLM call asked for it; 0 = the automatic first search
    labels: list[str] = field(default_factory=list)  # S# labels returned (new or seen before)
    chunk_ids: list[int] = field(default_factory=list)
    error: str | None = None  # invalid call or failing backend (counted as a failed call)
    skipped: bool = False  # not run: the passage word budget was already used up
    ms: float = 0.0


class Sources:
    """All chunks gathered in one agent run, labelled S1..Sn in the order first seen."""

    def __init__(self, max_words: int) -> None:
        self.hits: list[Hit] = []
        self.labels: dict[int, int] = {}  # chunk_id -> n (as in S<n>)
        self.words_left = max_words

    @property
    def full(self) -> bool:
        return self.words_left <= 0

    def add(self, hits: list[Hit]) -> tuple[list[str], str]:
        """Label new chunks while the word budget lasts. Returns the labels and the text the
        LLM reads: new chunks in full, chunks it has already seen by label only."""
        labels, blocks, left_out = [], [], 0
        for h in hits:
            if h.chunk_id in self.labels:
                n = self.labels[h.chunk_id]
                labels.append(f"S{n}")
                blocks.append(f"[S{n}] (already shown above)")
                continue
            words = len(h.text.split())
            if words > self.words_left:
                left_out += 1
                continue
            self.hits.append(h)
            n = len(self.hits)
            self.labels[h.chunk_id] = n
            self.words_left -= words
            labels.append(f"S{n}")
            blocks.append(format_source(n, h))
        if left_out:
            blocks.append(
                f"({left_out} more passage(s) left out: source limit reached. "
                "Answer from the sources you have.)"
            )
        return labels, "\n\n".join(blocks) or "No passages found."


def _tool_message(sources: Sources, out: ToolOutcome) -> tuple[list[str], str]:
    if out.error:
        return [], f"Error: {out.error}"
    if out.hits:
        return sources.add(out.hits)
    return [], out.text or "No results."


def first_message(question: str, seed_text: str) -> str:
    return f"Question: {question}\n\nResults of a first search for the question:\n\n{seed_text}"


def run_agent_iter(
    p: Prepared,
    llm: LLMProvider,
    toolbox: Toolbox,
    max_steps: int = 4,
    max_tool_words: int = 1500,
    seed_k: int = SEARCH_DEFAULT_K,
) -> Iterator["StepStarted | AgentStep | Answer"]:
    """Yields StepStarted/AgentStep events as the loop runs, then the final Answer.

    `p` is the plain-RAG preparation (embedding, retrieval, guardrail): its top `seed_k` hits are
    the first search, so the first LLM call can already answer a simple question.
    """
    sources = Sources(max_tool_words)
    steps: list[AgentStep] = []

    seed = AgentStep("search_textbook", {"query": p.question, "k": seed_k}, llm_call=0)
    yield StepStarted(seed.tool, seed.args)
    seed.labels, seed_text = sources.add(p.hits[:seed_k])
    seed.chunk_ids = [h.chunk_id for h in p.hits[:seed_k]]
    seed.ms = p.timings_ms.get("embed", 0.0) + p.timings_ms.get("retrieve", 0.0)
    steps.append(seed)
    yield seed

    messages: list[dict] = [{"role": "user", "content": first_message(p.question, seed_text)}]
    replies: list[ToolReply] = []
    final: str | None = None
    tools_ms = 0.0
    for call_no in range(1, max_steps + 1):
        reply = llm.generate_with_tools(AGENT_SYSTEM_PROMPT, messages, TOOLS)
        replies.append(reply)
        if not reply.tool_calls:
            final = reply.text
            break
        messages.append(
            {"role": "assistant", "content": reply.text, "tool_calls": reply.tool_calls}
        )
        for call in reply.tool_calls:
            step = AgentStep(call.name, dict(call.args), llm_call=call_no)
            yield StepStarted(step.tool, step.args)
            if sources.full:
                step.skipped = True
                content = "Source limit reached. Answer from the sources you have."
            else:
                out = toolbox.run(call)
                step.args = out.args or step.args
                step.error, step.ms = out.error, out.ms
                step.chunk_ids = [h.chunk_id for h in out.hits]
                step.labels, content = _tool_message(sources, out)
                tools_ms += out.ms
            log.debug(
                "agent step (LLM call %d) %s(%s) -> %s%s  %.0f ms",
                call_no,
                step.tool,
                step.args,
                f"error: {step.error}" if step.error else f"labels {step.labels}",
                " [skipped: source limit]" if step.skipped else "",
                step.ms,
            )
            messages.append({"role": "tool", "name": call.name, "id": call.id, "content": content})
            steps.append(step)
            yield step

    timings = dict(p.timings_ms)
    timings["llm"] = round(sum(r.latency_ms for r in replies), 1)
    timings["tools"] = round(tools_ms, 1)
    timings["total"] = round((time.perf_counter() - p.t_start) * 1000, 1)

    step_limit_hit = final is None
    if final is None or is_refusal(final):
        text, citations, invalid = REFUSAL, [], []
    else:
        text = final
        citations, invalid = parse_citations(text, sources.hits)

    last = replies[-1]
    yield Answer(
        question=p.question,
        text=text,
        refused=text == REFUSAL,
        citations=citations,
        invalid_citations=invalid,
        hits=sources.hits,
        provider=last.provider,
        model=last.model,
        input_tokens=sum(r.input_tokens for r in replies),
        output_tokens=sum(r.output_tokens for r in replies),
        cost_usd=sum(r.cost_usd for r in replies),
        timings_ms=timings,
        provider_errors=[e for r in replies for e in r.errors],
        steps=steps,
        llm_calls=len(replies),
        step_limit_hit=step_limit_hit,
    )


def run_agent(p: Prepared, llm: LLMProvider, toolbox: Toolbox, **kwargs) -> Answer:
    for item in run_agent_iter(p, llm, toolbox, **kwargs):
        if isinstance(item, Answer):
            return item
    raise RuntimeError("agent loop ended without an answer")  # pragma: no cover


def answer_with_agent(
    question: str,
    embedder: Embedder,
    retrieve: RetrieveFn,
    llm: LLMProvider,
    toolbox: Toolbox,
    guardrail_min_cosine: float = 0.0,
    **kwargs,
) -> Answer:
    """answer_question() for agent mode: same preparation and guardrail, then the tool loop."""
    p = prepare(question, embedder, retrieve, guardrail_min_cosine)
    if p.blocked:
        return finish(p, None)
    return run_agent(p, llm, toolbox, **kwargs)
