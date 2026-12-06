"""Question -> retrieve -> (guardrail) -> prompt -> LLM -> answer with citations. Timed per step.

Split into prepare() and finish() so the blocking /ask and the streaming /ask/stream share
everything except how the LLM is called.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from api.rag.embed import Embedder
from api.rag.generate import LLMProvider, LLMResult
from api.rag.prompt import (
    REFUSAL,
    SYSTEM_PROMPT,
    Citation,
    build_user_prompt,
    is_refusal,
    parse_citations,
)
from api.rag.retrieve import Hit

RetrieveFn = Callable[[np.ndarray], list[Hit]]  # query vector -> top chunks


@dataclass
class Answer:
    question: str
    text: str
    refused: bool
    citations: list[Citation]
    invalid_citations: list[str]
    hits: list[Hit]
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    timings_ms: dict[str, float] = field(default_factory=dict)
    provider_errors: list[str] = field(default_factory=list)
    guardrail: str | None = None  # why the question was refused before the LLM, if it was
    # Agent mode only (api/rag/agent.py): the tool-call trace, and how the loop ended.
    steps: list = field(default_factory=list)  # list[AgentStep]
    llm_calls: int = 0
    step_limit_hit: bool = False


@dataclass
class Prepared:
    question: str
    hits: list[Hit]
    user_prompt: str
    timings_ms: dict[str, float]
    blocked: str | None  # guardrail reason; None = go ahead and call the LLM
    t_start: float


def _ms(a: float, b: float) -> float:
    return round((b - a) * 1000, 1)


def guardrail_check(hits: list[Hit], min_cosine: float) -> str | None:
    """Refuse without an LLM call when nothing retrieved is even loosely related.

    Uses the best vector similarity among the hits. The threshold comes from the golden set:
    off-topic questions score below it, every answerable question scores above it.
    """
    if min_cosine <= 0:
        return None
    cosines = [h.cosine for h in hits if h.cosine is not None]
    if not cosines:
        return None  # keyword-only retrieval: no similarity signal, let the LLM decide
    best = max(cosines)
    if best < min_cosine:
        return f"out of scope: best similarity {best:.3f} < {min_cosine}"
    return None


def prepare(
    question: str, embedder: Embedder, retrieve: RetrieveFn, guardrail_min_cosine: float = 0.0
) -> Prepared:
    t0 = time.perf_counter()
    qvec = embedder.embed_query(question)
    t1 = time.perf_counter()
    hits = retrieve(qvec)
    t2 = time.perf_counter()
    return Prepared(
        question=question,
        hits=hits,
        user_prompt=build_user_prompt(question, hits),
        timings_ms={"embed": _ms(t0, t1), "retrieve": _ms(t1, t2)},
        blocked=guardrail_check(hits, guardrail_min_cosine),
        t_start=t0,
    )


def finish(p: Prepared, result: LLMResult | None, llm_ms: float = 0.0) -> Answer:
    """Turn the LLM's text (or a guardrail block, when result is None) into an Answer."""
    timings = dict(p.timings_ms)
    if result is not None:
        timings["llm"] = round(llm_ms, 1)
    timings["total"] = _ms(p.t_start, time.perf_counter())

    if result is None or is_refusal(result.text):
        text, citations, invalid = REFUSAL, [], []
    else:
        text = result.text
        citations, invalid = parse_citations(text, p.hits)

    return Answer(
        question=p.question,
        text=text,
        refused=text == REFUSAL,
        citations=citations,
        invalid_citations=invalid,
        hits=p.hits,
        provider=result.provider if result else "guardrail",
        model=result.model if result else "",
        input_tokens=result.input_tokens if result else 0,
        output_tokens=result.output_tokens if result else 0,
        cost_usd=result.cost_usd if result else 0.0,
        timings_ms=timings,
        provider_errors=result.errors if result else [],
        guardrail=p.blocked,
    )


def answer_question(
    question: str,
    embedder: Embedder,
    retrieve: RetrieveFn,
    llm: LLMProvider,
    guardrail_min_cosine: float = 0.0,
) -> Answer:
    p = prepare(question, embedder, retrieve, guardrail_min_cosine)
    if p.blocked:
        return finish(p, None)
    t = time.perf_counter()
    result = llm.generate(SYSTEM_PROMPT, p.user_prompt)
    return finish(p, result, (time.perf_counter() - t) * 1000)
