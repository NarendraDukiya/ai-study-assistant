"""LLM-as-judge for answer correctness and faithfulness.

One call per answer returns both verdicts as JSON. The judge's reliability is itself measured
by hand-labelling a sample and checking agreement (see the plan, milestone 6).
"""

import json
from dataclasses import dataclass

from api.rag.generate import GeminiProvider, LLMError

JUDGE_SYSTEM = """You grade answers from a textbook study assistant. Be strict and consistent.

You get: a QUESTION, a REFERENCE answer written by a teacher, the SOURCES (textbook passages) the \
assistant was given, and the assistant's ANSWER.

Return JSON with exactly these keys:
- "correctness": "correct" if the ANSWER gives the key facts of the REFERENCE with nothing \
wrong; "partial" if it is right but misses an important part of the REFERENCE; "incorrect" if \
it is wrong, contradicts the REFERENCE, or does not answer.
- "faithful": true if every factual claim in the ANSWER is supported by the SOURCES, false if \
any claim is not in the SOURCES (even if it is true in the real world).
- "reason": one short sentence explaining the verdicts.

Ignore citation markers like [S1] and differences in wording or formula notation."""


@dataclass
class Verdict:
    correctness: str  # correct | partial | incorrect | error
    faithful: bool | None
    reason: str
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def score(self) -> float | None:
        return {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}.get(self.correctness)


def judge_answer(
    judge: GeminiProvider, question: str, reference: str, sources: list[str], answer: str
) -> Verdict:
    src = "\n\n".join(f"[S{i}] {t}" for i, t in enumerate(sources, start=1))
    user = f"QUESTION: {question}\n\nREFERENCE: {reference}\n\nSOURCES:\n{src}\n\nANSWER: {answer}"
    try:
        r = judge.generate(JUDGE_SYSTEM, user, json_mode=True)
        data = json.loads(r.text)
        c = str(data.get("correctness", "")).lower()
        if c not in {"correct", "partial", "incorrect"}:
            raise ValueError(f"bad correctness {c!r}")
        return Verdict(
            c,
            bool(data.get("faithful")),
            str(data.get("reason", "")),
            r.input_tokens,
            r.output_tokens,
        )
    except (LLMError, ValueError) as exc:  # json.JSONDecodeError is a ValueError
        return Verdict("error", None, f"judge failed: {exc}"[:300])
