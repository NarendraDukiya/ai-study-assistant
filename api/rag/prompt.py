"""Prompt with numbered sources, and parsing of the [S#] citations in the answer."""

import re
from dataclasses import dataclass

from api.rag.retrieve import Hit

REFUSAL = "I don't know from these books."

SYSTEM_PROMPT = f"""You are a study assistant for school students. Answer the question using \
ONLY the numbered sources, which are passages from the student's textbook.

Rules:
- After each sentence, cite the source numbers it is based on, like [S1] or [S2][S3].
- If the sources do not contain the answer, reply with exactly: {REFUSAL}
- Do not use knowledge from outside the sources.
- Keep the answer short (2-5 sentences). Write formulas in plain text, e.g. F = G m1 m2 / r^2."""

CITATION_RE = re.compile(r"\[S(\d+)\]")


@dataclass
class Citation:
    label: str  # "S2"
    chunk_id: int
    chapter: str
    pages: str


def format_pages(start: int, end: int) -> str:
    return str(start) if start == end else f"{start}-{end}"


def format_chapter(hit: Hit) -> str:
    return f"{hit.chapter_no}. {hit.chapter_title}" if hit.chapter_no else hit.chapter_title


def build_user_prompt(question: str, hits: list[Hit]) -> str:
    blocks = [
        f"[S{i}] ({format_chapter(h)}, p. {format_pages(h.page_start, h.page_end)})\n{h.text}"
        for i, h in enumerate(hits, start=1)
    ]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def is_refusal(answer: str) -> bool:
    norm = answer.replace("’", "'").lower()
    return "i don't know from these books" in norm or "i do not know from these books" in norm


def parse_citations(answer: str, hits: list[Hit]) -> tuple[list[Citation], list[str]]:
    """Citations in order of first use, plus labels that point at no source (model errors)."""
    seen: set[int] = set()
    citations: list[Citation] = []
    invalid: list[str] = []
    for m in CITATION_RE.finditer(answer):
        n = int(m.group(1))
        if n in seen:
            continue
        seen.add(n)
        if 1 <= n <= len(hits):
            h = hits[n - 1]
            citations.append(
                Citation(
                    f"S{n}", h.chunk_id, format_chapter(h), format_pages(h.page_start, h.page_end)
                )
            )
        else:
            invalid.append(f"S{n}")
    return citations, invalid
