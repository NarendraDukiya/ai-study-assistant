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

# Agent mode: the model gets the question with a first search already done, and can call tools
# for more before answering. Kept fixed (never formatted per request) so Ollama's KV cache holds it.
AGENT_SYSTEM_PROMPT = f"""You are a study assistant for school students. You answer questions \
using ONLY passages from the student's textbook, which you get through tools.

The question comes with the results of a first search. Before answering:
- Check whether those sources cover EVERY part of the question.
- If a part is missing, call search_textbook with a short query for just that part. Use \
get_page to read a page you were pointed to, and list_chapters to see what the book covers.
- Do not repeat a search you already made. Stop searching once the sources are enough.

When you answer:
- After each sentence, cite the source numbers it is based on, like [S1] or [S2][S3]. Only \
cite labels you were given.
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


def format_source(n: int, hit: Hit) -> str:
    """One numbered source block, as the LLM sees it: [S2] (7. GRAVITATION, p. 136)\\ntext"""
    where = f"{format_chapter(hit)}, p. {format_pages(hit.page_start, hit.page_end)}"
    return f"[S{n}] ({where})\n{hit.text}"


def build_user_prompt(question: str, hits: list[Hit]) -> str:
    blocks = [format_source(i, h) for i, h in enumerate(hits, start=1)]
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
