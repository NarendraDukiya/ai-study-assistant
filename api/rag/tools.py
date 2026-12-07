"""Tools the agent's LLM can call: search the book, read a page, list the chapters.

The Toolbox only validates arguments and runs the backends; giving chunks their [S#] labels and
capping how much text goes back to the LLM is the agent loop's job (api/rag/agent.py). The
backends are plain functions, so tests can swap in fakes and the API/eval wire in Postgres.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field, ValidationError

from api.rag.generate import ToolCall, ToolSpec
from api.rag.retrieve import Hit

SEARCH_DEFAULT_K = 5
SEARCH_MAX_K = 8
PAGE_MAX_CHUNKS = 6  # a page is ~2-4 chunks of 150 words; more means the page number is shared


class SearchArgs(BaseModel):
    query: str = Field(..., min_length=2, max_length=200)
    k: int = Field(SEARCH_DEFAULT_K, ge=1, le=SEARCH_MAX_K)


class PageArgs(BaseModel):
    page: int = Field(..., ge=1, le=5000)


class NoArgs(BaseModel):
    pass


TOOLS: list[ToolSpec] = [
    ToolSpec(
        "search_textbook",
        "Search the textbook (keyword + meaning) and return the most relevant passages.",
        {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to look for, e.g. 'escape speed of the earth'",
                },
                "k": {
                    "type": "integer",
                    "description": f"How many passages (default {SEARCH_DEFAULT_K})",
                    "minimum": 1,
                    "maximum": SEARCH_MAX_K,
                },
            },
            "required": ["query"],
        },
    ),
    ToolSpec(
        "get_page",
        "Return the text of one printed page of the textbook.",
        {
            "type": "object",
            "properties": {"page": {"type": "integer", "description": "Printed page number"}},
            "required": ["page"],
        },
    ),
    ToolSpec("list_chapters", "List the book's chapters with their page ranges."),
]

ARG_MODELS: dict[str, type[BaseModel]] = {
    "search_textbook": SearchArgs,
    "get_page": PageArgs,
    "list_chapters": NoArgs,
}


@dataclass
class Chapter:
    book: str
    chapter_no: int | None
    chapter_title: str
    page_start: int
    page_end: int


@dataclass
class ToolOutcome:
    hits: list[Hit] = field(default_factory=list)  # chunks (search_textbook, get_page)
    text: str = ""  # anything else for the LLM (list_chapters)
    error: str | None = None  # invalid call or backend failure; shown to the LLM
    args: dict = field(default_factory=dict)  # validated args (defaults filled in)
    ms: float = 0.0


SearchFn = Callable[[str, int], list[Hit]]
PageFn = Callable[[int], list[Hit]]
ChaptersFn = Callable[[], list[Chapter]]


class Toolbox:
    def __init__(self, search: SearchFn, page: PageFn, chapters: ChaptersFn) -> None:
        self.search, self.page, self.chapters = search, page, chapters

    def run(self, call: ToolCall) -> ToolOutcome:
        """Never raises: a bad tool name, bad args or a failing backend become an error the LLM
        reads (and can recover from), not an error for the user."""
        t0 = time.perf_counter()
        out = self._run(call)
        out.ms = round((time.perf_counter() - t0) * 1000, 1)
        return out

    def _run(self, call: ToolCall) -> ToolOutcome:
        model = ARG_MODELS.get(call.name)
        if model is None:
            return ToolOutcome(error=f"unknown tool '{call.name}'; use one of {list(ARG_MODELS)}")
        try:
            args = model.model_validate(call.args or {})
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(map(str, e['loc'])) or 'args'}: {e['msg']}" for e in exc.errors()
            )
            return ToolOutcome(error=f"invalid arguments for {call.name}: {problems}")
        argd = args.model_dump()
        try:
            if isinstance(args, SearchArgs):
                return ToolOutcome(hits=self.search(args.query, args.k), args=argd)
            if isinstance(args, PageArgs):
                hits = self.page(args.page)
                if not hits:
                    return ToolOutcome(error=f"page {args.page} is not in the book", args=argd)
                return ToolOutcome(hits=hits, args=argd)
            return ToolOutcome(text=format_chapters(self.chapters()), args=argd)
        except Exception as exc:  # noqa: BLE001 - a DB hiccup is reported to the LLM, not raised
            from api.debug import no_catch

            if no_catch():
                raise
            return ToolOutcome(error=f"{call.name} failed: {type(exc).__name__}", args=argd)


def format_chapters(chapters: list[Chapter]) -> str:
    lines = []
    for c in chapters:
        name = f"{c.chapter_no}. {c.chapter_title}" if c.chapter_no else c.chapter_title
        lines.append(f"- {name} (pp. {c.page_start}-{c.page_end}, {c.book})")
    return "\n".join(lines) or "(no chapters)"


# --- Postgres backends -------------------------------------------------------------------------

_COLS = "d.book, d.chapter_no, d.chapter_title, c.page_start, c.page_end, c.text"

PAGE_SQL = f"""
SELECT c.id, 0.0 AS score, {_COLS}
FROM chunks c
JOIN documents d ON d.id = c.document_id
WHERE c.chunk_config = %(config)s AND c.page_start <= %(page)s AND c.page_end >= %(page)s
ORDER BY d.id, c.chunk_index
LIMIT %(limit)s
"""

CHAPTERS_SQL = """
SELECT d.book, d.chapter_no, d.chapter_title, min(c.page_start), max(c.page_end)
FROM documents d
JOIN chunks c ON c.document_id = d.id AND c.chunk_config = %(config)s
GROUP BY d.id
ORDER BY d.book, d.chapter_no NULLS LAST, min(c.page_start)
"""


def fetch_page(pool: ConnectionPool, config: str, page: int) -> list[Hit]:
    """Chunks whose page range covers `page` (chunks can span a page boundary)."""
    with pool.connection() as conn:
        rows = conn.execute(
            PAGE_SQL, {"config": config, "page": page, "limit": PAGE_MAX_CHUNKS}
        ).fetchall()
    return [Hit(*row) for row in rows]


def fetch_chapters(pool: ConnectionPool, config: str) -> list[Chapter]:
    with pool.connection() as conn:
        rows = conn.execute(CHAPTERS_SQL, {"config": config}).fetchall()
    return [Chapter(*row) for row in rows]
