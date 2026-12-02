"""Retrieval and answer metrics. Pure functions, so they're unit-tested without DB or LLM.

Pages are printed book pages. A retrieved chunk "covers" a page if
page_start <= page <= page_end (chunks can span a page boundary).
"""

import math
from collections.abc import Sequence

PageRange = tuple[int, int]  # (page_start, page_end) of a retrieved chunk


def covers(chunk: PageRange, page: int) -> bool:
    return chunk[0] <= page <= chunk[1]


def relevant(chunk: PageRange, source_pages: Sequence[int]) -> bool:
    return any(covers(chunk, p) for p in source_pages)


def recall_at_k(chunks: Sequence[PageRange], source_pages: Sequence[int], k: int) -> float:
    """Fraction of source pages covered by the top-k chunks.

    For a one-page ("direct") question this is 1 or 0; for multi-page questions it gives partial
    credit, e.g. 0.5 when one of two needed pages was retrieved.
    """
    top = chunks[:k]
    found = sum(1 for p in set(source_pages) if any(covers(c, p) for c in top))
    return found / len(set(source_pages))


def reciprocal_rank(chunks: Sequence[PageRange], source_pages: Sequence[int]) -> float:
    """1 / rank of the first chunk covering any source page; 0 if none does."""
    for rank, c in enumerate(chunks, start=1):
        if relevant(c, source_pages):
            return 1.0 / rank
    return 0.0


def citation_precision(cited: Sequence[PageRange], source_pages: Sequence[int]) -> float | None:
    """Fraction of cited chunks that cover a source page. None when nothing was cited."""
    if not cited:
        return None
    return sum(relevant(c, source_pages) for c in cited) / len(cited)


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile (pct in 0..100)."""
    if not values:
        return math.nan
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def mean(values: Sequence[float | None]) -> float:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else math.nan
