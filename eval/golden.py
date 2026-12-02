"""Golden evaluation set: schema, loading, and checks against the source PDFs.

    uv run python -m eval.golden            # schema + counts + verify evidence quotes in the PDFs
    uv run python -m eval.golden --no-pdf   # schema + counts only (no PDFs needed, used in CI)

Each row of eval/golden.jsonl:
    id, question, answer, source_pages (printed book pages), type, chapter,
    evidence (one verbatim quote per source page, so page numbers can be machine-checked),
    reviewed (set true once a human has checked the row).
"""

import argparse
import re
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

GOLDEN_PATH = Path(__file__).resolve().parent / "golden.jsonl"
PDF_DIR = Path(__file__).resolve().parent.parent / "data" / "pdfs"
TARGET = {"direct": 60, "multi": 20, "unanswerable": 20}


class GoldenItem(BaseModel):
    id: str = Field(pattern=r"^q\d{3}$")
    question: str = Field(min_length=5)
    answer: str = Field(min_length=2)
    source_pages: list[int]
    type: Literal["direct", "multi", "unanswerable"]
    chapter: int | None
    evidence: list[str]
    reviewed: bool = False

    @model_validator(mode="after")
    def _consistent(self) -> "GoldenItem":
        n = len(self.source_pages)
        if self.type == "unanswerable" and (n or self.evidence):
            raise ValueError(f"{self.id}: unanswerable must have no pages/evidence")
        if self.type == "direct" and n != 1:
            raise ValueError(f"{self.id}: direct needs exactly 1 source page")
        if self.type == "multi" and n < 2:
            raise ValueError(f"{self.id}: multi needs 2+ source pages")
        if self.type != "unanswerable" and len(self.evidence) != n:
            raise ValueError(f"{self.id}: need one evidence quote per source page")
        return self


def load_golden(path: Path = GOLDEN_PATH) -> list[GoldenItem]:
    items = [
        GoldenItem.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dupes = [i for i, c in Counter(x.id for x in items).items() if c > 1]
    if dupes:
        raise ValueError(f"duplicate ids: {dupes}")
    return items


def _norm(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def verify_evidence(items: list[GoldenItem], pdf_dir: Path = PDF_DIR) -> list[str]:
    """Each evidence quote must appear on its cited page. Returns problems found."""
    from api.rag.pdf import parse_pdf

    page_text: dict[int, str] = {}
    for f in sorted(pdf_dir.glob("*.pdf")):
        for p in parse_pdf(f).pages:
            if p.printed is not None:
                page_text[p.printed] = page_text.get(p.printed, "") + " " + _norm(p.text)

    problems = []
    for it in items:
        for page, quote in zip(it.source_pages, it.evidence, strict=True):
            q = _norm(quote)
            if q in page_text.get(page, ""):
                continue
            found = [pg for pg, t in page_text.items() if q in t]
            where = f"found on p.{found}" if found else "not found anywhere"
            problems.append(f"{it.id} p.{page}: quote {where}: {quote[:60]!r}")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true", help="skip checking quotes against PDFs")
    args = ap.parse_args()

    items = load_golden()
    counts = Counter(i.type for i in items)
    reviewed = sum(i.reviewed for i in items)
    print(f"{len(items)} items  {dict(counts)}  target {TARGET}  reviewed {reviewed}/{len(items)}")
    if not args.no_pdf:
        problems = verify_evidence(items)
        for p in problems:
            print("  PROBLEM", p)
        print(
            "evidence: all quotes found on their pages"
            if not problems
            else f"{len(problems)} problems"
        )
        if problems:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
