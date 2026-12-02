"""Parse textbook PDFs into clean page text with page numbers.

Written for NCERT PDFs (one chapter per file), but nothing here is NCERT-only except the
header words in RUNNING_HEADERS and the CHAPTER heading pattern.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

# Words that appear as the running header at the top of NCERT pages, besides the chapter title.
RUNNING_HEADERS = {"PHYSICS", "APPENDICES", "ANSWERS"}
FOOTER_RE = re.compile(r"^\s*Reprint\s+\d{4}-\d{2}\s*$")
CHAPTER_RE = re.compile(r"^CHAPTER\s+([A-Z]+)$")
_NUMBERS = ["ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE", "TEN"]
_NUMBERS += ["ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN"]
NUMBER_WORDS = {w: i for i, w in enumerate(_NUMBERS, start=1)}
# Windows-1252 punctuation that some PDFs leave as C1 control characters.
CP1252_FIXES = str.maketrans({"\x91": "‘", "\x92": "’", "\x93": "“", "\x94": "”", "\x96": "–"})


@dataclass
class Page:
    index: int  # 0-based page index in the PDF file
    printed: int | None  # page number printed in the book, used for citations
    text: str


@dataclass
class ParsedDoc:
    file_name: str
    chapter_no: int | None
    chapter_title: str
    pages: list[Page]


def decode_symbol_font(text: str) -> str:
    """Some PDFs map ASCII into the Private Use Area (U+F020..U+F0FF); shift it back."""
    return "".join(chr(ord(c) - 0xF000) if 0xF020 <= ord(c) <= 0xF0FF else c for c in text)


def _header_lines(lines: list[str], chapter_title: str) -> int:
    """How many of the first lines are running header (page number / book or chapter title)."""
    n = 0
    for line in lines[:2]:
        s = line.strip()
        if s.isdigit() or s in RUNNING_HEADERS or (chapter_title and s == chapter_title):
            n += 1
        else:
            break
    return n


def _printed_number(lines: list[str]) -> int | None:
    for line in lines[:2]:
        if line.strip().isdigit():
            return int(line.strip())
    return None


def clean_text(text: str) -> str:
    """Join lines into flowing text: fix hyphenated breaks, collapse whitespace."""
    text = text.translate(CP1252_FIXES)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # "infinit-\nesimally" -> "infinitesimally"
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_page(raw: str, chapter_title: str) -> tuple[int | None, str]:
    """Return (printed page number, page text without header and footer)."""
    lines = decode_symbol_font(raw).splitlines()
    printed = _printed_number(lines)
    lines = lines[_header_lines(lines, chapter_title) :]
    lines = [ln for ln in lines if not FOOTER_RE.match(ln)]
    return printed, clean_text("\n".join(lines))


def detect_chapter(page_texts: list[str], file_name: str) -> tuple[int | None, str]:
    """Chapter number and title from the first page; for appendices/answers, the running header
    (which may only appear from the second page on)."""
    tops = [
        [ln.strip() for ln in decode_symbol_font(t).splitlines() if ln.strip()][:3]
        for t in page_texts[:3]
    ]
    if tops and len(tops[0]) >= 2 and (m := CHAPTER_RE.match(tops[0][0])):
        return NUMBER_WORDS.get(m.group(1)), tops[0][1]
    for lines in tops:
        for line in lines:
            if line in RUNNING_HEADERS - {"PHYSICS"}:
                return None, line.title()
    return None, Path(file_name).stem


def fill_printed_numbers(pages: list[Page]) -> None:
    """Pages without a printed number (e.g. a chapter's first page) get one from their neighbours.

    Printed numbers run consecutively inside one PDF, so offset = printed - index is constant.
    """
    offsets = [p.printed - p.index for p in pages if p.printed is not None]
    if not offsets:
        return
    offset = max(set(offsets), key=offsets.count)
    for p in pages:
        if p.printed is None:
            p.printed = p.index + offset


def parse_pdf(path: str | Path) -> ParsedDoc:
    path = Path(path)
    with pymupdf.open(path) as doc:
        raws = [page.get_text() for page in doc]
    chapter_no, chapter_title = detect_chapter(raws, path.name)
    pages = []
    for i, raw in enumerate(raws):
        if i == 0 and chapter_no is not None:
            # Drop the "CHAPTER SEVEN / GRAVITATION" heading itself; keep the body.
            raw = "\n".join(decode_symbol_font(raw).splitlines()[2:])
        printed, text = clean_page(raw, chapter_title)
        pages.append(Page(index=i, printed=printed, text=text))
    fill_printed_numbers(pages)
    return ParsedDoc(path.name, chapter_no, chapter_title, pages)
