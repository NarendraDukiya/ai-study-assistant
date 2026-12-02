import pytest

from api.rag.chunking import chunk_fixed
from api.rag.pdf import (
    Page,
    clean_page,
    clean_text,
    decode_symbol_font,
    detect_chapter,
    fill_printed_numbers,
)


def test_decode_symbol_font():
    encoded = "".join(chr(0xF000 + ord(c)) for c in "GRAVITATION 7.1")
    assert decode_symbol_font(encoded) == "GRAVITATION 7.1"
    assert decode_symbol_font("plain ∆x") == "plain ∆x"


def test_clean_page_strips_header_and_footer():
    raw = "MOTION IN A STRAIGHT LINE\n15\nThe average velocity\nis defined.\nReprint 2026-27\n"
    printed, text = clean_page(raw, "MOTION IN A STRAIGHT LINE")
    assert printed == 15
    assert text == "The average velocity is defined."


def test_clean_page_number_first():
    printed, text = clean_page("128\nPHYSICS\nBody text.", "GRAVITATION")
    assert (printed, text) == (128, "Body text.")


def test_clean_text_joins_hyphenated_words():
    assert clean_text("infinit-\nesimally   small\n") == "infinitesimally small"


def test_detect_chapter():
    assert detect_chapter(["CHAPTER SEVEN\nGRAVITATION\n7.1 INTRO"], "keph107.pdf") == (
        7,
        "GRAVITATION",
    )
    # Answers: header only appears on the second page.
    pages = ["160\nPHYSICS\nChapter 1", "ANSWERS\n161\n..."]
    assert detect_chapter(pages, "keph1an.pdf") == (None, "Answers")
    assert detect_chapter(["no header"], "notes.pdf") == (None, "notes")


def test_fill_printed_numbers_uses_offset():
    pages = [Page(0, None, "a"), Page(1, 128, "b"), Page(2, 129, "c")]
    fill_printed_numbers(pages)
    assert [p.printed for p in pages] == [127, 128, 129]


def test_chunk_fixed_overlap_and_pages():
    pages = [Page(0, 10, " ".join(f"a{i}" for i in range(6))), Page(1, 11, "b0 b1 b2 b3")]
    chunks = chunk_fixed(pages, size=4, overlap=1)
    assert [c.text for c in chunks] == ["a0 a1 a2 a3", "a3 a4 a5 b0", "b0 b1 b2 b3"]
    assert [(c.page_start, c.page_end) for c in chunks] == [(10, 10), (10, 11), (11, 11)]
    assert [c.index for c in chunks] == [0, 1, 2]


def test_chunk_fixed_no_tiny_tail():
    pages = [Page(0, 1, " ".join(str(i) for i in range(5)))]
    chunks = chunk_fixed(pages, size=4, overlap=2)
    # Window 0-3, then 2-4; no third chunk that would only repeat overlap.
    assert [c.text for c in chunks] == ["0 1 2 3", "2 3 4"]


def test_chunk_fixed_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_fixed([], size=10, overlap=10)
