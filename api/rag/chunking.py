"""Split a document's pages into overlapping chunks that remember which pages they came from.

Sizes are counted in words (about 1.3 tokens per word for English textbook prose).
Chunks may cross a page boundary; each chunk keeps page_start and page_end so citations
and evaluation can match on any page the chunk covers.
"""

from dataclasses import dataclass

from api.rag.pdf import Page


@dataclass
class Chunk:
    index: int
    text: str
    page_start: int  # printed page numbers (fall back to PDF index + 1)
    page_end: int
    n_words: int


def chunk_fixed(pages: list[Page], size: int = 300, overlap: int = 50) -> list[Chunk]:
    """Fixed-size sliding window over all words of the document."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")

    words: list[str] = []
    word_page: list[int] = []
    for p in pages:
        page_no = p.printed if p.printed is not None else p.index + 1
        for w in p.text.split():
            words.append(w)
            word_page.append(page_no)

    chunks: list[Chunk] = []
    step = size - overlap
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        # A short tail already covered by the previous chunk's overlap adds nothing.
        if chunks and end - start <= overlap:
            break
        chunks.append(
            Chunk(
                index=len(chunks),
                text=" ".join(words[start:end]),
                page_start=word_page[start],
                page_end=word_page[end - 1],
                n_words=end - start,
            )
        )
        if end == len(words):
            break
        start += step
    return chunks
