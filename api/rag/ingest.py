"""Ingest PDFs: parse -> clean -> chunk -> store in Postgres.

Usage:
    uv run python -m api.rag.ingest data/pdfs --book "NCERT Physics Class XI Part I"

Re-running is safe: a document's chunks for the same chunk config are replaced.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from api.config import get_settings
from api.db import apply_schema
from api.rag.chunking import Chunk, chunk_fixed
from api.rag.embed import get_embedder
from api.rag.pdf import ParsedDoc, parse_pdf


def store(
    conn: psycopg.Connection,
    book: str,
    doc: ParsedDoc,
    config: str,
    chunks: list[Chunk],
    embeddings: np.ndarray,
) -> int:
    doc_id = conn.execute(
        """
        INSERT INTO documents (book, file_name, chapter_no, chapter_title, page_count)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (book, file_name) DO UPDATE
            SET chapter_no = EXCLUDED.chapter_no,
                chapter_title = EXCLUDED.chapter_title,
                page_count = EXCLUDED.page_count
        RETURNING id
        """,
        (book, doc.file_name, doc.chapter_no, doc.chapter_title, len(doc.pages)),
    ).fetchone()[0]
    conn.execute(
        "DELETE FROM chunks WHERE document_id = %s AND chunk_config = %s", (doc_id, config)
    )
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO chunks
                (document_id, chunk_config, chunk_index, page_start, page_end, n_words, text,
                 embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            [
                (doc_id, config, c.index, c.page_start, c.page_end, c.n_words, c.text, e)
                for c, e in zip(chunks, embeddings, strict=True)
            ],
        )
    return doc_id


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("pdf_dir", type=Path)
    ap.add_argument("--book", required=True, help="book name shown in citations")
    ap.add_argument("--size", type=int, default=300, help="chunk size in words")
    ap.add_argument("--overlap", type=int, default=50, help="overlap in words")
    ap.add_argument(
        "--skip", nargs="*", default=["keph1ps.pdf"], help="files to skip (front matter)"
    )
    args = ap.parse_args()

    config = f"fixed-{args.size}-{args.overlap}"
    files = sorted(f for f in args.pdf_dir.glob("*.pdf") if f.name not in args.skip)
    if not files:
        raise SystemExit(f"no PDFs found in {args.pdf_dir}")

    t0 = time.perf_counter()
    total = 0
    embedder = get_embedder()
    print(f"embedding model: {embedder.model_name} ({embedder.dim} dims)")
    with psycopg.connect(get_settings().database_url) as conn:
        apply_schema(conn)
        conn.commit()
        register_vector(conn)
        for f in files:
            doc = parse_pdf(f)
            chunks = chunk_fixed(doc.pages, args.size, args.overlap)
            embeddings = embedder.embed_passages([c.text for c in chunks])
            store(conn, args.book, doc, config, chunks, embeddings)
            conn.commit()
            total += len(chunks)
            pages = f"p. {doc.pages[0].printed}-{doc.pages[-1].printed}"
            print(f"{f.name:14} {doc.chapter_title[:45]:45} {pages:12} {len(chunks):4} chunks")
    print(f"done: {len(files)} files, {total} chunks ({config}) in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
