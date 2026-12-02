-- Idempotent schema; applied by `python -m api.rag.ingest` before loading.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id            BIGSERIAL PRIMARY KEY,
    book          TEXT NOT NULL,
    file_name     TEXT NOT NULL,
    chapter_no    INT,
    chapter_title TEXT NOT NULL,
    page_count    INT NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (book, file_name)
);

-- One row per chunk. chunk_config (e.g. 'fixed-300-50') lets several chunkings of the same
-- book live side by side, so chunk-size experiments don't overwrite each other.
CREATE TABLE IF NOT EXISTS chunks (
    id           BIGSERIAL PRIMARY KEY,
    document_id  BIGINT NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    chunk_config TEXT NOT NULL,
    chunk_index  INT NOT NULL,
    page_start   INT NOT NULL,
    page_end     INT NOT NULL,
    n_words      INT NOT NULL,
    text         TEXT NOT NULL,
    UNIQUE (document_id, chunk_config, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_config_idx ON chunks (chunk_config);

-- Embeddings from BAAI/bge-small-en-v1.5 (384 dims, L2-normalised). Changing the embedding
-- model to one with another size means changing this column and re-ingesting.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedding vector(384);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- Full-text search (English stemming, stop words removed), kept in sync by Postgres itself.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('english', text)) STORED;
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);

-- Exact-match answer cache. The key hashes the normalised question together with everything
-- that changes the answer (retrieval settings, model, prompt), so a config change never serves
-- an answer produced under the old one.
CREATE TABLE IF NOT EXISTS answer_cache (
    key        TEXT PRIMARY KEY,
    response   JSONB NOT NULL,
    hits       INT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per /ask request: what was asked, what happened, how long each step took, what it cost.
CREATE TABLE IF NOT EXISTS request_log (
    id                  BIGSERIAL PRIMARY KEY,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    endpoint            TEXT NOT NULL,
    question            TEXT NOT NULL,
    cached              BOOLEAN NOT NULL DEFAULT false,
    refused             BOOLEAN,
    guardrail           TEXT,
    provider            TEXT,
    model               TEXT,
    input_tokens        INT,
    output_tokens       INT,
    cost_usd            DOUBLE PRECISION,
    timings_ms          JSONB,
    retrieved_chunk_ids BIGINT[],
    cited_chunk_ids     BIGINT[],
    error               TEXT
);
CREATE INDEX IF NOT EXISTS request_log_created_idx ON request_log (created_at);
