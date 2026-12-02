from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "AI Study Assistant"
    database_url: str = "postgresql://study:study@localhost:5432/study"

    # Retrieval
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # bge v1.5 retrieves better when queries (not passages) get this instruction prefix.
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    chunk_config: str = "fixed-300-50"  # which chunking /search reads from
    preload_models: bool = True  # load the embedding model at startup, not on the first request
    top_k: int = 5  # chunks given to the LLM
    retrieval_mode: str = "hybrid"  # vector | keyword | hybrid
    retrieval_candidates: int = 20  # per method, before RRF fusion
    # Off by default: on the golden set neither MiniLM nor bge-reranker-base improved recall@5
    # over hybrid (0.900), and they cost 1.7 s / 12.9 s per query on a laptop CPU.
    rerank: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 20  # chunks the cross-encoder scores before keeping top_k

    # Guardrail: refuse before calling the LLM when the best vector similarity is below this.
    # Golden set: off-topic questions 0.48-0.54, lowest answerable 0.553. 0 disables.
    guardrail_min_cosine: float = 0.52

    # Answer cache (Postgres) and request log.
    cache_enabled: bool = True
    log_requests: bool = True
    rate_limit_per_min: int = 20  # /ask requests per client IP per minute; 0 disables

    # LLM providers, tried in this order: the first that answers wins (fallback chain).
    llm_providers: str = "ollama,gemini"
    llm_timeout_s: float = 120.0  # a 3B model on a laptop CPU can take a while
    llm_temperature: float = 0.0

    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    # Tried in order after gemini_model fails (e.g. its free daily quota is used up). Each
    # model has its own quota. Not used when one provider is forced (evals stay single-model).
    gemini_fallback_models: str = "gemini-3.1-flash-lite"
    # USD per 1M tokens, for cost/question. 0 = not set: copy the paid-tier prices for
    # gemini_model from ai.google.dev/pricing into .env (GEMINI_PRICE_IN / GEMINI_PRICE_OUT).
    gemini_price_in: float = 0.0
    gemini_price_out: float = 0.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
