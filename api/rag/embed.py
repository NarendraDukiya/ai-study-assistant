"""Local embedding model (sentence-transformers), loaded once per process."""

from functools import lru_cache

import numpy as np

from api.config import get_settings


class Embedder:
    def __init__(self, model_name: str, query_prefix: str = "") -> None:
        # Imported here so modules that only need the type don't pay torch's import time.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.query_prefix = query_prefix
        self.model = SentenceTransformer(model_name, device="cpu")
        self.dim = self.model.get_embedding_dimension()

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode(self.query_prefix + text, normalize_embeddings=True)

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
        )


@lru_cache
def get_embedder() -> Embedder:
    s = get_settings()
    return Embedder(s.embedding_model, s.query_prefix)
