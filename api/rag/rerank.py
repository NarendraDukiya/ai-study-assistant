"""Cross-encoder reranker: scores (question, chunk) pairs jointly, which is far more accurate
than comparing two separately computed embeddings, but too slow to run over the whole book.
So it reorders a short candidate list from hybrid search."""

from dataclasses import replace
from functools import lru_cache

from api.config import get_settings
from api.rag.retrieve import Hit


class Reranker:
    def __init__(self, model_name: str, max_length: int = 512) -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.model = CrossEncoder(model_name, device="cpu", max_length=max_length)

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        if not hits:
            return []
        scores = self.model.predict([(query, h.text) for h in hits], batch_size=32)
        ranked = sorted(zip(hits, scores, strict=True), key=lambda p: float(p[1]), reverse=True)
        return [replace(h, score=float(s)) for h, s in ranked[:k]]


@lru_cache
def get_reranker() -> Reranker:
    return Reranker(get_settings().reranker_model)
