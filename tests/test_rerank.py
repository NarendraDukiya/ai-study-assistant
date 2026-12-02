from api.rag.rerank import Reranker
from api.rag.retrieve import Hit


class FakeCrossEncoder:
    """Scores a pair by how many question words appear in the chunk."""

    def predict(self, pairs, batch_size=32):
        return [sum(w in text for w in q.split()) for q, text in pairs]


def test_rerank_orders_by_cross_encoder_score_and_cuts_to_k():
    r = Reranker.__new__(Reranker)  # skip loading a real model
    r.model = FakeCrossEncoder()
    hits = [
        Hit(1, 0.9, "b", 1, "c", 1, 1, "unrelated text"),
        Hit(2, 0.5, "b", 1, "c", 2, 2, "torque is the moment of force"),
        Hit(3, 0.7, "b", 1, "c", 3, 3, "moment of inertia"),
    ]
    out = r.rerank("moment of force", hits, k=2)
    assert [h.chunk_id for h in out] == [2, 3]
    assert out[0].score == 3.0
    assert r.rerank("q", [], k=5) == []
