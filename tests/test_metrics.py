import math

from eval.metrics import (
    citation_precision,
    covers,
    mean,
    percentile,
    recall_at_k,
    reciprocal_rank,
)


def test_covers_page_range():
    assert covers((129, 130), 130)
    assert not covers((129, 130), 131)


def test_recall_direct_and_multi():
    chunks = [(10, 10), (20, 21), (5, 5)]
    assert recall_at_k(chunks, [21], k=5) == 1.0
    assert recall_at_k(chunks, [5], k=2) == 0.0  # p.5 only at rank 3
    assert recall_at_k(chunks, [10, 99], k=5) == 0.5  # multi: one of two pages found


def test_reciprocal_rank():
    chunks = [(1, 1), (2, 3), (3, 3)]
    assert reciprocal_rank(chunks, [3]) == 0.5
    assert reciprocal_rank(chunks, [9]) == 0.0


def test_citation_precision():
    assert citation_precision([(10, 11), (40, 40)], [11]) == 0.5
    assert citation_precision([], [11]) is None


def test_percentile_and_mean():
    vals = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    assert percentile(vals, 50) == 500
    assert percentile(vals, 95) == 1000
    assert mean([1.0, None, 3.0]) == 2.0
    assert math.isnan(mean([None]))


def test_rrf_fuse_rewards_agreement():
    from api.rag.retrieve import Hit, rrf_fuse

    def h(cid):
        return Hit(cid, 0.0, "b", 1, "c", 1, 1, "t")

    vector = [h(1), h(2), h(3)]
    keyword = [h(3), h(4), h(1)]
    fused = rrf_fuse([vector, keyword], k=3, rrf_k=60)
    # 1: 1/61 + 1/63, 3: 1/63 + 1/61 (tie, vector's first-seen order kept), then 2 (1/62).
    assert [x.chunk_id for x in fused] == [1, 3, 2]
    assert fused[0].score == 1 / 61 + 1 / 63
    assert rrf_fuse([[], []], k=5) == []
