import pytest

from eval.golden import GOLDEN_PATH, GoldenItem, load_golden


def test_item_rules():
    ok = dict(id="q001", question="What is g?", answer="9.8 m/s2", chapter=7)
    GoldenItem(**ok, source_pages=[130], type="direct", evidence=["quote"])
    with pytest.raises(ValueError):
        GoldenItem(**ok, source_pages=[130, 131], type="direct", evidence=["a", "b"])
    with pytest.raises(ValueError):
        GoldenItem(**ok, source_pages=[130], type="multi", evidence=["a"])
    with pytest.raises(ValueError):
        GoldenItem(**ok, source_pages=[130], type="direct", evidence=[])


@pytest.mark.skipif(not GOLDEN_PATH.exists(), reason="golden set not written yet")
def test_golden_file_is_valid():
    items = load_golden()
    assert len(items) >= 30
