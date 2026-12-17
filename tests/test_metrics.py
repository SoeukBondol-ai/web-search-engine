import math

import pytest

from webdev_search.evaluation.metrics import (
    average_precision,
    build_pool,
    evaluate,
    ndcg_at_k,
    precision_at_k,
    reciprocal_rank,
)

JUDGED = {"d1": 2, "d3": 1, "d9": 2}
RANKING = ["d1", "d2", "d3", "d4"]


def test_precision_at_k() -> None:
    assert precision_at_k(RANKING, JUDGED, k=4) == pytest.approx(0.5)


def test_average_precision() -> None:
    # hits at ranks 1 and 3; 3 relevant docs in total
    assert average_precision(RANKING, JUDGED) == pytest.approx((1 / 1 + 2 / 3) / 3)


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(["d2", "d3"], JUDGED) == pytest.approx(0.5)


def test_ndcg_perfect_and_partial() -> None:
    assert ndcg_at_k(["d1", "d9", "d3"], JUDGED) == pytest.approx(1.0)
    actual = 2 / math.log2(2) + 1 / math.log2(4)
    ideal = 2 / math.log2(2) + 2 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKING, JUDGED) == pytest.approx(actual / ideal)


def test_evaluate_and_pool() -> None:
    result = evaluate({"q1": RANKING}, {"q1": JUDGED})
    assert result["n_queries"] == 1
    pool = build_pool([{"q1": ["a", "b"]}, {"q1": ["b", "c"]}, {"q1": ["d"]}])
    assert pool["q1"] == ["a", "b", "c", "d"]
    with pytest.raises(ValueError):
        build_pool([{"q1": ["a"]}])


def test_evaluate_names_metrics_by_cutoff() -> None:
    result = evaluate({"q1": RANKING}, {"q1": JUDGED}, k=4)
    assert result["P@4"] == pytest.approx(0.5)
    assert "nDCG@4" in result
    assert "P@10" not in result


def test_evaluate_without_judged_queries() -> None:
    assert evaluate({"q1": RANKING}, {"q2": JUDGED})["n_queries"] == 0
