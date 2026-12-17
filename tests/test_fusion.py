import pytest

from webdev_search.corpus import Ranking
from webdev_search.retrieval.fusion import HybridRetriever, reciprocal_rank_fusion


class FixedRetriever:
    def __init__(self, ranking: Ranking) -> None:
        self.ranking = ranking

    def search(self, query: str, k: int) -> Ranking:
        return self.ranking[:k]


def test_rrf_rewards_documents_ranked_well_by_both_systems() -> None:
    fused = reciprocal_rank_fusion([[("a", 9.0), ("b", 1.0)], [("b", 0.9), ("c", 0.1)]], rrf_k=60)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert max(fused, key=fused.__getitem__) == "b"


def test_hybrid_ignores_score_scales() -> None:
    sparse = FixedRetriever([("a", 30.0), ("b", 20.0)])
    dense = FixedRetriever([("b", 0.9), ("a", 0.1)])
    ranking = HybridRetriever([sparse, dense]).search("q", k=2)
    assert {doc_id for doc_id, _ in ranking} == {"a", "b"}
    assert ranking[0][1] == pytest.approx(ranking[1][1])
