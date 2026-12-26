from typing import TYPE_CHECKING, cast

import numpy as np

from webdev_search.corpus import Document, Ranking
from webdev_search.preprocess.chunking import Passage
from webdev_search.retrieval.dense import DenseIndex, DenseRetriever, ExactSearch
from webdev_search.retrieval.fusion import RerankRetriever, page_starts

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


class FirstStage:
    def search(self, query: str, k: int) -> Ranking:
        return [(f"d{i}", 1.0 - i / 10) for i in range(6)][:k]


class FakeCrossEncoder:
    """Prefers a later document, with negative scores like a real cross-encoder's logits."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [-10.0 + int(text.removeprefix("d")) for _query, text in pairs]


def rerank(depth: int) -> RerankRetriever:
    encoder = cast("CrossEncoder", FakeCrossEncoder())
    return RerankRetriever(FirstStage(), lambda _query, ids: list(ids), encoder, depth=depth)


def test_documents_below_the_rerank_depth_are_kept_in_first_stage_order() -> None:
    ranking = rerank(depth=3).search("q", k=6)
    assert [doc_id for doc_id, _ in ranking] == ["d2", "d1", "d0", "d3", "d4", "d5"]
    scores = [score for _, score in ranking]
    assert scores == sorted(scores, reverse=True)
    assert len(set(scores)) == len(scores)


def test_a_short_result_list_still_reranks_the_full_depth() -> None:
    assert [doc_id for doc_id, _ in rerank(depth=3).search("q", k=1)] == ["d2"]


def test_page_starts_reads_the_title_and_first_words(corpus: list[Document]) -> None:
    texts = page_starts({d.doc_id: d for d in corpus}, max_words=3)
    assert texts("any query", ["Web/JavaScript/var"]) == ["var\nThe var statement"]


def test_best_passages_picks_the_passage_closest_to_the_query() -> None:
    passages = [
        Passage("a#0", "a", "intro"),
        Passage("a#1", "a", "match"),
        Passage("b#0", "b", "b"),
    ]
    embeddings = np.array([[1, 0], [0, 1], [1, 0]], dtype=np.float32)
    index = DenseIndex("fake", passages, embeddings)
    query_vector = np.array([0, 1], dtype=np.float32)
    dense = DenseRetriever(index, lambda _query: query_vector, ExactSearch(embeddings))
    assert [p.text for p in dense.best_passages("q", ["b", "a"])] == ["b", "match"]
