import numpy as np

from webdev_search.preprocess.chunking import Passage
from webdev_search.retrieval.dense import DenseIndex, DenseRetriever, ExactSearch


def test_documents_are_scored_by_their_best_passage_and_k_is_filled() -> None:
    passages = [Passage(f"a#{i}", "a", "") for i in range(6)] + [
        Passage("b#0", "b", ""),
        Passage("c#0", "c", ""),
    ]
    embeddings = np.array([[1.0, 0.0]] * 6 + [[0.6, 0.8], [0.0, 1.0]], dtype=np.float32)
    index = DenseIndex("fake", passages, embeddings)
    retriever = DenseRetriever(
        index,
        lambda _query: np.array([1.0, 0.0], dtype=np.float32),
        ExactSearch(embeddings),
        passages_per_doc=1,
    )
    ranking = retriever.search("anything", k=3)
    assert [doc_id for doc_id, _ in ranking] == ["a", "b", "c"]
    assert [round(score, 2) for _, score in ranking] == [1.0, 0.6, 0.0]
