"""Hybrid search with reciprocal rank fusion, and cross-encoder re-ranking."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Protocol

from webdev_search.corpus import DocId, Document, Ranking
from webdev_search.retrieval.sparse import top_k

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Retriever(Protocol):
    def search(self, query: str, k: int) -> Ranking: ...


def reciprocal_rank_fusion(rankings: Sequence[Ranking], rrf_k: int = 60) -> dict[DocId, float]:
    """score(d) = sum over rankings of 1 / (rrf_k + rank of d). Uses ranks only, never raw scores."""
    fused: dict[DocId, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (doc_id, _score) in enumerate(ranking, start=1):
            fused[doc_id] += 1 / (rrf_k + rank)
    return fused


class HybridRetriever:
    def __init__(self, retrievers: Sequence[Retriever], depth: int = 100, rrf_k: int = 60) -> None:
        self.retrievers = retrievers
        self.depth = depth
        self.rrf_k = rrf_k

    def search(self, query: str, k: int) -> Ranking:
        rankings = [retriever.search(query, self.depth) for retriever in self.retrievers]
        return top_k(reciprocal_rank_fusion(rankings, self.rrf_k), k)


def load_cross_encoder(model_name: str) -> CrossEncoder:
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name, device="cpu")


type CandidateTexts = Callable[[str, Sequence[DocId]], list[str]]
"""(query, doc_ids) -> the text of each document that the cross-encoder reads."""


def page_starts(documents: Mapping[DocId, Document], max_words: int = 300) -> CandidateTexts:
    """The title and the first `max_words` words of each page, whatever the query is."""

    def texts(_query: str, doc_ids: Sequence[DocId]) -> list[str]:
        pages = [documents[doc_id] for doc_id in doc_ids]
        return [f"{page.title}\n{' '.join(page.text.split()[:max_words])}" for page in pages]

    return texts


class RerankRetriever:
    """Re-scores the first stage's top `depth` documents with a cross-encoder on (query, text).

    Documents below `depth` keep their first-stage order under the re-ranked ones, so a run is as
    deep as every other system's and MAP compares like with like.
    """

    def __init__(
        self,
        first_stage: Retriever,
        candidate_texts: CandidateTexts,
        cross_encoder: CrossEncoder,
        depth: int = 50,
    ) -> None:
        self.first_stage = first_stage
        self.candidate_texts = candidate_texts
        self.cross_encoder = cross_encoder
        self.depth = depth

    def search(self, query: str, k: int) -> Ranking:
        first_stage = [doc_id for doc_id, _ in self.first_stage.search(query, max(k, self.depth))]
        candidates, rest = first_stage[: self.depth], first_stage[self.depth :]
        if not candidates:
            return []
        texts = self.candidate_texts(query, candidates)
        scores = self.cross_encoder.predict([(query, text) for text in texts])
        reranked = top_k(dict(zip(candidates, map(float, scores), strict=True)), len(candidates))
        lowest = reranked[-1][1]
        below = [(doc_id, lowest - position) for position, doc_id in enumerate(rest, start=1)]
        return (reranked + below)[:k]
