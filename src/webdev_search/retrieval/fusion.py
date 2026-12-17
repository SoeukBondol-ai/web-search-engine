"""Hybrid search with reciprocal rank fusion, and cross-encoder re-ranking."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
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


class RerankRetriever:
    """Re-scores the first stage's top `depth` documents with a cross-encoder on (query, doc)."""

    def __init__(
        self,
        first_stage: Retriever,
        documents: Mapping[DocId, Document],
        cross_encoder: CrossEncoder,
        depth: int = 50,
        max_words: int = 300,
    ) -> None:
        self.first_stage = first_stage
        self.documents = documents
        self.cross_encoder = cross_encoder
        self.depth = depth
        self.max_words = max_words

    def _doc_text(self, doc_id: DocId) -> str:
        document = self.documents[doc_id]
        return f"{document.title}\n{' '.join(document.text.split()[: self.max_words])}"

    def search(self, query: str, k: int) -> Ranking:
        candidates = [doc_id for doc_id, _ in self.first_stage.search(query, self.depth)]
        if not candidates:
            return []
        scores = self.cross_encoder.predict([(query, self._doc_text(d)) for d in candidates])
        return top_k(dict(zip(candidates, map(float, scores), strict=True)), k)
