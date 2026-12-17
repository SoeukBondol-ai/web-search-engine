"""Approximate nearest neighbour search with a FAISS HNSW index, checked against exact search.

HNSW needs no training step and its recall is set at query time by `efSearch`, so one index
supports the whole recall-vs-latency study.
"""

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from webdev_search.retrieval.dense import ExactSearch


@dataclass(frozen=True, slots=True)
class AnnResult:
    method: str
    ef_search: int | None
    recall_at_k: float
    latency_ms: float


class HnswSearch:
    def __init__(self, embeddings: np.ndarray, m: int = 32, ef_construction: int = 200) -> None:
        import faiss

        self.index: Any = faiss.IndexHNSWFlat(embeddings.shape[1], m, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = ef_construction
        self.index.add(embeddings)

    def set_ef_search(self, ef_search: int) -> None:
        self.index.hnsw.efSearch = ef_search

    def top_passages(self, query_vector: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        scores, positions = self.index.search(query_vector.reshape(1, -1), n)
        found = positions[0] >= 0
        return scores[0][found], positions[0][found]


def recall_vs_exact(
    embeddings: np.ndarray,
    query_vectors: np.ndarray,
    ef_search_values: list[int],
    k: int = 10,
) -> list[AnnResult]:
    """Recall@k of HNSW against exact search, and mean latency per query, for each efSearch.

    Each setting gets one untimed warm-up query, so cold caches do not land on the first one.
    """
    exact = ExactSearch(embeddings)
    hnsw = HnswSearch(embeddings)

    def mean_latency_and_results(search: ExactSearch | HnswSearch) -> tuple[float, list[set[int]]]:
        search.top_passages(query_vectors[0], k)
        results, start = [], time.perf_counter()
        for vector in query_vectors:
            results.append(set(search.top_passages(vector, k)[1].tolist()))
        return 1000 * (time.perf_counter() - start) / len(query_vectors), results

    exact_ms, truth = mean_latency_and_results(exact)
    report = [AnnResult("exact", None, 1.0, exact_ms)]
    for ef_search in ef_search_values:
        hnsw.set_ef_search(ef_search)
        latency_ms, found = mean_latency_and_results(hnsw)
        recall = float(np.mean([len(f & t) / len(t) for f, t in zip(found, truth, strict=True)]))
        report.append(AnnResult("hnsw", ef_search, recall, latency_ms))
    return report
