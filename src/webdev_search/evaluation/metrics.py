"""Retrieval metrics required by the project: P@10, MAP, nDCG@10, MRR, plus pooling.

Conventions
-----------
- qrels: {query_id: {doc_id: grade}} with graded relevance 0, 1, 2.
- run:   {query_id: [doc_id, ...]} ranked best first.
- Binary metrics (P@k, AP, RR) count a document as relevant when grade >= `min_rel` (default 1).
- nDCG uses the graded value directly as the gain (linear gain).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence

Qrels = Mapping[str, Mapping[str, int]]
Run = Mapping[str, Sequence[str]]


def precision_at_k(
    ranking: Sequence[str], judged: Mapping[str, int], k: int = 10, min_rel: int = 1
) -> float:
    hits = sum(1 for doc_id in ranking[:k] if judged.get(doc_id, 0) >= min_rel)
    return hits / k


def average_precision(ranking: Sequence[str], judged: Mapping[str, int], min_rel: int = 1) -> float:
    n_relevant = sum(1 for grade in judged.values() if grade >= min_rel)
    if n_relevant == 0:
        return 0.0
    hits = 0
    total = 0.0
    for rank, doc_id in enumerate(ranking, start=1):
        if judged.get(doc_id, 0) >= min_rel:
            hits += 1
            total += hits / rank
    return total / n_relevant


def reciprocal_rank(ranking: Sequence[str], judged: Mapping[str, int], min_rel: int = 1) -> float:
    for rank, doc_id in enumerate(ranking, start=1):
        if judged.get(doc_id, 0) >= min_rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranking: Sequence[str], judged: Mapping[str, int], k: int = 10) -> float:
    def dcg(gains: Iterable[int]) -> float:
        return sum(gain / math.log2(position + 2) for position, gain in enumerate(gains))

    actual = dcg(judged.get(doc_id, 0) for doc_id in ranking[:k])
    ideal = dcg(sorted(judged.values(), reverse=True)[:k])
    return actual / ideal if ideal > 0 else 0.0


def evaluate(run: Run, qrels: Qrels, k: int = 10) -> dict[str, float]:
    """Mean of each metric over the queries that have judgments. Keys name the cutoff, e.g. P@10."""
    qids = [qid for qid in qrels if qid in run]

    def mean(metric: Callable[[Sequence[str], Mapping[str, int]], float]) -> float:
        return sum(metric(run[qid], qrels[qid]) for qid in qids) / len(qids) if qids else 0.0

    return {
        f"P@{k}": mean(lambda ranking, judged: precision_at_k(ranking, judged, k)),
        "MAP": mean(average_precision),
        f"nDCG@{k}": mean(lambda ranking, judged: ndcg_at_k(ranking, judged, k)),
        "MRR": mean(reciprocal_rank),
        "n_queries": len(qids),
    }


def build_pool(runs: Sequence[Run], depth: int = 10) -> dict[str, list[str]]:
    """Pooling: union of the top-`depth` results of every system, per query (needs >= 3 systems)."""
    if len(runs) < 3:
        raise ValueError("The project requires pooling over at least 3 systems.")
    pool: dict[str, list[str]] = {}
    for run in runs:
        for qid, ranking in run.items():
            seen = pool.setdefault(qid, [])
            for doc_id in ranking[:depth]:
                if doc_id not in seen:
                    seen.append(doc_id)
    return pool
