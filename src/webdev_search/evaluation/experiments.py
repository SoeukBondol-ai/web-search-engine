"""Run systems over the query set (TREC runs, latency, metrics when qrels exist) and tune BM25."""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from webdev_search.engine import SearchEngine, SystemId
from webdev_search.evaluation.metrics import evaluate
from webdev_search.evaluation.trec import read_qrels, read_queries, write_run
from webdev_search.retrieval.sparse import Bm25Retriever

K1_GRID = (0.6, 0.9, 1.2, 1.6, 2.0)
B_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True, slots=True)
class SystemResult:
    system: SystemId
    mean_latency_ms: float
    metrics: dict[str, float]


def run_systems(
    engine: SearchEngine, systems: Sequence[SystemId], output: Path, depth: int = 100
) -> list[SystemResult]:
    paths = engine.paths
    queries = read_queries(paths.queries)
    qrels = read_qrels(paths.qrels) if paths.qrels.exists() else {}
    results = []
    for system in systems:
        retriever = engine.retriever(system)
        retriever.search("warm up", 1)
        run, total_seconds = {}, 0.0
        for qid, query in queries.items():
            start = time.perf_counter()
            run[qid] = retriever.search(query, depth)
            total_seconds += time.perf_counter() - start
        write_run(run, tag=system, path=output / f"{system}.trec")
        ranked_ids = {qid: [doc_id for doc_id, _ in ranking] for qid, ranking in run.items()}
        metrics = evaluate(ranked_ids, qrels) if qrels else {}
        results.append(SystemResult(system, 1000 * total_seconds / len(queries), metrics))
    return results


def tune_bm25(engine: SearchEngine, depth: int = 100) -> list[dict[str, float]]:
    """Metrics of BM25 on the judged queries for every k1 and b of the grid."""
    if not engine.paths.qrels.exists():
        raise ValueError(f"No judgments at {engine.paths.qrels}. Tuning needs them.")
    queries = read_queries(engine.paths.queries)
    qrels = read_qrels(engine.paths.qrels)
    rows = []
    for k1 in K1_GRID:
        for b in B_GRID:
            retriever = Bm25Retriever(engine.inverted_index, engine.analyzer, k1, b)
            run = {
                qid: [doc_id for doc_id, _ in retriever.search(queries[qid], depth)]
                for qid in qrels
            }
            rows.append({"k1": k1, "b": b, **evaluate(run, qrels)})
    return rows


def results_table(results: Sequence[SystemResult]) -> str:
    """Markdown table: one row per system, metrics then mean latency."""
    metric_names = list(results[0].metrics) if results and results[0].metrics else []
    header = ["System", *metric_names, "Latency (ms)"]
    rows = [
        [
            result.system,
            *(f"{result.metrics[name]:.4f}" for name in metric_names),
            f"{result.mean_latency_ms:.1f}",
        ]
        for result in results
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)
