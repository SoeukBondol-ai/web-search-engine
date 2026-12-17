"""Run every system over the query set: TREC runs, mean latency, and metrics when qrels exist."""

import time
from collections.abc import Sequence
from dataclasses import dataclass

from webdev_search.engine import SearchEngine, SystemId
from webdev_search.evaluation.metrics import evaluate
from webdev_search.evaluation.trec import read_qrels, read_queries, write_run


@dataclass(frozen=True, slots=True)
class SystemResult:
    system: SystemId
    mean_latency_ms: float
    metrics: dict[str, float]


def run_systems(
    engine: SearchEngine, systems: Sequence[SystemId], depth: int = 100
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
        write_run(run, tag=system, path=paths.runs / f"{system}.trec")
        ranked_ids = {qid: [doc_id for doc_id, _ in ranking] for qid, ranking in run.items()}
        metrics = evaluate(ranked_ids, qrels) if qrels else {}
        results.append(SystemResult(system, 1000 * total_seconds / len(queries), metrics))
    return results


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
