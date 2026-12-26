"""Compare saved runs on the judged queries: significance, judged coverage and example queries."""

from collections.abc import Mapping, Sequence
from itertools import combinations

from webdev_search.evaluation.metrics import Qrels, Run, ndcg_at_k
from webdev_search.evaluation.significance import paired_randomization_test


def ndcg_per_query(run: Run, qrels: Qrels) -> dict[str, float]:
    return {qid: ndcg_at_k(run.get(qid, []), judged) for qid, judged in qrels.items()}


def unjudged_in_top(run: Run, qrels: Qrels, k: int = 10) -> list[tuple[str, str]]:
    """(qid, doc_id) of top-k results nobody graded. They count as not relevant in the metrics."""
    return [
        (qid, doc_id)
        for qid, judged in qrels.items()
        for doc_id in run.get(qid, [])[:k]
        if doc_id not in judged
    ]


def pairwise_tests(runs: Mapping[str, Run], qrels: Qrels) -> list[dict[str, object]]:
    scores = {name: ndcg_per_query(run, qrels) for name, run in runs.items()}
    tests: list[dict[str, object]] = []
    for first, second in combinations(runs, 2):
        differences = [scores[second][qid] - scores[first][qid] for qid in qrels]
        tests.append(
            {
                "from": first,
                "to": second,
                "mean_ndcg10_change": sum(differences) / len(differences),
                "better": sum(d > 0 for d in differences),
                "worse": sum(d < 0 for d in differences),
                "p_randomization": paired_randomization_test(differences),
            }
        )
    return tests


def largest_wins(
    winner: Run, loser: Run, qrels: Qrels, queries: Mapping[str, str], n: int = 3
) -> list[dict[str, object]]:
    """The `n` queries where `winner` beats `loser` by the most nDCG@10, with both top-3 lists."""

    def top(run: Run, qid: str) -> Sequence[tuple[str, int | None]]:
        return [(doc_id, qrels[qid].get(doc_id)) for doc_id in run.get(qid, [])[:3]]

    winning, losing = ndcg_per_query(winner, qrels), ndcg_per_query(loser, qrels)
    gaps = {qid: winning[qid] - losing[qid] for qid in qrels}
    best = sorted((qid for qid in gaps if gaps[qid] > 0), key=lambda q: -gaps[q])[:n]
    return [
        {
            "qid": qid,
            "query": queries[qid],
            "ndcg10_winner": winning[qid],
            "ndcg10_loser": losing[qid],
            "winner_top3": top(winner, qid),
            "loser_top3": top(loser, qid),
        }
        for qid in best
    ]
