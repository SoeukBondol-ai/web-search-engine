"""Research question: does splitting code identifiers improve BM25 on the judged queries?

    uv run python experiments/identifiers.py            # runs/identifiers/*.trec and results.json

Compares whole names, parts only, and whole names plus parts, with the same k1 and b. Without
judgments it only writes the runs, so they can join the pool (`webdev-search pool --extra-runs`).
"""

import argparse
import json
from pathlib import Path

from webdev_search.corpus import load_documents
from webdev_search.evaluation.compare import pairwise_tests, unjudged_in_top
from webdev_search.evaluation.environment import environment
from webdev_search.evaluation.metrics import evaluate
from webdev_search.evaluation.trec import read_qrels, read_queries, read_run, write_run
from webdev_search.index.inverted_index import build_index
from webdev_search.paths import Paths
from webdev_search.preprocess.analyzer import Analyzer
from webdev_search.retrieval.sparse import DEFAULT_B, DEFAULT_K1, Bm25Retriever

whole = Analyzer()
parts = Analyzer(split_identifiers=True)


def whole_and_parts(text: str) -> list[str]:
    whole_terms = whole(text)
    known = set(whole_terms)
    return whole_terms + [term for term in parts(text) if term not in known]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path())
    parser.add_argument("--k1", type=float, default=DEFAULT_K1)
    parser.add_argument("--b", type=float, default=DEFAULT_B)
    args = parser.parse_args()
    paths = Paths(args.root)
    output = paths.runs / "identifiers"
    documents, queries = load_documents(paths.documents), read_queries(paths.queries)
    runs = {}
    for name, analyzer in {
        "whole": whole,
        "parts": parts,
        "whole_and_parts": whole_and_parts,
    }.items():
        retriever = Bm25Retriever(build_index(documents, analyzer), analyzer, args.k1, args.b)
        path = output / f"{name}.trec"
        write_run({qid: retriever.search(q, 100) for qid, q in queries.items()}, name, path)
        runs[name] = read_run(path)
    if not paths.qrels.exists():
        print(f"No judgments yet. Runs saved in {output}.")
        return
    qrels = read_qrels(paths.qrels)
    report = {
        "k1": args.k1,
        "b": args.b,
        "systems": {name: evaluate(run, qrels) for name, run in runs.items()},
        "tests": pairwise_tests(runs, qrels),
        "unjudged_in_top10": {name: unjudged_in_top(run, qrels) for name, run in runs.items()},
        "environment": environment(),
    }
    (output / "results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
