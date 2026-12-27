"""Compare two fixes for lost keywords (`while`, `for...of`) on the link test.

    uv run python experiments/stop_words.py --root link_test     # runs/stop_words.json

- keep_keywords: JavaScript keywords are no longer stop words.
- fallback: the stop list stays; a query with no terms left searches the unfiltered terms, which
  the index also stores. Document lengths still count filtered terms, so other queries keep their
  BM25 scores.

The better fix is chosen on the development half of the queries; the test half reports it.
`title_probe` searches the exact title of every page whose title the current analyzer empties.
It shows whether these pages can be found at all. It is not a sample of what users ask.
"""

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from webdev_search.corpus import load_documents
from webdev_search.evaluation.environment import environment
from webdev_search.evaluation.metrics import evaluate, ndcg_at_k
from webdev_search.evaluation.significance import paired_randomization_test
from webdev_search.evaluation.trec import read_qrels, read_queries
from webdev_search.index.inverted_index import InvertedIndex, build_index
from webdev_search.paths import Paths
from webdev_search.preprocess import analyzer as analysis
from webdev_search.preprocess.analyzer import Analyzer
from webdev_search.retrieval.sparse import Bm25Retriever, TfidfRetriever

# JavaScript reserved words and contextual keywords that are also English stop words.
KEYWORDS = frozenset({"as", "do", "for", "from", "if", "in", "of", "this", "while", "with"})
CURRENT_STOP_WORDS = analysis.STOP_WORDS | KEYWORDS
TUNED = (1.2, 0.25)  # best k1, b on the development half (experiments/link_test.py)

type Analyze = Callable[[str], list[str]]


def analyzer_with(stop_words: frozenset[str]) -> Analyze:
    unfiltered = Analyzer(remove_stop_words=False, stem=False)
    return lambda text: [analysis._stem(t) for t in unfiltered(text) if t not in stop_words]


def is_dev(query: str) -> bool:
    """The same fixed split as experiments/link_test.py."""
    return int(hashlib.md5(query.encode()).hexdigest(), 16) % 2 == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("link_test"))
    paths = Paths(parser.parse_args().root)
    documents = load_documents(paths.documents)
    queries, qrels = read_queries(paths.queries), read_qrels(paths.qrels)

    current = analyzer_with(CURRENT_STOP_WORDS)
    keeps_keywords = analyzer_with(CURRENT_STOP_WORDS - KEYWORDS)
    unfiltered = analyzer_with(frozenset())

    def with_fallback(text: str) -> list[str]:
        return current(text) or unfiltered(text)

    current_index = build_index(documents, current)
    full_index = InvertedIndex(
        build_index(documents, unfiltered).postings, current_index.doc_lengths
    )
    variants: dict[str, tuple[InvertedIndex, Analyze]] = {
        "current": (current_index, current),
        "keep_keywords": (build_index(documents, keeps_keywords), keeps_keywords),
        "fallback": (full_index, with_fallback),
    }

    probe = {d.doc_id: d.title for d in documents if not current(d.title)}
    probe_qrels = {doc_id: {doc_id: 1} for doc_id in probe}
    groups = {
        "dev": {qid: q for qid, q in queries.items() if is_dev(q)},
        "test": {qid: q for qid, q in queries.items() if not is_dev(q)},
    }
    groups["test_with_keyword"] = {
        qid: q for qid, q in groups["test"].items() if current(q) != keeps_keywords(q)
    }

    systems = {}
    per_query: dict[str, dict[str, float]] = {}
    for name, (index, analyze) in variants.items():
        for system, retriever in {
            "bm25_tuned": Bm25Retriever(index, analyze, *TUNED),
            "bm25_default": Bm25Retriever(index, analyze),
            "tfidf": TfidfRetriever(index, analyze),
        }.items():
            runs = {qid: [d for d, _ in retriever.search(q, 100)] for qid, q in queries.items()}
            probe_runs = {qid: [d for d, _ in retriever.search(q, 100)] for qid, q in probe.items()}
            per_query[f"{name}/{system}"] = {
                qid: ndcg_at_k(runs[qid], qrels[qid]) for qid in groups["test"]
            }
            systems[f"{name}/{system}"] = {
                **{g: evaluate(runs, {qid: qrels[qid] for qid in qs}) for g, qs in groups.items()},
                "title_probe": evaluate(probe_runs, probe_qrels),
                "empty_results": sum(not run for run in runs.values()),
            }

    comparisons = {}
    for name in ("keep_keywords", "fallback"):
        for system in ("bm25_tuned", "bm25_default", "tfidf"):
            before, after = per_query[f"current/{system}"], per_query[f"{name}/{system}"]
            differences = [after[qid] - before[qid] for qid in before]
            comparisons[f"{name}/{system}"] = {
                "mean_ndcg10_change": sum(differences) / len(differences),
                "better": sum(d > 0 for d in differences),
                "worse": sum(d < 0 for d in differences),
                "p_randomization": paired_randomization_test(differences),
            }

    report = {
        "queries": {name: len(group) for name, group in groups.items()},
        "title_probe": sorted(probe.values()),
        "postings": {
            name: sum(map(len, index.postings.values())) for name, (index, _) in variants.items()
        },
        "systems": systems,
        "test_change_vs_current": comparisons,
        "environment": environment(),
    }
    paths.runs.mkdir(parents=True, exist_ok=True)
    (paths.runs / "stop_words.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(report["queries"], report["postings"], report["title_probe"], sep="\n")
    for name, result in systems.items():
        scores = {g: round(result[g]["nDCG@10"], 4) for g in (*groups, "title_probe")}
        print(name, scores, "empty:", result["empty_results"])
    for name, result in comparisons.items():
        print(name, result)


if __name__ == "__main__":
    main()
