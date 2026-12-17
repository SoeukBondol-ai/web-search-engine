"""TREC file formats: queries (qid<TAB>query), runs (qid Q0 docid rank score tag), qrels."""

from collections.abc import Mapping
from pathlib import Path

from webdev_search.corpus import Ranking


def read_queries(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8") as file:
        rows = (line.rstrip("\n").split("\t", 1) for line in file if line.strip())
        return {qid: query for qid, query in rows}


def write_run(run: Mapping[str, Ranking], tag: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for qid, ranking in run.items():
            for rank, (doc_id, score) in enumerate(ranking, start=1):
                file.write(f"{qid} Q0 {doc_id} {rank} {score:.6f} {tag}\n")


def read_run(path: Path) -> dict[str, list[str]]:
    """qid -> doc ids in rank order."""
    run: dict[str, list[tuple[int, str]]] = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            qid, _q0, doc_id, rank, _score, _tag = line.split()
            run.setdefault(qid, []).append((int(rank), doc_id))
    return {qid: [doc_id for _, doc_id in sorted(ranked)] for qid, ranked in run.items()}


def read_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            qid, _iteration, doc_id, grade = line.split()
            qrels.setdefault(qid, {})[doc_id] = int(grade)
    return qrels
