"""Human relevance judging: blind sheets, agreement between two judges, and the final qrels.

Grades come only from people. This module copies, checks and compares them; it never fills one in.
"""

import csv
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from webdev_search.corpus import DocId, Document
from webdev_search.evaluation.environment import SEED

type Pair = tuple[str, DocId]
type Grades = dict[Pair, int]

GRADES = ("0", "1", "2")
SHEET_COLUMNS = ("qid", "query", "title", "url", "snippet", "grade", "doc_id")


def read_table(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def write_table(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def refuse_to_overwrite(path: Path, answer_columns: Sequence[str]) -> None:
    """Human work is irreplaceable, so a sheet with any answer in it is never rewritten."""
    if path.exists() and any(row[c].strip() for row in read_table(path) for c in answer_columns):
        raise ValueError(
            f"{path} already holds human answers. Move it away before making a new one."
        )


def write_judge_sheets(
    pool: Mapping[str, Sequence[DocId]],
    queries: Mapping[str, str],
    documents: Mapping[DocId, Document],
    snippet: Callable[[Document, str], str],
    paths: Sequence[Path],
) -> None:
    """One sheet per judge with the same pairs. Each has its own document order within a query."""
    for path in paths:
        refuse_to_overwrite(path, ["grade"])
    for judge, path in enumerate(paths):
        shuffler = random.Random(SEED + judge)
        rows = []
        for qid, pooled in pool.items():
            for doc_id in shuffler.sample(sorted(pooled), len(pooled)):
                document = documents[doc_id]
                rows.append(
                    {
                        "qid": qid,
                        "query": queries[qid],
                        "title": document.title,
                        "url": document.url,
                        "snippet": snippet(document, queries[qid]),
                        "grade": "",
                        "doc_id": doc_id,
                    }
                )
        write_table(path, SHEET_COLUMNS, rows)


def read_grades(path: Path, column: str = "grade") -> Grades:
    """Every pair of a finished sheet. Raises if any grade is missing or is not 0, 1 or 2."""
    rows = read_table(path)
    bad = [number for number, row in enumerate(rows, start=2) if row[column].strip() not in GRADES]
    if bad:
        lines = ", ".join(map(str, bad[:10]))
        raise ValueError(
            f"{path}: {len(bad)} of {len(rows)} rows have no grade of 0, 1 or 2 (lines {lines}...)."
        )
    return {(row["qid"], row["doc_id"]): int(row[column]) for row in rows}


def cohen_kappa(first: Sequence[int], second: Sequence[int]) -> float:
    """Agreement beyond chance: (observed - expected) / (1 - expected)."""
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    counts_first, counts_second = Counter(first), Counter(second)
    expected = sum(counts_first[g] * counts_second[g] for g in counts_first) / n**2
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def write_qrels(grades: Grades, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = (f"{qid} 0 {doc_id} {grade}\n" for (qid, doc_id), grade in sorted(grades.items()))
    path.write_text("".join(lines), encoding="utf-8")


def merge_judgments(first: Path, second: Path, disagreements: Path) -> tuple[Grades, dict]:
    """Agreed grades plus the team's resolutions, and a summary of the agreement.

    Unresolved pairs are written to `disagreements` with an empty `final_grade` for the team.
    """
    a, b = read_grades(first), read_grades(second)
    if a.keys() != b.keys():
        raise ValueError(f"{first} and {second} do not contain the same pairs.")
    pairs = sorted(a)
    conflicts = [pair for pair in pairs if a[pair] != b[pair]]
    resolved: Grades = {}
    if disagreements.exists():
        resolved = {
            (row["qid"], row["doc_id"]): int(row["final_grade"])
            for row in read_table(disagreements)
            if row["final_grade"].strip() in GRADES
        }
    details = {(row["qid"], row["doc_id"]): row for row in read_table(first)}
    rows = [
        {
            **{c: details[pair][c] for c in ("qid", "query", "title", "url", "doc_id")},
            "judge_1": a[pair],
            "judge_2": b[pair],
            "final_grade": resolved.get(pair, ""),
        }
        for pair in conflicts
    ]
    columns = ("qid", "query", "title", "url", "judge_1", "judge_2", "final_grade", "doc_id")
    write_table(disagreements, columns, rows)
    grades = {pair: a[pair] for pair in pairs if a[pair] == b[pair]}
    grades |= {pair: resolved[pair] for pair in conflicts if pair in resolved}
    summary = {
        "pairs": len(pairs),
        "queries": len({qid for qid, _ in pairs}),
        "cohen_kappa": cohen_kappa([a[p] for p in pairs], [b[p] for p in pairs]),
        "agreement": 1 - len(conflicts) / len(pairs),
        "disagreements": len(conflicts),
        "unresolved": len(pairs) - len(grades),
        "final_grades": dict(sorted(Counter(grades.values()).items())),
    }
    return grades, summary
