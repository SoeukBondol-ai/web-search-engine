from pathlib import Path

import pytest

from webdev_search.corpus import Document
from webdev_search.evaluation.compare import largest_wins, pairwise_tests, unjudged_in_top
from webdev_search.evaluation.judging import (
    cohen_kappa,
    merge_judgments,
    read_grades,
    read_table,
    write_judge_sheets,
    write_qrels,
    write_table,
)
from webdev_search.evaluation.trec import read_qrels

FLEX, LET, VAR = "Web/CSS/flexbox", "Web/JavaScript/let", "Web/JavaScript/var"


@pytest.fixture
def sheets(corpus: list[Document], tmp_path: Path) -> list[Path]:
    paths = [tmp_path / "judge_1.tsv", tmp_path / "judge_2.tsv"]
    documents = {document.doc_id: document for document in corpus}
    pool = {"q1": [LET, VAR, FLEX]}
    write_judge_sheets(pool, {"q1": "let vs var"}, documents, lambda d, _q: d.text[:20], paths)
    return paths


def fill(path: Path, grades: dict[str, str], column: str = "grade") -> None:
    rows = read_table(path)
    write_table(path, list(rows[0]), [{**r, column: grades.get(r["doc_id"], "")} for r in rows])


def test_sheets_are_empty_and_hold_the_same_pairs(sheets: list[Path]) -> None:
    first, second = (read_table(path) for path in sheets)
    assert {row["doc_id"] for row in first} == {row["doc_id"] for row in second} == {LET, VAR, FLEX}
    assert all(row["grade"] == "" for row in first + second)
    assert "system" not in first[0]


def test_filled_sheets_are_never_overwritten(corpus: list[Document], sheets: list[Path]) -> None:
    fill(sheets[1], {LET: "2"})
    with pytest.raises(ValueError, match="human answers"):
        write_judge_sheets({}, {}, {}, lambda _d, _q: "", sheets)


def test_missing_or_invalid_grades_are_rejected(sheets: list[Path]) -> None:
    fill(sheets[0], {LET: "2", VAR: "3", FLEX: "0"})
    with pytest.raises(ValueError, match="1 of 3 rows"):
        read_grades(sheets[0])


def test_kappa_matches_a_hand_calculation() -> None:
    # observed 3/4; expected (2*3 + 2*1) / 16 = 1/2; kappa = 0.5
    assert cohen_kappa([0, 0, 1, 1], [0, 0, 0, 1]) == pytest.approx(0.5)
    assert cohen_kappa([2, 2], [2, 2]) == 1.0


def test_disagreements_wait_for_the_team_and_then_become_qrels(
    sheets: list[Path], tmp_path: Path
) -> None:
    fill(sheets[0], {LET: "2", VAR: "2", FLEX: "0"})
    fill(sheets[1], {LET: "2", VAR: "1", FLEX: "0"})
    conflicts = tmp_path / "disagreements.tsv"
    grades, summary = merge_judgments(sheets[0], sheets[1], conflicts)
    assert summary["unresolved"] == 1
    assert ("q1", VAR) not in grades

    fill(conflicts, {VAR: "1"}, column="final_grade")
    grades, summary = merge_judgments(sheets[0], sheets[1], conflicts)
    assert summary["unresolved"] == 0
    write_qrels(grades, tmp_path / "qrels.txt")
    assert read_qrels(tmp_path / "qrels.txt") == {"q1": {LET: 2, VAR: 1, FLEX: 0}}


def test_comparison_finds_wins_and_unjudged_pages() -> None:
    qrels = {"q1": {"a": 2}, "q2": {"b": 2}}
    good, bad = {"q1": ["a"], "q2": ["b"]}, {"q1": ["x", "a"], "q2": ["b"]}
    assert unjudged_in_top(bad, qrels) == [("q1", "x")]
    wins = largest_wins(good, bad, qrels, {"q1": "one", "q2": "two"})
    assert [win["query"] for win in wins] == ["one"]
    assert wins[0]["loser_top3"] == [("x", None), ("a", 2)]
    test = pairwise_tests({"bad": bad, "good": good}, qrels)[0]
    assert (test["better"], test["worse"]) == (1, 0)
