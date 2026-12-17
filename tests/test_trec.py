from pathlib import Path

from webdev_search.evaluation.trec import read_qrels, read_queries, read_run, write_run


def test_run_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "bm25.trec"
    write_run({"q1": [("Web/CSS/grid", 3.5), ("Web/CSS/flex", 1.0)]}, tag="bm25", path=path)
    assert path.read_text().splitlines()[0] == "q1 Q0 Web/CSS/grid 1 3.500000 bm25"
    assert read_run(path) == {"q1": ["Web/CSS/grid", "Web/CSS/flex"]}


def test_queries_and_qrels_are_parsed(tmp_path: Path) -> None:
    (tmp_path / "queries.tsv").write_text("q1\tlet vs var\nq2\tcss grid\n")
    (tmp_path / "qrels.txt").write_text("q1 0 Web/JavaScript/let 2\nq1 0 Web/CSS/grid 0\n")
    assert read_queries(tmp_path / "queries.tsv") == {"q1": "let vs var", "q2": "css grid"}
    assert read_qrels(tmp_path / "qrels.txt") == {
        "q1": {"Web/JavaScript/let": 2, "Web/CSS/grid": 0}
    }
