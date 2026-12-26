import json
from pathlib import Path

import pytest

from webdev_search.cli import build_parser
from webdev_search.corpus import Document, save_documents
from webdev_search.engine import SYSTEM_IDS, SearchEngine
from webdev_search.index.inverted_index import build_index
from webdev_search.paths import Paths
from webdev_search.preprocess.analyzer import Analyzer


def run_cli(root: Path, *arguments: str) -> None:
    args = build_parser().parse_args(["--root", str(root), *arguments])
    args.handler(args, Paths(args.root))


@pytest.fixture
def project(corpus: list[Document], tmp_path: Path) -> Paths:
    paths = Paths(tmp_path)
    save_documents(corpus, paths.documents)
    build_index(corpus, Analyzer()).save(paths.inverted_index)
    paths.queries.parent.mkdir(parents=True)
    paths.queries.write_text("q1\tblock scoped let\nq2\tflexbox\n")
    return paths


def write_qrels(paths: Paths) -> None:
    paths.qrels.parent.mkdir(parents=True, exist_ok=True)
    paths.qrels.write_text("q1 0 Web/JavaScript/let 2\nq2 0 Web/CSS/flexbox 2\n")


def test_pool_covers_every_system_by_default() -> None:
    assert build_parser().parse_args(["pool"]).systems == list(SYSTEM_IDS)


def test_tune_writes_the_whole_grid(project: Paths) -> None:
    write_qrels(project)
    run_cli(project.root, "tune")
    report = json.loads((project.runs / "bm25_grid.json").read_text())
    assert len({(row["k1"], row["b"]) for row in report["grid"]}) == 25
    assert all(row["nDCG@10"] == 1.0 for row in report["grid"])
    assert report["environment"]["machine"]["cpu"]


def test_tune_without_judgments_says_so(project: Paths) -> None:
    with pytest.raises(ValueError, match="No judgments"):
        run_cli(project.root, "tune")


def test_run_uses_the_given_bm25_parameters_and_records_them(project: Paths) -> None:
    output = project.runs / "tuned"
    arguments = ["run", "--systems", "bm25", "--k1", "0.6", "--b", "0", "--output", str(output)]
    run_cli(project.root, *arguments)
    settings = json.loads((output / "results.json").read_text())["settings"]
    assert (settings["k1"], settings["b"]) == (0.6, 0.0)
    expected = SearchEngine(project, k1=0.6, b=0).bm25.search("flexbox", 1)[0][1]
    assert f"{expected:.6f}" in (output / "bm25.trec").read_text()


def test_stats_saves_the_numbers_and_the_histogram(project: Paths) -> None:
    run_cli(project.root, "stats")
    assert json.loads((project.runs / "collection_stats.json").read_text())["documents"] == 4
    assert (project.runs / "document_lengths.png").read_bytes().startswith(b"\x89PNG")
