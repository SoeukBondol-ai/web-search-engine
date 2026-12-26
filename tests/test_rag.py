import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from webdev_search.api.app import create_app
from webdev_search.corpus import Document, save_documents
from webdev_search.engine import SearchEngine
from webdev_search.evaluation.judging import read_table, write_table
from webdev_search.evaluation.rag import (
    Question,
    context_precision,
    context_recall,
    propose_label,
    read_answer_grades,
    save_answers,
    score,
    write_answer_sheet,
    write_failures,
)
from webdev_search.index.inverted_index import build_index
from webdev_search.paths import Paths
from webdev_search.preprocess.analyzer import Analyzer
from webdev_search.preprocess.chunking import chunk_document
from webdev_search.rag.assistant import Answer, ask_without_retrieval
from webdev_search.rag.citations import citation_problem, cited_numbers
from webdev_search.rag.prompt import NO_ANSWER, Message
from webdev_search.retrieval.dense import DenseIndex, DenseRetriever, ExactSearch

LET = "Web/JavaScript/let"


class FakeModel:
    """Returns a fixed answer and remembers the prompts it was given."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.prompts: list[Sequence[Message]] = []

    def __call__(self, messages: Sequence[Message]) -> str:
        self.prompts.append(messages)
        return self.answer


def make_engine(corpus: list[Document], root: Path, model: FakeModel) -> SearchEngine:
    paths = Paths(root)
    save_documents(corpus, paths.documents)
    build_index(corpus, Analyzer()).save(paths.inverted_index)
    engine = SearchEngine(paths, generate=model)
    passages = [passage for document in corpus for passage in chunk_document(document)]
    vectors = np.ones((len(passages), 2), dtype=np.float32)
    engine.dense = DenseRetriever(
        DenseIndex("fake", passages, vectors),
        lambda _query: np.ones(2, dtype=np.float32),
        ExactSearch(vectors),
    )
    return engine


def test_answer_cites_the_numbered_passages(corpus: list[Document], tmp_path: Path) -> None:
    model = FakeModel("let is block-scoped [1].")
    answer = make_engine(corpus, tmp_path, model).assistant("bm25").ask("block scoped let", k=2)
    prompt = model.prompts[0][-1]["content"]
    assert "[1] let\nURL: https://developer.mozilla.org/en-US/docs/Web/JavaScript/let" in prompt
    assert prompt.count("The let declaration") == 1
    assert prompt.endswith("Question: block scoped let")
    assert answer.passages[0].doc_id == LET
    assert (answer.cited, answer.citation_problem) == ([1], None)


def test_the_baseline_gets_no_passages() -> None:
    model = FakeModel("From memory.")
    answer = ask_without_retrieval("what is let", model)
    assert model.prompts[0][-1]["content"] == "what is let"
    assert (answer.passages, answer.citation_problem) == ([], None)


@pytest.mark.parametrize(
    ("text", "numbers", "problem"),
    [
        ("Use let [2]. Also var [1][2].", [2, 1], None),
        ("Both work [1, 3].", [1, 3], None),
        ("No source here.", [], "missing"),
        ("See [7].", [7], "invalid"),
        ("Use `items[0]`:\n```js\nitems[9]\n```", [], "missing"),
    ],
)
def test_citations(text: str, numbers: list[int], problem: str | None) -> None:
    assert cited_numbers(text) == numbers
    assert citation_problem(numbers, num_passages=3) == problem


def test_ask_endpoint_returns_sources(corpus: list[Document], tmp_path: Path) -> None:
    engine = make_engine(corpus, tmp_path, FakeModel("Block scope [1]."))
    client = TestClient(create_app(engine))
    body = client.get("/api/ask", params={"q": "block scoped let", "system": "bm25"}).json()
    assert body["answer"] == "Block scope [1]."
    assert body["citationProblem"] is None
    assert body["sources"][0]["isCited"] is True
    assert body["sources"][0]["url"].endswith(LET)


def test_context_metrics() -> None:
    assert context_recall(["a", "b", "c"], ["a", "z"]) == 0.5
    assert context_precision(["a", "b", "c"], ["a", "z"]) == pytest.approx(1 / 3)
    assert propose_label(["b"], ["a"])[0] == "retrieval failure"
    assert propose_label(["a", "b"], ["a"])[0] == "generation failure"


QUESTIONS = [Question("r1", "what is let", "A block-scoped variable.", [LET])]


def test_saved_answers_are_reused_until_the_question_changes(tmp_path: Path) -> None:
    model = FakeModel("x")

    def answer(question: str) -> Answer:
        return ask_without_retrieval(question, model)

    path = tmp_path / "a.jsonl"
    save_answers(QUESTIONS, answer, path)
    save_answers(QUESTIONS, answer, path)
    assert len(model.prompts) == 1
    save_answers([Question("r1", "what is var", "", [])], answer, path)
    assert len(model.prompts) == 2


def test_blind_sheet_to_scores_and_failures(corpus: list[Document], tmp_path: Path) -> None:
    model = FakeModel(NO_ANSWER)
    assistant = make_engine(corpus, tmp_path, model).assistant("bm25")
    configs = {
        "rag": save_answers(QUESTIONS, lambda q: assistant.ask(q, 1), tmp_path / "rag.jsonl"),
        "llm-only": save_answers(
            QUESTIONS, lambda q: ask_without_retrieval(q, model), tmp_path / "llm.jsonl"
        ),
    }
    sheet, key, failures = tmp_path / "sheet.tsv", tmp_path / "key.json", tmp_path / "fail.tsv"
    write_answer_sheet(QUESTIONS, configs, sheet, key)
    rows = read_table(sheet)
    assert not any(row["correctness"] or row["faithfulness"] for row in rows)
    assert "llm-only" not in sheet.read_text()
    with pytest.raises(ValueError, match="not judged yet"):
        read_answer_grades(sheet, key)

    ids = json.loads(key.read_text())
    judged = [
        row | {"correctness": "0", "faithfulness": "1" if ids[row["id"]]["config"] == "rag" else ""}
        for row in rows
    ]
    write_table(sheet, list(rows[0]), judged)
    grades = read_answer_grades(sheet, key)
    assert score(grades)["rag"]["faithfulness"] == 1
    assert score(grades)["llm-only"]["faithfulness"] is None
    assert write_failures(QUESTIONS, configs, grades, failures) == 1
    assert read_table(failures)[0]["proposed_label"] == "generation failure"
    assert read_table(failures)[0]["final_label"] == ""
