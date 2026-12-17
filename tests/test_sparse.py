from pathlib import Path

import pytest

from webdev_search.corpus import Document
from webdev_search.index.inverted_index import InvertedIndex, build_index
from webdev_search.preprocess.analyzer import Analyzer
from webdev_search.retrieval.sparse import Bm25Retriever, TfidfRetriever

ANALYZER = Analyzer()


@pytest.fixture
def index(corpus: list[Document]) -> InvertedIndex:
    return build_index(corpus, ANALYZER)


@pytest.mark.parametrize("retriever_class", [Bm25Retriever, TfidfRetriever])
def test_the_matching_page_ranks_first(index: InvertedIndex, retriever_class: type) -> None:
    retriever = retriever_class(index, ANALYZER)
    assert retriever.search("how does flexbox work", k=3)[0][0] == "Web/CSS/flexbox"
    assert retriever.search("block scoped let", k=3)[0][0] == "Web/JavaScript/let"


@pytest.mark.parametrize("retriever_class", [Bm25Retriever, TfidfRetriever])
def test_unknown_words_return_nothing(index: InvertedIndex, retriever_class: type) -> None:
    assert retriever_class(index, ANALYZER).search("kubernetes", k=10) == []


def test_results_are_sorted_and_cut_at_k(index: InvertedIndex) -> None:
    ranking = Bm25Retriever(index, ANALYZER).search("variable declares", k=2)
    assert len(ranking) == 2
    assert ranking[0][1] >= ranking[1][1]


def test_tfidf_scores_are_cosines(index: InvertedIndex) -> None:
    scores = [score for _, score in TfidfRetriever(index, ANALYZER).search("variable", k=10)]
    assert all(0 < score <= 1 for score in scores)


def test_bm25_term_frequency_saturates() -> None:
    def doc(doc_id: str, text: str) -> Document:
        return Document(doc_id, "", "", text, "test", "")

    index = build_index(
        [doc("once", "grid"), doc("many", "grid " * 50), doc("other", "flex")], ANALYZER
    )
    scores = dict(Bm25Retriever(index, ANALYZER, b=0).search("grid", k=3))
    assert scores["many"] < scores["once"] * (1.2 + 1)


def test_saved_index_gives_the_same_results(index: InvertedIndex, tmp_path: Path) -> None:
    path = tmp_path / "index.json.gz"
    index.save(path)
    query = "event listener on target"
    assert Bm25Retriever(InvertedIndex.load(path), ANALYZER).search(query, 4) == Bm25Retriever(
        index, ANALYZER
    ).search(query, 4)
