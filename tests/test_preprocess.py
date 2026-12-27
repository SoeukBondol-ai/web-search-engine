import pytest

from webdev_search.corpus import Document
from webdev_search.preprocess.analyzer import Analyzer
from webdev_search.preprocess.chunking import chunk_document


def make_doc(doc_id: str, title: str, text: str) -> Document:
    return Document(doc_id, url="", title=title, text=text, source="test", section="")


def test_code_is_split_on_punctuation_and_case_folded() -> None:
    analyze = Analyzer(remove_stop_words=False, stem=False)
    assert analyze("Array.prototype.map() and flex-direction") == [
        "array",
        "prototype",
        "map",
        "and",
        "flex",
        "direction",
    ]


def test_stop_words_go_but_javascript_keywords_stay() -> None:
    assert Analyzer(stem=False)("what is the let keyword") == ["let", "keyword"]


@pytest.mark.parametrize("query", ["while", "for...of", "this", "do...while", "if", "in", "with"])
def test_searching_for_a_keyword_keeps_its_terms(query: str) -> None:
    assert Analyzer(stem=False)(query) == [word for word in query.split("...") if word]


def test_stemming_matches_plural_and_singular() -> None:
    analyze = Analyzer()
    assert analyze("event listeners") == analyze("event listener")


def test_identifier_splitting_is_opt_in() -> None:
    assert Analyzer(stem=False)("addEventListener") == ["addeventlistener"]
    assert Analyzer(stem=False, split_identifiers=True)("addEventListener") == [
        "add",
        "event",
        "listener",
    ]


def test_chunks_overlap_and_start_with_the_title() -> None:
    document = make_doc("d", "Title", " ".join(f"w{i}" for i in range(10)))
    passages = chunk_document(document, size=4, overlap=1)
    assert [p.text.split()[1:] for p in passages] == [
        ["w0", "w1", "w2", "w3"],
        ["w3", "w4", "w5", "w6"],
        ["w6", "w7", "w8", "w9"],
    ]
    assert all(p.text.startswith("Title\n") and p.doc_id == "d" for p in passages)


def test_chunking_rejects_overlap_not_smaller_than_size() -> None:
    with pytest.raises(ValueError, match="overlap"):
        chunk_document(make_doc("d", "t", "a b c"), size=2, overlap=2)
