"""Inverted index, our own code: term -> {doc_id: term frequency}, plus document lengths."""

import gzip
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from webdev_search.corpus import DocId, Document
from webdev_search.preprocess.analyzer import Analyzer


@dataclass(frozen=True, slots=True)
class InvertedIndex:
    postings: dict[str, dict[DocId, int]]
    doc_lengths: dict[DocId, int]

    @property
    def num_docs(self) -> int:
        return len(self.doc_lengths)

    @property
    def avg_doc_length(self) -> float:
        return sum(self.doc_lengths.values()) / self.num_docs if self.num_docs else 0.0

    def document_frequency(self, term: str) -> int:
        return len(self.postings.get(term, {}))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"postings": self.postings, "doc_lengths": self.doc_lengths}
        with gzip.open(path, "wt", encoding="utf-8") as file:
            json.dump(payload, file)

    @classmethod
    def load(cls, path: Path) -> Self:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            payload = json.load(file)
        return cls(postings=payload["postings"], doc_lengths=payload["doc_lengths"])


def index_text(document: Document) -> str:
    """The text a document is indexed under: its title, then its body."""
    return f"{document.title}\n{document.text}"


def build_index(documents: Iterable[Document], analyzer: Analyzer) -> InvertedIndex:
    postings: dict[str, dict[DocId, int]] = {}
    doc_lengths: dict[DocId, int] = {}
    for document in documents:
        terms = analyzer(index_text(document))
        doc_lengths[document.doc_id] = len(terms)
        for term, count in Counter(terms).items():
            postings.setdefault(term, {})[document.doc_id] = count
    return InvertedIndex(postings=postings, doc_lengths=doc_lengths)
