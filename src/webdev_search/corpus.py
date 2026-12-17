"""The document collection: one `Document` per crawled page, stored as JSON lines."""

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

type DocId = str
type Ranking = list[tuple[DocId, float]]
"""(doc_id, score) pairs, best first: what every retriever's `search` returns."""


@dataclass(frozen=True, slots=True)
class Document:
    doc_id: DocId
    url: str
    title: str
    text: str
    source: str
    section: str


def save_documents(documents: Iterable[Document], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(json.dumps(asdict(document), ensure_ascii=False) + "\n")
            count += 1
    return count


def load_documents(path: Path) -> list[Document]:
    with path.open(encoding="utf-8") as file:
        return [Document(**json.loads(line)) for line in file if line.strip()]
