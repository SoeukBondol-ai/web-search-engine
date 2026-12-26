"""Split documents into overlapping word windows (passages) for dense retrieval and RAG."""

from dataclasses import dataclass

from webdev_search.corpus import DocId, Document

type Chunking = tuple[int, int]
"""(size, overlap) in words."""

DEFAULT_CHUNKING: Chunking = (200, 40)


@dataclass(frozen=True, slots=True)
class Passage:
    passage_id: str
    doc_id: DocId
    text: str


def chunk_document(document: Document, size: int = 200, overlap: int = 40) -> list[Passage]:
    """Windows of `size` words that start every `size - overlap` words. The title leads each one."""
    if not 0 <= overlap < size:
        raise ValueError(f"Need 0 <= overlap < size, got size={size}, overlap={overlap}.")
    words = document.text.split()
    step = size - overlap
    starts = range(0, max(len(words) - overlap, 1), step)
    return [
        Passage(
            passage_id=f"{document.doc_id}#{index}",
            doc_id=document.doc_id,
            text=f"{document.title}\n{' '.join(words[start : start + size])}",
        )
        for index, start in enumerate(starts)
    ]
