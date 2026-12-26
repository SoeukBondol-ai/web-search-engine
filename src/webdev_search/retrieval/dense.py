"""Dense retrieval: a sentence-transformers bi-encoder over passages, aggregated to documents.

Documents are longer than the encoder's input, so we embed overlapping passages and score a
document by its best passage (MaxP). Runs stay at document level, like every other system.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, Self

import numpy as np

from webdev_search.corpus import DocId, Ranking
from webdev_search.preprocess.chunking import Passage

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

DEFAULT_BI_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


class PassageSearch(Protocol):
    def top_passages(self, query_vector: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        """(scores, passage positions) of the `n` best passages, best first."""
        ...


@dataclass(frozen=True, slots=True)
class DenseIndex:
    model_name: str
    passages: list[Passage]
    embeddings: np.ndarray

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.embeddings)
        with (directory / "passages.jsonl").open("w", encoding="utf-8") as file:
            for passage in self.passages:
                file.write(json.dumps(asdict(passage), ensure_ascii=False) + "\n")
        (directory / "meta.json").write_text(json.dumps({"model_name": self.model_name}))

    @classmethod
    def load(cls, directory: Path) -> Self:
        with (directory / "passages.jsonl").open(encoding="utf-8") as file:
            passages = [Passage(**json.loads(line)) for line in file]
        return cls(
            model_name=json.loads((directory / "meta.json").read_text())["model_name"],
            passages=passages,
            embeddings=np.load(directory / "embeddings.npy"),
        )


def load_encoder(model_name: str) -> SentenceTransformer:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device="cpu")


def query_embedder(encoder: SentenceTransformer) -> Callable[[str], np.ndarray]:
    def embed(query: str) -> np.ndarray:
        vector = encoder.encode(query, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vector, dtype=np.float32)

    return embed


def build_dense_index(
    passages: list[Passage], encoder: SentenceTransformer, model_name: str
) -> DenseIndex:
    embeddings = encoder.encode(
        [passage.text for passage in passages],
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return DenseIndex(model_name, passages, np.asarray(embeddings, dtype=np.float32))


class ExactSearch:
    """Brute-force inner product. On unit vectors this is cosine similarity."""

    def __init__(self, embeddings: np.ndarray) -> None:
        self.embeddings = embeddings

    def top_passages(self, query_vector: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        scores = self.embeddings @ query_vector
        n = min(n, len(scores))
        best = np.argpartition(-scores, n - 1)[:n]
        order = best[np.argsort(-scores[best])]
        return scores[order], order


class DenseRetriever:
    def __init__(
        self,
        index: DenseIndex,
        embed_query: Callable[[str], np.ndarray],
        search: PassageSearch,
        passages_per_doc: int = 5,
    ) -> None:
        self.index = index
        self.embed_query = embed_query
        self.passage_search = search
        self.passages_per_doc = passages_per_doc
        self.positions: dict[DocId, list[int]] = defaultdict(list)
        for position, passage in enumerate(index.passages):
            self.positions[passage.doc_id].append(position)

    def best_passages(self, query: str, doc_ids: Sequence[DocId]) -> list[str]:
        """For each document, the text of its passage closest to the query (title included)."""
        query_vector = self.embed_query(query)
        texts = []
        for doc_id in doc_ids:
            positions = self.positions[doc_id]
            best = int(np.argmax(self.index.embeddings[positions] @ query_vector))
            texts.append(self.index.passages[positions[best]].text)
        return texts

    def search(self, query: str, k: int) -> Ranking:
        """Widen the passage search until it covers k distinct documents (or every passage)."""
        query_vector = self.embed_query(query)
        total = len(self.index.passages)
        n = k * self.passages_per_doc
        while True:
            scores, positions = self.passage_search.top_passages(query_vector, min(n, total))
            best_per_doc: dict[DocId, float] = {}
            for score, position in zip(scores.tolist(), positions.tolist(), strict=True):
                best_per_doc.setdefault(self.index.passages[position].doc_id, score)
            if len(best_per_doc) >= k or n >= total:
                return list(best_per_doc.items())[:k]
            n *= 2
