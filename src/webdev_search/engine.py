"""The search engine: every system, built from saved artifacts on first use and then kept.

System ids match the TREC run tags and the web UI: bm25, tfidf, dense, hybrid, rerank.
"""

from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import Literal, assert_never, get_args

from webdev_search.corpus import DocId, Document, load_documents
from webdev_search.index.inverted_index import InvertedIndex
from webdev_search.paths import Paths
from webdev_search.preprocess.analyzer import Analyzer
from webdev_search.preprocess.chunking import DEFAULT_CHUNKING, Chunking
from webdev_search.rag.assistant import Assistant
from webdev_search.rag.generate import Generator, OllamaGenerator
from webdev_search.retrieval.dense import (
    DEFAULT_BI_ENCODER,
    DenseIndex,
    DenseRetriever,
    ExactSearch,
    load_encoder,
    query_embedder,
)
from webdev_search.retrieval.fusion import (
    DEFAULT_CROSS_ENCODER,
    HybridRetriever,
    RerankRetriever,
    Retriever,
    load_cross_encoder,
    page_starts,
)
from webdev_search.retrieval.sparse import DEFAULT_B, DEFAULT_K1, Bm25Retriever, TfidfRetriever

type SystemId = Literal["bm25", "tfidf", "dense", "hybrid", "rerank"]
SYSTEM_IDS: tuple[SystemId, ...] = get_args(SystemId.__value__)
type RerankInput = Literal["page-start", "best-passage"]
"""What the cross-encoder reads: the first 300 words of a page, or its best dense passage."""
RERANK_INPUTS: tuple[RerankInput, ...] = get_args(RerankInput.__value__)


class SystemUnavailableError(RuntimeError):
    """A system's artifacts or libraries are missing. The message says how to fix it."""


def dense_index_dir(paths: Paths, model_name: str, chunking: Chunking) -> Path:
    size, overlap = chunking
    return paths.dense_dir / f"{model_name.replace('/', '__')}_{size}_{overlap}"


class SearchEngine:
    def __init__(
        self,
        paths: Paths,
        analyzer: Analyzer | None = None,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
        rerank_input: RerankInput = "page-start",
        chunking: Chunking = DEFAULT_CHUNKING,
        generate: Generator | None = None,
    ) -> None:
        self.paths = paths
        self.analyzer = analyzer or Analyzer()
        self.k1 = k1
        self.b = b
        self.rerank_input: RerankInput = rerank_input
        self.chunking = chunking
        self.generate = generate or OllamaGenerator()

    @cached_property
    def documents(self) -> dict[DocId, Document]:
        if not self.paths.documents.exists():
            raise SystemUnavailableError("No corpus yet. Run `webdev-search crawl` first.")
        return {document.doc_id: document for document in load_documents(self.paths.documents)}

    @cached_property
    def inverted_index(self) -> InvertedIndex:
        if not self.paths.inverted_index.exists():
            raise SystemUnavailableError("No index yet. Run `webdev-search index` first.")
        return InvertedIndex.load(self.paths.inverted_index)

    @cached_property
    def bm25(self) -> Bm25Retriever:
        return Bm25Retriever(self.inverted_index, self.analyzer, self.k1, self.b)

    @cached_property
    def tfidf(self) -> TfidfRetriever:
        return TfidfRetriever(self.inverted_index, self.analyzer)

    @cached_property
    def dense(self) -> DenseRetriever:
        directory = dense_index_dir(self.paths, DEFAULT_BI_ENCODER, self.chunking)
        if not directory.exists():
            raise SystemUnavailableError("No dense index. Run `webdev-search index --dense`.")
        try:
            encoder = load_encoder(DEFAULT_BI_ENCODER)
        except ImportError as error:
            raise SystemUnavailableError(
                "Dense retrieval needs `uv sync --group neural`."
            ) from error
        index = DenseIndex.load(directory)
        return DenseRetriever(index, query_embedder(encoder), ExactSearch(index.embeddings))

    @cached_property
    def hybrid(self) -> HybridRetriever:
        return HybridRetriever([self.bm25, self.dense])

    @cached_property
    def rerank(self) -> RerankRetriever:
        def best_passages(query: str, doc_ids: Sequence[DocId]) -> list[str]:
            return [passage.text for passage in self.dense.best_passages(query, doc_ids)]

        texts = (
            best_passages if self.rerank_input == "best-passage" else page_starts(self.documents)
        )
        return RerankRetriever(self.hybrid, texts, load_cross_encoder(DEFAULT_CROSS_ENCODER))

    def assistant(self, system: SystemId) -> Assistant:
        return Assistant(
            self.retriever(system), self.dense.best_passages, self.documents, self.generate
        )

    def retriever(self, system: SystemId) -> Retriever:
        match system:
            case "bm25":
                return self.bm25
            case "tfidf":
                return self.tfidf
            case "dense":
                return self.dense
            case "hybrid":
                return self.hybrid
            case "rerank":
                return self.rerank
            case _:
                assert_never(system)
