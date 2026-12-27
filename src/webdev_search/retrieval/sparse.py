"""Sparse retrieval on our own inverted index: TF-IDF with cosine similarity, and BM25."""

import heapq
import math
from collections import Counter, defaultdict

from webdev_search.corpus import DocId, Ranking
from webdev_search.index.inverted_index import InvertedIndex
from webdev_search.preprocess.analyzer import Analyzer

DEFAULT_K1 = 1.2
DEFAULT_B = 0.75


def top_k(scores: dict[DocId, float], k: int) -> Ranking:
    return heapq.nlargest(k, scores.items(), key=lambda item: item[1])


class TfidfRetriever:
    """Weights (1 + log tf) * log(N / df) on both sides, ranked by cosine similarity."""

    def __init__(self, index: InvertedIndex, analyzer: Analyzer) -> None:
        self.index = index
        self.analyzer = analyzer
        self.idf = {
            term: math.log(index.num_docs / len(postings))
            for term, postings in index.postings.items()
        }
        squared_norms: dict[DocId, float] = defaultdict(float)
        for term, postings in index.postings.items():
            for doc_id, tf in postings.items():
                squared_norms[doc_id] += ((1 + math.log(tf)) * self.idf[term]) ** 2
        self.doc_norms = {doc_id: math.sqrt(value) for doc_id, value in squared_norms.items()}

    def search(self, query: str, k: int) -> Ranking:
        query_weights = {
            term: (1 + math.log(tf)) * self.idf[term]
            for term, tf in Counter(self.analyzer(query)).items()
            if term in self.idf
        }
        query_norm = math.sqrt(sum(weight**2 for weight in query_weights.values()))
        if query_norm == 0:
            return []
        scores: dict[DocId, float] = defaultdict(float)
        for term, query_weight in query_weights.items():
            for doc_id, tf in self.index.postings[term].items():
                scores[doc_id] += query_weight * (1 + math.log(tf)) * self.idf[term]
        cosine = {
            doc_id: dot / (query_norm * self.doc_norms[doc_id])
            for doc_id, dot in scores.items()
            if self.doc_norms[doc_id] > 0
        }
        return top_k(cosine, k)


class Bm25Retriever:
    """Okapi BM25 with the Lucene-style idf log(1 + (N - df + 0.5) / (df + 0.5))."""

    def __init__(
        self,
        index: InvertedIndex,
        analyzer: Analyzer,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
    ) -> None:
        self.index = index
        self.analyzer = analyzer
        self.k1 = k1
        self.b = b

    def idf(self, term: str) -> float:
        df = self.index.document_frequency(term)
        return math.log(1 + (self.index.num_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int) -> Ranking:
        avg_length = self.index.avg_doc_length
        scores: dict[DocId, float] = defaultdict(float)
        for term in set(self.analyzer(query)):
            postings = self.index.postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for doc_id, tf in postings.items():
                length_norm = 1 - self.b + self.b * self.index.doc_lengths[doc_id] / avg_length
                scores[doc_id] += idf * tf * (self.k1 + 1) / (tf + self.k1 * length_norm)
        return top_k(scores, k)
