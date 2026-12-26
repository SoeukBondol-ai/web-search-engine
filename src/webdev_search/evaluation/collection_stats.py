"""Phase 1 collection statistics: documents, tokens, vocabulary and document lengths."""

from collections import Counter
from collections.abc import Sequence

import numpy as np

from webdev_search.corpus import Document
from webdev_search.index.inverted_index import index_text
from webdev_search.preprocess.analyzer import Analyzer

RAW_TOKENS = Analyzer(remove_stop_words=False, stem=False)


def raw_token_lengths(documents: Sequence[Document]) -> list[int]:
    return [len(RAW_TOKENS(index_text(document))) for document in documents]


def collection_stats(documents: Sequence[Document], analyzer: Analyzer) -> dict[str, object]:
    raw_lengths = np.array(raw_token_lengths(documents))
    vocabulary: set[str] = set()
    raw_vocabulary: set[str] = set()
    for document in documents:
        text = index_text(document)
        vocabulary.update(analyzer(text))
        raw_vocabulary.update(RAW_TOKENS(text))
    return {
        "documents": len(documents),
        "tokens": int(raw_lengths.sum()),
        "vocabulary_raw": len(raw_vocabulary),
        "vocabulary_after_preprocessing": len(vocabulary),
        "doc_length_tokens": {
            "mean": round(float(raw_lengths.mean()), 1),
            "median": float(np.median(raw_lengths)),
            "p10": float(np.percentile(raw_lengths, 10)),
            "p90": float(np.percentile(raw_lengths, 90)),
            "max": int(raw_lengths.max()),
        },
        "documents_per_section": dict(Counter(d.section for d in documents).most_common()),
    }
