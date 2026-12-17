"""Turn text into index terms. The same analyzer must run on documents and on queries.

Choices (justified in the report, Phase 1):
- Tokens are identifier-shaped (`[A-Za-z_$][A-Za-z0-9_$]*`) or numbers, so code such as
  `Array.prototype.map` and `flex-direction` splits on `.` and `-` into searchable words.
- Case folding: web APIs differ only by case rarely, and users type lower case.
- Stop words: a small English list; code keywords such as `let`, `var`, `new` are NOT stop words.
- Stemming: Porter, so `listeners` matches `listener`. Optional, to compare its effect.
- Identifier splitting (`addEventListener` -> add, event, listener): off by default; it is a
  candidate research question.
"""

import re
from dataclasses import dataclass
from functools import lru_cache

from nltk.stem import PorterStemmer

TOKEN_PATTERN = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*|\d+")
CAMEL_CASE_PATTERN = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

STOP_WORDS = frozenset(
    [
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    ]
)

_stemmer = PorterStemmer()


@lru_cache(maxsize=200_000)
def _stem(term: str) -> str:
    return _stemmer.stem(term)


def _split_identifier(token: str) -> list[str]:
    parts = CAMEL_CASE_PATTERN.findall(token)
    return parts if len(parts) > 1 else [token]


@dataclass(frozen=True, slots=True)
class Analyzer:
    lowercase: bool = True
    remove_stop_words: bool = True
    stem: bool = True
    split_identifiers: bool = False

    def __call__(self, text: str) -> list[str]:
        tokens = TOKEN_PATTERN.findall(text)
        if self.split_identifiers:
            tokens = [part for token in tokens for part in _split_identifier(token)]
        if self.lowercase:
            tokens = [token.lower() for token in tokens]
        if self.remove_stop_words:
            tokens = [token for token in tokens if token.lower() not in STOP_WORDS]
        if self.stem:
            tokens = [_stem(token) for token in tokens]
        return tokens
