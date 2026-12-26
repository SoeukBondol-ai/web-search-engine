"""The line of a page shown under its title, in the web UI and on the judging sheets."""

from webdev_search.corpus import Document
from webdev_search.preprocess.analyzer import Analyzer

SNIPPET_CHARS = 240


def make_snippet(document: Document, query: str, analyzer: Analyzer) -> str:
    """The first line of the page that shares a term with the query, else the first line."""
    query_terms = set(analyzer(query))
    lines = document.text.splitlines()
    best = next(
        (line for line in lines if query_terms & set(analyzer(line))), lines[0] if lines else ""
    )
    return best if len(best) <= SNIPPET_CHARS else best[:SNIPPET_CHARS].rsplit(" ", 1)[0] + "…"
