"""HTTP API for the web UI: GET /api/search?q=&k=&system= -> {"hits": [...], "latencyMs": ...}."""

import time
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

from webdev_search.corpus import Document
from webdev_search.engine import SearchEngine, SystemId, SystemUnavailableError
from webdev_search.preprocess.analyzer import Analyzer

SNIPPET_CHARS = 240


class CamelModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class Hit(CamelModel):
    doc_id: str
    title: str
    url: str
    section: str
    snippet: str
    score: float


class SearchResponse(CamelModel):
    hits: list[Hit]
    latency_ms: float


def make_snippet(document: Document, query: str, analyzer: Analyzer) -> str:
    """The first line of the page that shares a term with the query, else the first line."""
    query_terms = set(analyzer(query))
    lines = document.text.splitlines()
    best = next(
        (line for line in lines if query_terms & set(analyzer(line))), lines[0] if lines else ""
    )
    return best if len(best) <= SNIPPET_CHARS else best[:SNIPPET_CHARS].rsplit(" ", 1)[0] + "…"


def create_app(engine: SearchEngine) -> FastAPI:
    app = FastAPI(title="WebDev Search API")

    @app.get("/api/search", response_model=SearchResponse, response_model_by_alias=True)
    def search(
        q: Annotated[str, Query(min_length=1, max_length=500)],
        k: Annotated[int, Query(ge=1, le=100)] = 10,
        system: SystemId = "bm25",
    ) -> SearchResponse:
        try:
            retriever = engine.retriever(system)
            start = time.perf_counter()
            ranking = retriever.search(q, k)
            latency_ms = 1000 * (time.perf_counter() - start)
        except SystemUnavailableError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        hits = [to_hit(engine.documents[doc_id], score, q) for doc_id, score in ranking]
        return SearchResponse(hits=hits, latency_ms=latency_ms)

    def to_hit(document: Document, score: float, query: str) -> Hit:
        return Hit(
            doc_id=document.doc_id,
            title=document.title,
            url=document.url,
            section=document.section,
            snippet=make_snippet(document, query, engine.analyzer),
            score=score,
        )

    return app
