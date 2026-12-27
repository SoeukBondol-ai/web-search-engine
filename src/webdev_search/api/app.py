"""HTTP API for the web UI: GET /api/search and GET /api/ask."""

import time
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

from webdev_search.corpus import Document
from webdev_search.engine import SearchEngine, SystemId, SystemUnavailableError
from webdev_search.rag.citations import CitationProblem
from webdev_search.rag.generate import GeneratorUnavailableError
from webdev_search.snippet import make_snippet


class CamelModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class Hit(CamelModel):
    doc_id: str
    title: str
    url: str
    section: str
    snippet: str
    score: float


class Source(CamelModel):
    number: int
    title: str
    url: str
    section: str
    is_cited: bool


class AskResponse(CamelModel):
    answer: str
    sources: list[Source]
    citation_problem: CitationProblem | None
    latency_ms: float


class SearchResponse(CamelModel):
    hits: list[Hit]
    latency_ms: float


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

    @app.get("/api/ask", response_model=AskResponse, response_model_by_alias=True)
    def ask(
        q: Annotated[str, Query(min_length=1, max_length=500)],
        k: Annotated[int, Query(ge=1, le=10)] = 5,
        system: SystemId = "hybrid",
    ) -> AskResponse:
        try:
            answer = engine.assistant(system).ask(q, k)
        except (SystemUnavailableError, GeneratorUnavailableError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        sources = []
        for number, passage in enumerate(answer.passages, start=1):
            page = engine.documents[passage.doc_id]
            sources.append(
                Source(
                    number=number,
                    title=page.title,
                    url=page.url,
                    section=page.section,
                    is_cited=number in answer.cited,
                )
            )
        return AskResponse(
            answer=answer.text,
            sources=sources,
            citation_problem=answer.citation_problem,
            latency_ms=answer.retrieval_ms + answer.generation_ms,
        )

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
