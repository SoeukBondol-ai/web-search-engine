"""The question-answering assistant: retrieve pages, take their best passages, generate, cite."""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from webdev_search.corpus import DocId, Document
from webdev_search.preprocess.chunking import Passage
from webdev_search.rag.citations import CitationProblem, citation_problem, cited_numbers
from webdev_search.rag.generate import Generator
from webdev_search.rag.prompt import NO_ANSWER, Message, baseline_messages, rag_messages
from webdev_search.retrieval.fusion import Retriever

type PassagePicker = Callable[[str, Sequence[DocId]], list[Passage]]
"""(question, doc_ids) -> the passage of each document that best matches the question."""


@dataclass(frozen=True, slots=True)
class Answer:
    question: str
    text: str
    passages: list[Passage]
    cited: list[int]
    citation_problem: CitationProblem | None
    says_no_answer: bool
    messages: list[Message]
    retrieval_ms: float
    generation_ms: float


class Assistant:
    def __init__(
        self,
        retriever: Retriever,
        pick_passages: PassagePicker,
        documents: Mapping[DocId, Document],
        generate: Generator,
    ) -> None:
        self.retriever = retriever
        self.pick_passages = pick_passages
        self.documents = documents
        self.generate = generate

    def ask(self, question: str, k: int = 5) -> Answer:
        """Answer from the best passage of each of the top `k` pages, so all sources differ."""
        start = time.perf_counter()
        doc_ids = [doc_id for doc_id, _ in self.retriever.search(question, k)]
        passages = self.pick_passages(question, doc_ids)
        retrieval_ms = 1000 * (time.perf_counter() - start)
        messages = rag_messages(question, passages, self.documents)
        start = time.perf_counter()
        text = self.generate(messages)
        generation_ms = 1000 * (time.perf_counter() - start)
        cited = cited_numbers(text)
        return Answer(
            question=question,
            text=text,
            passages=passages,
            cited=cited,
            citation_problem=citation_problem(cited, len(passages)),
            says_no_answer=NO_ANSWER in text,
            messages=messages,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
        )


def ask_without_retrieval(question: str, generate: Generator) -> Answer:
    """The baseline: the same model and question with no passages, so no citations to check."""
    messages = baseline_messages(question)
    start = time.perf_counter()
    text = generate(messages)
    return Answer(
        question=question,
        text=text,
        passages=[],
        cited=[],
        citation_problem=None,
        says_no_answer=False,
        messages=messages,
        retrieval_ms=0.0,
        generation_ms=1000 * (time.perf_counter() - start),
    )
