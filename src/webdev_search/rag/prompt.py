"""Prompts for the assistant (numbered passages) and for the LLM-only baseline."""

from collections.abc import Mapping, Sequence

from webdev_search.corpus import DocId, Document
from webdev_search.preprocess.chunking import Passage

type Message = dict[str, str]

NO_ANSWER = "The passages do not contain the answer."

RAG_INSTRUCTIONS = f"""You answer questions about web development for students.
Use only the numbered passages. Do not use other knowledge.
After every claim, cite the passage that supports it, like [1] or [2].
If the passages do not contain the answer, reply exactly: {NO_ANSWER}
Keep the answer short: at most 150 words, with a small code example only if it helps."""

BASELINE_INSTRUCTIONS = """You answer questions about web development for students.
Keep the answer short: at most 150 words, with a small code example only if it helps."""


def passage_body(passage: Passage) -> str:
    """The passage without the title that chunking puts on its first line."""
    return passage.text.partition("\n")[2]


def rag_messages(
    question: str, passages: Sequence[Passage], documents: Mapping[DocId, Document]
) -> list[Message]:
    blocks = [
        f"[{number}] {documents[passage.doc_id].title}\n"
        f"URL: {documents[passage.doc_id].url}\n{passage_body(passage)}"
        for number, passage in enumerate(passages, start=1)
    ]
    content = "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return [
        {"role": "system", "content": RAG_INSTRUCTIONS},
        {"role": "user", "content": content},
    ]


def baseline_messages(question: str) -> list[Message]:
    return [
        {"role": "system", "content": BASELINE_INSTRUCTIONS},
        {"role": "user", "content": question},
    ]
