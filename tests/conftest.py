import pytest

from webdev_search.corpus import Document


def make_doc(doc_id: str, title: str, text: str, section: str = "JavaScript") -> Document:
    return Document(
        doc_id=doc_id,
        url=f"https://developer.mozilla.org/en-US/docs/{doc_id}",
        title=title,
        text=text,
        source="mdn",
        section=section,
    )


@pytest.fixture
def corpus() -> list[Document]:
    return [
        make_doc(
            "Web/JavaScript/let",
            "let",
            "The let declaration declares a block-scoped local variable.\n"
            "Unlike var, a let variable is not hoisted to the top of the function.",
        ),
        make_doc(
            "Web/JavaScript/var",
            "var",
            "The var statement declares a function-scoped or globally-scoped variable.",
        ),
        make_doc(
            "Web/CSS/flexbox",
            "Basic concepts of flexbox",
            "Flexbox lays out items in one dimension. Flex items grow and shrink along the main axis.",
            section="CSS",
        ),
        make_doc(
            "Web/API/addEventListener",
            "EventTarget: addEventListener() method",
            "addEventListener registers an event listener function on the event target.",
            section="Web APIs",
        ),
    ]
