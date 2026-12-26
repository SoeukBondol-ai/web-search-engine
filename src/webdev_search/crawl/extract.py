"""Boilerplate removal for MDN pages: keep the article, drop navigation and page furniture."""

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup, Tag

NOISE_SELECTORS = (
    "script, style, noscript, svg, button, form, nav, aside, header, footer",
    "details.baseline-indicator, mdn-survey, mdn-placement-sidebar, .article-footer",
    ".code-example .example-header, .prev-next",
    "section[aria-labelledby=specifications], section[aria-labelledby=browser_compatibility]",
)
BLOCK_TAGS = [
    "p",
    "li",
    "dt",
    "dd",
    "pre",
    "tr",
    "table",
    "blockquote",
    "div",
    "section",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "br",
]
TITLE_SUFFIX = re.compile(r"\s+[-|]\s+.*$")


@dataclass(frozen=True, slots=True)
class ExtractedPage:
    title: str
    text: str
    links: list[str]
    raw_chars: int


def _visible_text(element: Tag) -> str:
    """Text with a line break after each block element; inline elements stay in their sentence."""
    for block in element.find_all(BLOCK_TAGS):
        block.append("\n")
    lines = (" ".join(line.split()) for line in element.get_text().splitlines())
    return "\n".join(line for line in lines if line)


def extract_page(html: str) -> ExtractedPage:
    soup = BeautifulSoup(html, "lxml")
    links = [str(anchor["href"]) for anchor in soup.find_all("a", href=True)]
    raw_chars = len(_visible_text(soup.body or soup))

    root = soup.select_one("main#content") or soup.main or soup.body or soup
    heading = root.find("h1")
    page_title = soup.title.get_text() if soup.title else ""
    title = (
        heading.get_text(" ", strip=True) if heading else TITLE_SUFFIX.sub("", page_title).strip()
    )
    for selector in NOISE_SELECTORS:
        for element in root.select(selector):
            element.decompose()
    if heading := root.find("h1"):
        heading.decompose()

    return ExtractedPage(
        title=title,
        text=_visible_text(root),
        links=links,
        raw_chars=raw_chars,
    )
