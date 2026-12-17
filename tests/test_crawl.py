from pathlib import Path

import httpx

from webdev_search.corpus import Document
from webdev_search.crawl.crawler import CrawlConfig, Crawler
from webdev_search.crawl.extract import extract_page
from webdev_search.crawl.frontier import Frontier, normalize_url

ROOT = "https://docs.test/en-US/docs/Web/"
LONG_TEXT = " ".join(["Flex items grow and shrink along the main axis."] * 10)


def page(title: str, body: str, links: tuple[str, ...] = ()) -> str:
    anchors = "".join(f'<a href="{href}">link</a>' for href in links)
    return f"""<html><head><title>{title} - CSS | MDN</title></head><body>
      <header>Site header with menu</header>
      <nav>{anchors}</nav>
      <main id="content">
        <h1>{title}</h1>
        <details class="baseline-indicator">Baseline widely available</details>
        <section aria-labelledby="description"><p>{body}</p><pre>display: flex;</pre></section>
        <section aria-labelledby="browser_compatibility">Full support Chrome Firefox</section>
      </main>
      <aside>Sidebar table of contents</aside>
      <footer>Footer links</footer>
    </body></html>"""


SITE = {
    "/robots.txt": "User-agent: *\nDisallow: /en-US/docs/Web/Private",
    "/en-US/docs/Web/CSS": page(
        "CSS",
        LONG_TEXT,
        ("Flexbox#syntax", "/en-US/docs/Web/Private", "https://other.test/x", "Short"),
    ),
    "/en-US/docs/Web/Flexbox": page("Flexbox", LONG_TEXT, ("/en-US/docs/Web/CSS/",)),
    "/en-US/docs/Web/Short": page("Short", "Too short."),
}


def fake_site(request: httpx.Request) -> httpx.Response:
    if request.url.path not in SITE:
        return httpx.Response(404)
    content_type = "text/plain" if request.url.path.endswith(".txt") else "text/html"
    return httpx.Response(200, text=SITE[request.url.path], headers={"content-type": content_type})


def crawl(tmp_path: Path) -> tuple[Crawler, list[Document]]:
    config = CrawlConfig(
        contact="https://example.test/contact",
        seeds=[ROOT + "CSS"],
        allowed_prefixes=[ROOT],
        min_delay=0,
    )
    crawler = Crawler(
        config, tmp_path / "raw", httpx.Client(transport=httpx.MockTransport(fake_site))
    )
    return crawler, crawler.crawl()


def test_extraction_keeps_the_article_and_drops_page_furniture() -> None:
    extracted = extract_page(page("Flexbox", "Flex items grow."))
    assert extracted.title == "Flexbox"
    assert "Flex items grow." in extracted.text
    assert "display: flex;" in extracted.text
    for noise in ("Site header", "Sidebar", "Footer", "Baseline", "Full support", "\nFlexbox"):
        assert noise not in extracted.text
    assert extracted.raw_chars > len(extracted.text)


def test_inline_markup_stays_in_its_sentence() -> None:
    html = "<main id='content'><p>Use <code>let</code> or <a href='#'>const</a> here.</p><p>Next.</p></main>"
    assert extract_page(html).text == "Use let or const here.\nNext."


def test_urls_are_normalised_and_kept_inside_the_prefixes() -> None:
    assert normalize_url("Flexbox/#syntax", ROOT + "CSS") == ROOT + "Flexbox"
    frontier = Frontier([ROOT + "CSS"], [ROOT])
    frontier.add(
        ["/en-US/docs/Web/CSS/", "https://other.test/x", "Grid?lang=fr"], base=ROOT + "CSS"
    )
    assert [frontier.pop(), frontier.pop(), frontier.pop()] == [ROOT + "CSS", ROOT + "Grid", None]


def test_frontier_takes_turns_between_sections() -> None:
    frontier = Frontier([ROOT + "CSS", ROOT + "HTML"], [ROOT + "CSS", ROOT + "HTML"])
    frontier.add(["CSS/grid", "CSS/flex"], base=ROOT)
    assert [frontier.pop() for _ in range(4)] == [
        ROOT + "CSS",
        ROOT + "HTML",
        ROOT + "CSS/grid",
        ROOT + "CSS/flex",
    ]


def test_crawl_respects_robots_and_skips_short_pages(tmp_path: Path) -> None:
    crawler, documents = crawl(tmp_path)
    kept = {document.doc_id: document for document in documents}
    assert set(kept) == {"Web/CSS", "Web/Flexbox"}
    assert kept["Web/Flexbox"].title == "Flexbox"
    assert kept["Web/Flexbox"].url == ROOT + "Flexbox"
    assert crawler.stats.skipped == {"robots_disallowed": 1, "too_short": 1}
    assert crawler.stats.kept == 2
    assert 0 < crawler.stats.percent_text_kept < 100


def test_second_crawl_reads_the_cache_and_sends_no_page_requests(tmp_path: Path) -> None:
    crawl(tmp_path)
    requested: list[str] = []

    def record(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path)
        return fake_site(request)

    config = CrawlConfig(contact="x", seeds=[ROOT + "CSS"], allowed_prefixes=[ROOT], min_delay=0)
    client = httpx.Client(transport=httpx.MockTransport(record))
    documents = Crawler(config, tmp_path / "raw", client).crawl()
    assert {document.doc_id for document in documents} == {"Web/CSS", "Web/Flexbox"}
    assert requested == ["/robots.txt"]
