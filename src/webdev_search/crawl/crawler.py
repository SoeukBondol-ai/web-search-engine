"""The polite crawl loop: frontier -> robots check -> delayed fetch -> extract -> keep or skip.

Raw HTML is cached in `data/raw/`, so a rerun re-extracts offline and never refetches a page.
"""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from webdev_search.corpus import Document
from webdev_search.crawl.extract import extract_page
from webdev_search.crawl.frontier import Frontier, normalize_url
from webdev_search.crawl.politeness import Politeness

MDN_ROOT = "https://developer.mozilla.org/en-US/docs/"
MDN_SECTIONS = {
    "Web/HTML": "HTML",
    "Web/CSS": "CSS",
    "Web/JavaScript": "JavaScript",
    "Web/API": "Web APIs",
    "Web/HTTP": "HTTP",
}
MDN_SEEDS = [MDN_ROOT + path for path in MDN_SECTIONS]


@dataclass(frozen=True, slots=True)
class CrawlConfig:
    contact: str
    seeds: list[str] = field(default_factory=lambda: list(MDN_SEEDS))
    allowed_prefixes: list[str] = field(default_factory=lambda: list(MDN_SEEDS))
    max_pages: int = 3000
    min_delay: float = 1.0
    min_words: int = 50

    @property
    def user_agent(self) -> str:
        return f"WebDevSearchBot/0.1 (+{self.contact})"


@dataclass(slots=True)
class CrawlStats:
    fetched: int = 0
    kept: int = 0
    skipped: Counter[str] = field(default_factory=Counter)
    raw_chars: int = 0
    kept_chars: int = 0
    kept_words: int = 0

    @property
    def avg_doc_length_words(self) -> float:
        return self.kept_words / self.kept if self.kept else 0.0

    @property
    def percent_text_kept(self) -> float:
        """Share of each kept page's visible text that is left after boilerplate removal."""
        return 100 * self.kept_chars / self.raw_chars if self.raw_chars else 0.0

    def summary(self) -> dict[str, object]:
        return {
            "pages_fetched": self.fetched,
            "pages_kept": self.kept,
            "pages_skipped": dict(self.skipped),
            "avg_doc_length_words": round(self.avg_doc_length_words, 1),
            "percent_text_kept": round(self.percent_text_kept, 1),
        }


def mdn_doc_id(url: str) -> str:
    return urlsplit(url).path.removeprefix(urlsplit(MDN_ROOT).path)


def mdn_section(doc_id: str) -> str:
    return next(
        (name for prefix, name in MDN_SECTIONS.items() if doc_id.startswith(prefix)), "Other"
    )


class Crawler:
    def __init__(self, config: CrawlConfig, raw_dir: Path, client: httpx.Client) -> None:
        self.config = config
        self.raw_dir = raw_dir
        self.client = client
        self.politeness = Politeness(client, config.user_agent, config.min_delay)
        self.frontier = Frontier(config.seeds, config.allowed_prefixes)
        self.stats = CrawlStats()

    def _cache_path(self, url: str) -> Path:
        return self.raw_dir / f"{hashlib.sha1(url.encode()).hexdigest()}.html"

    def _fetch(self, url: str) -> tuple[str, str] | str:
        """(final_url, html) on success, otherwise the reason the page was skipped."""
        cached = self._cache_path(url)
        if cached.exists():
            self.stats.fetched += 1
            payload = json.loads(cached.read_text(encoding="utf-8"))
            return payload["url"], payload["html"]
        if not self.politeness.allows(url):
            return "robots_disallowed"
        self.politeness.wait_turn(url)
        try:
            response = self.client.get(url)
        except httpx.HTTPError:
            return "network_error"
        self.stats.fetched += 1
        if response.status_code != 200:
            return f"http_{response.status_code}"
        if "text/html" not in response.headers.get("content-type", ""):
            return "not_html"
        final_url = normalize_url(str(response.url), base="")
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps({"url": final_url, "html": response.text}), encoding="utf-8")
        return final_url, response.text

    def crawl(self) -> list[Document]:
        documents: list[Document] = []
        kept_urls: set[str] = set()
        while len(documents) < self.config.max_pages and (url := self.frontier.pop()):
            result = self._fetch(url)
            if isinstance(result, str):
                self.stats.skipped[result] += 1
                continue
            final_url, html = result
            page = extract_page(html)
            self.frontier.add(page.links, base=final_url)
            self.frontier.mark_seen(final_url)
            if not self.frontier.is_allowed(final_url):
                self.stats.skipped["redirected_outside"] += 1
                continue
            if final_url in kept_urls:
                self.stats.skipped["duplicate"] += 1
                continue
            words = len(page.text.split())
            if words < self.config.min_words:
                self.stats.skipped["too_short"] += 1
                continue
            doc_id = mdn_doc_id(final_url)
            documents.append(
                Document(
                    doc_id=doc_id,
                    url=final_url,
                    title=page.title,
                    text=page.text,
                    source="mdn",
                    section=mdn_section(doc_id),
                )
            )
            kept_urls.add(final_url)
            self.stats.kept += 1
            self.stats.raw_chars += page.raw_chars
            self.stats.kept_chars += len(page.text)
            self.stats.kept_words += words
        return documents
