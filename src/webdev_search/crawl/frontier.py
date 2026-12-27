"""URL frontier: one breadth-first queue per allowed prefix, visited in turn.

Round-robin across prefixes (HTML, CSS, JavaScript, Web APIs, HTTP) means a crawl capped at
N pages still covers every section, instead of exhausting the first one. Every MDN page links to its
`contributors.txt`, which is not a page, so those links are not queued.
"""

from collections import deque
from collections.abc import Iterable
from itertools import cycle
from urllib.parse import urldefrag, urljoin, urlsplit, urlunsplit


def normalize_url(href: str, base: str) -> str:
    """Absolute URL without fragment, query or trailing slash, with a lower-case scheme and host."""
    absolute, _fragment = urldefrag(urljoin(base, href))
    parts = urlsplit(absolute)
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, "", ""))


class Frontier:
    def __init__(self, seeds: Iterable[str], allowed_prefixes: Iterable[str]) -> None:
        self.queues: dict[str, deque[str]] = {prefix: deque() for prefix in allowed_prefixes}
        self.turns = cycle(list(self.queues))
        self.seen: set[str] = set()
        self.add(seeds, base="")

    def _prefix_of(self, url: str) -> str | None:
        matches = [prefix for prefix in self.queues if url.startswith(prefix)]
        return max(matches, key=len) if matches else None

    def is_allowed(self, url: str) -> bool:
        return self._prefix_of(url) is not None

    def add(self, hrefs: Iterable[str], base: str) -> None:
        for href in hrefs:
            url = normalize_url(href, base)
            prefix = self._prefix_of(url)
            is_page = not url.endswith("/contributors.txt")
            if prefix is not None and is_page and url not in self.seen:
                self.seen.add(url)
                self.queues[prefix].append(url)

    def mark_seen(self, url: str) -> None:
        self.seen.add(url)

    def pop(self) -> str | None:
        for _ in range(len(self.queues)):
            queue = self.queues[next(self.turns)]
            if queue:
                return queue.popleft()
        return None
