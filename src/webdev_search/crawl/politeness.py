"""robots.txt rules and a minimum delay between requests to the same host."""

import time
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx


class Politeness:
    def __init__(self, client: httpx.Client, user_agent: str, min_delay: float) -> None:
        self.client = client
        self.user_agent = user_agent
        self.min_delay = min_delay
        self.robots: dict[str, RobotFileParser] = {}
        self.last_request: dict[str, float] = {}

    def _rules(self, host_url: str) -> RobotFileParser:
        if host_url not in self.robots:
            parser = RobotFileParser()
            response = self.client.get(f"{host_url}/robots.txt")
            parser.parse(response.text.splitlines() if response.status_code == 200 else [])
            self.robots[host_url] = parser
        return self.robots[host_url]

    def allows(self, url: str) -> bool:
        parts = urlsplit(url)
        return self._rules(f"{parts.scheme}://{parts.netloc}").can_fetch(self.user_agent, url)

    def wait_turn(self, url: str) -> None:
        """Sleep until `min_delay` (or the host's Crawl-delay, if longer) has passed for this host."""
        parts = urlsplit(url)
        host_url = f"{parts.scheme}://{parts.netloc}"
        crawl_delay = self._rules(host_url).crawl_delay(self.user_agent)
        delay = max(self.min_delay, float(crawl_delay or 0))
        elapsed = time.monotonic() - self.last_request.get(host_url, float("-inf"))
        if elapsed < delay:
            time.sleep(delay - elapsed)
        self.last_request[host_url] = time.monotonic()
