"""Where every artifact lives. One place, so no module invents its own paths."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Paths:
    root: Path = Path()

    @property
    def raw_html(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def documents(self) -> Path:
        return self.root / "data" / "processed" / "docs.jsonl"

    @property
    def crawl_stats(self) -> Path:
        return self.root / "data" / "processed" / "crawl_stats.json"

    @property
    def inverted_index(self) -> Path:
        return self.root / "data" / "index" / "inverted_index.json.gz"

    @property
    def dense_dir(self) -> Path:
        return self.root / "data" / "index" / "dense"

    @property
    def queries(self) -> Path:
        return self.root / "data" / "queries" / "queries.tsv"

    @property
    def qrels(self) -> Path:
        return self.root / "data" / "qrels" / "qrels.txt"

    @property
    def runs(self) -> Path:
        return self.root / "runs"
