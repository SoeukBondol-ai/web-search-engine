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
    def judge_sheets(self) -> tuple[Path, Path]:
        return (self.qrels.parent / "judge_1.tsv", self.qrels.parent / "judge_2.tsv")

    @property
    def disagreements(self) -> Path:
        return self.qrels.parent / "disagreements.tsv"

    @property
    def rag_questions(self) -> Path:
        return self.root / "data" / "rag" / "questions.jsonl"

    @property
    def answer_sheet(self) -> Path:
        return self.root / "data" / "rag" / "answers_to_judge.tsv"

    @property
    def answer_key(self) -> Path:
        return self.root / "data" / "rag" / "answer_key.json"

    @property
    def failure_sheet(self) -> Path:
        return self.root / "data" / "rag" / "failures.tsv"

    @property
    def runs(self) -> Path:
        return self.root / "runs"
