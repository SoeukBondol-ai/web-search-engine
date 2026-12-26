"""Read the [n] citations of an answer and flag the ones that are missing or point nowhere."""

import re
from typing import Literal

CODE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`", re.S)
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

type CitationProblem = Literal["missing", "invalid"]


def cited_numbers(answer: str) -> list[int]:
    """Citation numbers in order of first use. Code is skipped, since `items[0]` is no citation."""
    groups = CITATION.findall(CODE.sub(" ", answer))
    return list(dict.fromkeys(int(number) for group in groups for number in group.split(",")))


def citation_problem(numbers: list[int], num_passages: int) -> CitationProblem | None:
    if not numbers:
        return "missing"
    return None if all(1 <= number <= num_passages for number in numbers) else "invalid"
