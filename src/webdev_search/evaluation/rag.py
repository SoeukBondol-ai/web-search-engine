"""RAG evaluation: saved answers, context metrics, the blind answer sheet, scores and failures.

Faithfulness and correctness come only from people. Failure types are proposals for the team.
"""

import json
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from webdev_search.corpus import DocId
from webdev_search.evaluation.environment import SEED
from webdev_search.evaluation.judging import read_table, refuse_to_overwrite, write_table
from webdev_search.rag.assistant import Answer

LLM_ONLY = "llm-only"
ANSWER_COLUMNS = (
    "id",
    "question",
    "reference_answer",
    "answer",
    "passages",
    "faithfulness",
    "correctness",
)
FAILURE_COLUMNS = (
    "config",
    "qid",
    "question",
    "answer",
    "faithfulness",
    "correctness",
    "evidence_doc_ids",
    "retrieved_doc_ids",
    "proposed_label",
    "reason",
    "final_label",
)


@dataclass(frozen=True, slots=True)
class Question:
    qid: str
    question: str
    reference_answer: str
    evidence_doc_ids: list[DocId]


def read_questions(path: Path) -> list[Question]:
    with path.open(encoding="utf-8") as file:
        return [Question(**json.loads(line)) for line in file if line.strip()]


def read_answers(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as file:
        return {row["qid"]: row for row in map(json.loads, file)}


def save_answers(
    questions: Sequence[Question], answer: Callable[[str], Answer], path: Path
) -> dict[str, dict]:
    """Answer every question once, one saved line each, so a stopped run continues where it was.

    An answer is reused only if its question text is unchanged.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    done = read_answers(path)
    rows = {}
    for item in questions:
        saved = done.get(item.qid)
        if saved is None or saved["question"] != item.question:
            saved = {"qid": item.qid, **asdict(answer(item.question))}
            with path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(saved, ensure_ascii=False) + "\n")
        rows[item.qid] = saved
    return rows


def context_recall(retrieved: Sequence[DocId], evidence: Sequence[DocId]) -> float:
    """Share of the evidence pages that are among the retrieved pages."""
    return len(set(retrieved) & set(evidence)) / len(set(evidence))


def context_precision(retrieved: Sequence[DocId], evidence: Sequence[DocId]) -> float:
    """Share of the retrieved pages that are evidence pages."""
    return len(set(retrieved) & set(evidence)) / len(retrieved) if retrieved else 0.0


def retrieved_ids(row: dict) -> list[DocId]:
    return [passage["doc_id"] for passage in row["passages"]]


def summarise(questions: Sequence[Question], answers: dict[str, dict]) -> dict[str, float | None]:
    """What can be measured without judging the answers themselves."""
    rows = [(item, answers[item.qid]) for item in questions]
    with_context = [(item, retrieved_ids(row)) for item, row in rows if row["passages"]]

    def mean(values: Sequence[float]) -> float | None:
        return sum(values) / len(values) if values else None

    return {
        "questions": len(rows),
        "context_recall": mean([context_recall(r, q.evidence_doc_ids) for q, r in with_context]),
        "context_precision": mean(
            [context_precision(r, q.evidence_doc_ids) for q, r in with_context]
        ),
        "missing_citations": sum(row["citation_problem"] == "missing" for _, row in rows),
        "invalid_citations": sum(row["citation_problem"] == "invalid" for _, row in rows),
        "says_no_answer": sum(row["says_no_answer"] for _, row in rows),
        "retrieval_ms": mean([row["retrieval_ms"] for _, row in rows]),
        "generation_ms": mean([row["generation_ms"] for _, row in rows]),
    }


def write_answer_sheet(
    questions: Sequence[Question], configs: dict[str, dict[str, dict]], sheet: Path, key: Path
) -> None:
    """All answers in random order under neutral ids. The key maps each id to its setting."""
    refuse_to_overwrite(sheet, ["faithfulness", "correctness"])
    pairs = [(config, item) for config in configs for item in questions]
    random.Random(SEED).shuffle(pairs)
    rows, ids = [], {}
    for number, (config, item) in enumerate(pairs, start=1):
        answer = configs[config][item.qid]
        ids[f"a{number:03d}"] = {"config": config, "qid": item.qid}
        rows.append(
            {
                "id": f"a{number:03d}",
                "question": item.question,
                "reference_answer": item.reference_answer,
                "answer": answer["text"],
                "passages": "\n\n".join(
                    f"[{n}] {passage['text']}" for n, passage in enumerate(answer["passages"], 1)
                ),
                "faithfulness": "",
                "correctness": "",
            }
        )
    write_table(sheet, ANSWER_COLUMNS, rows)
    key.write_text(json.dumps(ids, indent=1))


def read_answer_grades(sheet: Path, key: Path) -> list[dict]:
    """Judged rows: config, qid, faithfulness (0/1, None without passages), correctness (0/1/2)."""
    ids = json.loads(key.read_text())
    grades, bad = [], []
    for row in read_table(sheet):
        has_passages = bool(row["passages"].strip())
        faithful, correct = row["faithfulness"].strip(), row["correctness"].strip()
        if correct not in ("0", "1", "2") or (has_passages and faithful not in ("0", "1")):
            bad.append(row["id"])
            continue
        grades.append(
            ids[row["id"]]
            | {
                "faithfulness": int(faithful) if has_passages else None,
                "correctness": int(correct),
            }
        )
    if bad:
        raise ValueError(
            f"{sheet}: {len(bad)} rows are not judged yet or have an invalid value "
            f"({', '.join(bad[:10])}...)."
        )
    return grades


def score(grades: Sequence[dict]) -> dict[str, dict[str, float | None]]:
    """Per setting: share of faithful answers, mean correctness (0-1), share fully correct."""
    scores: dict[str, dict[str, float | None]] = {}
    for config in dict.fromkeys(grade["config"] for grade in grades):
        rows = [grade for grade in grades if grade["config"] == config]
        faithful = [r["faithfulness"] for r in rows if r["faithfulness"] is not None]
        scores[config] = {
            "answers": len(rows),
            "faithfulness": sum(faithful) / len(faithful) if faithful else None,
            "correctness": sum(r["correctness"] for r in rows) / (2 * len(rows)),
            "fully_correct": sum(r["correctness"] == 2 for r in rows) / len(rows),
        }
    return scores


def propose_label(retrieved: Sequence[DocId], evidence: Sequence[DocId]) -> tuple[str, str]:
    found = [doc_id for doc_id in evidence if doc_id in retrieved]
    if not found:
        return "retrieval failure", "No evidence page is among the retrieved pages."
    return (
        "generation failure",
        f"Evidence was retrieved ({', '.join(found)}), but the answer is not fully correct or "
        "not supported. Check that the passage shown really contains the answer.",
    )


def write_failures(
    questions: Sequence[Question],
    configs: dict[str, dict[str, dict]],
    grades: Sequence[dict],
    path: Path,
) -> int:
    """RAG answers that are not fully correct or not faithful, each with a proposed label."""
    refuse_to_overwrite(path, ["final_label"])
    by_qid = {item.qid: item for item in questions}
    rows = []
    for grade in grades:
        if grade["config"] == LLM_ONLY or (grade["correctness"] == 2 and grade["faithfulness"]):
            continue
        item, answer = by_qid[grade["qid"]], configs[grade["config"]][grade["qid"]]
        retrieved = retrieved_ids(answer)
        label, reason = propose_label(retrieved, item.evidence_doc_ids)
        rows.append(
            grade
            | {
                "question": item.question,
                "answer": answer["text"],
                "evidence_doc_ids": " ".join(item.evidence_doc_ids),
                "retrieved_doc_ids": " ".join(retrieved),
                "proposed_label": label,
                "reason": reason,
                "final_label": "",
            }
        )
    write_table(path, FAILURE_COLUMNS, rows)
    return len(rows)
