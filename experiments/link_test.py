"""Sparse-retrieval experiments on MDN's official content repository (github.com/mdn/content).

Automatic known-item test ("link test"): MDN tutorial and glossary pages, which are NOT indexed,
link into the documentation. The words of each link are the query; the linked page is the answer.
It needs no human judgments, so it does NOT replace the pooled, graded judgments the course asks for.

    git clone --depth 1 https://github.com/mdn/content mdn
    uv run python link_test.py build --mdn mdn --root link_test      # docs.jsonl, queries, qrels
    uv run webdev-search --root link_test index
    uv run webdev-search --root link_test stats
    uv run python link_test.py evaluate --root link_test             # runs/link_test.json
"""

import argparse
import hashlib
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

from webdev_search.corpus import Document, load_documents, save_documents
from webdev_search.crawl.crawler import mdn_section
from webdev_search.evaluation.metrics import evaluate, ndcg_at_k, reciprocal_rank
from webdev_search.index.inverted_index import build_index
from webdev_search.paths import Paths
from webdev_search.preprocess.analyzer import Analyzer
from webdev_search.retrieval.sparse import Bm25Retriever, TfidfRetriever

SECTIONS = ["html", "css", "javascript", "api", "http"]
LINK_SOURCES = ["learn_web_development", "glossary"]
MIN_WORDS = 50  # same rule as the crawler
NAMED = {
    "domxref",
    "cssxref",
    "jsxref",
    "htmlelement",
    "glossary",
    "httpheader",
    "httpstatus",
    "httpmethod",
    "svgattr",
    "svgelement",
    "mathmlelement",
    "rfc",
    "csp",
}
MACRO = re.compile(r"\{\{\s*([\w-]+)\s*(?:\((.*?)\))?\s*\}\}", re.S)
LINK = re.compile(r"\[((?:[^\[\]]|\[[^\]]*\])+)\]\((/en-US/docs/Web/[^)\s]+)\)")
VAGUE = re.compile(r"\b(this|here|these|above|below|see|our|following)\b", re.I)


def macro_text(match: re.Match[str]) -> str:
    """The words a reader sees for a cross-reference macro; layout macros show nothing."""
    name = match[1].lower()
    if name not in NAMED:
        return ""
    args = [a or b for a, b in re.findall(r'"([^"]*)"|\'([^\']*)\'', match[2] or "")]
    if not args:
        return (match[2] or "").strip()
    text = args[1] if len(args) > 1 and args[1] else args[0]
    return f"<{text}>" if name == "htmlelement" and len(args) == 1 else text


def plain(markdown: str) -> str:
    text = re.sub(r"```[^\n]*interactive-example.*?```", "", markdown, flags=re.S)
    text = re.sub(
        r"^## (Specifications|Browser compatibility)\n.*?(?=^## |\Z)", "", text, flags=re.S | re.M
    )
    text = MACRO.sub(macro_text, text)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[((?:[^\[\]]|\[[^\]]*\])+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"^```.*$|^>\s*(\[!\w+\])?|^#+ |^\s*- : ?|^\s*[-*] ", "", text, flags=re.M)
    text = re.sub(r"\*\*|`", "", text)
    return "\n".join(line for line in (" ".join(x.split()) for x in text.splitlines()) if line)


def read_page(path: Path) -> tuple[str, str, str]:
    """(slug, title, markdown body) of one index.md file."""
    _, front, body = path.read_text(encoding="utf-8").split("---\n", 2)
    field = lambda name: re.search(rf"^{name}: (>-\n\s+)?(.*)$", front, re.M)[2].strip()  # noqa: E731
    title = field("title")
    if title.startswith('"'):
        title = json.loads(title)
    elif title.startswith("'"):
        title = title[1:-1].replace("''", "'")
    return field("slug"), title.replace("`", ""), body


def build(args: argparse.Namespace) -> None:
    root, base = Paths(args.root), args.mdn / "files" / "en-us"
    documents, short = [], 0
    for section in SECTIONS:
        for path in sorted((base / "web" / section).rglob("index.md")):
            slug, title, body = read_page(path)
            text = plain(body)
            if len(text.split()) < MIN_WORDS:
                short += 1
                continue
            url = f"https://developer.mozilla.org/en-US/docs/{slug}"
            documents.append(Document(slug, url, title, text, "mdn", mdn_section(slug)))
    save_documents(documents, root.documents)

    by_slug = {d.doc_id.lower(): d.doc_id for d in documents}
    targets: dict[str, set[str]] = defaultdict(set)
    for source in LINK_SOURCES:
        for path in sorted((base / source).rglob("index.md")):
            for anchor, href in LINK.findall(read_page(path)[2]):
                slug = href.removeprefix("/en-US/docs/").rstrip("/").lower()
                query = " ".join(plain(anchor).split())
                if (
                    "#" in href
                    or slug not in by_slug
                    or VAGUE.search(query)
                    or query.startswith("/")
                ):
                    continue
                targets[query].add(by_slug[slug])
    root.queries.parent.mkdir(parents=True, exist_ok=True)
    root.qrels.parent.mkdir(parents=True, exist_ok=True)
    with root.queries.open("w") as queries, root.qrels.open("w") as qrels:
        for i, (query, pages) in enumerate(sorted(targets.items()), 1):
            queries.write(f"L{i:04d}\t{query}\n")
            qrels.writelines(f"L{i:04d} 0 {page} 1\n" for page in sorted(pages))
    print(
        f"{len(documents)} documents ({short} shorter than {MIN_WORDS} words), {len(targets)} queries"
    )


def is_code(query: str) -> bool:
    """A code name (addEventListener(), <input>, margin-top), not a phrase."""
    return bool(re.search(r"[<>()@._=:]|[a-z][A-Z]|^\S+-\S+$", query))


def run_all(retriever: object, queries: dict[str, str]) -> tuple[dict[str, list[str]], float]:
    retriever.search("warm up", 1)
    start = time.perf_counter()
    run = {qid: [d for d, _ in retriever.search(q, 100)] for qid, q in queries.items()}
    return run, 1000 * (time.perf_counter() - start) / len(queries)


def evaluate_all(args: argparse.Namespace) -> None:
    paths = Paths(args.root)
    from webdev_search.evaluation.trec import read_qrels, read_queries

    queries, qrels = read_queries(paths.queries), read_qrels(paths.qrels)
    documents = load_documents(paths.documents)
    titles = {d.doc_id: d.title for d in documents}
    # Half the queries choose k1 and b, the other half report results. The split is fixed by hash.
    in_dev = lambda q: int(hashlib.md5(q.encode()).hexdigest(), 16) % 2 == 0  # noqa: E731
    dev = {i: q for i, q in queries.items() if in_dev(q)}
    test = {i: q for i, q in queries.items() if not in_dev(q)}
    pick = lambda qs: {i: qrels[i] for i in qs}  # noqa: E731
    out: dict[str, object] = {
        "queries": len(queries),
        "dev": len(dev),
        "test": len(test),
        "test_code": sum(map(is_code, test.values())),
    }

    plain_an, split_an = Analyzer(), Analyzer(split_identifiers=True)
    index = build_index(documents, plain_an)
    split_index = build_index(documents, split_an)
    out["index_terms"] = {"plain": len(index.postings), "split": len(split_index.postings)}

    # Splitting that also keeps the whole name: forEach -> foreach (+ for, each if not stop words)
    def both_an(text: str) -> list[str]:
        whole, parts = plain_an(text), split_an(text)
        return whole + [term for term in parts if term not in set(whole)]

    both_index = build_index(documents, both_an)

    grid = {}
    for k1 in (0.6, 0.9, 1.2, 1.6, 2.0):
        for b in (0.0, 0.25, 0.5, 0.75, 1.0):
            run, _ = run_all(Bm25Retriever(index, plain_an, k1, b), dev)
            grid[f"{k1},{b}"] = round(evaluate(run, pick(dev))["nDCG@10"], 4)
    best = max(grid, key=grid.get)
    k1, b = map(float, best.split(","))
    out["grid_dev_ndcg10"], out["best"] = grid, best

    systems = {
        "tfidf": TfidfRetriever(index, plain_an),
        "bm25_default": Bm25Retriever(index, plain_an),
        "bm25_tuned": Bm25Retriever(index, plain_an, k1, b),
        "bm25_default_split": Bm25Retriever(split_index, split_an),
        "bm25_tuned_split": Bm25Retriever(split_index, split_an, k1, b),
    }
    systems["bm25_tuned_both"] = Bm25Retriever(both_index, both_an, k1, b)
    for name, analyzer in {
        "no_stemming": Analyzer(stem=False),
        "no_stop_word_removal": Analyzer(remove_stop_words=False),
        "no_case_folding": Analyzer(lowercase=False, stem=False),
    }.items():
        systems[name] = Bm25Retriever(build_index(documents, analyzer), analyzer, k1, b)
    runs, table = {}, {}
    for name, retriever in systems.items():
        run, ms = run_all(retriever, test)
        runs[name] = run
        rows = {
            "all": test,
            "code": {i: q for i, q in test.items() if is_code(q)},
            "phrase": {i: q for i, q in test.items() if not is_code(q)},
        }
        table[name] = {
            g: {m: round(v, 4) for m, v in evaluate(run, pick(qs)).items()}
            for g, qs in rows.items()
        }
        table[name]["latency_ms"] = round(ms, 2)
        table[name]["found_in_top10"] = round(
            sum(bool(set(run[i][:10]) & set(qrels[i])) for i in test) / len(test), 4
        )
        table[name]["empty_results"] = sum(not run[i] for i in test)
    out["systems"] = table

    def compare(a: str, b_: str) -> dict[str, object]:
        diff = {i: ndcg_at_k(runs[b_][i], qrels[i]) - ndcg_at_k(runs[a][i], qrels[i]) for i in test}
        values, rng = list(diff.values()), random.Random(0)
        observed = abs(sum(values))
        extreme = sum(
            abs(sum(v if rng.random() < 0.5 else -v for v in values)) >= observed - 1e-12
            for _ in range(10_000)
        )
        show = lambda i: {  # noqa: E731
            "query": test[i],
            "target": titles[next(iter(qrels[i]))],
            a: reciprocal_rank(runs[a][i], qrels[i]),
            b_: reciprocal_rank(runs[b_][i], qrels[i]),
        }
        order = sorted(diff, key=lambda i: (diff[i], i))
        return {
            "mean_diff": round(sum(values) / len(values), 4),
            "better": sum(v > 0 for v in values),
            "worse": sum(v < 0 for v in values),
            "p_randomization": (extreme + 1) / 10_001,
            "most_worse": [show(i) for i in order[:12]],
            "most_better": [show(i) for i in order[::-1][:12]],
        }

    out["tfidf_vs_bm25"] = compare("tfidf", "bm25_default")
    out["default_vs_tuned"] = compare("bm25_default", "bm25_tuned")
    out["plain_vs_split"] = compare("bm25_default", "bm25_default_split")
    out["tuned_plain_vs_split"] = compare("bm25_tuned", "bm25_tuned_split")
    out["tuned_plain_vs_both"] = compare("bm25_tuned", "bm25_tuned_both")
    for name in ("no_stemming", "no_stop_word_removal"):
        out[f"tuned_vs_{name}"] = compare("bm25_tuned", name)
    fails = [i for i in test if not set(runs["bm25_tuned"][i][:10]) & set(qrels[i])]
    out["bm25_failures"] = [
        {
            "query": test[i],
            "target": titles[next(iter(qrels[i]))],
            "terms": plain_an(test[i]),
            "top3": [titles[d] for d in runs["bm25_tuned"][i][:3]],
        }
        for i in fails
    ]
    paths.runs.mkdir(parents=True, exist_ok=True)
    (paths.runs / "link_test.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(
        json.dumps(
            {k: v for k, v in out.items() if k != "bm25_failures"}, indent=1, ensure_ascii=False
        )
    )
    print(len(fails), "failures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("build")
    p.add_argument("--mdn", type=Path, required=True)
    p.set_defaults(handler=build)
    q = commands.add_parser("evaluate")
    q.set_defaults(handler=evaluate_all)
    for sub in (p, q):
        sub.add_argument("--root", type=Path, default=Path("link_test"))
    arguments = parser.parse_args()
    arguments.handler(arguments)
