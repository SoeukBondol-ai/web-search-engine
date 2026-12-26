"""Command line: `webdev-search <command>`. Each command reads and writes the files in `Paths`."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from webdev_search.corpus import load_documents, save_documents
from webdev_search.engine import RERANK_INPUTS, SYSTEM_IDS, SearchEngine, dense_index_dir
from webdev_search.paths import Paths
from webdev_search.preprocess.analyzer import Analyzer
from webdev_search.rag.generate import DEFAULT_LLM
from webdev_search.retrieval.dense import DEFAULT_BI_ENCODER
from webdev_search.retrieval.fusion import DEFAULT_CROSS_ENCODER
from webdev_search.retrieval.sparse import DEFAULT_B, DEFAULT_K1

RAG_CHUNKINGS = ((200, 40), (100, 20))
RAG_K = (3, 5)


def crawl(args: argparse.Namespace, paths: Paths) -> None:
    import httpx

    from webdev_search.crawl.crawler import CrawlConfig, Crawler

    config = CrawlConfig(contact=args.contact, max_pages=args.max_pages, min_delay=args.delay)
    headers = {"User-Agent": config.user_agent}
    with httpx.Client(headers=headers, follow_redirects=True, timeout=30) as client:
        crawler = Crawler(config, paths.raw_html, client)
        documents = crawler.crawl()
    save_documents(documents, paths.documents)
    summary = crawler.stats.summary()
    paths.crawl_stats.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def index(args: argparse.Namespace, paths: Paths) -> None:
    from webdev_search.index.inverted_index import build_index

    documents = load_documents(paths.documents)
    build_index(documents, Analyzer()).save(paths.inverted_index)
    print(f"Inverted index: {len(documents)} documents -> {paths.inverted_index}")
    if args.dense:
        from webdev_search.preprocess.chunking import chunk_document
        from webdev_search.retrieval.dense import build_dense_index, load_encoder

        passages = [p for d in documents for p in chunk_document(d, args.chunk_size, args.overlap)]
        encoder = load_encoder(DEFAULT_BI_ENCODER)
        directory = dense_index_dir(paths, DEFAULT_BI_ENCODER, (args.chunk_size, args.overlap))
        build_dense_index(passages, encoder, DEFAULT_BI_ENCODER).save(directory)
        print(f"Dense index: {len(passages)} passages -> {directory}")


def stats(_args: argparse.Namespace, paths: Paths) -> None:
    from webdev_search.evaluation.collection_stats import collection_stats, raw_token_lengths
    from webdev_search.evaluation.plots import length_histogram

    documents = load_documents(paths.documents)
    summary = collection_stats(documents, Analyzer())
    length_histogram(raw_token_lengths(documents), paths.runs / "document_lengths.png")
    output = paths.runs / "collection_stats.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def configured_engine(args: argparse.Namespace, paths: Paths) -> SearchEngine:
    return SearchEngine(paths, k1=args.k1, b=args.b, rerank_input=args.rerank_input)


def run(args: argparse.Namespace, paths: Paths) -> None:
    from webdev_search.evaluation.environment import environment
    from webdev_search.evaluation.experiments import results_table, run_systems

    output = args.output or paths.runs
    results = run_systems(configured_engine(args, paths), args.systems, output)
    table = results_table(results)
    (output / "results.md").write_text(table + "\n")
    report = {
        "settings": {"k1": args.k1, "b": args.b, "rerank_input": args.rerank_input},
        "results": [asdict(result) for result in results],
        "environment": environment([DEFAULT_BI_ENCODER, DEFAULT_CROSS_ENCODER]),
    }
    (output / "results.json").write_text(json.dumps(report, indent=2))
    print(table)


def tune(_args: argparse.Namespace, paths: Paths) -> None:
    from webdev_search.evaluation.environment import environment
    from webdev_search.evaluation.experiments import tune_bm25

    rows = tune_bm25(SearchEngine(paths))
    report = {
        "note": "Every row is measured on all judged queries. Picking the best row and reporting "
        "its score on the same queries is optimistic.",
        "grid": rows,
        "environment": environment(),
    }
    output = paths.runs / "bm25_grid.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    for row in sorted(rows, key=lambda row: row["nDCG@10"], reverse=True):
        print("  ".join(f"{name}={value:.4g}" for name, value in row.items()))
    print(f"-> {output}")


def pool(args: argparse.Namespace, paths: Paths) -> None:
    """Write one blind sheet per judge: every pooled (query, document) pair with an empty grade."""
    from webdev_search.evaluation.judging import write_judge_sheets
    from webdev_search.evaluation.metrics import build_pool
    from webdev_search.evaluation.trec import read_queries, read_run
    from webdev_search.snippet import make_snippet

    run_files = [paths.runs / f"{system}.trec" for system in args.systems] + args.extra_runs
    pooled = build_pool([read_run(path) for path in run_files], depth=args.depth)
    documents = {d.doc_id: d for d in load_documents(paths.documents)}
    analyzer = Analyzer()
    write_judge_sheets(
        pooled,
        read_queries(paths.queries),
        documents,
        lambda document, query: make_snippet(document, query, analyzer),
        paths.judge_sheets,
    )
    print(f"{sum(map(len, pooled.values()))} pairs from {len(run_files)} runs for each judge:")
    print(*paths.judge_sheets, sep="\n")


def qrels(_args: argparse.Namespace, paths: Paths) -> None:
    from webdev_search.evaluation.judging import merge_judgments, write_qrels

    grades, summary = merge_judgments(*paths.judge_sheets, paths.disagreements)
    output = paths.runs / "judging.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if summary["unresolved"]:
        raise SystemExit(f"Fill in final_grade in {paths.disagreements}, then run this again.")
    write_qrels(grades, paths.qrels)
    print(f"-> {paths.qrels}")


def compare(args: argparse.Namespace, paths: Paths) -> None:
    from webdev_search.evaluation.compare import largest_wins, pairwise_tests, unjudged_in_top
    from webdev_search.evaluation.environment import environment
    from webdev_search.evaluation.trec import read_qrels, read_queries, read_run

    judged, queries = read_qrels(paths.qrels), read_queries(paths.queries)
    runs = {system: read_run(paths.runs / f"{system}.trec") for system in args.systems}
    report = {
        "judged_queries": len(judged),
        "unjudged_in_top10": {name: unjudged_in_top(run, judged) for name, run in runs.items()},
        "tests": pairwise_tests(runs, judged),
        "environment": environment(),
    }
    if "dense" in runs and "bm25" in runs:
        report["dense_beats_bm25"] = largest_wins(runs["dense"], runs["bm25"], judged, queries)
        report["bm25_beats_dense"] = largest_wins(runs["bm25"], runs["dense"], judged, queries)
    (paths.runs / "comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def ann(args: argparse.Namespace, paths: Paths) -> None:
    import numpy as np

    from webdev_search.evaluation.environment import environment
    from webdev_search.evaluation.trec import read_queries
    from webdev_search.retrieval.ann import recall_vs_exact

    engine = SearchEngine(paths)
    queries = list(read_queries(paths.queries).values())
    query_vectors = np.stack([engine.dense.embed_query(query) for query in queries])
    report = recall_vs_exact(engine.dense.index.embeddings, query_vectors, args.ef_search)
    rows = [asdict(result) for result in report]
    ann_report = {"results": rows, "environment": environment([DEFAULT_BI_ENCODER])}
    (paths.runs / "ann.json").write_text(json.dumps(ann_report, indent=2))
    for row in rows:
        print(row)


def ask(args: argparse.Namespace, paths: Paths) -> None:
    from webdev_search.rag.assistant import ask_without_retrieval
    from webdev_search.rag.generate import OllamaGenerator

    generate = OllamaGenerator(args.model)
    if args.no_retrieval:
        print(ask_without_retrieval(args.question, generate).text)
        return
    engine = SearchEngine(
        paths, k1=args.k1, b=args.b, rerank_input=args.rerank_input, generate=generate
    )
    answer = engine.assistant(args.system).ask(args.question, args.k)
    print(answer.text + "\n\nSources:")
    for number, passage in enumerate(answer.passages, start=1):
        page = engine.documents[passage.doc_id]
        print(f"{'*' if number in answer.cited else ' '} [{number}] {page.title} - {page.url}")
    if answer.citation_problem:
        print(f"Warning: {answer.citation_problem} citation.")


def rag_run(args: argparse.Namespace, paths: Paths) -> None:
    """Answer every question with the LLM alone and with RAG for each chunking and k."""
    from webdev_search.evaluation.environment import environment
    from webdev_search.evaluation.rag import LLM_ONLY, read_questions, save_answers, summarise
    from webdev_search.rag.assistant import ask_without_retrieval
    from webdev_search.rag.generate import OllamaGenerator

    questions = read_questions(args.questions or paths.rag_questions)
    generate = OllamaGenerator(args.model)
    output = paths.runs / "rag"
    settings = {
        "questions_file": str(args.questions or paths.rag_questions),
        "system": args.system,
        "k1": args.k1,
        "b": args.b,
        "rerank_input": args.rerank_input,
        "generator": generate.describe(),
    }
    settings_file = output / "settings.json"
    if settings_file.exists() and json.loads(settings_file.read_text()) != settings:
        raise SystemExit(
            f"{output} holds answers from other settings. Move that folder away first."
        )
    output.mkdir(parents=True, exist_ok=True)
    settings_file.write_text(json.dumps(settings, indent=2))

    generate([{"role": "user", "content": "warm up"}])
    summary = {}
    answers = save_answers(
        questions, lambda q: ask_without_retrieval(q, generate), output / f"{LLM_ONLY}.jsonl"
    )
    summary[LLM_ONLY] = summarise(questions, answers)
    for size, overlap in RAG_CHUNKINGS:
        engine = SearchEngine(
            paths,
            k1=args.k1,
            b=args.b,
            rerank_input=args.rerank_input,
            chunking=(size, overlap),
            generate=generate,
        )
        assistant = engine.assistant(args.system)
        assistant.retriever.search("warm up", 1)
        for k in RAG_K:
            config = f"rag-{size}-{overlap}-k{k}"
            answers = save_answers(
                questions, lambda q, a=assistant, k=k: a.ask(q, k), output / f"{config}.jsonl"
            )
            summary[config] = summarise(questions, answers)
            print(config, summary[config], flush=True)
    models = [DEFAULT_BI_ENCODER, DEFAULT_CROSS_ENCODER]
    report = {"settings": settings, "summary": summary, "environment": environment(models)}
    (output / "summary.json").write_text(json.dumps(report, indent=2))


def rag_sheet(_args: argparse.Namespace, paths: Paths) -> None:
    from webdev_search.evaluation.rag import read_questions, write_answer_sheet

    questions = read_questions(paths.rag_questions)
    missing = [q.qid for q in questions if not q.reference_answer.strip()]
    if missing:
        raise SystemExit(f"No reference answer yet for: {', '.join(missing)}")
    write_answer_sheet(questions, rag_answers(paths), paths.answer_sheet, paths.answer_key)
    print(f"-> {paths.answer_sheet}")


def rag_score(_args: argparse.Namespace, paths: Paths) -> None:
    from webdev_search.evaluation.rag import (
        read_answer_grades,
        read_questions,
        score,
        write_failures,
    )

    grades = read_answer_grades(paths.answer_sheet, paths.answer_key)
    scores = score(grades)
    (paths.runs / "rag" / "scores.json").write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))
    questions = read_questions(paths.rag_questions)
    count = write_failures(questions, rag_answers(paths), grades, paths.failure_sheet)
    print(f"{count} failed answers with proposed labels -> {paths.failure_sheet}")


def rag_answers(paths: Paths) -> dict[str, dict[str, dict]]:
    from webdev_search.evaluation.rag import read_answers

    return {path.stem: read_answers(path) for path in sorted((paths.runs / "rag").glob("*.jsonl"))}


def serve(args: argparse.Namespace, paths: Paths) -> None:
    import uvicorn

    from webdev_search.api.app import create_app

    uvicorn.run(create_app(configured_engine(args, paths)), host=args.host, port=args.port)


def add_rag_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--system", choices=SYSTEM_IDS, default="hybrid", help="Retriever")
    parser.add_argument("--model", default=DEFAULT_LLM, help="Ollama model name")
    add_engine_options(parser)


def add_engine_options(parser: argparse.ArgumentParser) -> None:
    """Settings shared by every command that searches: BM25 also feeds hybrid and rerank."""
    parser.add_argument("--k1", type=float, default=DEFAULT_K1, help="BM25 tf saturation")
    parser.add_argument("--b", type=float, default=DEFAULT_B, help="BM25 length normalisation")
    parser.add_argument("--rerank-input", choices=RERANK_INPUTS, default="page-start")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="webdev-search", description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(), help="Project folder (default: .)")
    commands = parser.add_subparsers(dest="command", required=True)

    crawl_parser = commands.add_parser("crawl", help="Crawl MDN into data/processed/docs.jsonl")
    crawl_parser.add_argument("--contact", required=True, help="URL or email for the User-Agent")
    crawl_parser.add_argument("--max-pages", type=int, default=3000)
    crawl_parser.add_argument("--delay", type=float, default=1.0, help="Seconds between requests")
    crawl_parser.set_defaults(handler=crawl)

    index_parser = commands.add_parser("index", help="Build the inverted index (and dense index)")
    index_parser.add_argument("--dense", action="store_true", help="Also embed passages")
    index_parser.add_argument("--chunk-size", type=int, default=200)
    index_parser.add_argument("--overlap", type=int, default=40)
    index_parser.set_defaults(handler=index)

    commands.add_parser("stats", help="Collection statistics").set_defaults(handler=stats)

    run_parser = commands.add_parser("run", help="Run systems on the queries, write TREC runs")
    run_parser.add_argument("--systems", nargs="+", choices=SYSTEM_IDS, default=list(SYSTEM_IDS))
    run_parser.add_argument(
        "--output", type=Path, help="Folder for this run's files (default: runs/)"
    )
    add_engine_options(run_parser)
    run_parser.set_defaults(handler=run)

    commands.add_parser("tune", help="BM25 k1 x b grid -> runs/bm25_grid.json").set_defaults(
        handler=tune
    )

    pool_parser = commands.add_parser("pool", help="Pool runs into a sheet for human judging")
    pool_parser.add_argument("--systems", nargs="+", choices=SYSTEM_IDS, default=list(SYSTEM_IDS))
    pool_parser.add_argument("--depth", type=int, default=10)
    pool_parser.add_argument(
        "--extra-runs", type=Path, nargs="*", default=[], help="More TREC runs to pool, by path"
    )
    pool_parser.set_defaults(handler=pool)

    commands.add_parser(
        "qrels", help="Check both judges' sheets, report kappa, write qrels.txt"
    ).set_defaults(handler=qrels)

    compare_parser = commands.add_parser("compare", help="Significance tests and example queries")
    compare_parser.add_argument(
        "--systems", nargs="+", choices=SYSTEM_IDS, default=list(SYSTEM_IDS)
    )
    compare_parser.set_defaults(handler=compare)

    ann_parser = commands.add_parser("ann", help="HNSW recall@10 vs exact search, and latency")
    ann_parser.add_argument("--ef-search", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    ann_parser.set_defaults(handler=ann)

    ask_parser = commands.add_parser("ask", help="Answer one question with cited sources")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--k", type=int, default=5, help="Number of passages")
    ask_parser.add_argument("--no-retrieval", action="store_true", help="LLM-only baseline")
    add_rag_options(ask_parser)
    ask_parser.set_defaults(handler=ask)

    rag_run_parser = commands.add_parser(
        "rag-run", help="Answer all questions with every RAG setting -> runs/rag/"
    )
    rag_run_parser.add_argument("--questions", type=Path, help="Default: data/rag/questions.jsonl")
    add_rag_options(rag_run_parser)
    rag_run_parser.set_defaults(handler=rag_run)

    commands.add_parser("rag-sheet", help="Blind sheet of answers to judge").set_defaults(
        handler=rag_sheet
    )
    commands.add_parser(
        "rag-score", help="Score the judged answers and propose failure labels"
    ).set_defaults(handler=rag_score)

    serve_parser = commands.add_parser("serve", help="Serve the search API for the web UI")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    add_engine_options(serve_parser)
    serve_parser.set_defaults(handler=serve)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args, Paths(args.root))
