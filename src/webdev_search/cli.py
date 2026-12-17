"""Command line: `webdev-search <command>`. Each command reads and writes the files in `Paths`."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from webdev_search.corpus import load_documents, save_documents
from webdev_search.engine import SYSTEM_IDS, SearchEngine, dense_index_dir
from webdev_search.paths import Paths
from webdev_search.preprocess.analyzer import Analyzer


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
        from webdev_search.retrieval.dense import (
            DEFAULT_BI_ENCODER,
            build_dense_index,
            load_encoder,
        )

        passages = [p for d in documents for p in chunk_document(d, args.chunk_size, args.overlap)]
        encoder = load_encoder(DEFAULT_BI_ENCODER)
        directory = dense_index_dir(paths, DEFAULT_BI_ENCODER)
        build_dense_index(passages, encoder, DEFAULT_BI_ENCODER).save(directory)
        print(f"Dense index: {len(passages)} passages -> {directory}")


def stats(_args: argparse.Namespace, paths: Paths) -> None:
    from webdev_search.evaluation.collection_stats import collection_stats

    summary = collection_stats(load_documents(paths.documents), Analyzer())
    output = paths.runs / "collection_stats.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def run(args: argparse.Namespace, paths: Paths) -> None:
    from webdev_search.evaluation.experiments import results_table, run_systems

    results = run_systems(SearchEngine(paths), args.systems)
    table = results_table(results)
    (paths.runs / "results.md").write_text(table + "\n")
    print(table)


def pool(args: argparse.Namespace, paths: Paths) -> None:
    """Write the judging sheet: every pooled (query, document) pair with an empty grade column."""
    from webdev_search.evaluation.metrics import build_pool
    from webdev_search.evaluation.trec import read_queries, read_run

    runs = [read_run(paths.runs / f"{system}.trec") for system in args.systems]
    queries = read_queries(paths.queries)
    documents = {d.doc_id: d for d in load_documents(paths.documents)}
    sheet = paths.qrels.parent / "pool_to_judge.tsv"
    sheet.parent.mkdir(parents=True, exist_ok=True)
    pooled = build_pool(runs, depth=args.depth)
    with sheet.open("w", encoding="utf-8") as file:
        file.write("qid\tquery\tdoc_id\ttitle\turl\tgrade\n")
        for qid, doc_ids in pooled.items():
            for doc_id in doc_ids:
                document = documents[doc_id]
                file.write(f"{qid}\t{queries[qid]}\t{doc_id}\t{document.title}\t{document.url}\t\n")
    print(f"{sum(map(len, pooled.values()))} pairs to judge -> {sheet}")


def ann(args: argparse.Namespace, paths: Paths) -> None:
    import numpy as np

    from webdev_search.evaluation.trec import read_queries
    from webdev_search.retrieval.ann import recall_vs_exact

    engine = SearchEngine(paths)
    queries = list(read_queries(paths.queries).values())
    query_vectors = np.stack([engine.dense.embed_query(query) for query in queries])
    report = recall_vs_exact(engine.dense.index.embeddings, query_vectors, args.ef_search)
    rows = [asdict(result) for result in report]
    (paths.runs / "ann.json").write_text(json.dumps(rows, indent=2))
    for row in rows:
        print(row)


def serve(args: argparse.Namespace, paths: Paths) -> None:
    import uvicorn

    from webdev_search.api.app import create_app

    uvicorn.run(create_app(SearchEngine(paths)), host=args.host, port=args.port)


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
    run_parser.set_defaults(handler=run)

    pool_parser = commands.add_parser("pool", help="Pool runs into a sheet for human judging")
    pool_parser.add_argument(
        "--systems", nargs="+", choices=SYSTEM_IDS, default=["bm25", "tfidf", "dense"]
    )
    pool_parser.add_argument("--depth", type=int, default=10)
    pool_parser.set_defaults(handler=pool)

    ann_parser = commands.add_parser("ann", help="HNSW recall@10 vs exact search, and latency")
    ann_parser.add_argument("--ef-search", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    ann_parser.set_defaults(handler=ann)

    serve_parser = commands.add_parser("serve", help="Serve the search API for the web UI")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.set_defaults(handler=serve)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args, Paths(args.root))
