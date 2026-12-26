# WebDev Search AI

Search engine and RAG assistant over web development documentation (MDN and web standards).
Final project for Web Information Retrieval and Analytics (AMSI51IRW), ITC.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                 # core + dev tools (ruff, ty, pytest)
uv sync --group neural --group rag      # neural retrieval and the LLM (large download; or use Colab)
```

## Daily commands

```bash
uv run ruff format .        # format
uv run ruff check --fix .   # lint
uv run ty check             # type check
uv run pytest               # tests
```

See `CLAUDE.md` for the requirement checklist and `docs/CONVENTIONS.md` for the coding rules.

## Backend pipeline

Every step reads and writes files under `data/` and `runs/` (never committed).

```bash
uv sync --group neural                                   # CPU PyTorch, sentence-transformers, FAISS
uv run webdev-search crawl --contact "<url or email>"     # polite MDN crawl -> data/processed/docs.jsonl
uv run webdev-search index --dense                       # inverted index + passage embeddings
uv run webdev-search stats                               # collection statistics -> runs/collection_stats.json
uv run webdev-search run                                 # every system on data/queries/queries.tsv -> runs/*.trec
uv run webdev-search pool                                # top-10 pool of all 5 systems -> data/qrels/judge_1.tsv, judge_2.tsv
uv run webdev-search qrels                               # check both sheets, Cohen's kappa -> data/qrels/qrels.txt
uv run webdev-search compare                             # significance tests, dense vs BM25 examples -> runs/comparison.json
uv run webdev-search tune                                # BM25 k1 x b grid on the judged queries -> runs/bm25_grid.json
uv run webdev-search ann                                 # HNSW recall@10 vs exact search, latency -> runs/ann.json
uv run webdev-search serve                               # search API on http://127.0.0.1:8000
```

The crawler respects robots.txt, waits at least 1 s between requests, caches raw HTML in
`data/raw/` (a rerun re-extracts offline), and visits the five MDN sections in turn so a capped
crawl stays balanced. Systems: `bm25`, `tfidf` (our own inverted index), `dense`
(all-MiniLM-L6-v2 over 200-word passages, best passage per page), `hybrid` (BM25 + dense with
RRF), `rerank` (hybrid top 50 re-scored by ms-marco-MiniLM-L-6-v2).

### RAG assistant

Runs a local open-weight model (Qwen3 4B Instruct, Apache 2.0) with [Ollama](https://ollama.com).

```bash
ollama pull qwen3:4b-instruct
uv run webdev-search index --dense --chunk-size 100 --overlap 20   # second chunking setting
uv run webdev-search ask "What is a closure?"            # answer with numbered sources
uv run webdev-search rag-run                             # LLM alone, and RAG for 2 chunkings x k = 3, 5 -> runs/rag/
uv run webdev-search rag-sheet                           # blind sheet -> data/rag/answers_to_judge.tsv
uv run webdev-search rag-score                           # scores, and failures with proposed labels
```

The assistant retrieves the top k pages, gives the model the best passage of each, and flags any
answer with a missing or invalid citation. Judging rules are in `docs/judging_guidelines.md`.

## Web UI

React + TypeScript + Tailwind CSS app in `web/`. Requires Node and [pnpm](https://pnpm.io/).

```bash
cd web
pnpm install
pnpm dev                    # http://localhost:5173
pnpm check                  # prettier, tsc, oxlint, vitest
```

Run `uv run webdev-search serve` first. The dev server proxies `/api` to it, and the UI calls
`GET /api/search?q=&k=&system=`, which returns
`{"hits": [{"docId", "title", "url", "section", "snippet", "score"}], "latencyMs"}`.

The Ask button also calls `GET /api/ask?q=&k=&system=` and shows the answer with its sources.

The design follows the taste canvas in `taste/foundable/` (open `taste/foundable/index.html`).
Fonts: Inter and Plus Jakarta Sans, both SIL Open Font License, bundled through Fontsource.

## Data and licenses

- MDN Web Docs content by Mozilla Contributors, CC-BY-SA 2.5+.
- WHATWG Living Standards, CC BY 4.0 (if used).
- W3C documents under the W3C Document License (if used).

The crawled corpus is not redistributed in this repository.
