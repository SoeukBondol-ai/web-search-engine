# AI tool usage log

The course allows AI coding assistants only if their use is declared in the report
(which tool, and for which parts). Add one line per piece of work.

| Date | Tool | Part of the project | What it did | Reviewed by |
|---|---|---|---|---|
| 2026-12-17 | Claude | Project setup | Created the uv project, ruff/ty config, CLAUDE.md, metrics cross-check and tests | |
| 2026-12-17 | Claude Code (Opus 5.5) | Code cleanup | Renamed variables in `evaluation/metrics.py`, fixed `evaluate()` to label metrics by the given k, added tests | |
| 2026-12-17 | Claude Code (Opus 5.5) | Web UI | Scaffolded `web/` (Vite, React, TypeScript, Tailwind, zod, vitest) with a search page on mock data and a typed API client | |
| 2026-12-17 | Claude Code (Opus 5.5) | Docs | Wrote `docs/CONVENTIONS.md`, updated README and CLAUDE.md layout | |
| 2026-12-17 | Claude Code (Opus 5.5) | Tooling | Moved the project to Python 3.13 (pyproject, ruff, ty, docs) | |
| 2026-12-17 | Claude Code (Opus 5.5), extract-taste / refine-taste skills | Web UI design | Extracted a design taste canvas from foundable.com into `taste/foundable/` (v1, refined v2) and redesigned the React UI from it | |
| 2026-12-17 | Claude Code (Opus 5.5) | Backend | Wrote the crawler, analyzer, chunking, inverted index, TF-IDF, BM25, dense (MaxP), FAISS HNSW study, RRF hybrid, cross-encoder rerank, TREC I/O, pooling sheet, collection stats, FastAPI endpoint, CLI and tests; ran a 100-page test crawl; connected the UI to the API | |
| 2026-12-26 | Claude Code (Opus 5.6) | Backend, evaluation | Pooling defaults to all five systems; added `tune` (BM25 k1 x b grid), configurable k1/b, a best-passage input for the re-ranker, equal run depth for `rerank`, and environment metadata saved with results; added tests | |
| 2026-12-26 | Claude Code (Opus 5.6) | Preprocessing, crawler | Compared two fixes for lost JavaScript keywords (`experiments/stop_words.py`) and removed the keywords from the stop word list; removed code language labels and Previous/Next links from extracted pages; formatted `experiments/link_test.py`; added a paired randomization test and a robots.txt wildcard test | |
| 2026-12-26 | Claude (as declared in the report, Table 10) | `experiments/link_test.py` | Known-item link test on the MDN repository: design, script, runs and analysis | |
| 2026-12-26 | Claude Code (Opus 5.6) | Data collection | Ran the 50-page trial crawl and the full crawl; drafted 40 search queries and 35 RAG questions with suggested evidence pages (no grades, no reference answers) | |
| 2026-12-26 | Claude Code (Opus 5.6) | Evaluation | Wrote the judging sheets, the `qrels` check with Cohen's kappa, `compare`, `experiments/identifiers.py`, the length histogram and a draft of `docs/judging_guidelines.md` | |
| 2026-12-26 | Claude Code (Opus 5.6) | RAG and web UI | Wrote the RAG module, `ask`, `rag-run`, `rag-sheet`, `rag-score`, `GET /api/ask` and the answer box, with tests | |
| 2026-12-27 | Claude Code (Opus 5.6) | Crawler, experiments | Stopped queueing contributor lists; corrected suggested evidence pages and replaced two draft RAG questions; ran all systems, the HNSW study and the RAG answers on draft questions | |
