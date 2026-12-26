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
| before 2026-12-26 | (team: fill in the tool, if any) | `experiments/link_test.py` | Link test on the MDN repository; author and tool not known to Claude Code, which only ran it | |
