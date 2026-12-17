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
