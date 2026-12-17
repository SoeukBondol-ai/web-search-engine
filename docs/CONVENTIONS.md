# Coding conventions

These are the house rules for WebDev Search AI. They keep the code small, readable and easy to grade.
`CLAUDE.md` holds the project requirements. This file says how we write the code.

## Principles

1. **Smallest change that works.** Prefer deleting code to adding it. Do not add a layer, wrapper or option until a second caller needs it.
2. **Name the data shape first.** Before writing logic, write down the types it reads and returns. Most bugs are a wrong shape.
3. **One source of truth.** A constant, a list of systems, or a metric name lives in one place. Everything else imports it.
4. **Validate at the edge, trust inside.** Parse files, HTTP responses and user input once, where they enter. Inner code trusts its types and has no defensive checks.
5. **Make illegal states impossible.** Model "loading / done / failed" as one tagged union, not as three booleans.
6. **Readable over clever.** A new teammate should answer "where does this value come from?" in under 30 seconds.
7. **Prove it works.** Run it on real input before calling it done. "It compiles" is not proof.

## Naming

- Names say what a value **is**: `doc_id`, `ranking`, `judged`, `qrels`. Not `d`, `x`, `data`, `tmp`.
- One-letter names only for well-known math (`k1`, `b`, `k` in BM25 and P@k).
- Functions are verbs (`build_pool`, `search`). Booleans read as questions (`is_mock_mode`, `has_title`).
- Use the IR vocabulary from the lectures: query, document, posting, run, qrels, pool.

## Comments and docstrings

- Code explains **what**. A comment explains **why**, and only when the code cannot.
- No commented-out code, no "TODO later" without an issue, no comments that repeat the line below.
- Every public function has a type signature. Add a docstring when the contract is not obvious from the name and types, for example the grading convention in `metrics.py`.

## Python (`src/webdev_search/`)

- Python 3.13, `src/` layout. Type hints on every public function. `ty` must pass.
- Functions return values. Avoid mutating arguments and avoid module-level state.
- Core IR is our own code: inverted index, TF-IDF, BM25, QLM. No Lucene, Pyserini, Elasticsearch or `rank_bm25`.
- Every retriever exposes `search(query: str, k: int) -> list[tuple[str, float]]`, best first.
- Every run is saved as TREC (`runs/<system>.trec`). Every reported number comes from a saved file.
- Record seeds, model names and versions. Time queries with `time.perf_counter()`.
- Notebooks stay thin. Logic lives in `src/`, notebooks call it.
- Raise on impossible input at the boundary (`ValueError` with a message that says what to fix). Do not catch exceptions you cannot handle.

## TypeScript and React (`web/`)

- Vite, React, TypeScript (strict) and Tailwind CSS v4. Styling uses Tailwind classes in the JSX. No separate CSS files beyond `index.css`.
- Design tokens (colours, fonts, shadows, motion) live once in the `@theme` block of `web/src/index.css`. Use `text-ink`, `shadow-lift` and the like; add a token there instead of repeating a raw value.
- The visual language comes from `taste/foundable/`: white ground, navy-black ink, pill controls, layered navy shadows. Read its header rules before UI work.
- Types for external data come from a `zod` schema (`z.infer`). Parse every API response with the schema before use.
- No `any` and no `as` casts. Narrow with a type guard that really checks (`isSystemId`), or a `switch` on a `kind` field.
- Model UI state as a discriminated union (`SearchState`). Every `switch` ends with `const _exhaustive: never = x`.
- Components are small function components. Props are a typed object. Keep state in the closest component that needs it.
- Accessibility is part of done: every input has a label, errors use `role="alert"`, buttons are real `<button>`s.
- Show the user when data is mock or incomplete. Never present mock numbers as results.

## Tests

- Test behavior a user of the code can observe, not internals. A refactor should not break a test.
- Every bug fix comes with a test that failed before the fix.
- Python tests live in `tests/`. Frontend tests sit next to the code as `*.test.ts`.

## Before you commit

```bash
# Python
uv run ruff format . && uv run ruff check . && uv run ty check && uv run pytest

# Frontend
cd web && pnpm format && pnpm check
```

All of it must pass. Then add a line to `docs/ai_usage.md` if an AI tool wrote or changed any part.

## Commits

- One logical change per commit. The subject is imperative and under 72 characters: `Add BM25 retriever with k1 and b parameters`.
- The body says **why**, not what the diff already shows.
- Never commit `data/`, `runs/`, `.venv/`, `node_modules/` or secrets.
