# CLAUDE.md: WebDev Search AI (AMSI51IRW final project)

Read this file at the start of every session. It is the source of truth for what this
project must deliver. If a request conflicts with it, point out the conflict before acting.

## 1. The project in one paragraph

Final project for **Web Information Retrieval and Analytics (AMSI51IRW)**, ITC.
We build **WebDev Search AI**: a search engine over web development documentation
(HTML, CSS, JavaScript, Web APIs, HTTP), plus a **RAG question-answering assistant** on top
of it, and we **evaluate both**. Users are students and developers learning web development who
ask things like "What is the difference between let, const and var?" or "How does CSS
Flexbox work?". The system extends the lecture pipeline:
Boolean → TF-IDF → BM25 → dense → hybrid + re-ranking → RAG.

- **Track:** B (own crawled collection). We crawl the docs ourselves with a polite crawler.
- **Deadline:** Week 16. **Presentation:** Weeks 15–16 (15–20 min talk + 5–10 min Q&A).
- **Submission:** PDF report (max 20 pages), code repository / notebooks, presentation slides.

## 2. Data sources and licenses (cite all of them in the report)

| Source | Content | License | Status |
|---|---|---|---|
| MDN Web Docs (developer.mozilla.org, en-US) | HTML, CSS, JS, Web APIs, HTTP | CC-BY-SA 2.5+, attribute "Mozilla Contributors" | **Primary source** |
| WHATWG specs (html.spec.whatwg.org etc.) | HTML / DOM living standards | CC BY 4.0 | Optional, to add documents |
| W3C TR (w3.org/TR) | Web standards | W3C Document License (attribution + notice, limited derivatives) | Optional, index only, link back |
| javascript.info | JS tutorial | Site terms forbid republishing/copying; repo mentions CC-BY-NC-SA | **Excluded unless the lecturer approves** |

Rules: respect robots.txt, rate-limit (≥ 1 s between requests per host), identify the crawler
with a User-Agent containing a contact, collect no personal data, and do not redistribute the
raw corpus publicly. Even though MDN's source is on GitHub, Track B requires **crawling**.

## 3. Hard requirements (checklist)

### Dataset (Track B)
- [ ] **2,000–50,000 documents** (or passages after chunking). Subset if larger.
- [ ] Usable text, legal to collect, judgeable by the team.
- [ ] Crawl statistics: **pages fetched, pages kept, average document length, % of text that survived boilerplate removal**.
- [ ] **≥ 30 queries** with pooled, graded relevance judgments (built by us).
- [ ] **≥ 30 RAG questions** with **reference answers** written by us.

### Phase 1: Collection, exploration, preprocessing
- [ ] Collection statistics: #documents, #tokens, vocabulary size, document-length distribution.
- [ ] EDA plots of the dataset distribution.
- [ ] Preprocessing choices **justified** (tokenisation, case folding, stop words, stemming vs. lemmatisation), with their **effect shown on a few queries**.
- [ ] Crawler description: URL frontier, robots.txt handling, politeness delay, clean-text and title extraction.

### Phase 2: Sparse baselines (implement ALL)
- [x] **Inverted index from our own code** (positional index optional).
- [x] **TF-IDF + cosine similarity.**
- [ ] **BM25**, plus a short study of **k1 and b** on our collection.
- [ ] (Optional) Query likelihood with Dirichlet smoothing.
- [ ] Compare the baselines with the Section 4 metrics.

### Phase 3: Neural retrieval
- [ ] Dense retrieval with a pretrained **sentence-transformers bi-encoder**.
- [ ] Show queries where **dense beats BM25** and where **BM25 beats dense**.
- [ ] **FAISS** ANN index (IVF or HNSW): report **recall@10 vs. exact search** and **query latency**; justify `nprobe` / `efSearch`.
- [ ] **Hybrid** BM25 + dense with **reciprocal rank fusion (RRF)**.
- [ ] **Cross-encoder re-ranking** of the top candidates.
- [ ] Stage-by-stage table **BM25 → dense → hybrid → re-ranked** with effectiveness AND latency; discuss the quality–latency trade-off.

### Phase 4: RAG
- [ ] Pipeline: retrieve → build prompt → generate → **cite source documents in every answer**.
- [ ] **With vs. without retrieval**: LLM alone vs. RAG on the same questions.
- [ ] **≥ 2 chunking settings** (size and/or overlap) and different numbers of retrieved passages **k**.
- [ ] LLM: small open-weight instruction-tuned model on Colab (or an API if approved). Report model name and settings.

### Phase 5: Error analysis and research question
- [ ] Label **≥ 20 failed RAG answers** as **retrieval failure** (evidence not retrieved) or **generation failure** (evidence retrieved, answer wrong or unsupported), with examples of each.
- [ ] One research question, one experiment, an evidence-based answer. Candidates:
  - Does indexing the **page title as a separate, higher-weighted field** improve BM25? (the brief's own Track B example)
  - Does splitting code identifiers (`addEventListener` → add / event / listener) help BM25?
  - Does chunk size change answer faithfulness?
  - Does LLM query rewriting beat pseudo-relevance feedback?

## 4. Evaluation rules (must be measured, not demoed)

- Use the **evaluation harness from the lecture** as the official one. `src/webdev_search/evaluation/metrics.py` is only a cross-check.
- **Pooling:** top 10 results from **≥ 3 systems** per query, merged; judge **every** pooled document.
- **Graded relevance:** 0 = not relevant, 1 = partly, 2 = highly relevant.
- Report how many documents were judged and **how disagreements between judges were resolved**.
- **Retrieval metrics for every system:** P@10, MAP, nDCG@10, MRR, and **mean query latency (ms)**.
- **RAG metrics on ≥ 30 questions**, retrieval and generation evaluated separately:
  - Retrieval: **context recall** (is the needed evidence in the top k?) and **context precision**.
  - Generation: **faithfulness** (every claim supported by the retrieved passages?) and **correctness** (matches the reference answer?).
  - Hand judging or an LLM judge. **If an LLM judge is used, check it against our own judgments on ≥ 10 questions.**
- **Final results table:** one table comparing all systems (sparse vs. neural vs. hybrid + re-ranking) on all metrics.

## 5. Report structure (max 20 pages)

1. Problem statement: domain, users, information need.
2. Collection and test set: source, statistics, preprocessing, how queries and judgments were built.
3. Methods: the systems built and why.
4. Results and comparison: the all-systems table and the RAG evaluation.
5. Error analysis and research question.
6. Conclusion and limitations: best system for our users, what does not work, next steps.

## 6. Integrity rules (Claude must follow these)

- **Relevance judgments and reference answers are made by the team.** Claude may draft queries,
  build the pools, and propose labels, but it must never fill in qrels or reference answers as
  if a human had judged them. Mark anything Claude drafted as a draft.
- **Declare AI use:** every time Claude writes or changes code or text, add a line to
  `docs/ai_usage.md` (date, tool, which part). The report must declare which tool was used for which parts.
- Cite every dataset, pretrained model, library, paper and code source, including licenses.
- Teams may discuss ideas but not share code or relevance judgments.
- Never invent numbers. Every number in the report comes from a saved run or results file.

## 7. Tooling (uv, ruff, ty)

Use `uv` for everything. Never use `pip install` or activate venvs by hand.

```bash
uv sync                                  # core + dev dependencies
uv sync --group neural --group rag       # add sentence-transformers, FAISS, transformers
uv add <pkg>                             # add a runtime dependency
uv add --dev <pkg>                       # add a dev tool
uv run python -m <module>                # run code
uv run pytest                            # tests
uv run ruff format .                     # format
uv run ruff check --fix .                # lint
uv run ty check                          # type check
```

Before saying a task is done, run: `uv run ruff format . && uv run ruff check . && uv run ty check && uv run pytest`.

## 8. Code conventions

- Python 3.13, `src/` layout, package `webdev_search`. Type hints on all public functions; ty must pass.
- **Core IR must be our own code:** inverted index, TF-IDF, BM25 (and QLM if done). No Elasticsearch,
  Lucene/Pyserini or `rank_bm25` for these. Libraries are fine for dense (sentence-transformers),
  ANN (FAISS), re-ranking (cross-encoder) and the LLM.
- Every retriever exposes `search(query: str, k: int) -> list[tuple[str, float]]` (doc_id, score, best first).
- Save every run in TREC format to `runs/<system>.trec` (`qid Q0 docid rank score tag`) so it can be pooled and evaluated.
- Measure latency per query with `time.perf_counter()`; report the mean in ms.
- Set and record random seeds; record model names and versions.
- Keep notebooks thin: logic lives in `src/`, notebooks call it.
- Detailed style rules (Python and the React UI): `docs/CONVENTIONS.md`.

## 9. Repository layout

```
src/webdev_search/
  cli.py        `webdev-search` commands: crawl, index, stats, run, pool, ann, serve
  engine.py     every system by id (bm25, tfidf, dense, hybrid, rerank), built on first use
  corpus.py     Document, Ranking, docs.jsonl I/O;  paths.py: where every artifact lives
  api/          FastAPI search endpoint for the web UI
  crawl/        frontier (per-section round robin), politeness (robots + delay), extract, crawler
  preprocess/   tokenisation, normalisation, chunking
  index/        inverted index (own code)
  retrieval/    sparse (tfidf, bm25), dense, ann (HNSW), fusion (RRF hybrid, cross-encoder rerank)
  rag/          prompt building, generation, citation, LLM-only baseline
  evaluation/   metrics (cross-check), pooling, RAG metrics
tests/          pytest
notebooks/      EDA, experiments, figures
data/           NOT committed: raw/ processed/ queries/ qrels/ rag/
runs/           NOT committed: TREC run files and result tables
docs/           ai_usage.md, judging guidelines, notes
web/            React + TypeScript + Tailwind search UI (pnpm; mock data until the API exists)
```

Data formats:
- `data/processed/docs.jsonl`: `{"doc_id", "url", "title", "text", "source", "section"}`
- `data/queries/queries.tsv`: `qid<TAB>query`
- `data/qrels/qrels.txt`: TREC qrels `qid 0 docid grade`
- `data/rag/questions.jsonl`: `{"qid", "question", "reference_answer", "evidence_doc_ids"}`

## 10. Status and open decisions

- [x] Topic chosen: web development documentation search + RAG (Track B).
- [x] Tooling: uv + ruff + ty set up.
- [ ] Confirm with the lecturer: dataset/topic approved, javascript.info excluded, LLM choice (Colab model or API).
- [ ] Decide team member roles and the judge-disagreement procedure.
- [ ] Pick the research question.
