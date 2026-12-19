# CADT Hub

A search engine over past CADT course work (lecture slides, labs, assignments, notebooks and seniors' projects), so juniors can find and learn from previous material.
Information Retrieval project: see `criteria.md` for the rubric and `plan.md` for the roadmap.

## Status

| Milestone | State |
|---|---|
| M1: Data collection, extraction, dedup, chunking | ✅ done |
| M2: Preprocessing, inverted index, Boolean search | ✅ done |
| M3: TF-IDF cosine, BM25, ranking comparison | ✅ done |
| M4: Streamlit search app | ✅ done |
| M5: Evaluation (relevance labels, P/R/F1/MAP/nDCG, ablations, error analysis) | ✅ done: [`eval/REPORT.md`](eval/REPORT.md) |
| M6: Link graph (PageRank, HITS), dataset only | ✅ done: [`eval/GRAPH_REPORT.md`](eval/GRAPH_REPORT.md) |
| M7: Dense, hybrid, reranking, RAG with Gemini (bonus) | ✅ done: `eval/REPORT.md` §6c, **Ask** page |
| M8: Polish, slides | next |

**Headline results** (36 queries, 752 graded judgments): BM25 nDCG@10 0.920 vs TF-IDF 0.893 (not significant, p = 0.16). Boolean set F1 0.51 vs 0.60 for BM25 at the same result size. The title/course boost is the largest single factor. Bonus: hybrid (BM25 + dense, RRF) ties BM25 and has the best P@5; dense alone and cross-encoder reranking are significantly *worse* on this collection, and the report explains why. Details and error analysis are in `eval/REPORT.md`.

## Quick start

Use a virtual environment: the dense-retrieval libraries pin versions that can clash with other tools in a global Python.

```bash
python -m venv --system-site-packages .venv        # reuses an installed torch/numpy if present
.venv\Scripts\activate                              # Windows  (macOS/Linux: source .venv/bin/activate)
python -m pip install -e ".[dev,dense,rag]"
python -m cadthub ingest && python -m cadthub index
python -m cadthub embed                             # optional: dense index for Dense/Hybrid/Rerank (~6 min CPU)
python -m streamlit run app/Home.py                 # opens http://localhost:8501
```

For written answers on the **Ask** page, copy `.env.example` to `.env` and set `GEMINI_API_KEY` (free key at https://aistudio.google.com/apikey). `.env` is git-ignored. Without a key, Ask still shows the most relevant passages.

## Setup

Requires Python 3.11+.

```bash
python -m pip install -e ".[dev]"
```

The raw data lives in `moodle_data/` (the Moodle export: `moodle_courses.json` plus `downloads/`). It isn't in git because it's large and owned by the courses. Put it next to this README.

## Run

```bash
python -m cadthub ingest     # moodle_data -> data/processed/*.jsonl + data/DATA_CARD.md  (~20 s)
python -m cadthub index      # inverted index -> data/index/  (~4 s; --all-variants for ablations)
python -m cadthub search 'chi square test' -m bm25 --explain   # ranked: bm25 (default) | tfidf | boolean
python -m cadthub search '"chi-square" AND lab' -m boolean
python -m cadthub compare    # TF-IDF vs BM25 on eval/queries.jsonl -> eval/ranking_comparison.md
python -m cadthub embed      # dense index (local bge-small-en-v1.5) -> data/index/dense-*.npz
python -m cadthub search 'how do I pick chart colours' -m hybrid    # dense | hybrid | rerank
python -m cadthub ask "What is byte pair encoding?"                 # RAG answer with Gemini, cited
python -m cadthub graph      # link graph + PageRank/HITS -> data/index/graph.json + eval/GRAPH_REPORT.md
python -m cadthub pool       # judging pool; lists (query, document) pairs that still need a label
python -m cadthub eval       # all experiments -> eval/results/ + eval/REPORT.md (~10 s)
python -m pytest -q          # unit tests
```

### Evaluation files

| File | Content |
|---|---|
| `eval/queries.jsonl` | 36 test queries (topical, conceptual, task, navigational, acronym) |
| `eval/qrels.tsv` | graded relevance labels (0/1/2) with the assessor's name |
| `eval/GUIDELINES.md` | judging rules |
| `eval/pool.jsonl` | the pooled documents that were judged |
| `eval/REPORT.md` | results, significance, ablations, tuning, error analysis, limitations |
| `eval/results/` | `summary.csv`, `per_query.csv`, `tuning_grid.csv`, charts |

Labels are a first pass by Claude. Review them on the app's **Evaluate** page (enter your name, adjust grades, save). Saves are logged in `eval/judgment_log.tsv`, and the report computes Cohen's κ between assessors from that log.

### Search app

`python -m streamlit run app/Home.py`

- **Search:** a query box (Enter to search), a method switch (BM25 / TF-IDF / Boolean), and sidebar filters for year, course, file type and contributor.
- **Result cards:** a title linking to Moodle, course, lecturer, year/term, the page or slide range, a highlighted snippet, **Download** (the original file, or the file inside a zip), and **Why this result?** with each term's contribution to the score.
- **Compare two methods:** two methods' top 10 side by side, with ✓ marking documents both found and Kendall τ.
- **Shareable searches:** the query and method are kept in the URL (`?q=…&m=bm25`).
- **About the data:** collection statistics and the full data card.

### Ranked search (TF-IDF, BM25)

Both methods score every ~300-word passage. A document is ranked by its **best passage** (MaxP), plus a weighted score of its **title/course** field (BM25 × 1.0, chosen by cross-validation; TF-IDF × 0.5), so a lab titled "Chi-square" beats a textbook page that mentions it once. In ranked mode, filters (`course:`, `type:`, …) and negations (`-word`) still restrict the results. `AND`/`OR`/parentheses are ignored. `--explain` prints each term's contribution to the score. See `eval/ranking_comparison.md` for how the two methods differ and why.

### Query syntax (Boolean search)

| Syntax | Example | Meaning |
|---|---|---|
| words | `anova lab` | both words (implicit AND) |
| `AND` `OR` `NOT` `( )` | `(anova OR chi-square) AND NOT regression` | operators must be UPPERCASE; NOT > AND > OR |
| `-word` | `regression -logistic` | same as `NOT logistic` |
| `"phrase"` | `"analysis of variance"` | words in this order (stop-words in between are allowed) |
| hyphenated | `chi-square`, `t-test` | treated as a phrase, so it also matches "chi square" |
| `course:` | `course:"data analysis"` | course title contains |
| `lecturer:` | `lecturer:sokkhey` | lecturer name contains |
| `type:` | `type:pdf`, `type:slides`, `type:notebook`, `type:video`, `type:page` | file type |
| `term:` | `term:Y3`, `term:Y3T1` | year / term |
| `module:` | `module:assign` | Moodle activity type |
| `contributor:` `title:` | `contributor:dara`, `title:lab` | who exported it / title contains |

Words match the passage text and also the title, file name, course and lecturer fields. Words are lower-cased, stop-words are removed and the rest are Porter-stemmed, so `testing` matches `tests`.

`make ingest` / `make test` do the same where `make` is available.

### Adding a friend's Moodle export

Copy their export, unchanged, into a folder named after them, then re-run ingest:

```
moodle_data/
  moodle_courses.json, downloads/      ← primary export
  contributors/
    <friend-name>/
      moodle_courses.json              ← same format as the primary one
      downloads/
```

Files the export lists are found automatically, even though its JSON paths start with `moodle_data\downloads\`. Lecture files that several people downloaded are merged into one document, credited to everyone in `contributors`. Their own assignments stay as separate documents. `moodle_data/contributors/` is git-ignored, so friends' files never get pushed. Only add someone's export with their permission.

### Outputs of `ingest`

| File | Content |
|---|---|
| `data/processed/docs.jsonl` | one record per document: course, lecturer(s), term, Moodle link, file info, per-page/slide text, duplicate links |
| `data/processed/chunks.jsonl` | ~300-word passages with page/slide ranges, used for retrieval |
| `data/processed/links.jsonl` | hyperlinks found in the documents, used for the web graph |
| `data/processed/ingest_report.json` | statistics |
| `data/DATA_CARD.md` | dataset description: sources, collection policy, pipeline, statistics, limitations |

## Layout

```
src/cadthub/ingest/   moodle.py (export parsing) · extract.py (pdf/pptx/ppt/docx/ipynb/xlsx/text)
                      dedup.py (sha256 + own MinHash) · chunk.py · pipeline.py · datacard.py
src/cadthub/index/    text.py (tokenize/stop-words/stem) · inverted_index.py (positional, from scratch)
                      boolean.py (query parser + sorted-list merges)
src/cadthub/rank/     tfidf.py (cosine, ltc) · bm25.py (Okapi) · compare.py (overlap, Kendall τ, profiles)
src/cadthub/evaluation/ qrels.py · pool.py · metrics.py (from scratch) · experiments.py · report.py
src/cadthub/graph/    build.py (graph from the dataset) · algorithms.py (PageRank, HITS from scratch) · report.py
src/cadthub/search.py single search entry point (CLI, app and evaluation all use it)
src/cadthub/ui.py     app helpers without Streamlit (filters, safe snippet HTML, downloads)
app/                  Home.py (navigation) · app_common.py · views/search.py · graph.py · evaluate.py · about.py
eval/                 queries.jsonl (test queries) · ranking_comparison.md
tests/                pytest unit tests
data/                 generated artifacts (git-ignored except DATA_CARD.md)
```
