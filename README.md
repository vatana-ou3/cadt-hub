# CADT Hub

A search engine over past CADT course work (lecture slides, labs, assignments, notebooks and seniors' projects), so juniors can find and learn from previous material.
Information Retrieval project: see `criteria.md` for the rubric and `plan.md` for the roadmap.

## Status

| Milestone | State |
|---|---|
| M1: Data collection, extraction, dedup, chunking | ✅ done |
| M2: Inverted index + Boolean search | next |
| M3–M8 | planned (see `plan.md`) |

## Setup

Requires Python 3.11+.

```bash
python -m pip install -e ".[dev]"
```

The raw data lives in `moodle_data/` (the Moodle export: `moodle_courses.json` plus `downloads/`). It isn't in git because it's large and owned by the courses. Put it next to this README.

## Run

```bash
python -m cadthub ingest     # moodle_data -> data/processed/*.jsonl + data/DATA_CARD.md  (~20 s)
python -m pytest -q          # unit tests
```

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
tests/                pytest unit tests
data/                 generated artifacts (git-ignored except DATA_CARD.md)
```
