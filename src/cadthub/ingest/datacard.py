"""Render data/DATA_CARD.md from ingest_report.json (a graded deliverable)."""
from __future__ import annotations

import json

from cadthub import config


def _table(rows: list[tuple], headers: tuple[str, ...]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def render(report: dict) -> str:
    r = report
    dd = r["dedup"]
    problems = r["problems"]
    prob_rows = [(p["status"], (p["member"] or p["file"] or "").split("/")[-1], p["note"][:90]) for p in problems]
    return f"""# CADT Hub: Data Card

_Generated from `data/processed/ingest_report.json` on {r['generated']}. Re-run `python -m cadthub ingest` to refresh._

## 1. Source

| | |
|---|---|
| Origin | CADT e-learning (Moodle) at `https://elearning.cadt.edu.kh`, export in `moodle_data/` |
| How it was collected | Each contributor exported the courses they're enrolled in, using their own account: the primary export in `moodle_data/` and friends' exports in `moodle_data/contributors/<name>/`, all in the same format (`moodle_courses.json` with course, section, module, Moodle URL and local files, plus `downloads/`). Contributors: {', '.join(r['contributors'])} |
| Coverage | {r['n_courses']} courses ({r['n_courses_with_docs']} with indexed material), Year 1 to Year 4 |
| Provenance kept | Every document keeps `course_name`, `lecturers`, `term`, `module_type`, `module_name`, `source_url` (Moodle link) and `local_path`. Files linked from several modules keep all of them in `sources` |
| Intended use | Educational: helping CADT juniors find past course material. Results link back to Moodle, which needs a CADT login |
| Not included | Student grades, forum posts, attendance, and personal data. Video and image files are indexed by title only |

### Responsible collection
- We do **not** re-crawl Moodle. The pipeline reads only the existing export, and no credentials are stored in this repository.
- Nothing is fetched from the web. Hyperlinks inside documents are recorded (`links.jsonl`) and used as graph edges to the linked *site* (Phase 6), but the linked pages are never downloaded. Search covers only this collection.
- The material belongs to its lecturers and CADT. CADT Hub links to the original source and is meant for internal educational use only.

## 2. Processing pipeline (`src/cadthub/ingest/`)

1. **Load** `moodle_courses.json`. Parse course title, lecturer(s) and year/term from the course name and shortname; unescape HTML entities.
2. **Extract** text per unit (PDF page, slide, sheet, notebook cell), plus hyperlinks:
   PDF (PyMuPDF, with link annotations), PPTX (python-pptx, with notes and tables), legacy PPT (own parser for the OLE record stream), DOCX, IPYNB (markdown and code cells, outputs dropped), XLSX (first {config.SHEET_MAX_ROWS} rows per sheet), TXT/CSV/RMD/MD/R/PY.
   ZIP archives are opened and their text members indexed as separate documents (hidden and tool folders such as `.Rproj.user` are skipped).
3. **Clean:** Unicode NFKC, control characters removed, hyphenated line breaks re-joined, whitespace collapsed, and repeated headers/footers (a short line on at least {int(config.BOILERPLATE_FRACTION * 100)}% of pages) plus bare page numbers stripped. That removed **{r['boilerplate_lines_removed']:,} lines**.
4. **Deduplicate:** identical bytes (sha256), then identical normalised text, then near-duplicates using our own MinHash ({config.MINHASH_PERMS} permutations over {config.SHINGLE_SIZE}-word shingles, verified with exact Jaccard). At Jaccard ≥ {config.DUP_JACCARD} the duplicate is dropped and its sources are linked to the kept copy. Source and rendered versions of the same file inside one archive (for example `Ch 9- boxplots_violins.Rmd` and `docs/boxplots_violins.md`) are merged from Jaccard {config.NEAR_DUP_JACCARD}, because the R code lowers their overlap. The same applies to a file and its rendered copy in the same folder (for example `Lab 06 Chi-square.Rmd` and `.pdf`), from Jaccard {config.SAME_NAME_JACCARD}. Other pairs between {config.NEAR_DUP_JACCARD} and {config.DUP_JACCARD} are recorded as related and both are kept. Duplicate chains are merged with union-find. The copy kept is the one with a Moodle link, then a top-level file, then the preferred format (PDF > PPTX > DOCX > …), then the longest text.
5. **Chunk** into {config.CHUNK_WORDS}-word passages with a {config.CHUNK_OVERLAP}-word overlap. Each chunk records the page/slide range it covers. Documents with no text (videos, Moodle assignment pages) get one synthetic chunk (*title + type + course*) so they can still be found.

## 3. Statistics

| Metric | Value |
|---|---|
| Records (files, zip members, Moodle pages) | {r['n_records']} |
| Indexed documents (after dedup) | {r['n_indexed_docs']} |
| Passages (chunks) | {r['n_chunks']} ({r['n_synthetic_chunks']} synthetic) |
| Words indexed | {r['total_words_indexed']:,} |
| Hyperlinks extracted | {r['n_links']} ({r['n_unique_link_urls']} unique URLs) |
| Files on disk missing from the JSON | {r['n_orphan_files']} |
| Exact byte duplicates | {dd.get('exact_bytes', 0)} |
| Exact text duplicates | {dd.get('exact_text', 0)} |
| Near-duplicates dropped (J ≥ {config.DUP_JACCARD}) | {dd.get('near_duplicate', 0)} |
| Source/rendered versions of one file merged (same archive and name, J ≥ {config.NEAR_DUP_JACCARD}; or same folder and file name, J ≥ {config.SAME_NAME_JACCARD}) | {dd.get('same_work_version', 0)} |
| Related pairs kept (J {config.NEAR_DUP_JACCARD}–{config.DUP_JACCARD}) | {dd.get('related_pairs_kept', 0)} |

### Contributors (one Moodle export each)
{_table([(c, v['docs'], v['unique']) for c, v in r['by_contributor'].items()],
        ('contributor', 'indexed docs they have', 'only they have'))}

### Extraction status
{_table(sorted(r['by_status'].items(), key=lambda x: -x[1]), ('status', 'records'))}

### Indexed documents by type
{_table(list(r['indexed_by_file_type'].items()), ('type', 'documents'))}

### Indexed documents by course
{_table(list(r['by_course'].items()), ('course', 'documents'))}

### Most-linked domains (input to the web graph)
{_table([tuple(x) for x in r['top_link_domains']], ('domain', 'links'))}

## 4. Known problems and limitations

{_table(prob_rows, ('status', 'file', 'note')) if prob_rows else '_No extraction errors._'}

- **Scanned PDFs** (`no_text`) have no text layer. They're searchable by title only until OCR is added.
- **Language:** most material is in English, and some contains Khmer. The lexical pipeline (stemming, stop-words) is English-only.
- **Spreadsheets and CSVs** are truncated to the first rows. They're indexed for their topic, not their full data.
- **Course skew:** a few courses (textbooks in Statistics and Cloud Computing, and the Data Visualization book repo) hold most of the words. Ranking uses chunk-level retrieval and BM25 length normalisation to counter this.
- **Student work:** the Moodle export mostly has lecturer material and assignment briefs. Seniors' own submissions are added through the Contribute page (`data/contrib/`, consent required), and get the same pipeline.

## 5. Files

| File | Content |
|---|---|
| `data/processed/docs.jsonl` | one record per document: provenance, status, per-unit text, duplicate links |
| `data/processed/chunks.jsonl` | retrieval passages of the indexed documents |
| `data/processed/links.jsonl` | `(doc_id, unit, url)` hyperlinks for the web graph |
| `data/processed/ingest_report.json` | the statistics above, as JSON |
"""


def write() -> None:
    report = json.loads(config.INGEST_REPORT.read_text(encoding="utf-8"))
    config.DATA_CARD.write_text(render(report), encoding="utf-8")
