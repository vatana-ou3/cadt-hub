# CADT Hub: Data Card

_Generated from `data/processed/ingest_report.json` on 2026-12-19 11:06. Re-run `python -m cadthub ingest` to refresh._

## 1. Source

| | |
|---|---|
| Origin | CADT e-learning (Moodle) at `https://elearning.cadt.edu.kh`, export in `moodle_data/` |
| How it was collected | Each contributor exported the courses they're enrolled in, using their own account: the primary export in `moodle_data/` and friends' exports in `moodle_data/contributors/<name>/`, all in the same format (`moodle_courses.json` with course, section, module, Moodle URL and local files, plus `downloads/`). Contributors: vatana |
| Coverage | 26 courses (17 with indexed material), Year 1 to Year 4 |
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
   PDF (PyMuPDF, with link annotations), PPTX (python-pptx, with notes and tables), legacy PPT (own parser for the OLE record stream), DOCX, IPYNB (markdown and code cells, outputs dropped), XLSX (first 60 rows per sheet), TXT/CSV/RMD/MD/R/PY.
   ZIP archives are opened and their text members indexed as separate documents (hidden and tool folders such as `.Rproj.user` are skipped).
3. **Clean:** Unicode NFKC, control characters removed, hyphenated line breaks re-joined, whitespace collapsed, and repeated headers/footers (a short line on at least 50% of pages) plus bare page numbers stripped. That removed **5,765 lines**.
4. **Deduplicate:** identical bytes (sha256), then identical normalised text, then near-duplicates using our own MinHash (128 permutations over 5-word shingles, verified with exact Jaccard). At Jaccard ≥ 0.9 the duplicate is dropped and its sources are linked to the kept copy. Source and rendered versions of the same file inside one archive (for example `Ch 9- boxplots_violins.Rmd` and `docs/boxplots_violins.md`) are merged from Jaccard 0.5, because the R code lowers their overlap. The same applies to a file and its rendered copy in the same folder (for example `Lab 06 Chi-square.Rmd` and `.pdf`), from Jaccard 0.3. Other pairs between 0.5 and 0.9 are recorded as related and both are kept. Duplicate chains are merged with union-find. The copy kept is the one with a Moodle link, then a top-level file, then the preferred format (PDF > PPTX > DOCX > …), then the longest text.
5. **Chunk** into 300-word passages with a 50-word overlap. Each chunk records the page/slide range it covers. Documents with no text (videos, Moodle assignment pages) get one synthetic chunk (*title + type + course*) so they can still be found.

## 3. Statistics

| Metric | Value |
|---|---|
| Records (files, zip members, Moodle pages) | 449 |
| Indexed documents (after dedup) | 351 |
| Passages (chunks) | 9867 (100 synthetic) |
| Words indexed | 2,417,081 |
| Hyperlinks extracted | 919 (669 unique URLs) |
| Files on disk missing from the JSON | 0 |
| Exact byte duplicates | 4 |
| Exact text duplicates | 0 |
| Near-duplicates dropped (J ≥ 0.9) | 37 |
| Source/rendered versions of one file merged (same archive and name, J ≥ 0.5; or same folder and file name, J ≥ 0.3) | 55 |
| Related pairs kept (J 0.5–0.9) | 7 |

### Contributors (one Moodle export each)
| contributor | indexed docs they have | only they have |
|---|---|---|
| vatana | 351 | 351 |

### Extraction status
| status | records |
|---|---|
| ok | 347 |
| metadata_only | 97 |
| no_text | 5 |

### Indexed documents by type
| type | documents |
|---|---|
| pdf | 124 |
| moodle-page | 83 |
| ipynb | 49 |
| md | 36 |
| xlsx | 11 |
| pptx | 9 |
| flv | 8 |
| txt | 7 |
| rmd | 5 |
| docx | 5 |
| r | 4 |
| mp4 | 4 |
| ppt | 3 |
| csv | 2 |
| py | 1 |

### Indexed documents by course
| course | documents |
|---|---|
| Data Visualization | 97 |
| Introduction to Effective Business Communication | 40 |
| Discrete Mathematics | 35 |
| Statistical Data Analysis | 31 |
| Probability & Statistics | 26 |
| Natural Language Processing | 22 |
| Cloud Computing | 19 |
| Introduction to Cybersecurity | 15 |
| Introduction to Networks | 15 |
| Advanced Programming | 13 |
| Information Literacy | 13 |
| Computer Vision | 9 |
| Computer Architecture | 8 |
| E-learning Demo | 3 |
| IELTS Mock Test | 3 |
| Soft Skill | 1 |
| Placement for Intensive English Program G10 | 1 |

### Most-linked domains (input to the web graph)
| domain | links |
|---|---|
| bookboon.com | 96 |
| github.com | 63 |
| en.wikipedia.org | 29 |
| www.prepubmed.org | 21 |
| www.business.com | 18 |
| www.boxofficemojo.com | 15 |
| www.youtube.com | 13 |
| cran.r-project.org | 13 |
| www.linkedin.com | 13 |
| youtu.be | 12 |
| dx.doi.org | 11 |
| cloudsecurityalliance.org | 8 |
| spatialreference.org | 7 |
| www.arxiv.org | 7 |
| aws.amazon.com | 7 |

## 4. Known problems and limitations

| status | file | note |
|---|---|---|
| no_text | FlipFlops8085.pdf | likely scanned: 0 chars over 1 pages |
| no_text | 3d-pie-assembled.pdf | likely scanned: 7 chars over 1 pages |
| no_text | sequencing_costs.pdf | likely scanned: 0 chars over 1 pages |
| no_text | 8_Broady_R__Nair_M_improving_Communication_And_Handling_Conflict.pdf | likely scanned: 0 chars over 18 pages |
| no_text | Session 1.1 Thu Intro to Bzcom.pdf | likely scanned: 122 chars over 22 pages |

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
