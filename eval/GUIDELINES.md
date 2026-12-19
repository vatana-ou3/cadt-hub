# Relevance judging guidelines

Each judgment answers one question: **would a junior who typed this query be glad they opened this document?** Judge the *document*, not the snippet. The snippet only shows where the document matched best.

| Grade | Meaning | Typical cases |
|---|---|---|
| **2: highly relevant** | The document is mainly about the query's topic, or it *is* the item being asked for. | The lecture or lab on that topic. The exact assignment named ("pointer lab submission" → *Lab3-Pointer_Submission*). A notebook implementing the technique. A reading focused on the topic. |
| **1: partially relevant** | The document covers the topic substantively in part of it, or is closely related material that helps. | A textbook chapter or section on the topic. A lecture where the topic is one of several sections. An exercise that applies the technique. The same topic at a different level (a Year 1 statistics deck for a Year 3 query). |
| **0: not relevant** | The terms appear only in passing, in a different sense, or not at all. | "set" in *Set Operation* for "8085 instruction set". A syllabus that only lists the topic name. A Moodle stub whose title shares a generic word ("Lab 2" for "tf-idf lab"). Bibliographies and reference lists. |

## Rules for recurring cases

1. **Course mismatch isn't automatically 0.** Hypothesis testing in *Probability & Statistics* still helps someone searching in *Statistical Data Analysis*. Judge the content.
2. **Big textbooks** (Lind, *R in Action*, *Statistical Methods and Data Analysis*, the cloud computing book, the Data Visualization book) are **1** when they hold a real section on the topic, and **0** when it's only mentioned. They're never 2: a junior wants the focused material first.
3. **Moodle assignment and quiz stubs** (title only) are **2** if the title is exactly what's asked for, **1** if it's the right activity for the topic but less specific, and otherwise **0**.
4. **Syllabi and course overviews** are **0** unless the query asks about the course itself.
5. **Duplicates were already merged** by deduplication. Don't penalise a document for existing in two formats.
6. **Several aspects in one query** (`mean median mode`): a document covering only some of them can still be **2** if those parts are central, and **1** if they're incidental.
7. **When torn between two grades, choose the lower one.**

## Process

- **Pooling:** for each query, the top 10 of BM25, TF-IDF and the analyzer variants of BM25, plus every Boolean (AND) match, were judged. Later the top 10 of dense, hybrid and rerank (Phase 7) were added and judged before those methods were compared. Current counts are in `eval/REPORT.md` §1. Documents outside the pool count as not relevant.
- **Assessor:** first-pass labels by Claude (`assessor=claude`), working from title, course, type and best-matching passage, opening the full text when unsure. Team members review and override labels on the app's **Evaluate** page, and overrides are recorded with their name.
- **Agreement:** a second assessor re-judges a sample of queries. Agreement is reported as Cohen's κ in `eval/REPORT.md` once a human sample exists.
