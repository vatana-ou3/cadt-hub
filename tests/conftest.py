"""Shared fixtures: a tiny hand-made corpus where every expected result is checkable by eye."""
import json

import pytest

from cadthub.index.inverted_index import LexicalIndex
from cadthub.index.text import AnalyzerConfig

DOCS = [
    # doc_id, title, course, type, contributors, passages
    ("d0", "Lab 06 Chi-square", "Statistical Data Analysis", "pdf", ["vatana"],
     ["The chi-square test of independence compares observed and expected counts.",
      "Use a contingency table. Analysis of variance is a different test."]),
    ("d1", "ANOVA lecture", "Statistical Data Analysis", "pptx", ["vatana", "dara"],
     ["One-way analysis of variance (ANOVA) compares group means.",
      "Regression and ANOVA are linear models."]),
    ("d2", "Logistic regression lab", "Machine Learning", "ipynb", ["dara"],
     ["Logistic regression predicts a binary label with the sigmoid function."]),
    ("d3", "C++ pointers", "Advanced Programming", "pdf", ["vatana"],
     ["In C++ a pointer stores an address. Pointers and arrays in C are related."]),
    ("d4", "8085 Instruction Set", "Computer Architecture", "pdf", ["vatana"],
     ["The 8085 instruction set has data transfer and arithmetic instructions."]),
]


@pytest.fixture(scope="session")
def corpus_files(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("corpus")
    docs_path, chunks_path = tmp / "docs.jsonl", tmp / "chunks.jsonl"
    with docs_path.open("w", encoding="utf-8") as fd, chunks_path.open("w", encoding="utf-8") as fc:
        for doc_id, title, course, ftype, contribs, passages in DOCS:
            fd.write(json.dumps({
                "doc_id": doc_id, "title": title, "filename": f"{title}.{ftype}", "file_type": ftype,
                "course_title": course, "course_name": course, "lecturers": ["Phauk Sokkhey"],
                "term": "Y3T1", "module_type": "resource", "module_name": title, "source_url": None,
                "local_path": None, "archive_member": None, "unit_kind": "page",
                "contributors": contribs, "status": "ok"}) + "\n")
            for i, text in enumerate(passages):
                fc.write(json.dumps({"chunk_id": f"{doc_id}#{i}", "doc_id": doc_id, "unit_start": i + 1,
                                     "unit_end": i + 1, "text": text}) + "\n")
    return docs_path, chunks_path


@pytest.fixture(scope="session")
def index(corpus_files):
    return LexicalIndex.build(AnalyzerConfig(), *corpus_files)
