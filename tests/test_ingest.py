"""Unit tests for Phase 1 (ingest): parsing, extraction helpers, dedup, chunking."""
import io

import pytest

from cadthub.ingest import chunk, dedup, moodle
from cadthub.ingest.extract import Unit, extract, normalize_text, strip_boilerplate


# --- Moodle metadata -----------------------------------------------------------

@pytest.mark.parametrize("name,expected", [
    ("Advance Algorithm (Lect. Dr. Va Hongly)", ["Va Hongly"]),
    ("CSG10Y3T1-DS-Data Visualization (Lect.TINH REAKSMEY)", ["Tinh Reaksmey"]),
    ("CSG10Y3T1-DS-Project Management (Jira, Trello, etc.)Lect.Mr. Born Seanghort Lect.VAN MARADY",
     ["Born Seanghort", "Van Marady"]),
    ("Basic Robotic (Lect. Mr. Lim Sangva &#38; Mr. Yim Bunchhat)", ["Lim Sangva", "Yim Bunchhat"]),
    ("CSG10Y4T1-DS-Natural Language Processing (NLP) (Lecturer: Mr.\xa0NAY Virakboth - Lab, "
     "Dr. LEANG Sotheara - Wrap up)", ["Nay Virakboth", "Leang Sotheara"]),
    ("IELTS Mock Test", []),
])
def test_parse_lecturers(name, expected):
    assert moodle.parse_lecturers(name) == expected


def test_parse_term_and_title():
    assert moodle.parse_term("CSG10Y4T1-DS-Computer Vision", "CSG10Y4T1-DS-CS") == "Y4T1"
    assert moodle.parse_term("Computer Architecture", "CAG10Y2_rottana") == "Y2"
    assert moodle.parse_term("Web Design", "WD_tin") is None
    assert moodle.course_title("CSG10Y3T1-DS-Statistical Data Analysis(Lect.Dr. Phauk Sokkhey)") \
        == "Statistical Data Analysis"
    assert moodle.course_title("Probability &#38; Statistics (Dr. Kim)") == "Probability & Statistics"


def test_doc_id_is_stable_and_member_specific():
    a = moodle.make_doc_id("x/y.zip")
    assert a == moodle.make_doc_id("x/y.zip")
    assert a != moodle.make_doc_id("x/y.zip", "inner.md")
    assert a.startswith("d_") and len(a) == 12


# --- Extraction helpers ---------------------------------------------------------

def test_normalize_text_dehyphenates_and_collapses():
    assert normalize_text("informa-\ntion  retrieval\r\n\n\n\nnext\x00") == "information retrieval\n\nnext"


def test_strip_boilerplate_keeps_title_once_and_table_numbers():
    pages = [Unit(i, f"CADT | Lecture 3\nContent of page {i}\n42\n7\nmore on {i}\n{i}") for i in range(1, 7)]
    removed = strip_boilerplate(pages)
    assert pages[0].text.startswith("CADT | Lecture 3")          # first occurrence kept
    assert all("CADT" not in p.text for p in pages[1:])
    assert all("\n42\n" in "\n" + p.text + "\n" for p in pages)  # mid-page number = data, kept
    assert all(not p.text.endswith(f"\n{p.n}") for p in pages)   # trailing page number removed
    assert removed == 5 + 6


def test_extract_ipynb_and_unknown_type():
    nb = b'{"cells": [{"cell_type": "markdown", "source": ["# BM25\\n", "see https://x.org/a."]},' \
         b'{"cell_type": "code", "source": "print(1)"}, {"cell_type": "raw", "source": "skip"}]}'
    ex = extract(nb, ".ipynb")
    assert ex.status == "ok" and [u.n for u in ex.units] == [1, 2]
    assert ex.links == [(1, "https://x.org/a")]
    assert extract(b"..", ".xyz").status == "metadata_only"
    assert extract(b"not a pdf", ".pdf").status == "error"


def test_extract_docx_roundtrip():
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_paragraph("Hypothesis testing exercise")
    buf = io.BytesIO()
    d.save(buf)
    ex = extract(buf.getvalue(), ".docx")
    assert ex.status == "ok" and "Hypothesis testing" in ex.text


# --- Dedup ----------------------------------------------------------------------

def test_minhash_estimates_jaccard():
    words = [f"w{i}" for i in range(400)]
    a = dedup.shingles(" ".join(words))
    b = dedup.shingles(" ".join(words[:300] + [f"x{i}" for i in range(100)]))
    true = dedup.jaccard(a, b)
    h = dedup.MinHasher(num_perm=256)
    est = (h.signature(a) == h.signature(b)).mean()
    assert abs(est - true) < 0.1


def test_near_duplicates_found_and_unrelated_ignored():
    base = " ".join(f"token{i}" for i in range(300))
    texts = {"a": base, "b": base + " extra words at the end", "c": " ".join(f"other{i}" for i in range(300))}
    pairs = dedup.near_duplicates(texts)
    assert [(p.a, p.b) for p in pairs] == [("a", "b")]
    assert pairs[0].jaccard > 0.9


def test_text_fingerprint_ignores_case_and_spacing():
    assert dedup.text_fingerprint("Hello,  World") == dedup.text_fingerprint("hello world")


# --- Chunking -------------------------------------------------------------------

def test_chunks_overlap_and_track_units():
    units = [{"n": 1, "text": " ".join(["a"] * 250)}, {"n": 2, "text": " ".join(["b"] * 250)}]
    cs = chunk.chunk_units(units, size=300, overlap=50)
    assert [c["n_words"] for c in cs] == [300, 250]
    assert (cs[0]["unit_start"], cs[0]["unit_end"]) == (1, 2)
    assert (cs[1]["unit_start"], cs[1]["unit_end"]) == (2, 2)
    assert chunk.chunk_units([], 300, 50) == []
    with pytest.raises(ValueError):
        chunk.chunk_units(units, size=50, overlap=50)
