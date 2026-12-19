"""Phase 2: text pipeline, inverted index and Boolean retrieval.

A tiny hand-made corpus makes every expected result checkable by eye.
"""
import json

import pytest

from cadthub.index import boolean
from cadthub.index.boolean import QuerySyntaxError, difference, intersect, union
from cadthub.index.inverted_index import LexicalIndex
from cadthub.index.text import Analyzer, AnalyzerConfig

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


@pytest.fixture(scope="module")
def index(tmp_path_factory):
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
    return LexicalIndex.build(AnalyzerConfig(), docs_path, chunks_path)


def ids(index, query):
    return sorted(index.docs[d]["doc_id"] for d in boolean.search(index, query).docs)


# --- text pipeline -------------------------------------------------------------

def test_tokenize_keeps_technical_tokens():
    toks = Analyzer.tokenize("C++ and C# use 8085? p=0.05, t-test & k-means; __init__ " + "9" * 12)
    assert toks == ["c++", "and", "c#", "use", "8085", "p", "0.05", "t", "test", "k", "means", "init"]


def test_analyze_positions_skip_stopwords_but_keep_gaps():
    a = Analyzer()
    assert a.analyze("Analysis of the Variance") == [("analysi", 0), ("varianc", 3)]
    assert Analyzer(AnalyzerConfig(stem=False)).terms("Testing tests") == ["testing", "tests"]
    assert Analyzer(AnalyzerConfig(stopwords=False)).terms("the test") == ["the", "test"]
    assert a.terms("ការវិភាគ data") == ["ការវិភាគ", "data"]     # Khmer kept as-is, not stemmed


def test_config_key_names_variants():
    assert AnalyzerConfig().key == "stem1-stop1"
    assert AnalyzerConfig(stem=False, stopwords=False).key == "stem0-stop0"


# --- merges --------------------------------------------------------------------

@pytest.mark.parametrize("a,b", [([], []), ([1, 3, 5], [2, 3, 4, 5, 9]), ([0, 1], [7, 8]), ([2], [2])])
def test_merges_match_set_semantics(a, b):
    assert intersect(a, b) == sorted(set(a) & set(b))
    assert union(a, b) == sorted(set(a) | set(b))
    assert difference(a, b) == sorted(set(a) - set(b))


# --- index ---------------------------------------------------------------------

def test_index_statistics(index):
    assert len(index.docs) == 5 and index.body.n == 7
    p = index.body.postings["varianc"]
    assert [index.chunk_ids[c] for c in p.ids] == ["d0#1", "d1#0"]
    assert list(p.tfs) == [1, 1]
    assert index.body.df("anova") == 2 and index.body.df("nonexistent") == 0
    assert index.units(index.chunk_ids.index("d0#1")) == (2, 2)
    assert index.body.lengths[0] == len(index.analyzer.terms(DOCS[0][5][0]))


def test_index_matches_sklearn_document_frequencies(index):
    sk = pytest.importorskip("sklearn.feature_extraction.text")
    texts = [t for d in DOCS for t in d[5]]
    cv = sk.CountVectorizer(analyzer=index.analyzer.terms, binary=True)
    X = cv.fit_transform(texts)
    df = dict(zip(cv.get_feature_names_out(), X.sum(axis=0).A1))
    assert set(df) == set(index.body.postings)
    assert all(index.body.postings[t].df == n for t, n in df.items())


def test_save_and_load_roundtrip(index, tmp_path):
    path = index.save(tmp_path / "idx.pkl")
    loaded = LexicalIndex.load(index.analyzer_cfg, path)
    assert loaded.chunk_ids == index.chunk_ids
    assert list(loaded.body.postings["anova"].pos) == list(index.body.postings["anova"].pos)


def test_load_missing_index_is_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m cadthub index"):
        LexicalIndex.load(AnalyzerConfig(), tmp_path / "nope.pkl")


# --- Boolean retrieval -----------------------------------------------------------

@pytest.mark.parametrize("query,expected", [
    ("anova", ["d1"]),
    ("regression", ["d1", "d2"]),
    ("regression AND NOT logistic", ["d1"]),
    ("regression -logistic", ["d1"]),
    ("anova OR pointer", ["d1", "d3"]),
    ("variance regression", ["d1"]),                       # implicit AND (across passages of d1)
    ("(chi OR logistic) AND test", ["d0"]),
    ("NOT regression", ["d0", "d3", "d4"]),
    ("chi-square", ["d0"]),                                # hyphenated word = phrase
    ('"analysis of variance"', ["d0", "d1"]),              # phrase across a stop-word
    ('"variance analysis"', []),                           # order matters
    ("c++ AND pointers", ["d3"]),
    ("8085", ["d4"]),
    ("lab", ["d0", "d2"]),                                 # title field (meta index)
    ("sokkhey", ["d0", "d1", "d2", "d3", "d4"]),           # lecturer field
    ("type:ipynb", ["d2"]),
    ("type:slides", ["d1"]),
    ('course:"data analysis" AND NOT anova', ["d0"]),
    ("contributor:dara", ["d1", "d2"]),
    ("term:y3", ["d0", "d1", "d2", "d3", "d4"]),
    ("title:lab regression", ["d2"]),
    ("the", []),                                           # stop-words only: no results
    ("the anova", ["d1"]),                                 # stop-word ignored inside a query
    ("zzzz", []),
])
def test_boolean_queries(index, query, expected):
    assert ids(index, query) == expected


def test_or_and_precedence(index):
    # regression OR (anova AND chi): d1 has regression, d2 has regression
    assert ids(index, "regression OR anova AND chi") == ids(index, "regression OR (anova AND chi)")
    assert ids(index, "regression OR anova AND chi") == ["d1", "d2"]


@pytest.mark.parametrize("query", ["", "NOT", "(anova", "anova)", "anova AND", "OR anova", "course:"])
def test_syntax_errors(index, query):
    with pytest.raises(QuerySyntaxError):
        boolean.search(index, query)


def test_result_carries_terms_and_phrase_chunks(index):
    r = boolean.search(index, '"analysis of variance" AND NOT logistic')
    assert r.terms == {"analysi", "varianc"}                 # negated terms are not highlighted
    assert {index.chunk_ids[c] for c in r.phrase_chunks} == {"d0#1", "d1#0"}
    best = boolean.matching_chunks(index, index.docs.index(next(d for d in index.docs if d["doc_id"] == "d0")),
                                   r.terms, r.phrase_chunks)
    assert index.chunk_ids[best[0][0]] == "d0#1"
