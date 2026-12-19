"""Phase 3: TF-IDF cosine, BM25, the ranked search pipeline and the comparison."""
import math
from collections import Counter

import numpy as np
import pytest
from conftest import DOCS

from cadthub import config, search as search_mod
from cadthub.index.inverted_index import FieldIndex
from cadthub.index.text import Analyzer
from cadthub.rank.bm25 import BM25
from cadthub.rank.compare import kendall_tau
from cadthub.rank.tfidf import TfIdf

PASSAGES = [t for d in DOCS for t in d[5]]


def qtf(text):
    return Counter(Analyzer().terms(text))


# --- TF-IDF --------------------------------------------------------------------

def test_tfidf_matches_independent_sklearn_computation(index):
    sk = pytest.importorskip("sklearn.feature_extraction.text")
    analyzer = index.analyzer.terms
    # sklearn gives the (1 + ln tf) matrix; idf = ln(N/df) and l2 norms applied by hand
    cv = sk.TfidfVectorizer(analyzer=analyzer, use_idf=False, sublinear_tf=True, norm=None)
    X = cv.fit_transform(PASSAGES).toarray()
    df = (X > 0).sum(axis=0)
    W = X * np.log(len(PASSAGES) / df)
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    q = cv.transform(["chi square test of variance"]).toarray()[0] * np.log(len(PASSAGES) / df)
    expected = W @ (q / np.linalg.norm(q))
    got = TfIdf(index.body).score(qtf("chi square test of variance"))
    np.testing.assert_allclose(got, expected, atol=1e-9)


def test_tfidf_cosine_bounds_and_self_similarity(index):
    s = TfIdf(index.body)
    scores = s.score(qtf(PASSAGES[0]))
    assert scores.max() == pytest.approx(1.0) and scores.argmax() == 0     # a passage is most similar to itself
    assert ((scores >= 0) & (scores <= 1 + 1e-12)).all()
    assert not s.score(qtf("zebra")).any()                                 # unknown term: all zero


# --- BM25 ----------------------------------------------------------------------

def test_bm25_robertson_matches_rank_bm25_library(index):
    rb = pytest.importorskip("rank_bm25")
    tokenized = [index.analyzer.terms(t) for t in PASSAGES]
    lib = rb.BM25Okapi(tokenized, k1=1.5, b=0.75)
    # query terms with df < N/2, so the library's negative-idf epsilon rule never kicks in
    query = index.analyzer.terms("chi square pointer instruction")
    ours = BM25(index.body, k1=1.5, b=0.75, idf_variant="robertson").score(Counter(query))
    np.testing.assert_allclose(ours, lib.get_scores(query), atol=1e-9)


def test_bm25_lucene_idf_is_never_negative(index):
    s = BM25(index.body)
    assert all(s.idf(df) > 0 for df in range(1, index.body.n + 1))
    assert BM25(index.body, idf_variant="robertson").idf(index.body.n) < 0


def _field(lengths_and_tfs):
    """FieldIndex with one term 't' at the given (length, tf) per item."""
    fi = FieldIndex()
    for i, (length, tf) in enumerate(lengths_and_tfs):
        fi.add(i, [("t", p) for p in range(tf)] + [("pad", tf + p) for p in range(length - tf)])
    fi.add(len(lengths_and_tfs), [("other", 0)] * 10)       # keeps df(t) < N
    return fi


def test_bm25_tf_saturates_but_tfidf_does_not():
    fi = _field([(100, tf) for tf in (1, 2, 5, 10, 20, 40)])
    bm = BM25(fi).score(Counter(t=1))[:6]
    assert np.all(np.diff(bm) > 0)                            # more occurrences still help ...
    assert bm[-1] < (BM25(fi).k1 + 1) * BM25(fi).idf(6)       # ... but never beyond the k1 ceiling
    assert (bm[5] - bm[4]) < (bm[1] - bm[0])                  # with diminishing returns


def test_bm25_b_controls_length_normalisation():
    fi = _field([(10, 2), (200, 2)])                          # same tf, short vs long item
    short, long_ = BM25(fi, b=0.75).score(Counter(t=1))[:2]
    assert short > long_
    no_norm = BM25(fi, b=0.0).score(Counter(t=1))[:2]
    assert no_norm[0] == pytest.approx(no_norm[1])


@pytest.mark.parametrize("cls", [TfIdf, BM25])
def test_explain_sums_to_score(index, cls):
    s = cls(index.body)
    q = qtf("analysis of variance anova regression")
    scores = s.score(q)
    for item in range(index.body.n):
        assert sum(s.explain(q, item).values()) == pytest.approx(scores[item])


# --- ranked search pipeline -------------------------------------------------------

@pytest.fixture
def tiny_search(index, corpus_files, monkeypatch):
    monkeypatch.setattr(search_mod, "get_index", lambda cfg=None: index)
    monkeypatch.setattr(config, "CHUNKS_JSONL", corpus_files[1])
    search_mod._chunk_texts.cache_clear()
    yield search_mod.search
    search_mod._chunk_texts.cache_clear()


def test_split_query_separates_text_and_filters():
    assert search_mod.split_query('anova lab course:"data analysis" -logistic NOT regression') == \
        ("anova lab", 'course:"data analysis" NOT "logistic" NOT "regression"')
    assert search_mod.split_query('(chi OR "analysis of variance") AND test') == ("chi analysis of variance test", "")


@pytest.mark.parametrize("method", ["tfidf", "bm25"])
def test_ranked_search_maxp_and_snippet(tiny_search, method):
    res = tiny_search("analysis of variance", method=method, k=5)
    top = res.hits[0]
    assert top.doc["doc_id"] in {"d0", "d1"} and res.total == 2
    assert top.score == pytest.approx(top.body_score + search_mod.META_WEIGHT[method] * top.meta_score)
    assert "**" in top.snippet and top.chunk_id.startswith(top.doc["doc_id"])
    assert [h.score for h in res.hits] == sorted((h.score for h in res.hits), reverse=True)


def test_title_only_matches_reach_results(tiny_search):
    # "lab" occurs only in titles (d0, d2): both reach the results through the meta field
    res = tiny_search("lab", method="bm25")
    assert {h.doc["doc_id"] for h in res.hits} == {"d0", "d2"}
    assert all(h.body_score == 0 and h.meta_score > 0 for h in res.hits)


def test_ranked_search_applies_filters_and_negation(tiny_search):
    assert {h.doc["doc_id"] for h in tiny_search("regression", method="bm25").hits} == {"d1", "d2"}
    assert [h.doc["doc_id"] for h in tiny_search("regression -logistic", method="bm25").hits] == ["d1"]
    assert [h.doc["doc_id"] for h in tiny_search("regression type:ipynb", method="tfidf").hits] == ["d2"]
    only_filter = tiny_search("type:pdf", method="bm25")             # nothing to score: unranked set
    assert only_filter.total == 3 and all(h.score is None for h in only_filter.hits)
    assert tiny_search("the of", method="bm25").total == 0


def test_unknown_method_is_rejected(tiny_search):
    with pytest.raises(ValueError, match="unknown method"):
        tiny_search("anova", method="pagerank")


# --- comparison --------------------------------------------------------------------

def test_kendall_tau():
    assert kendall_tau([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert kendall_tau([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert kendall_tau([1, 2, 3], [9, 3, 1, 2]) == pytest.approx(-1 / 3)   # shared items only: 1,2,3 vs 3,1,2
    assert kendall_tau([1, 2], [3, 4]) is None
