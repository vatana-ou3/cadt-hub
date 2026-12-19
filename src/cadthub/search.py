"""Single search entry point for the CLI, the app and the evaluation.

    search(query, method="bm25", k=20) -> SearchResponse

Methods
  boolean  unranked document set (AND/OR/NOT/phrases/filters)
  tfidf    TF-IDF cosine            } lexical: each passage is scored, a document
  bm25     Okapi BM25               } takes its best passage (MaxP) plus
                                      META_WEIGHT x its title/course score
  dense    embedding similarity: best passage or title card (local model)
  hybrid   Reciprocal Rank Fusion of the BM25 and dense rankings
  rerank   hybrid, then a cross-encoder reorders the top RERANK_DEPTH

In ranked mode, free words are scored, while field filters (course:, type:, ...)
and negations (-word, NOT word) still restrict the candidate documents.
New methods plug in here, so every caller and experiment shares one pipeline.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from cadthub import config
from cadthub.index import boolean
from cadthub.index.inverted_index import LexicalIndex
from cadthub.index.text import Analyzer, AnalyzerConfig
from cadthub.rank import as_np
from cadthub.rank.bm25 import BM25
from cadthub.rank.tfidf import TfIdf

METHODS = ("boolean", "tfidf", "bm25", "dense", "hybrid", "rerank")
NEURAL = ("dense", "hybrid", "rerank")      # need the dense index (python -m cadthub embed)
RANKERS = {"tfidf": TfIdf, "bm25": BM25}
RRF_K = 60                                   # Reciprocal Rank Fusion constant (Cormack et al. 2009)
FUSION_DEPTH = 200                           # how deep each ranking contributes to the fusion
# Title/course field boost. BM25 uses 1.0: 2-fold cross-validation picked it in
# both folds (eval/REPORT.md, "Tuning"); TF-IDF keeps the pre-registered 0.5.
META_WEIGHT = {"tfidf": 0.5, "bm25": 1.0}
SNIPPET_WORDS = 36


@dataclass
class Hit:
    rank: int
    doc: dict                          # DOC_FIELDS of the document
    score: float | None                # None for unranked (Boolean) results
    chunk_id: str | None               # best-matching passage
    units: tuple[int, int] | None      # page/slide range of that passage
    snippet: str = ""
    doc_no: int = -1                   # position in index.docs
    chunk_no: int = -1                 # position in index.chunk_ids
    body_score: float = 0.0            # ranked methods: best passage score
    meta_score: float = 0.0            #                 title/course field score
    detail: dict = field(default_factory=dict)   # method-specific evidence (ranks, similarities)


@dataclass
class SearchResponse:
    query: str
    method: str
    total: int                         # number of matching documents
    hits: list[Hit] = field(default_factory=list)
    ignored: list[str] = field(default_factory=list)
    terms: Counter = field(default_factory=Counter)   # analysed query terms (ranked methods)


def get_index(cfg: AnalyzerConfig | None = None) -> LexicalIndex:
    # Normalise before caching: lru_cache keys get_index() and get_index(cfg)
    # differently, which once loaded the index twice.
    return _load_index(cfg or AnalyzerConfig())


@lru_cache(maxsize=4)
def _load_index(cfg: AnalyzerConfig) -> LexicalIndex:
    return LexicalIndex.load(cfg)


@lru_cache(maxsize=1)
def get_dense():
    """The dense index for the default lexical index (they must cover the same passages)."""
    from cadthub.dense.index import DenseIndex

    dense = DenseIndex.load()
    dense.check(get_index())
    return dense


_scorer_cache: dict[tuple, tuple] = {}


def get_scorers(index: LexicalIndex, method: str, **params) -> tuple:
    """(passage scorer, metadata scorer) for a method, cached per index and parameters."""
    key = (id(index), method, tuple(sorted(params.items())))
    if key not in _scorer_cache:
        cls = RANKERS[method]
        _scorer_cache[key] = (cls(index.body, **params), cls(index.meta, **params))
    return _scorer_cache[key]


def first_chunk_of_docs(index: LexicalIndex) -> np.ndarray:
    """doc number -> its first passage number (-1 if none)."""
    if not hasattr(index, "_first_chunk"):
        cd = as_np(index.chunk_doc)
        first = np.full(len(index.docs), -1, dtype=np.int64)
        docs, at = np.unique(cd, return_index=True)
        first[docs] = at
        index._first_chunk = first
    return index._first_chunk


@lru_cache(maxsize=1)
def _chunk_texts() -> dict[str, str]:
    with config.CHUNKS_JSONL.open(encoding="utf-8") as f:
        return {c["chunk_id"]: c["text"] for c in map(json.loads, f)}


def chunk_text(chunk_id: str) -> str:
    return _chunk_texts().get(chunk_id, "")


def make_snippet(text: str, terms: set[str], analyzer: Analyzer, width: int = SNIPPET_WORDS) -> str:
    """Window of `width` words around the densest cluster of query terms, matches in **bold**."""
    words = text.split()
    if not words:
        return ""

    def is_hit(w: str) -> bool:
        return any(analyzer.term(t) in terms for t in analyzer.tokenize(w))

    hits = [i for i, w in enumerate(words) if is_hit(w)]
    if not hits:
        start = 0
    else:   # start where the most hits fall inside one window
        start = max(hits, key=lambda h: sum(h <= x < h + width for x in hits))
        start = max(0, start - width // 4)
    window = words[start:start + width]
    out = " ".join(f"**{w}**" if is_hit(w) else w for w in window)
    out = re.sub(r"\*\*\s+\*\*", " ", out)    # merge adjacent highlights
    return ("… " if start > 0 else "") + out + (" …" if start + width < len(words) else "")


def split_query(query: str) -> tuple[str, str]:
    """Ranked mode: (free text to score, Boolean filter query or '').

    'anova lab course:"data analysis" -logistic' ->
        ('anova lab', 'course:"data analysis" NOT logistic')
    AND/OR/parentheses carry no meaning for ranking and are dropped.
    """
    text, filters = [], []
    toks = boolean.lex(query)
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.kind == "FIELD":
            filters.append(f'{t.field}:"{t.value}"')
        elif t.kind == "OP" and t.value == "NOT" and i + 1 < len(toks) and toks[i + 1].kind in ("WORD", "PHRASE"):
            nxt = toks[i + 1]
            filters.append(f'NOT "{nxt.value}"')
            i += 1
        elif t.kind in ("WORD", "PHRASE"):
            text.append(t.value)
        i += 1
    return " ".join(text), " ".join(filters)


def _hit(index: LexicalIndex, rank: int, d: int, c: int, terms: set[str], score: float | None,
         body: float = 0.0, meta: float = 0.0, snippets: bool = True) -> Hit:
    if c < 0:
        c = int(first_chunk_of_docs(index)[d])
    cid = index.chunk_ids[c] if c >= 0 else None
    return Hit(rank=rank, doc=index.docs[d], score=score, chunk_id=cid,
               units=index.units(c) if c >= 0 else None,
               snippet=make_snippet(chunk_text(cid), terms, index.analyzer) if cid and snippets else "",
               doc_no=d, chunk_no=c, body_score=body, meta_score=meta)


def _boolean(index: LexicalIndex, query: str, k: int, snippets: bool = True) -> SearchResponse:
    result = boolean.search(index, query)
    # Boolean retrieval is unranked: present matches grouped by course, then title
    docs = sorted(result.docs, key=lambda d: (index.docs[d]["course_title"] or "", index.docs[d]["title"] or ""))
    hits = []
    for rank, d in enumerate(docs[:k], start=1):
        best = boolean.matching_chunks(index, d, result.terms, result.phrase_chunks) if snippets else []
        hits.append(_hit(index, rank, d, best[0][0] if best else -1, result.terms, None, snippets=snippets))
    return SearchResponse(query, "boolean", len(result.docs), hits, result.ignored)


def max_passage(index: LexicalIndex, chunk_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MaxP aggregation: (each document's best passage score, that passage's number or -1)."""
    n_docs = len(index.docs)
    body = np.zeros(n_docs)
    best = np.full(n_docs, -1, dtype=np.int64)
    hit = np.nonzero(chunk_scores > 0)[0]
    if len(hit):
        order = hit[np.argsort(-chunk_scores[hit], kind="stable")]
        docs, first = np.unique(as_np(index.chunk_doc)[order], return_index=True)
        best[docs] = order[first]
        body[docs] = chunk_scores[order[first]]
    return body, best


def rank_documents(index: LexicalIndex, qtf: Counter, method: str, meta_weight: float | None = None,
                   **params) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Lexical: score every document -> (total, best passage score, meta score, best passage number)."""
    body_scorer, meta_scorer = get_scorers(index, method, **params)
    body, best = max_passage(index, body_scorer.score(qtf))
    meta = meta_scorer.score(qtf)
    w = META_WEIGHT[method] if meta_weight is None else meta_weight
    return body + w * meta, body, meta, best


def dense_documents(index: LexicalIndex, text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dense: a document scores max(best passage similarity, title-card similarity)."""
    chunk_scores, meta = get_dense().scores(text)
    body, best = max_passage(index, chunk_scores)
    meta = np.where(body > 0, np.maximum(meta, 0.0), 0.0)   # title cards only count for retrieved documents
    return np.maximum(body, meta), body, meta, best


def _ranks(scores: np.ndarray, depth: int = FUSION_DEPTH) -> np.ndarray:
    """1-based rank of each document among the positive scores (0 = not ranked)."""
    ranks = np.zeros(len(scores), dtype=np.int64)
    pos = np.nonzero(scores > 0)[0]
    order = pos[np.argsort(-scores[pos], kind="stable")][:depth]
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks


def hybrid_documents(index: LexicalIndex, text: str, qtf: Counter):
    """Reciprocal Rank Fusion: score = sum over rankings of 1 / (RRF_K + rank).

    RRF uses ranks only, so BM25's unbounded scores and cosine similarities
    never have to be put on a common scale."""
    bm_total, _, _, bm_best = rank_documents(index, qtf, "bm25") if qtf else (
        np.zeros(len(index.docs)), None, None, np.full(len(index.docs), -1, dtype=np.int64))
    de_total, _, _, de_best = dense_documents(index, text)
    r_bm, r_de = _ranks(bm_total), _ranks(de_total)
    fused = np.where(r_bm > 0, 1.0 / (RRF_K + r_bm), 0.0) + np.where(r_de > 0, 1.0 / (RRF_K + r_de), 0.0)
    best = np.where(bm_best >= 0, bm_best, de_best)        # snippet: lexical passage if there is one
    return fused, bm_total, de_total, best, r_bm, r_de, de_best


def _and(*queries: str) -> str:
    """Conjunction of Boolean queries, skipping empty ones."""
    parts = [q for q in queries if q and q.strip()]
    return " AND ".join(f"({q})" for q in parts) if len(parts) > 1 else (parts[0] if parts else "")


def _ranked(index: LexicalIndex, query: str, method: str, k: int, extra_filters: str = "",
            snippets: bool = True, **params) -> SearchResponse:
    text, filters = split_query(query)
    filters = _and(filters, extra_filters)
    qtf = Counter(index.analyzer.terms(text))
    # dense methods can still use a query made of common words ("how to ..."); lexical ones can't
    if not qtf and not (method in NEURAL and text.strip()):
        if filters:   # filters only: nothing to score, fall back to the unranked set
            res = _boolean(index, filters, k, snippets)
            res.method, res.query = method, query
            return res
        return SearchResponse(query, method, 0, [], [text] if text else [])

    details: dict[int, dict] = {}
    if method in RANKERS:
        total, body, meta, best = rank_documents(index, qtf, method, **params)
    elif method == "dense":
        total, body, meta, best = dense_documents(index, text)
    else:   # hybrid and rerank
        total, body, meta, best, r_bm, r_de, dense_best = hybrid_documents(index, text, qtf)
    if filters:
        allowed = np.zeros(len(index.docs), dtype=bool)
        allowed[boolean.search(index, filters).docs] = True
        total = np.where(allowed, total, 0.0)
    matched = np.nonzero(total > 0)[0]
    order = list(matched[np.argsort(-total[matched], kind="stable")])
    scores = {int(d): float(total[d]) for d in order}
    if method in ("hybrid", "rerank"):
        details = {int(d): {"bm25_rank": int(r_bm[d]) or None, "dense_rank": int(r_de[d]) or None,
                            "hybrid_rank": i} for i, d in enumerate(order, 1)}
    if method == "rerank":
        order, scores = _rerank(index, text, order, best, dense_best, scores, details)

    terms = set(qtf)
    hits = []
    for r, d in enumerate(order[:k], start=1):
        h = _hit(index, r, int(d), int(best[d]), terms, scores[int(d)], float(body[d]), float(meta[d]), snippets)
        h.detail = details.get(int(d), {})
        hits.append(h)
    return SearchResponse(query, method, len(matched), hits, terms=qtf)


def _rerank(index: LexicalIndex, text: str, order: list, best: np.ndarray, dense_best: np.ndarray,
            scores: dict, details: dict) -> tuple[list, dict]:
    """Cross-encoder reorders the top RERANK_DEPTH (after filters); the rest keep the hybrid order.

    Each document is judged on up to two passages, its best BM25 passage and its
    best dense passage, and keeps the higher score: the lexically best passage of
    a notebook is often a code cell, while the explanation sits elsewhere."""
    from cadthub.dense.rerank import RERANK_DEPTH, rerank_scores

    head, tail = order[:RERANK_DEPTH], order[RERANK_DEPTH:]
    first = first_chunk_of_docs(index)
    pairs, owner = [], []
    for d in head:
        chunks = {int(c) for c in (best[d], dense_best[d]) if c >= 0} or ({int(first[d])} if first[d] >= 0 else set())
        for c in sorted(chunks):
            pairs.append((index.docs[d]["title"] or "", chunk_text(index.chunk_ids[c])))
            owner.append(d)
        if not chunks:
            pairs.append((index.docs[d]["title"] or "", ""))
            owner.append(d)
    per_doc: dict[int, float] = {}
    for d, s in zip(owner, rerank_scores(text, pairs)):
        per_doc[int(d)] = max(per_doc.get(int(d), float("-inf")), s)
    ce = [per_doc[int(d)] for d in head]
    ranked_head = [d for _, d in sorted(zip(ce, head), key=lambda x: -x[0])]
    new_scores = dict(scores)
    for d, s in zip(head, ce):
        new_scores[int(d)] = s
        details[int(d)]["cross_encoder"] = s
    return ranked_head + tail, new_scores


def search(query: str, method: str = "bm25", k: int = 20, filters: str = "",
           cfg: AnalyzerConfig = AnalyzerConfig(), snippets: bool = True, **params) -> SearchResponse:
    """filters: extra Boolean filter query ANDed with the query, e.g. from UI
    facets: '(term:Y3 OR term:Y4) AND type:pdf'.
    snippets=False skips snippet building (batch evaluation).
    params go to ranking: meta_weight (title/course boost) and ranker
    parameters (e.g. k1=1.2, b=0.5 for BM25)."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; available: {', '.join(METHODS)}")
    index = get_index(cfg)
    if method == "boolean":
        res = _boolean(index, _and(query, filters), k, snippets)
        res.query = query
        return res
    return _ranked(index, query, method, k, extra_filters=filters, snippets=snippets, **params)


def explain(hit: Hit, response: SearchResponse, cfg: AnalyzerConfig = AnalyzerConfig(), **params) -> dict:
    """Per-term contributions behind a lexical hit (for the report and the app).
    Dense, hybrid and rerank hits carry their evidence in hit.detail instead."""
    if response.method not in RANKERS:
        return {"passage": {}, "meta": {}, "meta_weight": 0.0, "detail": hit.detail}
    index = get_index(cfg)
    body_scorer, meta_scorer = get_scorers(index, response.method, **params)
    return {
        "passage": body_scorer.explain(response.terms, hit.chunk_no) if hit.chunk_no >= 0 else {},
        "meta": meta_scorer.explain(response.terms, hit.doc_no),
        "meta_weight": META_WEIGHT[response.method],
    }
