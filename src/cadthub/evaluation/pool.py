"""Pooling: the documents to judge for each query.

Pool = union of the top POOL_DEPTH documents of every pooled run plus the
complete Boolean result set (set-based P/R/F1 needs every Boolean match
judged). Each pool row carries what an assessor needs: title, course, type
and the passage that best matches the query.
"""
from __future__ import annotations

import json
from collections import Counter

from cadthub.evaluation.qrels import POOL, load_queries
from cadthub.index.text import AnalyzerConfig
from cadthub.search import get_index, make_snippet, chunk_text, rank_documents, search, first_chunk_of_docs

POOL_DEPTH = 10
POOL_RUNS = [  # (run name, method, analyzer config)
    ("bm25", "bm25", AnalyzerConfig()),
    ("tfidf", "tfidf", AnalyzerConfig()),
    *[(f"bm25-{c.key}", "bm25", c) for c in
      (AnalyzerConfig(stem=False), AnalyzerConfig(stopwords=False), AnalyzerConfig(stem=False, stopwords=False),
       AnalyzerConfig(acronyms=False))],
    ("tfidf-stem1-stop1-acr0", "tfidf", AnalyzerConfig(acronyms=False)),
]
NEURAL_POOL_RUNS = [("dense", "dense", AnalyzerConfig()), ("hybrid", "hybrid", AnalyzerConfig()),
                    ("rerank", "rerank", AnalyzerConfig())]


def pool_runs() -> list[tuple[str, str, AnalyzerConfig]]:
    """Lexical runs always; dense runs once the embedding index exists (Phase 7)."""
    from cadthub.ui import available_methods

    return POOL_RUNS + (NEURAL_POOL_RUNS if "dense" in available_methods() else [])
BOOLEAN_CAP = 60          # judge at most this many Boolean matches per query (none exceed it today)


def build_pool(extra_runs: dict[str, dict[str, list[str]]] | None = None) -> list[dict]:
    """extra_runs: {run name: {qid: ranked doc_ids}}, e.g. dense runs added in Phase 7."""
    index = get_index()
    rows = []
    for q in load_queries():
        sources: dict[str, list[str]] = {}
        for name, method, cfg in pool_runs():
            for h in search(q["query"], method=method, k=POOL_DEPTH, cfg=cfg, snippets=False).hits:
                sources.setdefault(h.doc["doc_id"], []).append(name)
        for h in search(q["query"], method="boolean", k=BOOLEAN_CAP).hits:
            sources.setdefault(h.doc["doc_id"], []).append("boolean")
        for name, run in (extra_runs or {}).items():
            for doc_id in run.get(q["qid"], [])[:POOL_DEPTH]:
                sources.setdefault(doc_id, []).append(name)

        # best passage per document for the assessor (BM25 MaxP passage)
        qtf = Counter(index.analyzer.terms(q["query"]))
        _, _, _, best = rank_documents(index, qtf, "bm25")
        first = first_chunk_of_docs(index)
        doc_no = {d["doc_id"]: i for i, d in enumerate(index.docs)}
        for doc_id, runs in sources.items():
            d = index.docs[doc_no[doc_id]]
            c = int(best[doc_no[doc_id]]) if best[doc_no[doc_id]] >= 0 else int(first[doc_no[doc_id]])
            rows.append({
                "qid": q["qid"], "query": q["query"], "doc_id": doc_id, "title": d["title"],
                "course": d["course_title"], "file_type": d["file_type"], "runs": runs,
                "snippet": make_snippet(chunk_text(index.chunk_ids[c]), set(qtf), index.analyzer, width=60)
                if c >= 0 else "",
            })
    return rows


def unjudged(rows: list[dict], qrels: dict[str, dict[str, int]]) -> list[dict]:
    """Pool rows that still need a judgment (e.g. after adding runs or changing the analyzer)."""
    return [r for r in rows if r["doc_id"] not in qrels.get(r["qid"], {})]


def write_pool(rows: list[dict], path=POOL) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_pool(path=POOL) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]
