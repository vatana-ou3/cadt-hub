"""Single search entry point for the CLI, the app and the evaluation.

    search(query, method="boolean", k=20) -> SearchResponse

New methods (tfidf, bm25, dense, hybrid, ...) plug in here, so every caller
and every experiment goes through exactly the same pipeline.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from cadthub import config
from cadthub.index import boolean
from cadthub.index.inverted_index import LexicalIndex
from cadthub.index.text import Analyzer, AnalyzerConfig

METHODS = ("boolean",)
SNIPPET_WORDS = 36


@dataclass
class Hit:
    rank: int
    doc: dict                          # DOC_FIELDS of the document
    score: float | None                # None for unranked (Boolean) results
    chunk_id: str | None               # best-matching passage
    units: tuple[int, int] | None      # page/slide range of that passage
    snippet: str = ""


@dataclass
class SearchResponse:
    query: str
    method: str
    total: int                         # number of matching documents
    hits: list[Hit] = field(default_factory=list)
    ignored: list[str] = field(default_factory=list)


@lru_cache(maxsize=4)
def get_index(cfg: AnalyzerConfig = AnalyzerConfig()) -> LexicalIndex:
    return LexicalIndex.load(cfg)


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


def search(query: str, method: str = "boolean", k: int = 20,
           cfg: AnalyzerConfig = AnalyzerConfig()) -> SearchResponse:
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; available: {', '.join(METHODS)}")
    index = get_index(cfg)
    result = boolean.search(index, query)
    # Boolean retrieval is unranked: present matches grouped by course, then title
    docs = sorted(result.docs, key=lambda d: (index.docs[d]["course_title"] or "", index.docs[d]["title"] or ""))
    hits = []
    for rank, d in enumerate(docs[:k], start=1):
        best = boolean.matching_chunks(index, d, result.terms, result.phrase_chunks)
        if best:
            c = best[0][0]
        else:   # matched on title/course/filters only: show the document's first passage
            c = next((i for i, doc in enumerate(index.chunk_doc) if doc == d), None)
        cid = index.chunk_ids[c] if c is not None else None
        hits.append(Hit(
            rank=rank, doc=index.docs[d], score=None, chunk_id=cid,
            units=index.units(c) if c is not None else None,
            snippet=make_snippet(chunk_text(cid), result.terms, index.analyzer) if cid else "",
        ))
    return SearchResponse(query, method, len(result.docs), hits, result.ignored)
