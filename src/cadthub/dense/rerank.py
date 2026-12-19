"""Cross-encoder reranking of the top candidates.

Unlike the bi-encoder used for dense search (query and passage embedded
separately), a cross-encoder reads the query and the passage together, so it
can judge whether the passage actually answers the query. It's too slow for
the whole collection, so it only reorders the first RERANK_DEPTH results.
"""
from __future__ import annotations

import os
from functools import lru_cache

RERANK_MODEL = os.environ.get("CADTHUB_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANK_DEPTH = 30
MAX_CHARS = 1500           # title + start of the best passage


@lru_cache(maxsize=1)
def load_reranker(model: str = RERANK_MODEL):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model, device="cpu", max_length=384)


def rerank_scores(query: str, candidates: list[tuple[str, str]], model: str = RERANK_MODEL) -> list[float]:
    """candidates: (title, passage text). Returns one relevance score per candidate (higher = better)."""
    if not candidates:
        return []
    pairs = [(query, f"{title}\n{text}"[:MAX_CHARS]) for title, text in candidates]
    return [float(s) for s in load_reranker(model).predict(pairs, batch_size=16, show_progress_bar=False)]
