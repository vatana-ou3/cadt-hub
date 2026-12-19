"""Okapi BM25.

  score(q, d) = sum_t qtf(t) * idf(t) * tf (k1 + 1) / (tf + k1 (1 - b + b |d| / avgdl))

idf variants:
  lucene     ln(1 + (N - df + 0.5) / (df + 0.5))   default: never negative
  robertson  ln((N - df + 0.5) / (df + 0.5))       classic; negative when df > N/2
             (used to cross-check against the rank_bm25 library in the tests)

Unlike cosine TF-IDF, tf saturates (k1) and length normalisation is tunable
(b), so long passages and repeated terms are not over-rewarded.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from cadthub.index.inverted_index import FieldIndex
from cadthub.rank import as_np

K1 = 1.5
B = 0.75


class BM25:
    name = "bm25"

    def __init__(self, fi: FieldIndex, k1: float = K1, b: float = B, idf_variant: str = "lucene"):
        if idf_variant not in ("lucene", "robertson"):
            raise ValueError(f"unknown idf variant {idf_variant!r}")
        self.fi, self.k1, self.b, self.idf_variant = fi, k1, b, idf_variant
        self.n = fi.n
        lengths = as_np(fi.lengths).astype(float)
        avgdl = lengths.mean() if len(lengths) else 1.0
        self.len_norm = k1 * (1.0 - b + b * lengths / (avgdl or 1.0))

    def idf(self, df: int) -> float:
        ratio = (self.n - df + 0.5) / (df + 0.5)
        return math.log(1.0 + ratio) if self.idf_variant == "lucene" else math.log(ratio)

    def score(self, qtf: Counter) -> np.ndarray:
        scores = np.zeros(self.n)
        for t, c in qtf.items():
            p = self.fi.postings.get(t)
            if p is None:
                continue
            ids = as_np(p.ids)
            tf = as_np(p.tfs).astype(float)
            scores[ids] += c * self.idf(p.df) * tf * (self.k1 + 1.0) / (tf + self.len_norm[ids])
        return scores

    def explain(self, qtf: Counter, item: int) -> dict[str, float]:
        """Contribution of each query term to score(q, item)."""
        out = {}
        for t, c in qtf.items():
            p = self.fi.postings.get(t)
            if p is None:
                continue
            k = np.searchsorted(as_np(p.ids), item)
            if k < p.df and p.ids[k] == item:
                tf = p.tfs[k]
                out[t] = c * self.idf(p.df) * tf * (self.k1 + 1.0) / (tf + self.len_norm[item])
        return out
