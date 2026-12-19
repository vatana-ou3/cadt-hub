"""TF-IDF vector space model with cosine similarity (SMART ltc.ltc).

  w(t, d) = (1 + ln tf) * ln(N / df)        documents and the query alike
  cos(q, d) = sum_t w(t,q) w(t,d) / (|q| |d|)

Document vector norms are precomputed once over the whole vocabulary, so a
query only touches the postings of its own terms (term-at-a-time scoring).
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from cadthub.index.inverted_index import FieldIndex, Postings
from cadthub.rank import as_np


class TfIdf:
    name = "tfidf"

    def __init__(self, fi: FieldIndex):
        self.fi = fi
        self.n = fi.n
        norms_sq = np.zeros(self.n)
        for p in fi.postings.values():
            norms_sq[as_np(p.ids)] += self._weights(p) ** 2     # ids are unique within a list
        self.norms = np.sqrt(norms_sq)
        self.norms[self.norms == 0] = 1.0

    def idf(self, df: int) -> float:
        return math.log(self.n / df) if df else 0.0

    def _weights(self, p: Postings) -> np.ndarray:
        return (1.0 + np.log(as_np(p.tfs))) * self.idf(p.df)

    def query_weights(self, qtf: Counter) -> dict[str, float]:
        return {t: (1.0 + math.log(c)) * self.idf(self.fi.df(t)) for t, c in qtf.items() if self.fi.df(t)}

    def score(self, qtf: Counter) -> np.ndarray:
        scores = np.zeros(self.n)
        qw = self.query_weights(qtf)
        qnorm = math.sqrt(sum(w * w for w in qw.values()))
        if qnorm == 0:
            return scores
        for t, w in qw.items():
            p = self.fi.postings[t]
            scores[as_np(p.ids)] += w * self._weights(p)
        return scores / (self.norms * qnorm)

    def explain(self, qtf: Counter, item: int) -> dict[str, float]:
        """Contribution of each query term to cos(q, item)."""
        qw = self.query_weights(qtf)
        qnorm = math.sqrt(sum(w * w for w in qw.values())) or 1.0
        out = {}
        for t, w in qw.items():
            p = self.fi.postings[t]
            k = np.searchsorted(as_np(p.ids), item)
            if k < p.df and p.ids[k] == item:
                out[t] = w * (1.0 + math.log(p.tfs[k])) * self.idf(p.df) / (self.norms[item] * qnorm)
        return out
