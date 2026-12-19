"""Phase 3: ranked retrieval (TF-IDF cosine, BM25) over a FieldIndex.

Every scorer works on any FieldIndex (passages or document metadata), takes
the query as a Counter of analysed terms and returns one score per item.
"""
from __future__ import annotations

from array import array
from collections import Counter

import numpy as np

from cadthub.index.text import Analyzer


def as_np(a: array) -> np.ndarray:
    """Zero-copy numpy view of an array('I')."""
    return np.frombuffer(a, dtype=np.dtype(f"u{a.itemsize}"))


def query_tf(analyzer: Analyzer, text: str) -> Counter:
    return Counter(analyzer.terms(text))
