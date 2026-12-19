"""Split documents into overlapping word-window passages.

Windows may span several pages/slides (slides are often only a few words),
so each chunk records the first and last unit it covers.
"""
from __future__ import annotations

from cadthub import config


def chunk_units(units: list[dict], size: int = config.CHUNK_WORDS,
                overlap: int = config.CHUNK_OVERLAP) -> list[dict]:
    """units: [{'n': int, 'text': str}] -> [{'ord', 'unit_start', 'unit_end', 'n_words', 'text'}]."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")
    words: list[str] = []
    unit_of: list[int] = []
    for u in units:
        w = u["text"].split()
        words.extend(w)
        unit_of.extend([u["n"]] * len(w))
    chunks: list[dict] = []
    step = size - overlap
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        chunks.append({
            "ord": len(chunks),
            "unit_start": unit_of[start],
            "unit_end": unit_of[end - 1],
            "n_words": end - start,
            "text": " ".join(words[start:end]),
        })
        if end == len(words):
            break
        start += step
    return chunks
