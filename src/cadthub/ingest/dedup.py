"""Exact and near-duplicate detection.

Exact: sha256 of the raw bytes and of the normalised text.
Near: MinHash signatures over word shingles (implemented here, no datasketch),
compared all-pairs (the corpus is a few hundred documents), with candidates
verified by exact Jaccard on the shingle sets.
"""
from __future__ import annotations

import hashlib
import re
import zlib
from dataclasses import dataclass

import numpy as np

from cadthub import config

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def text_fingerprint(text: str) -> str:
    """sha256 of lower-cased, whitespace-collapsed text."""
    norm = " ".join(_WORD_RE.findall(text.lower()))
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def shingles(text: str, k: int = config.SHINGLE_SIZE) -> set[int]:
    """Set of 32-bit hashes of k-word shingles."""
    words = _WORD_RE.findall(text.lower())
    if len(words) < k:
        return {zlib.crc32(" ".join(words).encode("utf-8"))} if words else set()
    return {zlib.crc32(" ".join(words[i:i + k]).encode("utf-8")) for i in range(len(words) - k + 1)}


class MinHasher:
    """Multiply-add-shift hashing of 32-bit shingle hashes:
    h_i(x) = ((a_i * x + b_i) mod 2^64) >> 32, a universal family (Dietzfelbinger).
    uint64 arithmetic in numpy wraps, which is exactly the mod 2^64.
    Signature = min of each h_i over the document's shingles.
    """

    def __init__(self, num_perm: int = config.MINHASH_PERMS, seed: int = config.MINHASH_SEED):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(0, np.iinfo(np.uint64).max, size=num_perm, dtype=np.uint64,
                              endpoint=True) | np.uint64(1)    # odd multipliers
        self.b = rng.integers(0, np.iinfo(np.uint64).max, size=num_perm, dtype=np.uint64, endpoint=True)

    def signature(self, sh: set[int]) -> np.ndarray:
        sig = np.full(len(self.a), np.iinfo(np.uint64).max, dtype=np.uint64)
        if not sh:
            return sig
        x = np.fromiter(sh, dtype=np.uint64, count=len(sh))
        with np.errstate(over="ignore"):
            for start in range(0, len(x), 4096):  # bounded memory for textbooks
                block = x[start:start + 4096]
                h = (np.outer(self.a, block) + self.b[:, None]) >> np.uint64(32)
                sig = np.minimum(sig, h.min(axis=1))
        return sig


def jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


@dataclass
class DupPair:
    a: str
    b: str
    jaccard: float


def near_duplicates(texts: dict[str, str]) -> list[DupPair]:
    """All pairs with verified Jaccard >= NEAR_DUP_JACCARD, highest first."""
    hasher = MinHasher()
    sh = {d: shingles(t) for d, t in texts.items()}
    ids = [d for d, s in sh.items() if len(s) >= config.MIN_SHINGLES_FOR_NEAR_DUP]
    if len(ids) < 2:
        return []
    sigs = np.stack([hasher.signature(sh[d]) for d in ids])
    pairs: list[DupPair] = []
    for i in range(len(ids)):
        est = (sigs[i + 1:] == sigs[i]).mean(axis=1)
        for j in np.nonzero(est >= config.NEAR_DUP_JACCARD - 0.1)[0]:  # loose estimate, then verify
            other = ids[i + 1 + j]
            jac = jaccard(sh[ids[i]], sh[other])
            if jac >= config.NEAR_DUP_JACCARD:
                pairs.append(DupPair(ids[i], other, round(jac, 4)))
    return sorted(pairs, key=lambda p: -p.jaccard)
