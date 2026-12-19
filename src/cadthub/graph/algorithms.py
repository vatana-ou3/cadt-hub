"""PageRank and HITS, implemented from scratch (power iteration with numpy).

Both take a node list and directed edges (src, dst); duplicate edges count once.
The tests check the results against networkx.
"""
from __future__ import annotations

import numpy as np


def _index(nodes: list[str], edges: list[tuple[str, str]]):
    pos = {n: i for i, n in enumerate(nodes)}
    pairs = sorted({(pos[s], pos[d]) for s, d in edges if s in pos and d in pos and s != d})
    src = np.array([p[0] for p in pairs], dtype=np.int64)
    dst = np.array([p[1] for p in pairs], dtype=np.int64)
    return pos, src, dst


def pagerank(nodes: list[str], edges: list[tuple[str, str]], damping: float = 0.85,
             tol: float = 1e-12, max_iter: int = 500) -> dict[str, float]:
    """PR(v) = (1-d)/N + d * (sum over u->v of PR(u)/outdeg(u) + dangling mass / N).

    Nodes without out-links ("dangling", e.g. leaf documents) spread their rank
    evenly over all nodes, so total rank stays 1."""
    n = len(nodes)
    if n == 0:
        return {}
    _, src, dst = _index(nodes, edges)
    outdeg = np.bincount(src, minlength=n).astype(float)
    dangling = outdeg == 0
    r = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        share = np.zeros(n)
        np.add.at(share, dst, r[src] / outdeg[src])
        new = (1 - damping) / n + damping * (share + r[dangling].sum() / n)
        if np.abs(new - r).sum() < tol:
            r = new
            break
        r = new
    return dict(zip(nodes, r.tolist()))


def hits(nodes: list[str], edges: list[tuple[str, str]], tol: float = 1e-12,
         max_iter: int = 1000) -> tuple[dict[str, float], dict[str, float]]:
    """Hubs and authorities (Kleinberg): a = A^T h, h = A a, each normalised to sum 1.

    A good hub points to many good authorities; a good authority is pointed to
    by many good hubs."""
    n = len(nodes)
    if n == 0:
        return {}, {}
    _, src, dst = _index(nodes, edges)
    h = np.full(n, 1.0 / n)
    a = np.zeros(n)
    for _ in range(max_iter):
        a = np.zeros(n)
        np.add.at(a, dst, h[src])
        a /= a.sum() or 1.0
        new_h = np.zeros(n)
        np.add.at(new_h, src, a[dst])
        new_h /= new_h.sum() or 1.0
        if np.abs(new_h - h).sum() < tol:
            h = new_h
            break
        h = new_h
    return dict(zip(nodes, h.tolist())), dict(zip(nodes, a.tolist()))
