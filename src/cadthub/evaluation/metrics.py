"""Retrieval effectiveness metrics, implemented from scratch.

Conventions (same as trec_eval / ir_measures, which the tests check against):
  - a document is relevant for binary metrics when rel >= 1
  - unjudged documents count as not relevant
  - nDCG uses linear gains (gain = rel) and log2(rank + 1) discounts
  - R@k and AP divide by the number of relevant documents in the qrels
"""
from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable, Sequence

Run = Sequence[str]                 # ranked doc ids, best first
Rels = dict[str, int]               # doc id -> graded relevance


def _relevant(rels: Rels) -> set[str]:
    return {d for d, r in rels.items() if r >= 1}


def precision_at(run: Run, rels: Rels, k: int) -> float:
    return sum(1 for d in run[:k] if rels.get(d, 0) >= 1) / k


def recall_at(run: Run, rels: Rels, k: int) -> float:
    relevant = _relevant(rels)
    if not relevant:
        return 0.0
    return sum(1 for d in run[:k] if d in relevant) / len(relevant)


def f1_at(run: Run, rels: Rels, k: int) -> float:
    p, r = precision_at(run, rels, k), recall_at(run, rels, k)
    return 2 * p * r / (p + r) if p + r else 0.0


def average_precision(run: Run, rels: Rels, k: int = 100) -> float:
    relevant = _relevant(rels)
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for i, d in enumerate(run[:k], start=1):
        if d in relevant:
            hits += 1
            total += hits / i
    return total / len(relevant)


def reciprocal_rank(run: Run, rels: Rels, k: int = 10) -> float:
    for i, d in enumerate(run[:k], start=1):
        if rels.get(d, 0) >= 1:
            return 1.0 / i
    return 0.0


def dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(i + 1) for i, g in enumerate(gains, start=1))


def ndcg_at(run: Run, rels: Rels, k: int = 10) -> float:
    ideal = dcg(sorted((r for r in rels.values() if r > 0), reverse=True)[:k])
    if ideal == 0:
        return 0.0
    return dcg([rels.get(d, 0) for d in run[:k]]) / ideal


def judged_at(run: Run, rels: Rels, k: int = 10) -> float:
    """Share of the top k that has a judgment: low values mean the scores are unreliable."""
    top = run[:k]
    return sum(1 for d in top if d in rels) / len(top) if top else 1.0


def set_scores(retrieved: set[str], rels: Rels) -> tuple[float, float, float]:
    """Unranked (Boolean) precision, recall and F1 of a result set."""
    relevant = _relevant(rels)
    tp = len(retrieved & relevant)
    p = tp / len(retrieved) if retrieved else 0.0
    r = tp / len(relevant) if relevant else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


# name -> function(run, rels); the order here is the column order in reports
RANKED_METRICS: dict[str, Callable[[Run, Rels], float]] = {
    "P@5": lambda run, rels: precision_at(run, rels, 5),
    "P@10": lambda run, rels: precision_at(run, rels, 10),
    "R@10": lambda run, rels: recall_at(run, rels, 10),
    "F1@10": lambda run, rels: f1_at(run, rels, 10),
    "MRR@10": lambda run, rels: reciprocal_rank(run, rels, 10),
    "MAP": lambda run, rels: average_precision(run, rels, 100),
    "nDCG@10": lambda run, rels: ndcg_at(run, rels, 10),
    "judged@10": lambda run, rels: judged_at(run, rels, 10),
}


def evaluate_run(runs: dict[str, Run], qrels: dict[str, Rels]) -> dict[str, dict[str, float]]:
    """Per-query scores: {qid: {metric: value}} over the queries that have judgments."""
    return {qid: {m: f(runs.get(qid, []), rels) for m, f in RANKED_METRICS.items()}
            for qid, rels in qrels.items()}


def mean_scores(per_query: dict[str, dict[str, float]]) -> dict[str, float]:
    metrics = next(iter(per_query.values())).keys()
    return {m: statistics.mean(q[m] for q in per_query.values()) for m in metrics}


def randomization_test(a: Sequence[float], b: Sequence[float], trials: int = 10_000, seed: int = 7) -> float:
    """Two-sided paired randomization (permutation) test on per-query scores.

    Under the null hypothesis the system labels are exchangeable for each
    query, so we flip the sign of each per-query difference at random and see
    how often the mean difference is at least as extreme as observed."""
    diffs = [x - y for x, y in zip(a, b)]
    observed = abs(sum(diffs))
    rng = random.Random(seed)
    extreme = sum(1 for _ in range(trials)
                  if abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12)
    return (extreme + 1) / (trials + 1)
