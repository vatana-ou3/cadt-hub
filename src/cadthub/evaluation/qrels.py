"""Relevance judgments (qrels) and the query set.

eval/qrels.tsv is tab-separated with a header:
    qid  doc_id  rel  assessor
rel: 0 = not relevant, 1 = partially relevant, 2 = highly relevant
(see eval/GUIDELINES.md). Unjudged documents count as not relevant.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from cadthub import config

EVAL_DIR = config.ROOT / "eval"
QUERIES = EVAL_DIR / "queries.jsonl"
QRELS = EVAL_DIR / "qrels.tsv"
POOL = EVAL_DIR / "pool.jsonl"

Qrels = dict[str, dict[str, int]]          # qid -> doc_id -> rel


def load_queries(path: Path = QUERIES) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_qrels(path: Path = QRELS, with_assessor: bool = False):
    qrels: Qrels = {}
    assessors: dict[tuple[str, str], str] = {}
    if not path.is_file():
        return (qrels, assessors) if with_assessor else qrels
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels.setdefault(row["qid"], {})[row["doc_id"]] = int(row["rel"])
            assessors[(row["qid"], row["doc_id"])] = row.get("assessor", "")
    return (qrels, assessors) if with_assessor else qrels


def save_qrels(qrels: Qrels, assessors: dict[tuple[str, str], str], path: Path = QRELS) -> None:
    """Write sorted by query then document, so diffs of hand edits stay readable."""
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["qid", "doc_id", "rel", "assessor"])
        for qid in sorted(qrels):
            for doc_id in sorted(qrels[qid]):
                w.writerow([qid, doc_id, qrels[qid][doc_id], assessors.get((qid, doc_id), "")])


def set_judgment(qid: str, doc_id: str, rel: int, assessor: str, path: Path = QRELS,
                 log: Path | None = None) -> None:
    """Set one label and append the change (with the previous label) to the
    judgment log, which is what inter-assessor agreement is computed from."""
    if rel not in (0, 1, 2):
        raise ValueError("rel must be 0, 1 or 2")
    qrels, assessors = load_qrels(path, with_assessor=True)
    previous = qrels.get(qid, {}).get(doc_id)
    log = log or path.with_name("judgment_log.tsv")
    new_log = not log.is_file()
    with log.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        if new_log:
            w.writerow(["time", "qid", "doc_id", "previous_rel", "previous_assessor", "rel", "assessor"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), qid, doc_id,
                    "" if previous is None else previous, assessors.get((qid, doc_id), ""), rel, assessor])
    qrels.setdefault(qid, {})[doc_id] = rel
    assessors[(qid, doc_id)] = assessor
    save_qrels(qrels, assessors, path)


def agreement_pairs(log: Path = EVAL_DIR / "judgment_log.tsv", first: str = "claude") -> list[tuple[int, int]]:
    """(first assessor's label, reviewer's label) for every pair a human reviewed.
    A reviewer saving the same grade counts as agreement; the latest review wins."""
    if not log.is_file():
        return []
    latest: dict[tuple[str, str], tuple[int, int]] = {}
    with log.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["previous_assessor"] == first and row["assessor"] != first and row["previous_rel"] != "":
                latest[(row["qid"], row["doc_id"])] = (int(row["previous_rel"]), int(row["rel"]))
            elif row["assessor"] != first and (row["qid"], row["doc_id"]) in latest:
                # a second human edit keeps the original first-assessor label
                latest[(row["qid"], row["doc_id"])] = (latest[(row["qid"], row["doc_id"])][0], int(row["rel"]))
    return list(latest.values())


def cohen_kappa(pairs: list[tuple[int, int]], labels=(0, 1, 2)) -> float | None:
    """Cohen's kappa: agreement beyond chance between two assessors."""
    n = len(pairs)
    if n == 0:
        return None
    observed = sum(a == b for a, b in pairs) / n
    expected = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in labels)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)
