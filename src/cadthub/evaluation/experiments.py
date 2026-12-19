"""Phase 5 experiments: every system on the same queries and qrels.

  main       Boolean (set) vs TF-IDF vs BM25, with a paired randomization test
  ablations  analyzer steps (stemming, stop-words, acronym joining) and the
             title/course boost, one change at a time from the BM25 default
  tuning     BM25 k1, b and title weight, chosen by 2-fold cross-validation
             (tuned on half the queries, scored on the other half)
  breakdown  per query type, per query, pool diagnostics
Results go to eval/results/ (CSV + PNG) and are rendered by report.py.
"""
from __future__ import annotations

import csv
import itertools
import json
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from cadthub.evaluation import metrics as M
from cadthub.evaluation.pool import load_pool
from cadthub.evaluation.qrels import EVAL_DIR, load_qrels, load_queries
from cadthub.index.text import AnalyzerConfig
from cadthub.search import META_WEIGHT, search

RESULTS = EVAL_DIR / "results"
DEPTH = 100
GRID = {"k1": (0.6, 0.9, 1.2, 1.5, 2.0), "b": (0.3, 0.5, 0.75, 0.9), "meta_weight": (0.25, 0.5, 1.0)}
KEY = "nDCG@10"           # the metric used for tuning and significance


@dataclass
class System:
    name: str
    method: str
    cfg: AnalyzerConfig = field(default_factory=AnalyzerConfig)
    params: dict = field(default_factory=dict)
    group: str = "main"
    note: str = ""


def ranked_run(queries: list[dict], s: System) -> dict[str, list[str]]:
    return {q["qid"]: [h.doc["doc_id"] for h in
                       search(q["query"], s.method, k=DEPTH, cfg=s.cfg, snippets=False, **s.params).hits]
            for q in queries}


def boolean_sets(queries: list[dict]) -> dict[str, set[str]]:
    return {q["qid"]: {h.doc["doc_id"] for h in search(q["query"], "boolean", k=10_000, snippets=False).hits}
            for q in queries}


PRE_REGISTERED = 0.5   # title weight fixed before any evaluation; the main comparison uses it

SYSTEMS = [
    System("TF-IDF", "tfidf", params={"meta_weight": PRE_REGISTERED}, note="ltc cosine, MaxP + 0.5 × title"),
    System("BM25", "bm25", params={"meta_weight": PRE_REGISTERED}, note="k1 1.5, b 0.75, MaxP + 0.5 × title"),
    # ablations: one change at a time from the BM25 default
    *[System(name, "bm25", cfg, params={"meta_weight": PRE_REGISTERED}, group="analyzer") for name, cfg in (
        ("no stemming", AnalyzerConfig(stem=False)),
        ("keep stop-words", AnalyzerConfig(stopwords=False)),
        ("no stemming, keep stop-words", AnalyzerConfig(stem=False, stopwords=False)),
        ("no acronym joining (a/b ≠ ab)", AnalyzerConfig(acronyms=False)))],
    *[System(f"title weight {w}", "bm25", params={"meta_weight": w}, group="title boost")
      for w in (0.0, 0.25, 1.0, 2.0)],
    System("TF-IDF, title weight 0", "tfidf", params={"meta_weight": 0.0}, group="title boost"),
    System("TF-IDF, title weight 1.0", "tfidf", params={"meta_weight": 1.0}, group="title boost"),
]
# Phase 7: compared with BM25 as the app runs it (title weight 1.0), which hybrid fuses with
NEURAL_BASE = "BM25 (app: title weight 1.0)"
NEURAL_SYSTEMS = [
    System(NEURAL_BASE, "bm25", params={"meta_weight": 1.0}, group="neural", note="lexical baseline"),
    System("Dense", "dense", group="neural", note="bge-small-en-v1.5, MaxP over passages + title card"),
    System("Hybrid (RRF)", "hybrid", group="neural", note="BM25 + dense, reciprocal rank fusion k=60"),
    System("Hybrid + rerank", "rerank", group="neural", note="cross-encoder ms-marco-MiniLM-L-6 on the top 30"),
]


def systems() -> list[System]:
    from cadthub.ui import available_methods

    return SYSTEMS + (NEURAL_SYSTEMS if "dense" in available_methods() else [])


def cross_validate(queries: list[dict], qrels) -> dict:
    """2-fold CV over the BM25 grid: folds are alternating queries."""
    combos = [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]
    scores = {}          # combo index -> {qid: nDCG@10}
    for i, params in enumerate(combos):
        per_q = M.evaluate_run(ranked_run(queries, System("grid", "bm25", params=params)), qrels)
        scores[i] = {q: v[KEY] for q, v in per_q.items()}
    qids = [q["qid"] for q in queries]
    folds = [qids[0::2], qids[1::2]]
    mean = lambda i, qs: statistics.mean(scores[i][q] for q in qs)
    outcome = []
    for k, test in enumerate(folds):
        train = folds[1 - k]
        best = max(scores, key=lambda i: (mean(i, train), -i))
        outcome.append({"fold": k + 1, "params": combos[best], "train": mean(best, train),
                        "test": mean(best, test), "test_default": None})
    overall_best = max(scores, key=lambda i: (mean(i, qids), -i))
    default = next(i for i, c in enumerate(combos) if c == {"k1": 1.5, "b": 0.75, "meta_weight": 0.5})
    for o, test in zip(outcome, folds):
        o["test_default"] = mean(default, test)
    return {
        "folds": outcome,
        "cv_tuned": statistics.mean(o["test"] for o in outcome),
        "cv_default": statistics.mean(o["test_default"] for o in outcome),
        "best_all": {"params": combos[overall_best], KEY: mean(overall_best, qids)},
        "grid": [{**c, KEY: mean(i, qids)} for i, c in enumerate(combos)],
    }


def pool_stats(qrels) -> dict:
    rows = load_pool()
    rel = lambda r: qrels.get(r["qid"], {}).get(r["doc_id"], 0) >= 1
    unique = Counter(r["runs"][0] for r in rows if rel(r) and len(set(r["runs"])) == 1)
    return {
        "pool_rows": len(rows),
        "judged": sum(len(v) for v in qrels.values()),
        "grades": dict(sorted(Counter(r for v in qrels.values() for r in v.values()).items())),
        "relevant_per_query": sorted(sum(r >= 1 for r in v.values()) for v in qrels.values()),
        "unique_relevant_by_run": dict(unique),
    }


def run_all(cv: bool = True) -> dict:
    queries, qrels = load_queries(), load_qrels()
    queries = [q for q in queries if q["qid"] in qrels]
    out = {"queries": queries, "systems": [], "per_query": {}, "means": {}, "latency_ms": {}}
    runs = {}
    for s in systems():
        t0 = time.perf_counter()
        runs[s.name] = ranked_run(queries, s)
        out["latency_ms"][s.name] = 1000 * (time.perf_counter() - t0) / len(queries)
        out["per_query"][s.name] = M.evaluate_run(runs[s.name], qrels)
        out["means"][s.name] = M.mean_scores(out["per_query"][s.name])
        out["systems"].append({"name": s.name, "group": s.group, "note": s.note, "method": s.method,
                               "analyzer": s.cfg.key, "params": s.params})
    # Boolean: unranked, so set-based precision / recall / F1 over the whole result set
    sets = boolean_sets(queries)
    out["boolean"] = {q: dict(zip(("P", "R", "F1", "size"), (*M.set_scores(sets[q], qrels[q]), len(sets[q]))))
                      for q in qrels}
    out["boolean_mean"] = {m: statistics.mean(v[m] for v in out["boolean"].values()) for m in ("P", "R", "F1", "size")}
    # BM25 top-k *as a set* at Boolean's result size, for a like-for-like comparison
    bm = runs["BM25"]
    out["bm25_at_boolean_size"] = {m: statistics.mean(
        dict(zip(("P", "R", "F1"), M.set_scores(set(bm[q][:max(1, len(sets[q]))]), qrels[q])))[m] for q in qrels)
        for m in ("P", "R", "F1")}

    ids = [q["qid"] for q in queries]
    out["significance"] = {
        m: M.randomization_test([out["per_query"]["BM25"][q][m] for q in ids],
                                [out["per_query"]["TF-IDF"][q][m] for q in ids])
        for m in ("nDCG@10", "MAP", "P@10", "MRR@10")}
    neural = [s.name for s in systems() if s.group == "neural" and s.name != NEURAL_BASE]
    if neural:
        base = [out["per_query"][NEURAL_BASE][q][KEY] for q in ids]
        out["neural_significance"] = {
            name: {m: M.randomization_test([out["per_query"][name][q][m] for q in ids],
                                           [out["per_query"][NEURAL_BASE][q][m] for q in ids])
                   for m in ("nDCG@10", "MAP")} for name in neural}
        out["neural_wins"] = {name: (sum(out["per_query"][name][q][KEY] > b + 1e-9 for q, b in zip(ids, base)),
                                     sum(out["per_query"][name][q][KEY] < b - 1e-9 for q, b in zip(ids, base)))
                              for name in neural}
    type_systems = ["TF-IDF", "BM25"] + ([NEURAL_BASE] + neural if neural else [])
    out["by_type"] = {}
    for qtype in sorted({q["type"] for q in queries}):
        qs = [q["qid"] for q in queries if q["type"] == qtype]
        out["by_type"][qtype] = {"n": len(qs), **{
            name: statistics.mean(out["per_query"][name][q][KEY] for q in qs) for name in type_systems},
            "Boolean F1": statistics.mean(out["boolean"][q]["F1"] for q in qs)}
    out["runs_top10"] = {name: {q: r[:10] for q, r in run.items()} for name, run in runs.items()
                         if name in ("TF-IDF", "BM25", NEURAL_BASE, *neural)}
    out["pool"] = pool_stats(qrels)
    if cv:
        out["tuning"] = cross_validate(queries, qrels)
    return out


# --- outputs -----------------------------------------------------------------------

def write_csvs(res: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    metrics = list(M.RANKED_METRICS)
    with (RESULTS / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "group", *metrics])
        for s in res["systems"]:
            w.writerow([s["name"], s["group"], *(f"{res['means'][s['name']][m]:.4f}" for m in metrics)])
        b = res["boolean_mean"]
        w.writerow(["Boolean (set)", "main", "", "", "", "", "", "", "", "", f"P={b['P']:.4f} R={b['R']:.4f} F1={b['F1']:.4f}"])
    with (RESULTS / "per_query.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "query", "type", "TF-IDF nDCG@10", "BM25 nDCG@10", "TF-IDF AP", "BM25 AP",
                    "Boolean P", "Boolean R", "Boolean F1", "Boolean size"])
        for q in res["queries"]:
            t, b, bo = res["per_query"]["TF-IDF"][q["qid"]], res["per_query"]["BM25"][q["qid"]], res["boolean"][q["qid"]]
            w.writerow([q["qid"], q["query"], q["type"], f"{t[KEY]:.4f}", f"{b[KEY]:.4f}", f"{t['MAP']:.4f}",
                        f"{b['MAP']:.4f}", f"{bo['P']:.4f}", f"{bo['R']:.4f}", f"{bo['F1']:.4f}", bo["size"]])
    if "tuning" in res:
        with (RESULTS / "tuning_grid.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[*GRID, KEY])
            w.writeheader()
            for row in res["tuning"]["grid"]:
                w.writerow({**row, KEY: f"{row[KEY]:.4f}"})
    (RESULTS / "results.json").write_text(json.dumps(
        {k: v for k, v in res.items() if k not in ("runs_top10",)}, indent=1, ensure_ascii=False, default=str),
        encoding="utf-8")


# Validated categorical slots (dataviz reference palette, light surface)
SURFACE, INK, INK_2, GRID_INK = "#fcfcfb", "#0b0b0b", "#52514e", "#e7e6e1"
C_BM25, C_TFIDF, C_TIE = "#2a78d6", "#eb6834", "#a3a29b"


def _axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.yaxis.grid(True, color=GRID_INK, linewidth=0.8)
    ax.set_axisbelow(True)


def write_figures(res: dict) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    RESULTS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK_2})
    paths = []

    # 1) main metrics, TF-IDF vs BM25 (two series: legend + direct value labels)
    metrics = ["P@5", "P@10", "R@10", "MRR@10", "MAP", "nDCG@10"]
    fig, ax = plt.subplots(figsize=(8, 3.6), facecolor=SURFACE)
    _axes(ax)
    width = 0.36
    for k, (name, color) in enumerate((("TF-IDF", C_TFIDF), ("BM25", C_BM25))):
        xs = [i + (k - 0.5) * (width + 0.02) for i in range(len(metrics))]
        vals = [res["means"][name][m] for m in metrics]
        ax.bar(xs, vals, width=width, color=color, label=name, edgecolor=SURFACE, linewidth=1)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK_2)
    ax.set_xticks(range(len(metrics)), metrics)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("mean over 36 queries")
    ax.legend(frameon=False, loc="upper left", ncols=2, fontsize=9)
    ax.set_title("TF-IDF vs BM25 on the same queries and judgments", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    paths.append(RESULTS / "main_metrics.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)

    # 2) per-query nDCG@10 difference, BM25 − TF-IDF, sorted
    rows = sorted(((q["qid"], res["per_query"]["BM25"][q["qid"]][KEY] - res["per_query"]["TF-IDF"][q["qid"]][KEY])
                   for q in res["queries"]), key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(8, 3.4), facecolor=SURFACE)
    _axes(ax)
    colors = [C_BM25 if d > 1e-9 else C_TFIDF if d < -1e-9 else C_TIE for _, d in rows]
    ax.bar(range(len(rows)), [d for _, d in rows], color=colors, width=0.75, edgecolor=SURFACE, linewidth=1)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_xticks(range(len(rows)), [q for q, _ in rows], rotation=90, fontsize=7)
    ax.set_ylabel("nDCG@10 difference")
    wins = sum(d > 1e-9 for _, d in rows)
    losses = sum(d < -1e-9 for _, d in rows)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=C_BM25, label=f"BM25 better ({wins})"),
                       Patch(color=C_TFIDF, label=f"TF-IDF better ({losses})"),
                       Patch(color=C_TIE, label=f"tie ({len(rows) - wins - losses})")],
              frameon=False, loc="upper left", fontsize=8)
    ax.set_title("Per-query nDCG@10: BM25 minus TF-IDF", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    paths.append(RESULTS / "per_query_diff.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)

    # 3) ablations: nDCG@10 per BM25 variant (single series; baseline highlighted).
    # TF-IDF variants stay in the report table, compared against TF-IDF, not here.
    variants = [s["name"] for s in res["systems"]
                if s["group"] in ("analyzer", "title boost") and s["method"] == "bm25"]
    names = ["BM25"] + variants
    vals = [res["means"][n][KEY] for n in names]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(names) + 0.9), facecolor=SURFACE)
    _axes(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID_INK, linewidth=0.8)
    ys = list(range(len(names)))[::-1]
    lo = min(vals) - 0.05
    ax.axvline(res["means"]["BM25"][KEY], color=C_BM25, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    ax.barh(ys, vals, left=0, color=[C_BM25 if n == "BM25" else C_TIE for n in names], height=0.62,
            edgecolor=SURFACE, linewidth=1, zorder=2)
    for y, v in zip(ys, vals):     # values in their own column, clear of bars and the baseline
        ax.text(1.0, y, f"{v:.3f}", va="center", ha="right", fontsize=8, color=INK_2)
    ax.set_yticks(ys, ["BM25 (default)"] + variants, fontsize=8)
    ax.set_xlim(lo, 1.0)
    ax.set_xlabel("nDCG@10   (dashed line: BM25 default)")
    ax.set_title("Ablations: one change at a time from the BM25 default", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    paths.append(RESULTS / "ablations.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)
    return paths
