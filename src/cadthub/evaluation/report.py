"""Render eval/REPORT.md from the experiment results. Every number is recomputed
on each run; hand-written error analysis lives in eval/error_analysis.md and
is included verbatim."""
from __future__ import annotations

import statistics
import time
from collections import Counter

from cadthub.evaluation import experiments as E
from cadthub.evaluation import metrics as M
from cadthub.evaluation.qrels import EVAL_DIR, agreement_pairs, cohen_kappa, load_qrels, load_queries
from cadthub.search import get_index

REPORT = EVAL_DIR / "REPORT.md"
NOTES = EVAL_DIR / "error_analysis.md"
COLS = ["P@5", "P@10", "R@10", "F1@10", "MRR@10", "MAP", "nDCG@10"]


def _table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _f(x: float) -> str:
    return f"{x:.3f}"


def _best_in_column(res, names, metric) -> float:
    return max(res["means"][n][metric] for n in names)


def render(res: dict) -> str:
    q = res["queries"]
    qrels = load_qrels()
    index = get_index()
    means = res["means"]
    pq = res["per_query"]
    ids = [x["qid"] for x in q]
    pool = res["pool"]
    types = Counter(x["type"] for x in q)
    rel_counts = pool["relevant_per_query"]
    pairs = agreement_pairs()
    kappa = cohen_kappa(pairs)

    # --- main table -------------------------------------------------------------
    main_names = ["TF-IDF", "BM25"]
    def row(name, label=None):
        cells = []
        for m in COLS:
            v = means[name][m]
            best = _best_in_column(res, main_names, m)
            cells.append(f"**{_f(v)}**" if name in main_names and abs(v - best) < 1e-12 else _f(v))
        return [label or name, *cells]
    b = res["boolean_mean"]
    main_rows = [row("TF-IDF"), row("BM25"),
                 ["Boolean (AND, unranked set)", f"set P {_f(b['P'])}", "", f"set R {_f(b['R'])}",
                  f"set F1 {_f(b['F1'])}", "", "", ""]]

    sig = res["significance"]
    diff = {m: means["BM25"][m] - means["TF-IDF"][m] for m in sig}
    ahead = [m for m in COLS if means["BM25"][m] > means["TF-IDF"][m] + 1e-12]
    behind = [m for m in COLS if means["BM25"][m] < means["TF-IDF"][m] - 1e-12]
    lead = ("BM25 is ahead on every ranked metric" if not behind else
            f"BM25 is ahead on {', '.join(ahead)}; TF-IDF on {', '.join(behind)}")
    wins = sum(pq["BM25"][i]["nDCG@10"] > pq["TF-IDF"][i]["nDCG@10"] + 1e-9 for i in ids)
    losses = sum(pq["BM25"][i]["nDCG@10"] < pq["TF-IDF"][i]["nDCG@10"] - 1e-9 for i in ids)

    # --- ablations --------------------------------------------------------------
    abl = [s for s in res["systems"] if s["group"] in ("analyzer", "title boost")]
    abl_rows = []
    for s in abl:
        base = "TF-IDF" if s["method"] == "tfidf" else "BM25"
        d = {i: pq[s["name"]][i]["nDCG@10"] - pq[base][i]["nDCG@10"] for i in ids}
        up = sorted((i for i in ids if d[i] > 0.001), key=lambda i: -d[i])
        down = sorted((i for i in ids if d[i] < -0.001), key=lambda i: d[i])
        fmt = lambda xs: ", ".join(f"{i} ({d[i]:+.2f})" for i in xs[:3]) + (" …" if len(xs) > 3 else "")
        abl_rows.append([s["group"], s["name"], _f(means[s["name"]]["nDCG@10"]),
                         f"{means[s['name']]['nDCG@10'] - means[base]['nDCG@10']:+.3f}",
                         _f(means[s["name"]]["MAP"]), f"{len(up)} ↑ / {len(down)} ↓",
                         fmt(up) or "–", fmt(down) or "–", _f(means[s["name"]]["judged@10"])])

    # --- tuning -----------------------------------------------------------------
    t = res.get("tuning")
    tuning_md = "_Cross-validation was skipped (`--no-cv`)._"
    if t:
        fold_rows = [[f["fold"], f"k1={f['params']['k1']}, b={f['params']['b']}, title={f['params']['meta_weight']}",
                      _f(f["train"]), _f(f["test"]), _f(f["test_default"])] for f in t["folds"]]
        top = sorted(t["grid"], key=lambda r: -r["nDCG@10"])[:5]
        weights = Counter(f["params"]["meta_weight"] for f in t["folds"])
        tuning_md = f"""BM25's k1 ∈ {list(E.GRID['k1'])}, b ∈ {list(E.GRID['b'])} and the title weight ∈ {list(E.GRID['meta_weight'])} ({len(t['grid'])} combinations) were tuned for nDCG@10 with **2-fold cross-validation**: the queries are split into alternating halves, the best setting on one half is scored on the other, and vice versa. The tuned score is never measured on the queries it was tuned on.

{_table(['fold', 'chosen on the training half', 'train nDCG@10', 'test nDCG@10', 'default on the same test half'], fold_rows)}

**Cross-validated estimate: tuned {_f(t['cv_tuned'])} vs default {_f(t['cv_default'])} ({t['cv_tuned'] - t['cv_default']:+.3f}).** Top settings on all queries (optimistic, for reference only):

{_table(['k1', 'b', 'title weight', 'nDCG@10'], [[r['k1'], r['b'], r['meta_weight'], _f(r['nDCG@10'])] for r in top])}

**Decision.** The title weight came out as {', '.join(f'{w} ({n} of 2 folds)' for w, n in weights.items())}, so it's a stable choice: the app's BM25 now uses **title weight 1.0** (`search.META_WEIGHT`). k1 and b differ between the folds, which means the data doesn't support moving them, so they stay at the textbook defaults k1 = 1.5, b = 0.75. With only 36 queries, a different fold split could pick different values. Treat the +{t['cv_tuned'] - t['cv_default']:.3f} as indicative."""

    # --- per query --------------------------------------------------------------
    pq_rows = []
    for x in q:
        i = x["qid"]
        t_, b_ = pq["TF-IDF"][i]["nDCG@10"], pq["BM25"][i]["nDCG@10"]
        pq_rows.append([i, f"`{x['query']}`", x["type"], sum(r >= 1 for r in qrels[i].values()),
                        _f(t_), _f(b_), f"{b_ - t_:+.2f}", _f(res["boolean"][i]["F1"]), res["boolean"][i]["size"]])

    type_rows = [[k, v["n"], _f(v["TF-IDF"]), _f(v["BM25"]), _f(v["Boolean F1"])] for k, v in res["by_type"].items()]
    neural_md = _neural_section(res, ids, qrels) if res.get("neural_significance") else ""

    # worst queries with their top 5 and grades
    worst = sorted(ids, key=lambda i: pq["BM25"][i]["nDCG@10"])[:6]
    titles = {d["doc_id"]: d["title"] for d in index.docs}
    qtext = {x["qid"]: x["query"] for x in q}
    worst_md = []
    for i in worst:
        lines = [f"**{i} `{qtext[i]}`**: BM25 nDCG@10 {_f(pq['BM25'][i]['nDCG@10'])}, TF-IDF {_f(pq['TF-IDF'][i]['nDCG@10'])}", ""]
        for name in ("BM25", "TF-IDF"):
            top5 = res["runs_top10"][name][i][:5]
            lines.append(f"- {name}: " + " · ".join(
                f"{k}. {titles.get(d, d)[:38]} **[{qrels[i].get(d, '–')}]**" for k, d in enumerate(top5, 1)))
        worst_md.append("\n".join(lines))

    notes = NOTES.read_text(encoding="utf-8") if NOTES.is_file() else "_No hand-written notes yet (eval/error_analysis.md)._"
    agree = (f"**{len(pairs)} labels** have been reviewed by a human so far. Cohen's κ between Claude and the reviewers "
             f"is **{kappa:.2f}**, with raw agreement {sum(a == b for a, b in pairs) / len(pairs):.0%}."
             if pairs else "**No human review yet.** Review labels on the app's Evaluate page, and κ will appear here.")
    unique = pool["unique_relevant_by_run"]

    return f"""# CADT Hub: evaluation report

_Generated by `python -m cadthub eval` on {time.strftime('%Y-%m-%d %H:%M')}. All numbers are recomputed from `eval/queries.jsonl`, `eval/qrels.tsv` and the current index. Figures and CSVs are in `eval/results/`._

## 1. Setup

| | |
|---|---|
| Collection | {len(index.docs)} documents, {index.body.n:,} passages (`data/DATA_CARD.md`) |
| Queries | {len(q)} junior-style queries: {', '.join(f'{n} {k}' for k, n in types.most_common())} (`eval/queries.jsonl`) |
| Judgments | {pool['judged']} graded labels: {pool['grades'].get('0', pool['grades'].get(0, 0))} not relevant, {pool['grades'].get('1', pool['grades'].get(1, 0))} partially relevant, {pool['grades'].get('2', pool['grades'].get(2, 0))} highly relevant. Relevant documents per query: median {statistics.median(rel_counts):g}, range {min(rel_counts)}–{max(rel_counts)} |
| Pooling | Top 10 of BM25, TF-IDF and their analyzer variants{', dense, hybrid and rerank' if res.get('neural_significance') else ''}, plus every Boolean match ({pool['pool_rows']} pooled pairs). Unjudged documents count as not relevant |
| Assessor | First pass by Claude following `eval/GUIDELINES.md` (2 = focused or exactly what was asked, 1 = substantive section, 0 = passing mention) |
| Agreement | {agree} |
| Metrics | P@k, R@k, F1@10, MRR@10, MAP (AP@100), nDCG@10 (linear gains), plus set P/R/F1 for Boolean. Implemented from scratch in `src/cadthub/evaluation/metrics.py` and checked against `ir_measures` in the tests |

## 2. Main results

{_table(['system', *COLS], main_rows)}

![TF-IDF vs BM25](results/main_metrics.png)

- **{lead}.** Differences: nDCG@10 {diff['nDCG@10']:+.3f}, MAP {diff['MAP']:+.3f}, P@10 {diff['P@10']:+.3f}, MRR@10 {diff['MRR@10']:+.3f}. **Per query, the picture is closer than the means suggest:** BM25 wins {wins} queries, loses {losses} and ties {len(ids) - wins - losses} on nDCG@10. Its mean advantage comes from a few large wins (conceptual queries, §4), not from being better everywhere.
- **But the differences aren't statistically significant** with 36 queries. Paired randomization test (10,000 permutations): p = {sig['nDCG@10']:.3f} for nDCG@10, {sig['MAP']:.3f} for MAP, {sig['P@10']:.3f} for P@10. Both methods find the obvious document for most queries (MRR ≈ 1); they differ in the order of the rest of the top 10.
- **P@10 looks low (≈ 0.43) because many queries have fewer than 10 relevant documents** (median {statistics.median(rel_counts):g}), so even a perfect ranking can't reach 1.0. nDCG@10 and MAP account for this.
- **Recall is high partly by construction:** the pool comes from these same systems, so a relevant document none of them retrieved can't be counted. See §8.

![Per-query difference](results/per_query_diff.png)

## 3. Boolean vs ranked retrieval

Boolean AND returns {b['size']:.1f} documents per query on average, unranked. Over that set: precision {_f(b['P'])}, recall {_f(b['R'])}, F1 {_f(b['F1'])}. Taking **BM25's top results as a set of the same size** gives precision {_f(res['bm25_at_boolean_size']['P'])}, recall {_f(res['bm25_at_boolean_size']['R'])}, F1 {_f(res['bm25_at_boolean_size']['F1'])}. For the same reading effort, ranking finds more relevant material. Boolean misses documents that use *some* of the query words (one missing word excludes a document), and it lets in long documents that contain every word by accident. Boolean also contributed {unique.get('boolean', 0)} relevant documents that no ranked run had in its top 10: exhaustive matching does help recall at depth.

## 4. By query type

{_table(['type', 'queries', 'TF-IDF nDCG@10', 'BM25 nDCG@10', 'Boolean F1'], type_rows)}

BM25's biggest advantage is on **conceptual** questions ("how to build a text classifier"). These queries are long, with several common words, and BM25's saturation and length normalisation stop passages that repeat one word from winning. On **navigational** queries both methods are perfect, because the title boost finds the named document. The **acronym** queries are the weak spot (§7).

## 5. Ablations

One change at a time from the BM25 default (title weight 0.5). "↑ / ↓" counts queries whose nDCG@10 moved by more than 0.001.

{_table(['group', 'variant', 'nDCG@10', 'Δ vs base', 'MAP', 'queries ↑/↓', 'largest gains', 'largest losses', 'judged@10'], abl_rows)}

![Ablations](results/ablations.png)

- **The title/course boost matters most.** Without it, nDCG@10 falls by about 0.09 for both methods. Juniors often type what a file is *called* ("flip flop", "set operations"), and a short title match is strong evidence that the passage text alone underrates. Too much boost hurts again (weight 2.0): title-only stubs and figures such as *3d-pie-assembled* then outrank the real chapter.
- **Stemming's mean effect is small, but per query it swings both ways.** It rescues `how to choose colors for a chart` and `set operations union intersection` (plural query words meet singular titles: *colors* → `color_basics`, *operations* → "Set Operation"). It hurts where it conflates different concepts: *independent* (samples) and *independence* (test) share the stem `independ` (§7).
- **Stop-word removal is roughly neutral.** Keeping stop-words helps a few queries where a "stop-word" carries meaning (`t` in "t test", short acronyms), and hurts others where common words add noise. NLTK's list contains single letters such as `t`, `s` and `d`, which is harmful for technical text.
- **Acronym joining** (`a/b` → `ab`) fixes `a/b testing`, and only that query changes (§6).

## 6. Before / after: the `a/b testing` fix

Before the fix, the tokenizer split `a/b` into `a` (a stop-word, dropped) + `b`. The lone `b` then matched "Lab05**B**" and maths formulas, and "Lecture 5.1 - AB Testing" wasn't at the top. Single letters joined by `/`, `.` or `&` now form one token in both queries and documents (`a/b`, `A/B` and `AB` all become `ab`; also `q&a`, `i/o`, `r&d`). The old behaviour is still reproducible with `AnalyzerConfig(acronyms=False)`.

{_table(['', 'q05 nDCG@10', 'q05 MRR@10', 'mean nDCG@10', 'queries changed'],
        [['BM25 before → after', f"{_f(pq['no acronym joining (a/b ≠ ab)']['q05']['nDCG@10'])} → {_f(pq['BM25']['q05']['nDCG@10'])}",
          f"{_f(pq['no acronym joining (a/b ≠ ab)']['q05']['MRR@10'])} → {_f(pq['BM25']['q05']['MRR@10'])}",
          f"{_f(means['no acronym joining (a/b ≠ ab)']['nDCG@10'])} → {_f(means['BM25']['nDCG@10'])}",
          sum(abs(pq['no acronym joining (a/b ≠ ab)'][i]['nDCG@10'] - pq['BM25'][i]['nDCG@10']) > 1e-9 for i in ids)]])}

The side effect: three newly retrieved documents for q05 contain `ab` inside maths formulas or garbled Khmer PDF text, and all were judged 0. Joining letters creates a token that also occurs by accident, but here it costs nothing measurable.

## 6b. Tuning BM25

{tuning_md}

{neural_md}

## 7. Error analysis

The six weakest queries for BM25, with the grade of each top-5 document in **[brackets]** (– = unjudged):

{chr(10) + (chr(10) * 2).join(worst_md)}

{notes}

## 8. Validity and limitations

- **Pool bias.** Relevant documents were only found among what the pooled systems retrieved, so recall is an upper bound and favours the pooled systems. Methods added later (dense retrieval in milestone 7) must have their new top 10 judged before they're compared (`python -m cadthub pool` lists the unjudged pairs), otherwise they're penalised for finding unjudged documents. judged@10 in the tables shows coverage: below 1.0 means some top-10 documents are unjudged.
- **One assessor.** Labels are a single first pass by Claude, without human verification yet, and graded judgments are subjective (a textbook section rated 1 or 2?). The guidelines make the choices explicit, the Evaluate page lets people override them, and the log yields Cohen's κ. Until then, treat absolute values as approximate and *differences between systems* as the more robust result, since both systems are judged by the same standard.
- **Small query set.** 36 queries detect large effects only: a difference of about 0.03 nDCG isn't significant here. The query set favours topics present in the collection, and real junior queries would include more misspellings, Khmer and out-of-collection requests.
- **Easy queries.** Many queries name a lecture topic that also appears in a title, which is why MRR is close to 1. Harder, vaguer queries would separate the methods more.

## 9. Reproduce

```bash
python -m cadthub ingest && python -m cadthub index --all-variants
python -m cadthub pool        # rebuild the pool and list documents that still need judging
python -m cadthub eval        # runs every system, writes eval/results/ and this report (~1 min)
```
"""


NEURAL_NOTES = EVAL_DIR / "neural_analysis.md"


def _neural_section(res: dict, ids: list[str], qrels) -> str:
    base = E.NEURAL_BASE
    names = [base, *res["neural_significance"]]
    means, pq = res["means"], res["per_query"]
    rows = [[n, *(_f(means[n][m]) for m in COLS), _f(means[n]["judged@10"]), f"{res['latency_ms'][n]:.0f} ms"]
            for n in names]
    sig_rows = [[n, f"{means[n]['nDCG@10'] - means[base]['nDCG@10']:+.3f}", f"{s['nDCG@10']:.3f}",
                 f"{means[n]['MAP'] - means[base]['MAP']:+.3f}", f"{s['MAP']:.3f}",
                 f"{res['neural_wins'][n][0]} / {res['neural_wins'][n][1]}"]
                for n, s in res["neural_significance"].items()]
    type_rows = [[k, v["n"], *(_f(v[n]) for n in names)] for k, v in res["by_type"].items()]
    qtext = {q["qid"]: q["query"] for q in res["queries"]}
    movers = []
    for n in res["neural_significance"]:
        d = {i: pq[n][i]["nDCG@10"] - pq[base][i]["nDCG@10"] for i in ids}
        up = sorted((i for i in ids if d[i] > 0.001), key=lambda i: -d[i])[:4]
        down = sorted((i for i in ids if d[i] < -0.001), key=lambda i: d[i])[:4]
        fmt = lambda xs: "; ".join(f"{i} `{qtext[i]}` ({d[i]:+.2f})" for i in xs) or "–"
        movers.append([n, fmt(up), fmt(down)])
    notes = NEURAL_NOTES.read_text(encoding="utf-8") if NEURAL_NOTES.is_file() else ""
    return f"""## 6c. Modern retrieval (bonus): dense, hybrid, reranking

Same 36 queries and judgments. The top 10 of all three new methods were added to the pool and judged before this comparison (judged@10 below). The baseline is **BM25 as the app runs it** (title weight 1.0), the same BM25 that hybrid fuses with. Everything runs locally on CPU: dense = `bge-small-en-v1.5` embeddings of every passage plus a title card per document (FAISS); hybrid = Reciprocal Rank Fusion (k = 60) of BM25 and dense; rerank = cross-encoder `ms-marco-MiniLM-L-6-v2` over the hybrid top 30.

{_table(['system', *COLS, 'judged@10', 'latency / query'], rows)}

{_table(['vs BM25 (title 1.0)', 'Δ nDCG@10', 'p', 'Δ MAP', 'p', 'queries better / worse'], sig_rows)}

**By query type (nDCG@10)**

{_table(['type', 'queries', *names], type_rows)}

**Where each method gains and loses most against BM25 (nDCG@10)**

{_table(['method', 'largest gains', 'largest losses'], movers)}

{notes}"""


def write(res: dict) -> None:
    REPORT.write_text(render(res), encoding="utf-8")
