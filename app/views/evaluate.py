"""Evaluate page: review and correct relevance judgments, see the latest results."""
from __future__ import annotations

import csv
import html

import streamlit as st
from app_common import inject_css, require_index

from cadthub import ui
from cadthub.evaluation import pool as pool_mod
from cadthub.evaluation import qrels as qrels_mod

GRADES = {0: "0 · not relevant", 1: "1 · partly", 2: "2 · highly"}

require_index()
inject_css()
st.title("Evaluate")
st.caption("Review the relevance labels behind eval/REPORT.md. Every save is logged with your name, so the "
           "report can measure agreement (Cohen's κ) between assessors.")

rows = pool_mod.load_pool(pool_mod.POOL)
if not rows:
    st.info("No judging pool yet. Build it with `python -m cadthub pool`.", icon=":material/info:")
    st.stop()
queries = qrels_mod.load_queries(qrels_mod.QUERIES)
qrels, assessors = qrels_mod.load_qrels(qrels_mod.QRELS, with_assessor=True)

with st.expander("Judging guidelines", icon=":material/rule:"):
    st.markdown("""
**2 · highly relevant**: mainly about the topic, or exactly the item asked for (the lab, lecture or assignment).
**1 · partly relevant**: a real section on the topic, an exercise applying it, or a textbook chapter.
**0 · not relevant**: the words appear only in passing or in another sense.
Big textbooks get at most 1. Syllabi are 0. When unsure, pick the lower grade. Full rules: `eval/GUIDELINES.md`.
""")

c1, c2 = st.columns([3, 1])
with c2:
    who = st.text_input("Your name", key="assessor", placeholder="required to save").strip()
    only_open = st.toggle("Only unjudged", key="only_open")


def label(q: dict) -> str:
    pooled = [r for r in rows if r["qid"] == q["qid"]]
    open_ = sum(r["doc_id"] not in qrels.get(q["qid"], {}) for r in pooled)
    human = sum(assessors.get((q["qid"], r["doc_id"]), "claude") not in ("claude", "") for r in pooled)
    status = f"{open_} unjudged" if open_ else (f"{human}/{len(pooled)} reviewed" if human else "first pass only")
    return f"{q['qid']} · {q['query']} · {status}"


with c1:
    q = st.selectbox("Query", queries, format_func=label, key="eval_query")

pooled = [r for r in rows if r["qid"] == q["qid"]]
if only_open:
    pooled = [r for r in pooled if r["doc_id"] not in qrels.get(q["qid"], {})]
if not pooled:
    st.success("Nothing left to judge for this query.", icon=":material/task_alt:")
    st.stop()

current = qrels.get(q["qid"], {})
with st.form(f"judge-{q['qid']}", border=False):
    choices = {}
    for r in pooled:
        doc_id = r["doc_id"]
        with st.container(border=True):
            left, right = st.columns([4, 1.3], vertical_alignment="center")
            who_set = assessors.get((q["qid"], doc_id), "")
            meta = " · ".join(x for x in (r["course"], r["file_type"].upper(),
                                          f"labelled by {who_set}" if who_set else "unjudged",
                                          "found by " + ", ".join(sorted(set(r["runs"])))) if x)
            left.html(f'<div class="hit"><div class="hit-head"><span class="hit-title">{html.escape(r["title"])}'
                      f'</span></div><div class="hit-meta" style="margin-left:0">{html.escape(meta)}</div>'
                      f'<div class="hit-snip" style="margin-left:0">{ui.snippet_html(r["snippet"])}</div></div>')
            choices[doc_id] = right.radio("Grade", list(GRADES), format_func=GRADES.get,
                                          index=current.get(doc_id, 0), key=f"g-{q['qid']}-{doc_id}",
                                          label_visibility="collapsed")
    saved = st.form_submit_button(f"Save {len(pooled)} judgments", type="primary", disabled=not who,
                                  help=None if who else "Enter your name first")

if saved:
    for doc_id, rel in choices.items():
        qrels_mod.set_judgment(q["qid"], doc_id, rel, who, path=qrels_mod.QRELS)
    changed = sum(current.get(d) != rel for d, rel in choices.items())
    st.toast(f"Saved {len(choices)} judgments ({changed} changed) for {q['qid']}", icon=":material/check:")

st.divider()
st.subheader("Latest results")
summary = qrels_mod.EVAL_DIR / "results" / "summary.csv"
if summary.is_file():
    with summary.open(encoding="utf-8") as f:
        table = [r for r in csv.DictReader(f) if r["group"] == "main" and r["P@5"]]
    st.dataframe([{k: v for k, v in r.items() if k != "group"} for r in table], hide_index=True, width="stretch")
    st.caption("From the last `python -m cadthub eval` run. Re-run it after changing labels; "
               "the full analysis is in eval/REPORT.md.")
else:
    st.caption("Run `python -m cadthub eval` to compute results.")
