"""Search page: query box, method switch, facet filters, result cards, compare mode."""
from __future__ import annotations

import html
import time

import streamlit as st
from app_common import INTEGRITY, inject_css, require_index

from cadthub import ui
from cadthub.index.boolean import QuerySyntaxError
from cadthub.rank.compare import kendall_tau
from cadthub.search import Hit, SearchResponse, explain, search

EXAMPLES = [
    "chi square test of independence",
    "8085 instruction set",
    "pointer lab submission",
    "how to choose colors for a chart",
    '"analysis of variance" AND lab',
    "word embeddings skip gram",
]
PAGE = 10

index = require_index()
METHODS = ui.available_methods()          # dense ones only once `python -m cadthub embed` has run
inject_css()
fac = ui.facets(index)

# --- state: the query and method live in the URL so a search can be shared ---------
if "q" not in st.session_state:
    st.session_state.q = st.query_params.get("q", "")
if "method" not in st.session_state:
    m = st.query_params.get("m", "bm25")
    st.session_state.method = m if m in METHODS else "bm25"


def use_example() -> None:
    if st.session_state.example:
        st.session_state.q = st.session_state.example
    st.session_state.example = None


def clear_filters() -> None:
    for key in ("f_years", "f_courses", "f_types", "f_contributors"):
        st.session_state[key] = []


# --- sidebar: filters ----------------------------------------------------------------
with st.sidebar:
    st.subheader("Filters")
    years = st.pills("Year", [y for y, _ in fac.years], selection_mode="multi", key="f_years",
                     format_func=lambda y: f"Year {y[1]}")
    courses = st.multiselect("Course", [c for c, _ in fac.courses], key="f_courses",
                             placeholder="All courses")
    types = st.multiselect("File type", [t for t, _ in fac.types], key="f_types", placeholder="All types")
    contributors = []
    if len(fac.contributors) > 1:
        contributors = st.multiselect("Shared by", [c for c, _ in fac.contributors], key="f_contributors",
                                      placeholder="Everyone")
    filters = ui.build_filters(courses, years, types, contributors)
    if filters:
        st.button("Clear filters", on_click=clear_filters, icon=":material/filter_alt_off:")
    st.divider()
    st.caption(f"{len(index.docs)} documents · {index.body.n:,} passages · "
               f"{len(fac.courses)} courses · {len(fac.contributors)} contributor(s)")

# --- header + query ------------------------------------------------------------------
st.title("CADT Hub")
st.caption("Search lectures, labs, assignments and notebooks from past CADT courses.")

q = st.text_input("Search", key="q", placeholder="e.g. chi square test, 8085 instruction set, word embeddings",
                  label_visibility="collapsed", icon=":material/search:").strip()
c1, c2 = st.columns([6, 2], vertical_alignment="center")
with c1:
    method = st.segmented_control("Method", METHODS, key="method", format_func=ui.METHOD_LABELS.get,
                                  label_visibility="collapsed") or "bm25"
with c2:
    compare = st.toggle("Compare two methods", key="compare")

with st.expander("Query tips"):
    st.markdown("""
| Type | To find |
|---|---|
| `anova lab` | documents about both words. Ranked methods (BM25, TF-IDF) put the best matches first |
| `"analysis of variance"` | the exact phrase |
| `regression -logistic` | regression but not logistic |
| `(anova OR chi-square) AND NOT regression` | Boolean logic. Choose the **Boolean** method; operators must be UPPERCASE |
| `course:"data analysis"` · `type:notebook` · `term:Y3` · `lecturer:sokkhey` | filters, usable in any method (the sidebar does the same) |

**BM25** is the default and usually best. **TF-IDF** favours short passages. **Boolean** returns every match, unranked.
""")

if q:
    st.query_params.update(q=q, m=method)
else:
    st.query_params.clear()


# --- rendering ---------------------------------------------------------------------------
def card_html(hit: Hit) -> str:
    d = hit.doc
    title = html.escape(d["title"] or d["filename"] or d["doc_id"])
    url = d["source_url"]
    title_html = (f'<a class="hit-title" href="{html.escape(url)}" target="_blank" rel="noopener">{title}</a>'
                  if url else f'<span class="hit-title">{title}</span>')
    badges = [ui.file_label(d)]
    loc = ui.location(d, hit.units)
    if loc:
        badges.append(loc)
    meta = [d["course_title"] or ""]
    if d["lecturers"]:
        meta.append(", ".join(d["lecturers"]))
    if d["term"]:
        meta.append(f"Year {d['term'][1]}" + (f" · Term {d['term'][3]}" if len(d["term"]) > 2 else ""))
    foot = []
    if hit.score is not None:
        foot.append(f"score {hit.score:.3f}")
    also = ui.other_formats(d["doc_id"])
    if also:
        foot.append("also available as " + ", ".join(a.upper() for a in also))
    if len(d["contributors"] or []) > 1:
        foot.append("shared by " + ", ".join(d["contributors"]))
    if not url:
        foot.append("no Moodle link")
    return (
        '<div class="hit">'
        f'<div class="hit-head"><span class="hit-rank">{hit.rank}</span>{title_html}'
        + "".join(f'<span class="badge">{html.escape(b)}</span>' for b in badges) + "</div>"
        f'<div class="hit-meta">{html.escape(" · ".join(m for m in meta if m))}</div>'
        + (f'<div class="hit-snip">{ui.snippet_html(hit.snippet)}</div>' if hit.snippet else "")
        + (f'<div class="hit-foot">{html.escape(" · ".join(foot))}</div>' if foot else "")
        + "</div>"
    )


def render_hit(hit: Hit, res: SearchResponse) -> None:
    d = hit.doc
    with st.container(border=True):
        st.html(card_html(hit))
        b1, b2, _ = st.columns([1, 1.4, 5])
        name = ui.download_name(d)
        if name:
            b1.download_button("Download", data=lambda doc=d: ui.file_bytes(doc), file_name=name,
                               mime=ui.mime_type(name), key=f"dl-{res.method}-{d['doc_id']}",
                               on_click="ignore", type="tertiary", icon=":material/download:")
        if hit.score is not None:
            with b2.popover("Why this result?", type="tertiary", icon=":material/help:"):
                if res.method not in ("bm25", "tfidf"):
                    explain_neural(hit, res.method)
                    return
                ex = explain(hit, res)
                terms = sorted(set(ex["passage"]) | set(ex["meta"]),
                               key=lambda t: -(ex["passage"].get(t, 0) + ex["meta_weight"] * ex["meta"].get(t, 0)))
                st.markdown(f"**{ui.METHOD_LABELS[res.method]} score {hit.score:.3f}** = best passage "
                            f"{hit.body_score:.3f} + {ex['meta_weight']} × title/course {hit.meta_score:.3f}")
                st.dataframe(
                    [{"term": t, "passage": round(ex["passage"].get(t, 0.0), 3),
                      "title/course": round(ex["meta"].get(t, 0.0), 3)} for t in terms],
                    hide_index=True, width="stretch")
                st.caption("Terms are stemmed (\"variance\" → varianc). Rare terms weigh more than common ones.")


def explain_neural(hit: Hit, method: str) -> None:
    d = hit.detail
    if method == "dense":
        st.markdown(f"**Dense similarity {hit.score:.3f}**: the larger of the best passage ({hit.body_score:.3f}) "
                    f"and the document's title card ({hit.meta_score:.3f}).")
        st.caption("Cosine similarity of meaning, not shared words: a passage can match without using your exact terms.")
        return
    ranks = [f"BM25 rank {d['bm25_rank']}" if d.get("bm25_rank") else "not in BM25's top 200",
             f"dense rank {d['dense_rank']}" if d.get("dense_rank") else "not in dense top 200"]
    st.markdown(f"**Hybrid**: {ranks[0]} · {ranks[1]} → fused rank {d.get('hybrid_rank', '?')}")
    st.caption("Reciprocal Rank Fusion: score = Σ 1 / (60 + rank). Documents both methods rank high come first.")
    if "cross_encoder" in d:
        st.markdown(f"**Reranker score {d['cross_encoder']:.2f}**: a cross-encoder read your question together with "
                    "this document's title and best passage, and moved it accordingly.")


def run_search(method: str, k: int) -> tuple[SearchResponse, float] | None:
    t0 = time.perf_counter()
    try:
        res = search(q, method=method, k=k, filters=filters)
    except QuerySyntaxError as e:
        st.error(f"Couldn't read that Boolean query: {e}. Operators must be UPPERCASE: AND, OR, NOT.")
        return None
    return res, time.perf_counter() - t0


def no_results(res: SearchResponse) -> None:
    tips = ["use fewer or more general words"]
    if filters:
        tips.insert(0, "remove some filters in the sidebar")
    if res.method == "boolean":
        tips.append("switch to BM25: Boolean needs every word to match")
    if res.ignored:
        tips.append(f"common words like {', '.join(repr(w) for w in res.ignored)} are ignored")
    st.info("No documents match. Try to " + ", or ".join(tips) + ".", icon=":material/search_off:")


# --- page body ------------------------------------------------------------------------------
if not q:
    st.pills("Try one of these", EXAMPLES, key="example", on_change=use_example)
    st.stop()

if compare:
    left, right = st.columns(2)
    picked = {}
    defaults = ("bm25", "rerank") if "rerank" in METHODS else ("tfidf", "bm25")
    for col, default, key in ((left, defaults[0], "cmp_a"), (right, defaults[1], "cmp_b")):
        picked[key] = col.selectbox("Method", METHODS, index=METHODS.index(default), key=key,
                                    format_func=ui.METHOD_LABELS.get)
    runs = {key: run_search(m, PAGE) for key, m in picked.items()}
    if None in runs.values():
        st.stop()
    ids = {key: [h.doc["doc_id"] for h in r.hits] for key, (r, _) in runs.items()}
    shared = len(set(ids["cmp_a"]) & set(ids["cmp_b"]))
    tau = kendall_tau(ids["cmp_a"], ids["cmp_b"])
    st.caption(f"Top {PAGE}: {shared} documents in common"
               + (f" · Kendall τ on the shared ones {tau:+.2f}" if tau is not None else "")
               + " · ✓ = in both lists")
    for col, key, other in ((left, "cmp_a", "cmp_b"), (right, "cmp_b", "cmp_a")):
        res, dt = runs[key]
        with col:
            st.markdown(f"**{res.total}** documents · {dt * 1000:.0f} ms")
            rows = []
            for h in res.hits:
                d = h.doc
                mark = ('<span class="cmp-both">✓ both</span>' if d["doc_id"] in ids[other]
                        else f'<span class="cmp-only">only {ui.METHOD_LABELS[res.method]}</span>')
                title = html.escape(d["title"] or d["filename"] or "")
                link = (f'<a class="hit-title" href="{html.escape(d["source_url"])}" target="_blank">{title}</a>'
                        if d["source_url"] else f'<span class="hit-title">{title}</span>')
                score = f" · {h.score:.3f}" if h.score is not None else ""
                loc = ui.location(d, h.units)
                rows.append(f'<div class="cmp-row"><div class="hit-head"><span class="hit-rank">{h.rank}</span>'
                            f'{link}{mark}</div><div class="hit-meta">{html.escape(d["course_title"] or "")}'
                            f'{" · " + loc if loc else ""}{score}</div></div>')
            st.html("".join(rows) or "<p>No results.</p>")
    st.stop()

# "Show more" grows the page; reset it whenever the search itself changes
signature = (q, method, filters)
if st.session_state.get("signature") != signature:
    st.session_state.signature = signature
    st.session_state.k = PAGE

out = run_search(method, st.session_state.k)
if out is None:
    st.stop()
res, dt = out
note = f" · ignored common words: {', '.join(res.ignored)}" if res.ignored else ""
st.markdown(f"**{res.total}** documents · {dt * 1000:.0f} ms · {ui.METHOD_LABELS[method]}"
            + (" · unranked, grouped by course" if method == "boolean" else "") + note)
if not res.hits:
    no_results(res)
    st.stop()
st.caption(f":material/school: {INTEGRITY}")
for hit in res.hits:
    render_hit(hit, res)
if res.total > len(res.hits):
    def more() -> None:
        st.session_state.k += PAGE
    st.button(f"Show more ({res.total - len(res.hits)} left)", on_click=more, width="stretch")
