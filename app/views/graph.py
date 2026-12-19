"""Graph page: PageRank / HITS rankings over the collection's link graph, plus a node explorer."""
from __future__ import annotations

import json

import streamlit as st
from app_common import inject_css

from cadthub.graph import report as graph_report

VARIANTS = {
    "chapters": "Chapters: documents linking documents",
    "content": "Content: + links to web sites",
    "full": "Full: + Moodle structure",
}
KINDS = {"chapters": ("crossref",), "content": ("crossref", "cites"), "full": ("crossref", "cites", "contains")}
MEASURES = {"pagerank": "PageRank", "hub": "HITS hub", "authority": "HITS authority"}
TYPE_LABEL = {"doc": "document", "site": "web site", "module": "Moodle module", "course": "course"}

inject_css()
st.title("Link graph")
st.caption("Which documents and sites the collection's own links point to. Nothing is fetched from the web: "
           "edges are Moodle structure, chapter cross-references and the hyperlinks inside documents.")


@st.cache_data(show_spinner=False)
def load(path: str, mtime: float) -> dict:
    return json.loads(open(path, encoding="utf-8").read())


path = graph_report.GRAPH_JSON
if not path.is_file():
    st.info("The graph isn't built yet. Run `python -m cadthub graph`, then reload.", icon=":material/info:")
    st.stop()
g = load(str(path), path.stat().st_mtime)
nodes, edges = g["nodes"], g["edges"]

c1, c2 = st.columns([3, 2])
variant = c1.segmented_control("Graph", list(VARIANTS), format_func=VARIANTS.get, key="g_variant",
                               default="chapters") or "chapters"
measure = c2.segmented_control("Measure", list(MEASURES), format_func=MEASURES.get, key="g_measure",
                               default="pagerank") or "pagerank"
s = g["scores"][variant]
present = sorted({nodes[n]["type"] for n in s[measure]}, key=list(TYPE_LABEL).index)
types = st.pills("Show", present, selection_mode="multi", default=present, key=f"g_types_{variant}",
                 format_func=lambda t: TYPE_LABEL[t] + "s")

ranked = sorted(((n, v) for n, v in s[measure].items() if nodes[n]["type"] in (types or present)),
                key=lambda kv: (-kv[1], kv[0]))
top = ranked[:25]
n_edges = len({(src, dst) for src, dst, k in edges if k in KINDS[variant]})
st.markdown(f"**{len(s[measure])}** nodes and **{n_edges}** edges in this graph · "
            f"showing the top {len(top)} by {MEASURES[measure]}")
st.dataframe(
    [{"#": i, "node": nodes[n]["label"], "type": TYPE_LABEL[nodes[n]["type"]], "course": nodes[n].get("course", ""),
      MEASURES[measure]: v, "in-links": s["indegree"].get(n, 0), "out-links": s["outdegree"].get(n, 0)}
     for i, (n, v) in enumerate(top, 1)],
    hide_index=True, width="stretch",
    column_config={MEASURES[measure]: st.column_config.ProgressColumn(
        format="%.4f", min_value=0.0, max_value=max((v for _, v in top), default=1.0) or 1.0)})

with st.expander("What do these measures mean?"):
    st.markdown("""
- **PageRank**: a node is important if important nodes link to it. In the chapters graph it surfaces the book's
  *prerequisite* chapters, the ones other chapters keep referring back to.
- **HITS hub**: a node that links to many good authorities, like the *directory of visualizations* chapter.
- **HITS authority**: a node that many good hubs link to.
- The **full** graph adds Moodle's course → module → file links. They make PageRank follow folder sizes rather than
  importance, which is why the other two versions exist. Full analysis: `eval/GRAPH_REPORT.md`.
""")

st.subheader("Explore a node")
options = [n for n, _ in ranked]
pick = st.selectbox("Node", options, format_func=lambda n: f"{nodes[n]['label']} ({TYPE_LABEL[nodes[n]['type']]})",
                    key=f"g_pick_{variant}_{measure}")
if pick:
    incoming = sorted({(src, k) for src, dst, k in edges if dst == pick and k in KINDS[variant]})
    outgoing = sorted({(dst, k) for src, dst, k in edges if src == pick and k in KINDS[variant]})
    left, right = st.columns(2)
    for col, title, items in ((left, f"Linked from ({len(incoming)})", incoming),
                              (right, f"Links to ({len(outgoing)})", outgoing)):
        col.markdown(f"**{title}**")
        col.dataframe([{"node": nodes[n]["label"], "type": TYPE_LABEL[nodes[n]["type"]], "link": k}
                       for n, k in items] or [{"node": "–", "type": "", "link": ""}],
                      hide_index=True, width="stretch", height=min(38 * (len(items) + 1) + 3, 360))
