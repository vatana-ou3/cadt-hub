"""Shared resources for all app pages: the cached index and the page CSS."""
from __future__ import annotations

import streamlit as st

from cadthub import search as search_mod
from cadthub import ui
from cadthub.index.inverted_index import LexicalIndex

INTEGRITY = "Use past work to learn, not to copy. If something helps you, cite it."

# Colours use inherit / translucent fills so cards read well in light and dark themes.
CSS = """
.hit { line-height: 1.45; }
.hit-head { display: flex; align-items: baseline; gap: .5rem; flex-wrap: wrap; }
.hit-rank { opacity: .55; font-variant-numeric: tabular-nums; min-width: 1.4rem; }
.hit-title { font-size: 1.08rem; font-weight: 600; text-decoration: none; }
.hit-title:hover { text-decoration: underline; }
.hit-meta { opacity: .75; font-size: .86rem; margin: .1rem 0 .35rem 1.9rem; }
.hit-snip { font-size: .92rem; margin-left: 1.9rem; overflow-wrap: anywhere; }
.hit-snip mark { background: rgba(250, 204, 21, .38); color: inherit; padding: 0 .1rem; border-radius: 3px; }
.hit-foot { font-size: .78rem; opacity: .6; margin: .35rem 0 0 1.9rem; }
.badge { font-size: .72rem; border: 1px solid rgba(128, 128, 128, .45); border-radius: 999px;
         padding: .05rem .5rem; white-space: nowrap; opacity: .85; }
.cmp-row { padding: .35rem 0; border-bottom: 1px solid rgba(128, 128, 128, .2); line-height: 1.35; }
.cmp-row .hit-meta { margin: .1rem 0 0 1.9rem; }
.cmp-both { color: rgb(22, 163, 74); font-size: .75rem; white-space: nowrap; }
.cmp-only { color: rgb(217, 119, 6); font-size: .75rem; white-space: nowrap; }
"""


def inject_css() -> None:
    st.html(f"<style>{CSS}</style>")


@st.cache_resource(show_spinner="Loading the search index…")
def load_index() -> LexicalIndex:
    """Load once per server process; also warms the passage texts, duplicate info
    and the scorers (TF-IDF norms take ~0.4 s), so the first search is fast too."""
    index = search_mod.get_index()
    search_mod._chunk_texts()
    ui.doc_extras()
    for method in search_mod.RANKERS:
        search_mod.get_scorers(index, method)
    if "dense" in ui.available_methods():
        try:            # load the embedding model now (~5 s) instead of on the first Hybrid search
            search_mod.get_dense().query_vec("warm up")
        except Exception:
            pass        # a broken dense setup must not take down lexical search
    return index


def require_index() -> LexicalIndex:
    try:
        return load_index()
    except FileNotFoundError as e:
        st.error(f"The search index isn't built yet. ({e})")
        st.markdown("Build it from the project folder, then reload this page:")
        st.code("python -m cadthub ingest\npython -m cadthub index", language="bash")
        st.stop()
