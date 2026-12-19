"""Ask page: a cited answer from the course materials (retrieval + Gemini)."""
from __future__ import annotations

import html
import re

import streamlit as st
from app_common import INTEGRITY, inject_css, require_index

from cadthub import ui
from cadthub.rag import answer as rag
from cadthub.search import make_snippet

EXAMPLES = [
    "What is the difference between a boxplot and a violin plot?",
    "How do I interpret the p-value of a chi-square test?",
    "What is byte pair encoding?",
    "What are IaaS, PaaS and SaaS?",
]

require_index()
inject_css()
st.title("Ask")
st.caption("Answers come only from CADT Hub's materials, with numbered citations to the exact sources. "
           "Retrieval runs locally; the answer is written by Google Gemini.")

key_ok = bool(rag.api_key())
if not key_ok:
    st.warning("No Gemini API key yet, so you'll get the most relevant passages without a written answer. "
               "Add `GEMINI_API_KEY=...` to a `.env` file in the project folder (see `.env.example`) and restart.",
               icon=":material/key:")


def use_example() -> None:
    if st.session_state.ask_example:
        st.session_state.question = st.session_state.ask_example
    st.session_state.ask_example = None


with st.form("ask", border=False):
    question = st.text_area("Your question", key="question", height=90,
                            placeholder="e.g. How do I choose colors for a chart?")
    asked = st.form_submit_button("Ask", type="primary", icon=":material/send:")
st.pills("Examples", EXAMPLES, key="ask_example", on_change=use_example)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=50)
def cached_ask(q: str, has_key: bool) -> rag.RagAnswer:
    # has_key is part of the cache key, so adding a key later doesn't serve stale "no key" results
    return rag.ask(q)


def linkify(answer: str, sources: dict[int, rag.Source]) -> str:
    """Escape the model's text, then turn [n] into links to the source cards below."""
    text = html.escape(answer).replace("\n", "<br>")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    def link(m):
        n = int(m.group(1))
        return (f'<a href="#src-{n}" title="{html.escape(sources[n].title)}">[{n}]</a>' if n in sources
                else f'<span style="color:#d97706" title="no such source">[{n}?]</span>')
    return re.sub(r"\[(\d+)\]", link, text)


q = (question or "").strip()
if asked and q:
    with st.spinner("Searching the materials and writing an answer…"):
        ans = cached_ask(q, key_ok)
    st.session_state.last_answer = ans
ans = st.session_state.get("last_answer")
if not ans:
    st.stop()

by_n = {s.n: s for s in ans.sources}
if ans.answer:
    with st.container(border=True):
        st.html(f'<div class="hit-snip" style="margin:0;font-size:1rem;line-height:1.6">{linkify(ans.answer, by_n)}</div>')
        if ans.invalid_citations:
            st.caption(f":material/warning: The answer cites source(s) {ans.invalid_citations} that weren't provided. "
                       "Treat those sentences with care.")
        st.caption(f"{ans.model} · retrieval: {ui.METHOD_LABELS.get(ans.retrieval, ans.retrieval)} · "
                   f"{len(ans.cited)} of {len(ans.sources)} sources cited · {INTEGRITY}")
elif ans.error and ans.error != "no_key":
    st.error(f"Gemini couldn't answer ({ans.error}). The most relevant passages are below.", icon=":material/error:")

st.subheader("Sources")
index = require_index()
terms = set(index.analyzer.terms(ans.question))
for s in ans.sources:
    cited = s.n in ans.cited
    title = html.escape(s.title)
    title_html = (f'<a class="hit-title" href="{html.escape(s.url)}" target="_blank" rel="noopener">{title}</a>'
                  if s.url else f'<span class="hit-title">{title}</span>')
    # preview the part of the passage that matches the question (Gemini sees the whole passage)
    preview = ui.snippet_html(make_snippet(s.text, terms, index.analyzer, width=60))
    st.html(f'<div class="hit" id="src-{s.n}" style="margin-bottom:.8rem">'
            f'<div class="hit-head"><span class="hit-rank">[{s.n}]</span>{title_html}'
            + (f'<span class="badge">{html.escape(s.location)}</span>' if s.location else "")
            + ('<span class="cmp-both">cited</span>' if cited else "") + "</div>"
            f'<div class="hit-meta">{html.escape(s.course)}</div><div class="hit-snip">{preview}</div></div>')
