"""About page: what is in the collection, where it came from, how search works."""
import json

import streamlit as st
from app_common import INTEGRITY, require_index

from cadthub import config, ui

index = require_index()
fac = ui.facets(index)

st.title("About the data")
st.markdown(
    "CADT Hub indexes course material that students exported from CADT's Moodle: lecture slides, labs, "
    "assignment briefs, notebooks and readings. Each result links back to its Moodle page, which needs a "
    "CADT login to open."
)
st.info(INTEGRITY, icon=":material/school:")

report = {}
if config.INGEST_REPORT.is_file():
    report = json.loads(config.INGEST_REPORT.read_text(encoding="utf-8"))

c = st.columns(4)
c[0].metric("Documents", f"{len(index.docs):,}")
c[1].metric("Passages", f"{index.body.n:,}")
c[2].metric("Words indexed", f"{report.get('total_words_indexed', index.body.total_terms):,}")
c[3].metric("Courses", len(fac.courses))

left, right = st.columns([3, 2])
with left:
    st.subheader("Courses")
    st.dataframe([{"course": name, "documents": n} for name, n in sorted(fac.courses, key=lambda x: -x[1])],
                 hide_index=True, width="stretch", height=420)
with right:
    st.subheader("File types")
    st.dataframe([{"type": t, "documents": n} for t, n in fac.types], hide_index=True, width="stretch")
    st.subheader("Shared by")
    st.dataframe([{"contributor": name, "documents": n} for name, n in fac.contributors],
                 hide_index=True, width="stretch")

st.subheader("How search works")
st.markdown(f"""
- Every file is split into passages of about 300 words. Words are lower-cased, common words such as "the" are
  dropped, and the rest are reduced to their stem, so *testing* also finds *tests*.
- **BM25** (the default) and **TF-IDF** score each passage. A document is ranked by its best passage, plus a
  bonus when its title or course name matches.
- **Boolean** returns every document that satisfies `AND` / `OR` / `NOT`, unranked.
- Copies of the same file are merged: the same slides downloaded by several students, or a lab as both `.Rmd`
  and `.pdf`. Merged results show "also available as".
- {report.get('dedup', {}).get('near_duplicate', 0) + report.get('dedup', {}).get('exact_bytes', 0)
   + report.get('dedup', {}).get('same_work_version', 0)} duplicate files were merged. Scanned PDFs without a text
  layer and videos can only be found by their title.
""")

if config.DATA_CARD.is_file():
    with st.expander("Full data card"):
        st.markdown(config.DATA_CARD.read_text(encoding="utf-8"))
