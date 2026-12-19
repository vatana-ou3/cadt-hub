"""CADT Hub app entry point: `streamlit run app/Home.py`."""
import sys
from pathlib import Path

import streamlit as st

# Pages import app_common from this folder, however the app is launched
APP_DIR = str(Path(__file__).resolve().parent)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

st.set_page_config(page_title="CADT Hub", page_icon=":material/school:", layout="wide")

pages = [
    st.Page("views/search.py", title="Search", icon=":material/search:", default=True),
    st.Page("views/ask.py", title="Ask", icon=":material/forum:"),
    st.Page("views/graph.py", title="Link graph", icon=":material/hub:"),
    st.Page("views/evaluate.py", title="Evaluate", icon=":material/fact_check:"),
    st.Page("views/about.py", title="About the data", icon=":material/database:"),
]
st.navigation(pages).run()
