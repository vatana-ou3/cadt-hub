# CADT Hub — each target is a thin wrapper over `python -m cadthub <cmd>`,
# so it also works on Windows without make (run the python line directly).
PY ?= python

.PHONY: setup ingest datacard index compare test app

setup:
	$(PY) -m pip install -e ".[dev]"

ingest:            ## Phase 1: extract, dedup, chunk moodle_data -> data/processed + DATA_CARD.md
	$(PY) -m cadthub ingest

datacard:          ## re-render data/DATA_CARD.md from the last ingest report
	$(PY) -m cadthub datacard

index:             ## Phase 2: inverted index -> data/index/
	$(PY) -m cadthub index

compare:           ## Phase 3: TF-IDF vs BM25 -> eval/ranking_comparison.md
	$(PY) -m cadthub compare

app:               ## Phase 4: search app at http://localhost:8501
	$(PY) -m streamlit run app/Home.py

test:
	$(PY) -m pytest -q
