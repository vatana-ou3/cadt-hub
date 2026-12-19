# CADT Hub — each target is a thin wrapper over `python -m cadthub <cmd>`,
# so it also works on Windows without make (run the python line directly).
PY ?= python

.PHONY: setup ingest datacard test app

setup:
	$(PY) -m pip install -e ".[dev]"

ingest:            ## Phase 1: extract, dedup, chunk moodle_data -> data/processed + DATA_CARD.md
	$(PY) -m cadthub ingest

datacard:          ## re-render data/DATA_CARD.md from the last ingest report
	$(PY) -m cadthub datacard

test:
	$(PY) -m pytest -q
