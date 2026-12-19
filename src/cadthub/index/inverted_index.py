"""Positional inverted index, built from scratch.

Two indexes share one structure:
  body  - over passages (chunks.jsonl); posting ids are chunk numbers
  meta  - over documents: title, file name, module, course, lecturers;
          posting ids are document numbers
Postings for a term are kept in four flat arrays (ids, tfs, offsets,
positions) instead of millions of small Python objects, so the whole corpus
fits comfortably in memory and pickles in a few seconds.
"""
from __future__ import annotations

import json
import pickle
import time
from array import array
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from cadthub import config
from cadthub.index.text import Analyzer, AnalyzerConfig

INDEX_VERSION = 2   # 2: AnalyzerConfig.acronyms

# Lightweight per-document fields kept in the index for filters and display
DOC_FIELDS = ("doc_id", "title", "filename", "file_type", "course_title", "course_name", "lecturers",
              "term", "module_type", "module_name", "source_url", "local_path", "archive_member",
              "unit_kind", "contributors", "status")


class Postings:
    """Sorted postings list of one term: ids[i] occurs tfs[i] times at
    pos[offs[i]:offs[i+1]]."""
    __slots__ = ("ids", "tfs", "offs", "pos")

    def __init__(self):
        self.ids = array("I")
        self.tfs = array("I")
        self.offs = array("I", [0])
        self.pos = array("I")

    def add(self, item: int, positions: list[int]) -> None:
        self.ids.append(item)
        self.tfs.append(len(positions))
        self.pos.extend(positions)
        self.offs.append(len(self.pos))

    @property
    def df(self) -> int:
        return len(self.ids)

    def positions(self, i: int) -> array:
        return self.pos[self.offs[i]:self.offs[i + 1]]

    def __getstate__(self):
        return (self.ids, self.tfs, self.offs, self.pos)

    def __setstate__(self, state):
        self.ids, self.tfs, self.offs, self.pos = state


@dataclass
class FieldIndex:
    """term -> Postings, plus the length (in terms) of every indexed item."""
    postings: dict[str, Postings] = field(default_factory=dict)
    lengths: array = field(default_factory=lambda: array("I"))

    def add(self, item: int, analyzed: list[tuple[str, int]]) -> None:
        assert item == len(self.lengths), "items must be added in order"
        by_term: dict[str, list[int]] = defaultdict(list)
        for term, pos in analyzed:
            by_term[term].append(pos)
        for term, positions in by_term.items():
            p = self.postings.get(term)
            if p is None:
                p = self.postings[term] = Postings()
            p.add(item, positions)
        self.lengths.append(len(analyzed))

    @property
    def n(self) -> int:
        return len(self.lengths)

    @property
    def total_terms(self) -> int:
        return sum(self.lengths)

    @property
    def avg_length(self) -> float:
        return self.total_terms / self.n if self.n else 0.0

    def df(self, term: str) -> int:
        p = self.postings.get(term)
        return p.df if p else 0


def meta_text(doc: dict) -> str:
    parts = [doc.get("title"), doc.get("filename"), doc.get("module_name"),
             doc.get("course_title"), " ".join(doc.get("lecturers") or [])]
    return "\n".join(p for p in parts if p)


@dataclass
class LexicalIndex:
    analyzer_cfg: AnalyzerConfig
    docs: list[dict]                  # DOC_FIELDS per document
    chunk_ids: list[str]
    chunk_doc: array                  # chunk number -> document number
    chunk_units: array                # flat [unit_start, unit_end] per chunk
    body: FieldIndex
    meta: FieldIndex
    built: str = ""
    build_seconds: float = 0.0
    version: int = INDEX_VERSION

    @property
    def analyzer(self) -> Analyzer:
        return Analyzer(self.analyzer_cfg)

    def units(self, chunk: int) -> tuple[int, int]:
        return self.chunk_units[2 * chunk], self.chunk_units[2 * chunk + 1]

    # --- build / persist -----------------------------------------------------

    @classmethod
    def build(cls, cfg: AnalyzerConfig = AnalyzerConfig(),
              docs_path: Path | None = None, chunks_path: Path | None = None) -> "LexicalIndex":
        t0 = time.time()
        analyzer = Analyzer(cfg)
        docs_path = docs_path or config.DOCS_JSONL
        chunks_path = chunks_path or config.CHUNKS_JSONL
        if not chunks_path.is_file():
            raise FileNotFoundError(f"{chunks_path} missing: run `python -m cadthub ingest` first")

        # Only documents that own chunks are searchable (canonical, non-archive)
        with chunks_path.open(encoding="utf-8") as f:
            chunks = [json.loads(line) for line in f]
        wanted = {c["doc_id"] for c in chunks}
        docs: list[dict] = []
        doc_no: dict[str, int] = {}
        with docs_path.open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d["doc_id"] in wanted:
                    doc_no[d["doc_id"]] = len(docs)
                    docs.append({k: d.get(k) for k in DOC_FIELDS})

        meta = FieldIndex()
        for i, d in enumerate(docs):
            meta.add(i, analyzer.analyze(meta_text(d)))

        body = FieldIndex()
        chunk_ids, chunk_doc, chunk_units = [], array("I"), array("I")
        for i, c in enumerate(chunks):
            body.add(i, analyzer.analyze(c["text"]))
            chunk_ids.append(c["chunk_id"])
            chunk_doc.append(doc_no[c["doc_id"]])
            chunk_units.extend((c["unit_start"], c["unit_end"]))

        return cls(cfg, docs, chunk_ids, chunk_doc, chunk_units, body, meta,
                   built=time.strftime("%Y-%m-%d %H:%M"), build_seconds=round(time.time() - t0, 1))

    @staticmethod
    def path_for(cfg: AnalyzerConfig) -> Path:
        return config.INDEX_DIR / f"lexical-{cfg.key}.pkl"

    def save(self, path: Path | None = None) -> Path:
        path = path or self.path_for(self.analyzer_cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    @classmethod
    def load(cls, cfg: AnalyzerConfig = AnalyzerConfig(), path: Path | None = None) -> "LexicalIndex":
        path = path or cls.path_for(cfg)
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing: run `python -m cadthub index` first")
        with path.open("rb") as f:
            idx = pickle.load(f)
        if getattr(idx, "version", None) != INDEX_VERSION:
            raise RuntimeError(f"{path} is from an older index version: rebuild with `python -m cadthub index`")
        return idx

    # --- reporting -----------------------------------------------------------

    def stats(self, top: int = 20) -> dict:
        by_df = sorted(self.body.postings.items(), key=lambda kv: -kv[1].df)[:top]
        return {
            "analyzer": self.analyzer_cfg.key,
            "documents": len(self.docs),
            "passages": self.body.n,
            "vocabulary_body": len(self.body.postings),
            "vocabulary_meta": len(self.meta.postings),
            "terms_indexed": self.body.total_terms,
            "avg_passage_terms": round(self.body.avg_length, 1),
            "postings_entries": sum(p.df for p in self.body.postings.values()),
            "singleton_terms": sum(1 for p in self.body.postings.values() if p.df == 1),
            "top_df_terms": [(t, p.df) for t, p in by_df],
            "build_seconds": self.build_seconds,
        }
