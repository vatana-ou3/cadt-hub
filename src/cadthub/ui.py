"""Presentation helpers for the Streamlit app (no Streamlit imports, so they are unit-testable)."""
from __future__ import annotations

import html
import json
import mimetypes
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from cadthub import config
from cadthub.index.inverted_index import LexicalIndex

# File-type groups shown as filters (label -> index file types)
TYPE_GROUPS = {
    "PDF": ("pdf",),
    "Slides": ("pptx", "ppt"),
    "Notebook": ("ipynb",),
    "Word": ("docx",),
    "Spreadsheet": ("xlsx", "csv"),
    "Text & code": ("txt", "md", "rmd", "r", "py"),
    "Video": ("mp4", "flv"),
    "Moodle page": ("moodle-page",),
}
TYPE_LABEL = {t: label for label, types in TYPE_GROUPS.items() for t in types}
YEARS = ("Y1", "Y2", "Y3", "Y4")
METHOD_LABELS = {"bm25": "BM25", "tfidf": "TF-IDF", "boolean": "Boolean",
                 "dense": "Dense", "hybrid": "Hybrid", "rerank": "Hybrid + rerank"}
LEXICAL_METHODS = ("bm25", "tfidf", "boolean")


def available_methods() -> tuple[str, ...]:
    """Lexical methods always; dense ones only when the embedding index and libraries exist."""
    try:
        import sentence_transformers  # noqa: F401
        from cadthub.dense.index import DEFAULT_MODEL, index_path
    except ImportError:
        return LEXICAL_METHODS
    return ("rerank", "hybrid", "dense") + LEXICAL_METHODS if index_path(DEFAULT_MODEL).is_file() else LEXICAL_METHODS
UNIT_NAMES = {"page": "page", "slide": "slide", "sheet": "sheet", "cell": "cell"}


@dataclass
class Facets:
    courses: list[tuple[str, int]]       # (course title, documents)
    types: list[tuple[str, int]]         # (type group label, documents)
    years: list[tuple[str, int]]
    contributors: list[tuple[str, int]]


def facets(index: LexicalIndex) -> Facets:
    docs = index.docs
    courses = Counter(d["course_title"] for d in docs if d["course_title"])
    types = Counter(TYPE_LABEL.get(d["file_type"], "Other") for d in docs)
    years = Counter((d["term"] or "")[:2] for d in docs if d["term"])
    contributors = Counter(c for d in docs for c in d["contributors"] or [])
    return Facets(
        courses=sorted(courses.items()),
        types=[(label, types[label]) for label in TYPE_GROUPS if types[label]],
        years=[(y, years[y]) for y in YEARS if years[y]],
        contributors=sorted(contributors.items(), key=lambda kv: (-kv[1], kv[0])),
    )


def _quote(value: str) -> str:
    return '"' + value.replace('"', "") + '"'


def build_filters(courses=(), years=(), type_groups=(), contributors=()) -> str:
    """Facet selections -> Boolean filter query: OR within a facet, AND across facets."""
    groups = [
        [f"course:{_quote(c)}" for c in courses],
        [f"term:{y}" for y in years],
        [f"type:{t}" for g in type_groups for t in TYPE_GROUPS.get(g, ())],
        [f"contributor:{_quote(c)}" for c in contributors],
    ]
    parts = [g[0] if len(g) == 1 else "(" + " OR ".join(g) + ")" for g in groups if g]
    return " AND ".join(parts)


_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


def snippet_html(snippet: str) -> str:
    """'… the **chi-square** test …' -> escaped HTML with <mark> highlights.

    Escaping first means course text can never inject markup, and characters
    such as $ * _ stay literal (no accidental LaTeX or italics)."""
    return _BOLD_RE.sub(r"<mark>\1</mark>", html.escape(snippet))


def location(doc: dict, units: tuple[int, int] | None) -> str:
    """'pages 12–14', 'slide 3', or '' for files without page structure."""
    if not units or units[0] <= 0:
        return ""
    name = UNIT_NAMES.get(doc.get("unit_kind") or "", "")
    if not name:
        return ""
    a, b = units
    return f"{name} {a}" if a == b else f"{name}s {a}–{b}"


def file_label(doc: dict) -> str:
    return TYPE_LABEL.get(doc["file_type"], doc["file_type"].upper())


@lru_cache(maxsize=1)
def doc_extras() -> dict[str, dict]:
    """doc_id -> duplicate copies and related documents (not stored in the index)."""
    out = {}
    with config.DOCS_JSONL.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out[d["doc_id"]] = {"filename": d["filename"], "file_type": d["file_type"],
                                "duplicates": [x["doc_id"] for x in d.get("duplicates", [])],
                                "near": [x["doc_id"] for x in d.get("near_duplicates", [])],
                                "local_path": d["local_path"], "archive_member": d["archive_member"]}
    return out


def other_formats(doc_id: str) -> list[str]:
    """File types of merged duplicate copies, e.g. ['rmd'] for a PDF rendered from R Markdown."""
    extras = doc_extras()
    me = extras.get(doc_id, {})
    return sorted({extras[d]["file_type"] for d in me.get("duplicates", [])
                   if d in extras and extras[d]["file_type"] != me.get("file_type")})


def download_name(doc: dict) -> str | None:
    if doc.get("archive_member"):
        return Path(doc["archive_member"]).name
    return Path(doc["local_path"]).name if doc.get("local_path") else None


def file_bytes(doc: dict) -> bytes:
    """Raw bytes of a document's file (zip members are read from their archive)."""
    path = config.ROOT / doc["local_path"]
    if doc.get("archive_member"):
        with zipfile.ZipFile(path) as zf:
            return zf.read(doc["archive_member"])
    return path.read_bytes()


def mime_type(name: str) -> str:
    return mimetypes.guess_type(name)[0] or "application/octet-stream"
