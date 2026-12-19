"""Text + hyperlink extraction, one extractor per file type.

Every extractor takes raw bytes (so zip members work the same as files on
disk) and returns an Extraction: a list of units (page / slide / sheet / file)
with text, plus the hyperlinks found in them for the web graph.
"""
from __future__ import annotations

import io
import json
import re
import struct
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

from cadthub import config

URL_RE = re.compile(r"https?://[^\s<>\"'()\[\]{}|\\^`]+", re.IGNORECASE)
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​﻿]")


@dataclass
class Unit:
    n: int          # 1-based page / slide / sheet number
    text: str


@dataclass
class Extraction:
    units: list[Unit] = field(default_factory=list)
    unit_kind: str = "file"                                     # page | slide | sheet | cell | file
    links: list[tuple[int, str]] = field(default_factory=list)  # (unit n, url)
    status: str = "ok"                                          # ok | no_text | metadata_only | error
    note: str = ""
    boilerplate_removed: int = 0

    @property
    def text(self) -> str:
        return "\n\n".join(u.text for u in self.units if u.text)


def normalize_text(s: str) -> str:
    """NFKC, drop control chars, re-join hyphenated line breaks, tidy whitespace."""
    s = unicodedata.normalize("NFKC", s)
    s = _CTRL_RE.sub("", s).replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"(\w)-\n(\w)", r"\1\2", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" ?\n ?", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def clean_url(u: str) -> str:
    return u.rstrip(".,;:!?)'\"")


def _text_links(units: list[Unit]) -> list[tuple[int, str]]:
    return [(u.n, clean_url(m.group(0))) for u in units for m in URL_RE.finditer(u.text)]


_PAGE_NUMBER_RE = re.compile(r"(page\s*)?\d{1,4}(\s*(/|of)\s*\d{1,4})?", re.IGNORECASE)
_EDGE_LINES = 2   # page numbers sit in the first/last lines of a page


def strip_boilerplate(units: list[Unit]) -> int:
    """Remove running headers/footers and page numbers. Returns lines removed.

    A header/footer is a short line containing a letter that repeats on most
    pages. Page numbers vary per page, so they are matched by pattern, but only
    at the top or bottom edge: bare numbers mid-page are table data.
    """
    if len(units) < config.BOILERPLATE_MIN_UNITS:
        return 0
    counts: Counter[str] = Counter()
    for u in units:
        counts.update({s for ln in u.text.split("\n")
                       if (s := ln.strip()) and len(s) <= config.BOILERPLATE_MAX_LEN
                       and any(ch.isalpha() for ch in s)})
    threshold = config.BOILERPLATE_FRACTION * len(units)
    boiler = {ln for ln, c in counts.items() if c >= threshold}
    removed = 0
    for k, u in enumerate(units):
        lines = u.text.split("\n")
        kept = []
        for i, ln in enumerate(lines):
            s = ln.strip()
            at_edge = i < _EDGE_LINES or i >= len(lines) - _EDGE_LINES
            # keep the first occurrence: a running title is the real title on page 1
            if (s in boiler and k > 0) or (at_edge and _PAGE_NUMBER_RE.fullmatch(s)):
                removed += 1
                continue
            kept.append(ln)
        u.text = "\n".join(kept).strip()
    return removed


# --- Extractors ---------------------------------------------------------------

def _pdf(data: bytes) -> Extraction:
    import fitz  # PyMuPDF

    ex = Extraction(unit_kind="page")
    with fitz.open(stream=data, filetype="pdf") as doc:
        for i, page in enumerate(doc, start=1):
            ex.units.append(Unit(i, normalize_text(page.get_text("text"))))
            for ln in page.get_links():
                if ln.get("uri", "").lower().startswith(("http://", "https://")):
                    ex.links.append((i, clean_url(ln["uri"])))
    chars = sum(len(u.text) for u in ex.units)
    if ex.units and chars / len(ex.units) < config.MIN_CHARS_PER_PAGE:
        ex.status, ex.note = "no_text", f"likely scanned: {chars} chars over {len(ex.units)} pages"
    return ex


def _pptx(data: bytes) -> Extraction:
    from pptx import Presentation

    ex = Extraction(unit_kind="slide")
    prs = Presentation(io.BytesIO(data))
    for i, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        for shape in slide.shapes:
            parts.extend(_shape_text(shape, i, ex.links))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(notes)
        ex.units.append(Unit(i, normalize_text("\n".join(parts))))
    return ex


def _shape_text(shape, slide_n: int, links: list[tuple[int, str]]) -> list[str]:
    out: list[str] = []
    if hasattr(shape, "shapes"):  # group shape
        for s in shape.shapes:
            out.extend(_shape_text(s, slide_n, links))
        return out
    if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
        for para in shape.text_frame.paragraphs:
            for run in para.runs:
                addr = run.hyperlink.address if run.hyperlink else None
                if addr and addr.lower().startswith(("http://", "https://")):
                    links.append((slide_n, clean_url(addr)))
        out.append(shape.text_frame.text)
    if getattr(shape, "has_table", False) and shape.has_table:
        for row in shape.table.rows:
            out.append(" | ".join(c.text for c in row.cells))
    return out


# Legacy binary .ppt record types (MS-PPT spec)
_PPT_SLIDE = 0x03EE                  # SlideContainer
_PPT_NOTES = 0x03F0                  # NotesContainer
_PPT_MAIN_MASTER = 0x03F8            # MainMasterContainer
_PPT_SLIDE_LIST_WITH_TEXT = 0x0FF0
_PPT_SLIDE_PERSIST_ATOM = 0x03F3
_PPT_TEXT_CHARS_ATOM = 0x0FA0        # UTF-16LE
_PPT_TEXT_BYTES_ATOM = 0x0FA8        # 8-bit
_PPT_SCOPES = {_PPT_SLIDE, _PPT_NOTES, _PPT_MAIN_MASTER, _PPT_SLIDE_LIST_WITH_TEXT}


def _ppt(data: bytes) -> Extraction:
    """Old PowerPoint 97-2003: walk the nested record stream for text atoms.

    Text lives either in each SlideContainer's drawing (newer writers) or in
    the document-level SlideListWithText, split by SlidePersistAtoms (older
    writers). Both are collected; slide containers win when they have text.
    Master and notes text is skipped.
    """
    import olefile

    ole = olefile.OleFileIO(io.BytesIO(data))
    if not ole.exists("PowerPoint Document"):
        return Extraction(status="error", note="no 'PowerPoint Document' stream")
    stream = ole.openstream("PowerPoint Document").read()
    from_slides: list[list[str]] = []
    from_list: list[list[str]] = [[]]
    stack: list[tuple[int, int]] = []        # (end offset, record type) of open containers
    pos = 0
    while pos + 8 <= len(stream):
        while stack and pos >= stack[-1][0]:
            stack.pop()
        ver_inst, rec_type, rec_len = struct.unpack_from("<HHI", stream, pos)
        body = pos + 8
        if (ver_inst & 0x000F) == 0x000F:   # container: descend into children
            stack.append((body + rec_len, rec_type))
            if rec_type == _PPT_SLIDE:
                from_slides.append([])
            pos = body
            continue
        scope = next((t for _, t in reversed(stack) if t in _PPT_SCOPES), None)
        if rec_type == _PPT_SLIDE_PERSIST_ATOM and scope == _PPT_SLIDE_LIST_WITH_TEXT and from_list[-1]:
            from_list.append([])
        elif rec_type in (_PPT_TEXT_CHARS_ATOM, _PPT_TEXT_BYTES_ATOM):
            payload = stream[body: body + rec_len]
            text = (payload.decode("utf-16-le", errors="ignore") if rec_type == _PPT_TEXT_CHARS_ATOM
                    else payload.decode("latin-1", errors="ignore"))
            if text.strip() and text.strip() != "*":    # "*" is the slide-number placeholder
                if scope == _PPT_SLIDE:
                    from_slides[-1].append(text)
                elif scope == _PPT_SLIDE_LIST_WITH_TEXT:
                    from_list[-1].append(text)
        pos = body + rec_len
    slides = from_slides if any(from_slides) else from_list
    ex = Extraction(unit_kind="slide")
    for i, parts in enumerate(slides, start=1):
        ex.units.append(Unit(i, normalize_text("\n".join(parts))))
    ex.links = _text_links(ex.units)
    if not ex.units:
        ex.status, ex.note = "no_text", "no text atoms found"
    return ex


def _docx(data: bytes) -> Extraction:
    import docx

    d = docx.Document(io.BytesIO(data))
    parts = [p.text for p in d.paragraphs]
    for table in d.tables:
        for row in table.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    ex = Extraction(units=[Unit(1, normalize_text("\n".join(parts)))])
    for rel in d.part.rels.values():
        if rel.reltype.endswith("/hyperlink") and rel.is_external:
            if rel.target_ref.lower().startswith(("http://", "https://")):
                ex.links.append((1, clean_url(rel.target_ref)))
    ex.links += _text_links(ex.units)
    return ex


def _ipynb(data: bytes) -> Extraction:
    nb = json.loads(data.decode("utf-8", errors="replace"))
    ex = Extraction(unit_kind="cell")
    for i, cell in enumerate(nb.get("cells", []), start=1):
        src = cell.get("source", "")
        src = "".join(src) if isinstance(src, list) else src
        if cell.get("cell_type") in ("markdown", "code") and src.strip():
            ex.units.append(Unit(i, normalize_text(src)))
    ex.links = _text_links(ex.units)
    return ex


def _xlsx(data: bytes) -> Extraction:
    import openpyxl

    ex = Extraction(unit_kind="sheet")
    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        for i, ws in enumerate(wb.worksheets, start=1):
            lines = [f"Sheet: {ws.title}"]
            for row in ws.iter_rows(max_row=config.SHEET_MAX_ROWS, values_only=True):
                cells = [str(v) for v in row if v not in (None, "")]
                if cells:
                    lines.append(" | ".join(cells))
            ex.units.append(Unit(i, normalize_text("\n".join(lines))))
    finally:
        wb.close()
    ex.links = _text_links(ex.units)
    return ex


def _plain(data: bytes, max_lines: int | None = None) -> Extraction:
    text = data.decode("utf-8", errors="replace")
    if max_lines:
        text = "\n".join(text.splitlines()[:max_lines])
    ex = Extraction(units=[Unit(1, normalize_text(text))])
    ex.links = _text_links(ex.units)
    return ex


_EXTRACTORS = {
    ".pdf": _pdf,
    ".pptx": _pptx,
    ".ppt": _ppt,
    ".docx": _docx,
    ".ipynb": _ipynb,
    ".xlsx": _xlsx,
    ".csv": lambda b: _plain(b, config.CSV_MAX_LINES),
    ".txt": _plain, ".rmd": _plain, ".md": _plain, ".r": _plain, ".py": _plain,
}


def extract(data: bytes, ext: str) -> Extraction:
    """Dispatch on extension; never raises (errors become status='error')."""
    ext = ext.lower()
    fn = _EXTRACTORS.get(ext)
    if fn is None:
        return Extraction(status="metadata_only", note=f"no extractor for {ext or 'no extension'}")
    try:
        ex = fn(data)
    except Exception as e:  # corrupt or unusual files must not stop the pipeline
        return Extraction(status="error", note=f"{type(e).__name__}: {e}")
    if ex.unit_kind in ("page", "slide"):
        ex.boilerplate_removed = strip_boilerplate(ex.units)
    ex.units = [u for u in ex.units if u.text]
    seen: set[tuple[int, str]] = set()
    ex.links = [l for l in ex.links if not (l in seen or seen.add(l))]
    if ex.status == "ok" and not ex.units:
        ex.status, ex.note = "no_text", "extracted text is empty"
    return ex
