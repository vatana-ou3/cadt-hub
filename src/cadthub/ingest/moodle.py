"""Read the Moodle export (moodle_courses.json) into source records.

Each downloaded file becomes one FileSource carrying full provenance
(course, lecturer, term, section, module, Moodle URL). A file referenced by
several modules keeps every reference in `sources`. File-less modules such as
assignments and quizzes become MoodlePage records (title + link only).
"""
from __future__ import annotations

import hashlib
import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from cadthub import config

_TITLE = r"(?:H\.E\.?\s+)?(?:Dr|Mr|Ms|Mrs|Lect)\.?"
# Name words must not be the next title ("Born Seanghort Lect.VAN MARADY")
_WORD = r"(?!Lect|(?:Lab|Wrap|Dr|Mr|Ms|Mrs)\b)[A-Z][A-Za-z]+"
_NAME = rf"({_WORD}(?:\s+{_WORD}){{1,2}})"
_LECTURER_RE = re.compile(_TITLE + r"\s*" + _NAME)
_TERM_RE = re.compile(r"Y(\d)(?:T(\d))?")
_CODE_PREFIX_RE = re.compile(r"^[A-Z0-9]+-DS-")


def clean_text(s: str | None) -> str:
    """Unescape HTML entities (&#38;) and normalise non-breaking spaces."""
    if not s:
        return ""
    return re.sub(r"\s+", " ", html.unescape(s).replace("\xa0", " ")).strip()


def parse_lecturers(course_name: str) -> list[str]:
    """'CSG10Y4T1-DS-NLP (Lecturer: Mr. NAY Virakboth - Lab, ...)' -> ['Nay Virakboth', ...]."""
    names: list[str] = []
    for m in _LECTURER_RE.finditer(clean_text(course_name)):
        name = " ".join(w.capitalize() for w in m.group(1).split())
        if name not in names:
            names.append(name)
    return names


def parse_term(course_name: str, shortname: str) -> str | None:
    """Year/term like 'Y3T1' (or 'Y2' when only the year is known)."""
    for s in (shortname, course_name):
        m = _TERM_RE.search(s or "")
        if m:
            return f"Y{m.group(1)}" + (f"T{m.group(2)}" if m.group(2) else "")
    return None


def course_title(course_name: str) -> str:
    """Human course title without code prefix and lecturer suffix."""
    s = _CODE_PREFIX_RE.sub("", clean_text(course_name))
    s = re.split(r"\(|Lect", s, maxsplit=1)[0]
    return s.strip(" -") or clean_text(course_name)


def make_doc_id(rel_path: str, member: str | None = None) -> str:
    key = rel_path if member is None else f"{rel_path}::{member}"
    return "d_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]


@dataclass
class Course:
    course_id: int
    course_name: str
    course_shortname: str
    course_title: str
    lecturers: list[str]
    term: str | None


@dataclass
class ModuleRef:
    section: str | None
    module_id: int
    module_type: str
    module_name: str
    source_url: str


@dataclass
class FileSource:
    path: Path                     # absolute path on disk
    rel_path: str                  # posix path relative to project root
    course: Course
    sources: list[ModuleRef] = field(default_factory=list)


@dataclass
class MoodlePage:
    course: Course
    module: ModuleRef


def _course(c: dict) -> Course:
    name = clean_text(c["course_name"])
    return Course(
        course_id=c["course_id"],
        course_name=name,
        course_shortname=c.get("course_shortname") or "",
        course_title=course_title(name),
        lecturers=parse_lecturers(name),
        term=parse_term(name, c.get("course_shortname") or ""),
    )


def load_moodle(json_path: Path = config.MOODLE_JSON) -> tuple[list[Course], list[FileSource], list[MoodlePage]]:
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    courses: list[Course] = []
    files: dict[str, FileSource] = {}
    pages: list[MoodlePage] = []
    for c in raw:
        course = _course(c)
        courses.append(course)
        for sec in c.get("sections", []):
            for m in sec.get("modules", []):
                ref = ModuleRef(
                    section=clean_text(sec.get("section_name")) or None,
                    module_id=m["module_id"],
                    module_type=m["type"],
                    module_name=clean_text(m["name"]),
                    source_url=m["url"],
                )
                if not m.get("files"):
                    if m["type"] in config.MOODLE_PAGE_TYPES:
                        pages.append(MoodlePage(course, ref))
                    continue
                for f in m["files"]:
                    rel = f.replace("\\", "/")
                    if rel not in files:
                        files[rel] = FileSource(config.ROOT / rel, rel, course)
                    files[rel].sources.append(ref)
    return courses, list(files.values()), pages


def orphan_files(known: list[FileSource]) -> list[FileSource]:
    """Files under downloads/ that the JSON does not reference (kept, flagged)."""
    seen = {f.rel_path for f in known}
    by_folder = {}
    for f in known:
        by_folder.setdefault(Path(f.rel_path).parts[2], f.course)
    out = []
    for p in sorted(config.MOODLE_DOWNLOADS.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(config.ROOT).as_posix()
        if rel in seen:
            continue
        folder = Path(rel).parts[2]
        course = by_folder.get(folder) or Course(-1, folder, "", folder, [], None)
        out.append(FileSource(p, rel, course))
    return out
