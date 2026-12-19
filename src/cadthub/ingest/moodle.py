"""Read Moodle exports (moodle_courses.json + downloads/) into source records.

There is one export per contributor: the primary one in moodle_data/ and
friends' exports in moodle_data/contributors/<name>/, all in the same format.
Each downloaded file becomes one FileSource carrying full provenance
(contributor, course, lecturer, term, section, module, Moodle URL). A file
referenced by several modules keeps every reference in `sources`. File-less
modules such as assignments and quizzes become MoodlePage records.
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


# The scraper captured Moodle's completion badge before the name and the
# accessibility label of the activity type after it:
#   "To do Lab1-Array1D_Submission Assignment", "Completed Array in C File"
_STATUS_PREFIX_RE = re.compile(r"^(?:To do|Completed|Done|Continue|Not completed)\s*:?\s+", re.IGNORECASE)
_TYPE_SUFFIX = {"resource": "File", "assign": "Assignment", "folder": "Folder", "quiz": "Quiz",
                "hvp": "Interactive Content", "url": "URL", "pdfannotator": "PDF Annotation",
                "forum": "Forum", "attendance": "Attendance", "page": "Page", "book": "Book",
                "lesson": "Lesson"}


def clean_module_name(name: str | None, module_type: str) -> str:
    s = _STATUS_PREFIX_RE.sub("", clean_text(name))
    label = _TYPE_SUFFIX.get(module_type)
    if label:
        for suffix in (label, label.split()[-1]):      # "Interactive Content" or just "Content"
            if s.endswith(" " + suffix):
                s = s[: -len(suffix) - 1]
                break
    return s.strip() or clean_text(name)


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
class Export:
    """One person's Moodle export: <root>/moodle_courses.json + <root>/downloads/."""
    contributor: str
    root: Path

    @property
    def json_path(self) -> Path:
        return self.root / "moodle_courses.json"

    @property
    def downloads(self) -> Path:
        return self.root / "downloads"


@dataclass
class FileSource:
    path: Path                     # absolute path on disk
    rel_path: str                  # posix path relative to project root
    course: Course
    contributor: str
    sources: list[ModuleRef] = field(default_factory=list)


@dataclass
class MoodlePage:
    course: Course
    module: ModuleRef
    contributors: list[str] = field(default_factory=list)


def discover_exports() -> list[Export]:
    """The primary export in moodle_data/ plus every moodle_data/contributors/<name>/."""
    exports = []
    if config.MOODLE_JSON.is_file():
        exports.append(Export(config.PRIMARY_CONTRIBUTOR, config.MOODLE_DIR))
    if config.CONTRIBUTORS_DIR.is_dir():
        for d in sorted(config.CONTRIBUTORS_DIR.iterdir()):
            if (d / "moodle_courses.json").is_file():
                exports.append(Export(d.name, d))
    return exports


def resolve_file(export: Export, raw_path: str) -> Path:
    """JSON paths look like 'moodle_data\\downloads\\<course>\\<file>' whoever exported
    them, so re-anchor everything from 'downloads/' onto this export's folder."""
    p = raw_path.replace("\\", "/")
    i = p.find("downloads/")
    return export.root / p[i:] if i >= 0 else export.root / p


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


def load_moodle(exports: list[Export] | None = None) -> tuple[list[Course], list[FileSource], list[MoodlePage]]:
    """Merge all exports. Courses and file-less pages shared by several people
    (same course_id / module_id) are kept once; files stay per export and
    overlapping copies are merged later by deduplication."""
    exports = discover_exports() if exports is None else exports
    courses: dict[int, Course] = {}
    files: dict[str, FileSource] = {}
    pages: dict[int, MoodlePage] = {}
    for ex in exports:
        for c in json.loads(ex.json_path.read_text(encoding="utf-8")):
            course = courses.setdefault(c["course_id"], _course(c))
            for sec in c.get("sections", []):
                for m in sec.get("modules", []):
                    ref = ModuleRef(
                        section=clean_text(sec.get("section_name")) or None,
                        module_id=m["module_id"],
                        module_type=m["type"],
                        module_name=clean_module_name(m["name"], m["type"]),
                        source_url=m["url"],
                    )
                    if not m.get("files"):
                        if m["type"] in config.MOODLE_PAGE_TYPES:
                            page = pages.setdefault(m["module_id"], MoodlePage(course, ref))
                            if ex.contributor not in page.contributors:
                                page.contributors.append(ex.contributor)
                        continue
                    for f in m["files"]:
                        path = resolve_file(ex, f)
                        rel = path.relative_to(config.ROOT).as_posix()
                        if rel not in files:
                            files[rel] = FileSource(path, rel, course, ex.contributor)
                        files[rel].sources.append(ref)
    return list(courses.values()), list(files.values()), list(pages.values())


def orphan_files(known: list[FileSource], exports: list[Export] | None = None) -> list[FileSource]:
    """Files under an export's downloads/ that its JSON does not reference (kept, flagged)."""
    exports = discover_exports() if exports is None else exports
    seen = {f.rel_path for f in known}
    course_of_folder = {(f.contributor, f.path.relative_to(config.ROOT).parent.name): f.course for f in known}
    out = []
    for ex in exports:
        if not ex.downloads.is_dir():
            continue
        for p in sorted(ex.downloads.rglob("*")):
            rel = p.relative_to(config.ROOT).as_posix()
            if not p.is_file() or rel in seen:
                continue
            folder = p.relative_to(ex.downloads).parts[0]
            course = course_of_folder.get((ex.contributor, folder)) or Course(-1, folder, "", folder, [], None)
            out.append(FileSource(p, rel, course, ex.contributor))
    return out
