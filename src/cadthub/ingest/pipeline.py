"""Phase 1 pipeline: Moodle export -> extracted, de-duplicated, chunked JSONL.

Outputs (data/processed/):
  docs.jsonl     one record per document: provenance + per-unit text
  chunks.jsonl   retrieval passages of canonical (non-duplicate) documents
  links.jsonl    hyperlinks found in documents (input to the web graph)
  ingest_report.json  statistics used by DATA_CARD.md
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import zipfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path, PurePosixPath

from cadthub import config
from cadthub.ingest import chunk, dedup, moodle
from cadthub.ingest.extract import Extraction, extract

# Preference when choosing which copy of a duplicate to keep
_TYPE_RANK = {".pdf": 0, ".pptx": 1, ".docx": 2, ".ipynb": 3, ".md": 4, ".rmd": 5, ".ppt": 6}


def _base_record(src: moodle.FileSource, doc_id: str, filename: str, ext: str,
                 size: int, sha: str, member: str | None) -> dict:
    c = src.course
    first = src.sources[0] if src.sources else None
    # The module name describes a single file well ("Array in C"), but a folder
    # module ("Lesson Documents") holds many files, so those use their own name.
    if member or first is None or first.module_type == "folder":
        title = PurePosixPath(filename).stem
    else:
        title = first.module_name
    return {
        "doc_id": doc_id,
        "title": title,
        "filename": filename,
        "file_type": ext.lstrip(".") or "none",
        "course_id": c.course_id,
        "course_name": c.course_name,
        "course_title": c.course_title,
        "course_shortname": c.course_shortname,
        "lecturers": c.lecturers,
        "term": c.term,
        "module_type": first.module_type if first else None,
        "module_name": first.module_name if first else None,
        "source_url": first.source_url if first else None,
        "sources": [asdict(s) for s in src.sources],
        "local_path": src.rel_path,
        "archive_member": member,
        "size_bytes": size,
        "sha256": sha,
        "in_moodle_json": bool(src.sources),
        "contributors": [src.contributor],
    }


def _with_extraction(rec: dict, ex: Extraction) -> dict:
    rec.update({
        "status": ex.status,
        "status_note": ex.note,
        "unit_kind": ex.unit_kind,
        "n_units": len(ex.units),
        "n_words": sum(len(u.text.split()) for u in ex.units),
        "boilerplate_lines_removed": ex.boilerplate_removed,
        "units": [{"n": u.n, "text": u.text} for u in ex.units],
        "_links": ex.links,
    })
    return rec


def _metadata_only(rec: dict, note: str) -> dict:
    return _with_extraction(rec, Extraction(status="metadata_only", note=note))


def _zip_members(src: moodle.FileSource) -> list[dict]:
    """Index text-bearing members of a zip as their own documents."""
    out = []
    with zipfile.ZipFile(src.path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = {p.lower() for p in PurePosixPath(info.filename).parts[:-1]}
            name = PurePosixPath(info.filename).name
            ext = PurePosixPath(name).suffix.lower()
            if (parts & config.ZIP_SKIP_DIR_PARTS or name.startswith(".")
                    or ext not in config.TEXT_EXTS or info.file_size > config.ZIP_MAX_MEMBER_BYTES):
                continue
            data = zf.read(info)
            rec = _base_record(src, moodle.make_doc_id(src.rel_path, info.filename), name, ext,
                               len(data), hashlib.sha256(data).hexdigest(), info.filename)
            out.append(_with_extraction(rec, extract(data, ext)))
    return out


def _process_file(src: moodle.FileSource) -> list[dict]:
    ext = src.path.suffix.lower()
    data = src.path.read_bytes()
    rec = _base_record(src, moodle.make_doc_id(src.rel_path), src.path.name, ext,
                       len(data), hashlib.sha256(data).hexdigest(), None)
    if ext in config.ARCHIVE_EXTS:
        members = _zip_members(src)
        rec = _metadata_only(rec, f"archive: {len(members)} text members indexed separately")
        rec["archive_children"] = [m["doc_id"] for m in members]
        return [rec] + members
    if ext in config.MEDIA_EXTS:
        return [_metadata_only(rec, "media file: indexed by title only")]
    return [_with_extraction(rec, extract(data, ext))]


def _page_record(p: moodle.MoodlePage) -> dict:
    c, m = p.course, p.module
    rec = {
        "doc_id": f"m_{m.module_id}",
        "title": m.module_name,
        "filename": None,
        "file_type": "moodle-page",
        "course_id": c.course_id,
        "course_name": c.course_name,
        "course_title": c.course_title,
        "course_shortname": c.course_shortname,
        "lecturers": c.lecturers,
        "term": c.term,
        "module_type": m.module_type,
        "module_name": m.module_name,
        "source_url": m.source_url,
        "sources": [asdict(m)],
        "local_path": None,
        "archive_member": None,
        "size_bytes": 0,
        "sha256": None,
        "in_moodle_json": True,
        "contributors": list(p.contributors),
    }
    return _metadata_only(rec, f"Moodle {m.module_type} page without downloadable files")


def _canonical_key(d: dict) -> tuple:
    return (not d["in_moodle_json"], d["archive_member"] is not None,
            _TYPE_RANK.get("." + d["file_type"], 9), -d["n_words"], d["doc_id"])


_CHAPTER_PREFIX_RE = re.compile(r"^ch(apter)?\s*\d+\s*[-_.]\s*", re.IGNORECASE)


def _work_stem(d: dict) -> str:
    """'Ch 9- boxplots_violins.Rmd' and 'docs/boxplots_violins.md' -> 'boxplots_violins'."""
    return _CHAPTER_PREFIX_RE.sub("", PurePosixPath(d["filename"]).stem.lower()).strip()


def _folder(d: dict) -> str:
    """Directory a document lives in (inside its archive for zip members)."""
    if d["archive_member"]:
        return f"{d['local_path']}::{PurePosixPath(d['archive_member']).parent}"
    return str(PurePosixPath(d["local_path"]).parent)


def _same_work(a: dict, b: dict) -> bool:
    """Source and rendered versions of one file inside the same archive (e.g. .Rmd vs .md)."""
    return (a["archive_member"] is not None and a["local_path"] == b["local_path"]
            and _work_stem(a) == _work_stem(b))


def _resolve_duplicates(docs: list[dict]) -> dict:
    """Mark exact + near duplicates (union-find, so chains collapse to one
    canonical copy); returns stats. Mutates docs in place."""
    by_id = {d["doc_id"]: d for d in docs}
    parent: dict[str, str] = {}
    why: dict[str, tuple[str, float]] = {}

    def root(i: str) -> str:
        while i in parent:
            i = parent[i]
        return i

    def union(a: str, b: str, reason: str, score: float = 1.0) -> int:
        ra, rb = root(a), root(b)
        if ra == rb:
            return 0
        keep, drop = sorted((by_id[ra], by_id[rb]), key=_canonical_key)
        parent[drop["doc_id"]] = keep["doc_id"]
        why[drop["doc_id"]] = (reason, score)
        return 1

    textual = [d for d in docs if d["status"] == "ok"]
    stats = Counter()
    # 1) identical bytes, 2) identical normalised text
    for key, reason in ((lambda d: d["sha256"], "exact_bytes"),
                        (lambda d: dedup.text_fingerprint(_full_text(d)), "exact_text")):
        groups: dict[str, list[str]] = {}
        for d in textual:
            if d["doc_id"] not in parent:
                groups.setdefault(key(d), []).append(d["doc_id"])
        for g in groups.values():
            for other in g[1:]:
                stats[reason] += union(g[0], other, reason)
    # 3) near-duplicates via MinHash
    pairs = dedup.near_duplicates({d["doc_id"]: _full_text(d) for d in textual if d["doc_id"] not in parent})
    related = []
    for p in pairs:
        if p.jaccard >= config.DUP_JACCARD:
            stats["near_duplicate"] += union(p.a, p.b, "near_duplicate", p.jaccard)
        elif _same_work(by_id[p.a], by_id[p.b]):
            stats["same_work_version"] += union(p.a, p.b, "same_work_version", p.jaccard)
        else:
            related.append(p)
    # 4) same folder + same name in another format (source vs rendered)
    groups: dict[tuple[str, str], list[dict]] = {}
    for d in textual:
        if d["doc_id"] not in parent:
            groups.setdefault((_folder(d), PurePosixPath(d["filename"]).stem.lower()), []).append(d)
    for g in groups.values():
        for x in range(len(g)):
            for y in range(x + 1, len(g)):
                jac = dedup.jaccard(dedup.shingles(_full_text(g[x])), dedup.shingles(_full_text(g[y])))
                if jac >= config.SAME_NAME_JACCARD:
                    stats["same_work_version"] += union(g[x]["doc_id"], g[y]["doc_id"],
                                                        "same_work_version", round(jac, 4))

    for d in docs:
        d["duplicate_of"] = root(d["doc_id"]) if d["doc_id"] in parent else None
        d["duplicates"] = []
        d["near_duplicates"] = []
    for i, (reason, score) in why.items():
        keep = by_id[root(i)]
        keep["duplicates"].append({"doc_id": i, "reason": reason, "jaccard": score})
        # the same lecture file downloaded by several friends: credit everyone on the kept copy
        keep["contributors"] += [c for c in by_id[i]["contributors"] if c not in keep["contributors"]]
    seen: set[tuple[str, str]] = set()
    for p in related:
        ra, rb = root(p.a), root(p.b)
        if ra == rb or (min(ra, rb), max(ra, rb)) in seen:
            continue
        seen.add((min(ra, rb), max(ra, rb)))
        by_id[ra]["near_duplicates"].append({"doc_id": rb, "jaccard": p.jaccard})
        by_id[rb]["near_duplicates"].append({"doc_id": ra, "jaccard": p.jaccard})
    stats["related_pairs_kept"] = len(seen)
    return dict(stats)


def _full_text(d: dict) -> str:
    return "\n\n".join(u["text"] for u in d["units"])


def _synthetic_text(d: dict) -> str:
    """Searchable stand-in for documents with no extractable text."""
    kind = {"moodle-page": f"Moodle {d['module_type']}"}.get(d["file_type"], f"{d['file_type']} file")
    return f"{d['title']}. {kind} in {d['course_title']}."


def _write_jsonl(path: Path, rows) -> int:
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def run(verbose: bool = True) -> dict:
    t0 = time.time()
    log = print if verbose else (lambda *a, **k: None)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    exports = moodle.discover_exports()
    if not exports:
        raise SystemExit(f"No Moodle export found: expected {config.MOODLE_JSON}")
    courses, files, pages = moodle.load_moodle(exports)
    orphans = moodle.orphan_files(files, exports)
    log(f"[ingest] exports: {', '.join(e.contributor for e in exports)}")
    log(f"[ingest] {len(courses)} courses, {len(files)} files in JSON, "
        f"{len(orphans)} orphan files, {len(pages)} file-less Moodle pages")

    docs: list[dict] = []
    for i, src in enumerate(files + orphans, start=1):
        recs = _process_file(src)
        docs.extend(recs)
        top = recs[0]
        log(f"  [{i:3d}/{len(files) + len(orphans)}] {top['status']:<13} {top['file_type']:<5} "
            f"{top['n_units']:4d} units  {src.path.name[:70]}"
            + (f"  (+{len(recs) - 1} members)" if len(recs) > 1 else ""))
    docs.extend(_page_record(p) for p in pages)

    dup_stats = _resolve_duplicates(docs)
    log(f"[dedup] {dup_stats}")

    links = []
    for d in docs:
        for unit, url in d.pop("_links"):
            links.append({"doc_id": d["doc_id"], "unit": unit, "url": url})

    chunks = []
    for d in docs:
        if d["duplicate_of"] or d.get("archive_children"):
            continue
        units = d["units"] if d["status"] == "ok" else [{"n": 0, "text": _synthetic_text(d)}]
        for c in chunk.chunk_units(units):
            chunks.append({"chunk_id": f"{d['doc_id']}#{c['ord']}", "doc_id": d["doc_id"],
                           "synthetic": d["status"] != "ok", **c})

    n_docs = _write_jsonl(config.DOCS_JSONL, docs)
    n_chunks = _write_jsonl(config.CHUNKS_JSONL, chunks)
    n_links = _write_jsonl(config.LINKS_JSONL, links)

    report = _report(exports, courses, docs, chunks, links, dup_stats, orphans, time.time() - t0)
    config.INGEST_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"[done] {n_docs} docs, {n_chunks} chunks, {n_links} links -> {config.PROCESSED_DIR} "
        f"({report['seconds']}s)")
    return report


def _report(exports, courses, docs, chunks, links, dup_stats, orphans, seconds) -> dict:
    indexed = [d for d in docs if not d["duplicate_of"] and not d.get("archive_children")]
    per_course = Counter(d["course_title"] for d in indexed)
    return {
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "seconds": round(seconds, 1),
        "contributors": [e.contributor for e in exports],
        # indexed docs each contributor has a copy of, and how many only they have
        "by_contributor": {e.contributor: {
            "docs": sum(e.contributor in d["contributors"] for d in indexed),
            "unique": sum(d["contributors"] == [e.contributor] for d in indexed),
        } for e in exports},
        "n_courses": len(courses),
        "n_courses_with_docs": len(per_course),
        "n_records": len(docs),
        "n_indexed_docs": len(indexed),
        "n_chunks": len(chunks),
        "n_synthetic_chunks": sum(c["synthetic"] for c in chunks),
        "n_links": len(links),
        "n_unique_link_urls": len({l["url"] for l in links}),
        "n_orphan_files": len(orphans),
        "total_words_indexed": sum(d["n_words"] for d in indexed),
        "boilerplate_lines_removed": sum(d["boilerplate_lines_removed"] for d in docs),
        "by_status": dict(Counter(d["status"] for d in docs)),
        "by_file_type": dict(Counter(d["file_type"] for d in docs).most_common()),
        "indexed_by_file_type": dict(Counter(d["file_type"] for d in indexed).most_common()),
        "by_course": dict(per_course.most_common()),
        "dedup": dup_stats,
        "duplicates": [{"doc": d["doc_id"], "title": d["title"], "kept": d["duplicate_of"]}
                       for d in docs if d["duplicate_of"]],
        "problems": [{"doc": d["doc_id"], "file": d["local_path"], "member": d["archive_member"],
                      "status": d["status"], "note": d["status_note"]}
                     for d in docs if d["status"] in ("no_text", "error")],
        "top_link_domains": Counter(l["url"].split("/")[2].lower() for l in links
                                    if l["url"].count("/") >= 2).most_common(15),
    }
