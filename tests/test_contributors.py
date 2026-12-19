"""Several Moodle exports (mine + friends') merge into one corpus."""
import json

import pytest

from cadthub import config
from cadthub.ingest import moodle, pipeline

LECTURE = "Hypothesis testing compares a null hypothesis with an alternative. " * 40


def _export(root, course_id, modules, files):
    """Write an export in the scraper's format; JSON paths always start with moodle_data\\downloads."""
    for rel, text in files.items():
        p = root / "downloads" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    course = {"course_id": course_id, "course_name": "CSG10Y3T1-DS-Statistics (Lect.Dr. Phauk Sokkhey)",
              "course_shortname": "CSG10Y3T1-DS-SDA", "sections": [{"section_name": None, "modules": modules}]}
    (root / "moodle_courses.json").write_text(json.dumps([course]), encoding="utf-8")


def _module(mid, mtype, name, files=()):
    return {"module_id": mid, "type": mtype, "name": name,
            "url": f"https://elearning.cadt.edu.kh/mod/{mtype}/view.php?id={mid}",
            "files": ["moodle_data\\downloads\\" + f.replace("/", "\\") for f in files]}


@pytest.fixture
def two_exports(tmp_path, monkeypatch):
    root = tmp_path
    mine = root / "moodle_data"
    friend = mine / "contributors" / "dara"
    monkeypatch.setattr(config, "ROOT", root)
    monkeypatch.setattr(config, "MOODLE_DIR", mine)
    monkeypatch.setattr(config, "MOODLE_JSON", mine / "moodle_courses.json")
    monkeypatch.setattr(config, "CONTRIBUTORS_DIR", mine / "contributors")
    processed = root / "data" / "processed"
    for name, value in {"PROCESSED_DIR": processed, "DOCS_JSONL": processed / "docs.jsonl",
                        "CHUNKS_JSONL": processed / "chunks.jsonl", "LINKS_JSONL": processed / "links.jsonl",
                        "INGEST_REPORT": processed / "ingest_report.json"}.items():
        monkeypatch.setattr(config, name, value)

    shared = [_module(1, "resource", "Lecture 4", ["Stats/lecture4.txt"]), _module(2, "assign", "Assignment 1")]
    _export(mine, 10, shared, {"Stats/lecture4.txt": LECTURE})
    _export(friend, 10,
            shared + [_module(3, "resource", "Dara's report", ["Stats/report.txt"])],
            {"Stats/lecture4.txt": LECTURE,
             "Stats/report.txt": "Chi-square report on survey data " * 30,
             "Stats/extra.txt": "not listed in the json"})
    return mine, friend


def test_load_merges_exports(two_exports):
    mine, friend = two_exports
    exports = moodle.discover_exports()
    assert [e.contributor for e in exports] == [config.PRIMARY_CONTRIBUTOR, "dara"]
    courses, files, pages = moodle.load_moodle(exports)
    assert len(courses) == 1                                   # same course_id -> one course
    assert {f.contributor for f in files} == {config.PRIMARY_CONTRIBUTOR, "dara"}
    assert any(f.path == friend / "downloads/Stats/report.txt" for f in files)  # re-anchored path
    assert len(pages) == 1 and pages[0].contributors == [config.PRIMARY_CONTRIBUTOR, "dara"]
    orphans = moodle.orphan_files(files, exports)
    assert [o.path.name for o in orphans] == ["extra.txt"] and orphans[0].contributor == "dara"


def test_pipeline_dedups_shared_files_and_credits_everyone(two_exports):
    report = pipeline.run(verbose=False)
    docs = [json.loads(l) for l in config.DOCS_JSONL.read_text(encoding="utf-8").splitlines()]
    lectures = [d for d in docs if d["filename"] == "lecture4.txt"]
    kept = [d for d in lectures if not d["duplicate_of"]]
    assert len(lectures) == 2 and len(kept) == 1
    assert sorted(kept[0]["contributors"]) == sorted([config.PRIMARY_CONTRIBUTOR, "dara"])
    assert report["by_contributor"]["dara"]["unique"] == 2     # report.txt + extra.txt
    assert report["by_contributor"][config.PRIMARY_CONTRIBUTOR]["unique"] == 0
