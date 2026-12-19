"""Directed link graph built only from the collection itself (nothing is fetched).

Nodes
  course:<id>    a Moodle course
  module:<id>    a Moodle activity that holds files (a resource or folder)
  doc:<doc_id>   an indexed document (file, zip member or Moodle page)
  site:<host>    a web site that documents link to (the page is never fetched)
Edges (kind)
  contains   course -> module -> document, course -> Moodle page    (Moodle structure)
  crossref   document -> document: "Chapter \\@ref(label)" in the R Markdown book
             chapters, resolved through their "{#label}" anchors     (authors' own links)
  cites      document -> site: hyperlinks found in the document text or PDF annotations
Filename mentions were tried as document -> document links and rejected:
generic names ("introduction") match ordinary words in unrelated lectures.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from cadthub import config

ANCHOR_RE = re.compile(r"\{#([a-z0-9-]+)\}")
REF_RE = re.compile(r"\\@ref\(([a-z0-9-]+)\)")
NON_CHAPTER = ("fig", "tab", "eq")          # figure/table/equation labels are not documents
KINDS = ("contains", "crossref", "cites")
VARIANTS = {
    "full": ("contains", "crossref", "cites"),
    "content": ("crossref", "cites"),        # without the Moodle structure
    "chapters": ("crossref",),               # documents linking documents only
}


@dataclass
class Graph:
    nodes: dict[str, dict] = field(default_factory=dict)    # id -> {type, label, course}
    edges: list[tuple[str, str, str]] = field(default_factory=list)   # (src, dst, kind)

    def add_node(self, node_id: str, **attrs) -> None:
        self.nodes.setdefault(node_id, attrs)

    def add_edge(self, src: str, dst: str, kind: str) -> None:
        if src != dst:
            self.edges.append((src, dst, kind))

    def variant(self, name: str) -> tuple[list[str], list[tuple[str, str]]]:
        """(nodes, unique edges) of one variant; nodes without any edge of that variant are dropped."""
        kinds = VARIANTS[name]
        edges = sorted({(s, d) for s, d, k in self.edges if k in kinds})
        used = {n for e in edges for n in e}
        return [n for n in self.nodes if n in used], edges


def site_of(url: str) -> str | None:
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return None
    host = host[4:] if host.startswith("www.") else host
    return host if "." in host else None


def build() -> Graph:
    with config.DOCS_JSONL.open(encoding="utf-8") as f:
        docs = [json.loads(line) for line in f]
    canonical = {d["doc_id"] for d in docs if not d["duplicate_of"] and not d.get("archive_children")}
    root = {d["doc_id"]: (d["duplicate_of"] or d["doc_id"]) for d in docs}
    by_id = {d["doc_id"]: d for d in docs}
    g = Graph()

    # Moodle structure: duplicates bring their own modules to the kept copy
    for d in docs:
        target = root[d["doc_id"]]
        if target not in canonical:
            continue
        keep = by_id[target]
        g.add_node(f"doc:{target}", type="doc", label=keep["title"], course=keep["course_title"],
                   file_type=keep["file_type"])
        course = f"course:{d['course_id']}"
        g.add_node(course, type="course", label=d["course_title"], course=d["course_title"])
        if d["file_type"] == "moodle-page":
            g.add_edge(course, f"doc:{target}", "contains")
            continue
        for s in d.get("sources", []):
            module = f"module:{s['module_id']}"
            g.add_node(module, type="module", label=s["module_name"], course=d["course_title"])
            g.add_edge(course, module, "contains")
            g.add_edge(module, f"doc:{target}", "contains")

    # chapter cross-references: resolve \@ref(label) through {#label} anchors
    label_doc: dict[str, str] = {}
    refs: list[tuple[str, str]] = []
    for doc_id in canonical:
        text = "\n".join(u["text"] for u in by_id[doc_id]["units"])
        for label in ANCHOR_RE.findall(text):
            if not label.startswith(NON_CHAPTER):
                label_doc.setdefault(label, doc_id)
        refs.extend((doc_id, label) for label in REF_RE.findall(text))
    for src, label in refs:
        if label in label_doc:
            g.add_edge(f"doc:{src}", f"doc:{label_doc[label]}", "crossref")

    # hyperlinks -> site nodes
    with config.LINKS_JSONL.open(encoding="utf-8") as f:
        for line in f:
            link = json.loads(line)
            src = root.get(link["doc_id"])
            host = site_of(link["url"])
            if src in canonical and host:
                g.add_node(f"site:{host}", type="site", label=host, course="")
                g.add_edge(f"doc:{src}", f"site:{host}", "cites")
    return g


def stats(g: Graph) -> dict:
    out = {"nodes_by_type": defaultdict(int), "edges_by_kind": defaultdict(int)}
    for n in g.nodes.values():
        out["nodes_by_type"][n["type"]] += 1
    for _, _, k in set(g.edges):
        out["edges_by_kind"][k] += 1
    for name in VARIANTS:
        nodes, edges = g.variant(name)
        has_out = {s for s, _ in edges}
        out[name] = {"nodes": len(nodes), "edges": len(edges),
                     "dangling": sum(n not in has_out for n in nodes)}
    out["nodes_by_type"] = dict(out["nodes_by_type"])
    out["edges_by_kind"] = dict(out["edges_by_kind"])
    return out
