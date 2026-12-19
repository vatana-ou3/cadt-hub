"""Phase 6: PageRank/HITS against networkx and by hand; graph building on a tiny collection."""
import json

import pytest

from cadthub import config
from cadthub.graph.algorithms import hits, pagerank
from cadthub.graph.build import build, site_of

NODES = list("abcdef")
EDGES = [("a", "b"), ("a", "c"), ("b", "c"), ("c", "a"), ("d", "c"), ("e", "c"), ("e", "f"), ("a", "b")]  # f dangling, dup a->b


def test_pagerank_matches_networkx():
    nx = pytest.importorskip("networkx")
    G = nx.DiGraph()
    G.add_nodes_from(NODES)
    G.add_edges_from(EDGES)
    ref = nx.pagerank(G, alpha=0.85, tol=1e-12, max_iter=1000)
    ours = pagerank(NODES, EDGES)
    assert sum(ours.values()) == pytest.approx(1.0)
    for n in NODES:
        assert ours[n] == pytest.approx(ref[n], abs=1e-8)


def test_hits_matches_networkx():
    nx = pytest.importorskip("networkx")
    G = nx.DiGraph()
    G.add_nodes_from(NODES)
    G.add_edges_from(EDGES)
    ref_h, ref_a = nx.hits(G, max_iter=1000, tol=1e-12)
    h, a = hits(NODES, EDGES)
    for n in NODES:
        assert h[n] == pytest.approx(ref_h[n], abs=1e-6)
        assert a[n] == pytest.approx(ref_a[n], abs=1e-6)


def test_pagerank_by_hand_on_a_cycle_and_a_star():
    cyc = pagerank(["x", "y", "z"], [("x", "y"), ("y", "z"), ("z", "x")])
    assert all(v == pytest.approx(1 / 3) for v in cyc.values())          # symmetric: equal rank
    star = pagerank(["hub", "s1", "s2", "s3"], [("s1", "hub"), ("s2", "hub"), ("s3", "hub")])
    assert max(star, key=star.get) == "hub"
    assert pagerank([], []) == {}


def test_hits_hub_and_authority_roles():
    # a directory page links to three chapters: it is the hub, they are authorities
    h, a = hits(["dir", "c1", "c2", "c3"], [("dir", "c1"), ("dir", "c2"), ("dir", "c3")])
    assert max(h, key=h.get) == "dir" and a["dir"] == 0
    assert a["c1"] == pytest.approx(1 / 3)


def test_site_of():
    assert site_of("https://www.GitHub.com/clauswilke/dataviz") == "github.com"
    assert site_of("http://localhost/x") is None and site_of("not a url") is None


def test_build_from_tiny_collection(tmp_path, monkeypatch):
    def doc(doc_id, title, text, course=1, module=10, ftype="md", dup=None):
        return {"doc_id": doc_id, "title": title, "filename": f"{title}.{ftype}", "file_type": ftype,
                "course_id": course, "course_title": f"Course {course}", "duplicate_of": dup,
                "units": [{"n": 1, "text": text}],
                "sources": [{"module_id": module, "module_name": f"M{module}"}] if ftype != "moodle-page" else []}
    docs = [
        doc("d1", "dists", "# Distributions {#histograms} see Chapter \\@ref(amounts) and \\@ref(fig:x)"),
        doc("d2", "amounts", "# Amounts {#amounts} back to \\@ref(histograms)"),
        doc("d2b", "amounts copy", "copy", module=11, dup="d2"),
        doc("m1", "Lab 1", "", ftype="moodle-page"),
    ]
    links = [{"doc_id": "d1", "unit": 1, "url": "https://www.github.com/a"},
             {"doc_id": "d2b", "unit": 1, "url": "https://youtu.be/x"}]
    (tmp_path / "docs.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs), encoding="utf-8")
    (tmp_path / "links.jsonl").write_text("".join(json.dumps(l) + "\n" for l in links), encoding="utf-8")
    monkeypatch.setattr(config, "DOCS_JSONL", tmp_path / "docs.jsonl")
    monkeypatch.setattr(config, "LINKS_JSONL", tmp_path / "links.jsonl")
    g = build()
    edges = set(g.edges)
    assert ("doc:d1", "doc:d2", "crossref") in edges and ("doc:d2", "doc:d1", "crossref") in edges
    assert not any("fig" in d for _, d, _ in edges)                       # figure labels are not documents
    assert ("module:11", "doc:d2", "contains") in edges                   # duplicate's module points to the kept copy
    assert ("doc:d2", "site:youtu.be", "cites") in edges                  # and so do its links
    assert ("course:1", "doc:m1", "contains") in edges and "doc:d2b" not in g.nodes
    nodes, var_edges = g.variant("chapters")
    assert sorted(nodes) == ["doc:d1", "doc:d2"] and len(var_edges) == 2


def test_graph_page_renders_and_explores(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    from cadthub.graph import report as graph_report

    nodes = {"doc:a": {"type": "doc", "label": "directory", "course": "DV"},
             "doc:b": {"type": "doc", "label": "histograms", "course": "DV"},
             "site:x.org": {"type": "site", "label": "x.org", "course": ""}}
    edges = [["doc:a", "doc:b", "crossref"], ["doc:b", "site:x.org", "cites"]]
    scores = {}
    for v, kinds in {"chapters": ("crossref",), "content": ("crossref", "cites"),
                     "full": ("crossref", "cites", "contains")}.items():
        e = [(s, d) for s, d, k in edges if k in kinds]
        ns = sorted({n for pair in e for n in pair})
        pr = pagerank(ns, e)
        h, a = hits(ns, e)
        scores[v] = {"pagerank": pr, "hub": h, "authority": a,
                     "indegree": {d: 1 for _, d in e}, "outdegree": {s: 1 for s, _ in e}}
    path = tmp_path / "graph.json"
    path.write_text(json.dumps({"nodes": nodes, "edges": edges, "scores": scores}), encoding="utf-8")
    monkeypatch.setattr(graph_report, "GRAPH_JSON", path)
    monkeypatch.syspath_prepend(str(config.ROOT / "app"))
    at = AppTest.from_file(str(config.ROOT / "app" / "views" / "graph.py"), default_timeout=30).run()
    assert not at.exception
    top = at.dataframe[0].value
    assert list(top["node"]) == ["histograms", "directory"]               # b is linked to, a is not
    at.segmented_control(key="g_measure").set_value("hub").run()
    assert at.dataframe[0].value["node"].iloc[0] == "directory"
    at.segmented_control(key="g_variant").set_value("content").run()
    assert not at.exception and "x.org" in set(at.dataframe[0].value["node"])
