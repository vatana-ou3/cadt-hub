"""Phase 4: UI helpers, and the Streamlit pages driven headlessly with AppTest
against the tiny corpus from conftest.py."""
import sys
import zipfile

import pytest

from cadthub import config, search as search_mod, ui

ROOT = config.ROOT
APP = ROOT / "app"


# --- helpers -------------------------------------------------------------------------

def test_build_filters_or_within_and_across():
    assert ui.build_filters() == ""
    assert ui.build_filters(years=["Y3"]) == "term:Y3"
    assert ui.build_filters(courses=["Data Analysis"], years=["Y3", "Y4"], type_groups=["Slides"]) == \
        'course:"Data Analysis" AND (term:Y3 OR term:Y4) AND (type:pptx OR type:ppt)'
    assert ui.build_filters(contributors=['da"ra']) == 'contributor:"dara"'      # quotes can't break the query


def test_snippet_html_escapes_then_highlights():
    out = ui.snippet_html('cost $5 < $10 and **chi-square** <script>x</script> a_b *c*')
    assert "<mark>chi-square</mark>" in out
    assert "<script>" not in out and "&lt;script&gt;" in out
    assert "$5 &lt; $10" in out


@pytest.mark.parametrize("kind,units,expected", [
    ("page", (3, 3), "page 3"), ("page", (3, 5), "pages 3–5"), ("slide", (1, 2), "slides 1–2"),
    ("file", (1, 1), ""), ("page", (0, 0), ""), ("page", None, ""),
])
def test_location(kind, units, expected):
    assert ui.location({"unit_kind": kind}, units) == expected


def test_file_bytes_reads_files_and_zip_members(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    (tmp_path / "a.txt").write_bytes(b"plain")
    with zipfile.ZipFile(tmp_path / "b.zip", "w") as zf:
        zf.writestr("dir/inner.md", b"member")
    assert ui.file_bytes({"local_path": "a.txt", "archive_member": None}) == b"plain"
    assert ui.file_bytes({"local_path": "b.zip", "archive_member": "dir/inner.md"}) == b"member"
    assert ui.download_name({"local_path": "b.zip", "archive_member": "dir/inner.md"}) == "inner.md"
    assert ui.download_name({"local_path": None, "archive_member": None}) is None


def test_other_formats(monkeypatch):
    extras = {"a": {"file_type": "pdf", "duplicates": ["b", "c"]}, "b": {"file_type": "rmd", "duplicates": []},
              "c": {"file_type": "pdf", "duplicates": []}}
    monkeypatch.setattr(ui, "doc_extras", lambda: extras)
    assert ui.other_formats("a") == ["rmd"]          # same-type copies (other contributors) aren't "formats"
    assert ui.other_formats("missing") == []


def test_facets(index):
    f = ui.facets(index)
    assert ("Statistical Data Analysis", 2) in f.courses
    assert dict(f.types) == {"PDF": 3, "Slides": 1, "Notebook": 1}
    assert f.years == [("Y3", 5)] and f.contributors[0] == ("vatana", 4)


# --- pages -----------------------------------------------------------------------------

@pytest.fixture
def app_env(index, corpus_files, monkeypatch):
    st = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    docs_path, chunks_path = corpus_files
    monkeypatch.setattr(search_mod, "get_index", lambda cfg=None: index)
    # the tiny corpus has no dense index: don't let a real one on disk switch on neural methods
    monkeypatch.setattr(ui, "available_methods", lambda: ui.LEXICAL_METHODS)
    monkeypatch.setattr(config, "DOCS_JSONL", docs_path)
    monkeypatch.setattr(config, "CHUNKS_JSONL", chunks_path)
    monkeypatch.syspath_prepend(str(APP))
    for cache in (search_mod._chunk_texts, ui.doc_extras):
        cache.cache_clear()
    st.cache_resource.clear()
    yield lambda page: AppTest.from_file(str(APP / page), default_timeout=30)
    for cache in (search_mod._chunk_texts, ui.doc_extras):
        cache.cache_clear()
    st.cache_resource.clear()
    sys.modules.pop("app_common", None)


def _header(at) -> str:
    return next((m.value for m in at.markdown if m.value.startswith("**") and "documents" in m.value), "")


def _cards(at) -> list[str]:
    return [h.proto.body for h in at.get("html") if 'class="hit"' in h.proto.body]


def test_empty_state_offers_examples(app_env):
    at = app_env("views/search.py").run()
    assert not at.exception
    assert at.get("button_group")                    # method switch and example pills render
    assert not _cards(at)


def test_example_pill_runs_a_search(app_env):
    at = app_env("views/search.py").run()
    examples = next(p for p in at.get("button_group") if p.key == "example")
    examples.set_value("word embeddings skip gram").run()
    assert at.text_input(key="q").value == "word embeddings skip gram"


def test_ranked_search_renders_cards(app_env):
    at = app_env("views/search.py").run()
    at.text_input(key="q").input("analysis of variance").run()
    assert not at.exception
    assert _header(at).startswith("**2** documents")
    cards = _cards(at)
    assert len(cards) == 2 and "<mark>" in cards[0] and "score" in cards[0]
    assert len(at.get("popover")) == 2               # "Why this result?" for ranked hits


def test_boolean_search_and_syntax_error(app_env):
    at = app_env("views/search.py").run()
    at.segmented_control(key="method").set_value("boolean").run()
    at.text_input(key="q").input("regression AND NOT logistic").run()
    assert _header(at).startswith("**1** documents") and "unranked" in _header(at)
    assert not at.get("popover")                     # no score to explain
    at.text_input(key="q").input("(anova OR").run()
    assert at.error and "UPPERCASE" in at.error[0].value


def test_sidebar_filters_restrict_results(app_env):
    at = app_env("views/search.py").run()
    at.text_input(key="q").input("regression").run()
    assert _header(at).startswith("**2** documents")
    at.multiselect(key="f_types").set_value(["Notebook"]).run()
    assert _header(at).startswith("**1** documents") and "Logistic regression lab" in _cards(at)[0]
    at.button[0].click().run()                       # "Clear filters"
    assert _header(at).startswith("**2** documents")


def test_no_results_gives_tips(app_env):
    at = app_env("views/search.py").run()
    at.text_input(key="q").input("zebra").run()
    assert at.info and "Try to" in at.info[0].value


def test_compare_mode(app_env):
    at = app_env("views/search.py").run()
    at.text_input(key="q").input("regression").run()
    at.toggle(key="compare").set_value(True).run()
    assert not at.exception
    rows = "".join(h.proto.body for h in at.get("html"))
    assert rows.count('class="cmp-row"') == 4 and "✓ both" in rows


def test_about_page(app_env):
    at = app_env("views/about.py").run()
    assert not at.exception
    assert [m.value for m in at.metric][:2] == ["5", "7"]
