"""Phase 7: dense/hybrid/rerank plumbing and RAG, with fake models (no downloads, no API calls)."""
import numpy as np
import pytest

from cadthub import config, search as search_mod
from cadthub.dense import index as dense_mod
from cadthub.dense.index import DenseIndex
from cadthub.rag import answer as rag


class FakeDense:
    """Dense scores chosen by hand: 'sigmoid' is semantically closest to d2's passage."""

    def __init__(self, index, chunk_sims: dict[str, float], meta_sims: dict[str, float] | None = None):
        self.chunk = np.array([chunk_sims.get(cid, 0.0) for cid in index.chunk_ids], dtype=np.float32)
        self.meta = np.array([(meta_sims or {}).get(d["doc_id"], 0.0) for d in index.docs], dtype=np.float32)

    def scores(self, query):
        return self.chunk, self.meta


@pytest.fixture
def env(index, corpus_files, monkeypatch):
    monkeypatch.setattr(search_mod, "get_index", lambda cfg=None: index)
    monkeypatch.setattr(config, "CHUNKS_JSONL", corpus_files[1])
    search_mod._chunk_texts.cache_clear()
    yield index
    search_mod._chunk_texts.cache_clear()


def use_dense(monkeypatch, index, chunk_sims, meta_sims=None):
    monkeypatch.setattr(search_mod, "get_dense", lambda: FakeDense(index, chunk_sims, meta_sims))


def ids(res):
    return [h.doc["doc_id"] for h in res.hits]


def test_ranks_and_rrf(env, monkeypatch):
    assert list(search_mod._ranks(np.array([0.0, 0.5, 0.9, 0.5]))) == [0, 2, 1, 3]
    # BM25 finds d1 and d2 for "regression"; dense prefers d2 and also finds d4 (no shared word)
    use_dense(monkeypatch, env, {"d2#0": 0.9, "d1#1": 0.5, "d4#0": 0.4})
    res = search_mod.search("regression", "hybrid", k=5)
    assert ids(res)[:2] == ["d2", "d1"] or ids(res)[:2] == ["d1", "d2"]
    assert "d4" in ids(res)                                      # dense-only document joins the fused list
    top = res.hits[0]
    expected = sum(1 / (search_mod.RRF_K + r) for r in (top.detail["bm25_rank"], top.detail["dense_rank"]) if r)
    assert top.score == pytest.approx(expected)
    d4 = next(h for h in res.hits if h.doc["doc_id"] == "d4")
    assert d4.detail["bm25_rank"] is None and d4.detail["dense_rank"] == 3


def test_dense_uses_title_cards_and_works_without_content_words(env, monkeypatch):
    use_dense(monkeypatch, env, {"d3#0": 0.3, "d4#0": 0.2}, meta_sims={"d4": 0.8, "d0": 0.9})
    res = search_mod.search("how to", "dense", k=5)               # only stop-words: lexical would give nothing
    assert ids(res) == ["d4", "d3"]                               # d0's title card alone doesn't retrieve it
    assert res.hits[0].score == pytest.approx(0.8)
    assert search_mod.search("how to", "bm25").total == 0


def test_rerank_reorders_head_and_respects_filters(env, monkeypatch):
    use_dense(monkeypatch, env, {"d2#0": 0.9, "d1#1": 0.5})
    import cadthub.dense.rerank as rr
    seen = []
    def fake_ce(query, candidates, model=None):
        seen.extend(t for t, _ in candidates)
        return [5.0 if "ANOVA" in title else -1.0 for title, _ in candidates]
    monkeypatch.setattr(rr, "rerank_scores", fake_ce)
    res = search_mod.search("regression", "rerank", k=5)
    assert ids(res)[0] == "d1" and res.hits[0].detail["cross_encoder"] == 5.0
    seen.clear()
    filtered = search_mod.search("regression type:ipynb", "rerank", k=5)
    assert ids(filtered) == ["d2"] and seen == ["Logistic regression lab"]   # filter applied before reranking


def test_dense_index_roundtrip_and_staleness(env, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path)
    vecs = np.eye(len(env.chunk_ids), 8, dtype=np.float32)
    d = DenseIndex("fake/model", vecs, np.eye(len(env.docs), 8, dtype=np.float32), list(env.chunk_ids),
                   [x["doc_id"] for x in env.docs])
    d.save()
    loaded = DenseIndex.load("fake/model")
    loaded.check(env)
    np.testing.assert_array_equal(loaded.chunk_vecs, vecs)
    monkeypatch.setattr(loaded, "query_vec", lambda q: vecs[2])
    chunk_scores, _ = loaded.scores("x", top_passages=3)
    assert chunk_scores.argmax() == 2 and (chunk_scores > 0).sum() == 3    # faiss top-3, others 0
    stale = DenseIndex("fake/model", vecs, vecs, list(reversed(env.chunk_ids)), [x["doc_id"] for x in env.docs])
    with pytest.raises(RuntimeError, match="cadthub embed"):
        stale.check(env)
    with pytest.raises(FileNotFoundError, match="cadthub embed"):
        DenseIndex.load("other/model")


def test_neural_methods_explain_via_detail(env, monkeypatch):
    use_dense(monkeypatch, env, {"d2#0": 0.9})
    res = search_mod.search("regression", "hybrid", k=3)
    ex = search_mod.explain(res.hits[0], res)
    assert ex["detail"] == res.hits[0].detail and ex["passage"] == {}


# --- RAG -------------------------------------------------------------------------------

def test_rag_without_key_returns_sources(env, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(rag, "_load_env", lambda: None)
    out = rag.ask("what is analysis of variance", method="bm25", generate=lambda *a: pytest.fail("no call"))
    assert out.error == "no_key" and out.answer is None
    assert [s.doc_id for s in out.sources][:2] in (["d1", "d0"], ["d0", "d1"]) and out.sources[0].n == 1


def test_rag_answer_citations_checked(env, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(rag, "_load_env", lambda: None)
    prompts = []
    def fake(prompt, model, key):
        prompts.append((prompt, model, key))
        return "ANOVA compares group means [1]. It is a linear model [2][9]."
    out = rag.ask("anova regression", method="bm25", generate=fake)    # retrieves d1 and d2
    prompt, model, key = prompts[0]
    assert key == "test-key" and model == rag.model_name()
    assert "[1] ANOVA lecture" in prompt and "Question: anova regression" in prompt
    assert len(out.sources) == 2
    assert out.cited == [1, 2] and out.invalid_citations == [9] and not out.error


def test_rag_api_error_keeps_sources(env, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(rag, "_load_env", lambda: None)
    def boom(*a):
        raise RuntimeError("quota exceeded")
    out = rag.ask("anova", method="bm25", generate=boom)
    assert out.error.startswith("RuntimeError: quota") and out.sources and out.answer is None


def test_gemini_empty_answer_is_an_error(monkeypatch):
    genai = pytest.importorskip("google.genai")
    from types import SimpleNamespace

    class Models:
        def generate_content(self, model, contents, config):
            assert config.system_instruction == rag.SYSTEM and config.max_output_tokens >= 2048
            return SimpleNamespace(text="", candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")])
    monkeypatch.setattr(genai, "Client", lambda api_key: SimpleNamespace(models=Models()))
    with pytest.raises(RuntimeError, match="empty answer.*MAX_TOKENS"):
        rag.gemini_generate("prompt", "gemini-2.5-flash", "k")


def test_rag_no_sources(env, monkeypatch):
    out = rag.ask("zebra xylophone", method="bm25", generate=lambda *a: pytest.fail("no call"))
    assert out.sources == [] and "couldn't find" in out.answer


def test_ask_page(env, corpus_files, monkeypatch):
    st = pytest.importorskip("streamlit")
    import sys

    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(config, "DOCS_JSONL", corpus_files[0])
    monkeypatch.syspath_prepend(str(config.ROOT / "app"))
    monkeypatch.setattr(rag, "api_key", lambda: "k")
    src = [rag.Source(1, "d1", "ANOVA lecture", "Stats", "slide 1", "https://x/1", "One-way analysis of variance"),
           rag.Source(2, "d0", "Lab 06", "Stats", "", None, "chi-square <b>test</b>")]
    monkeypatch.setattr(rag, "ask", lambda q, method=None: rag.RagAnswer(
        q, "ANOVA compares **means** [1]. See also [3].", src, cited=[1], invalid_citations=[3],
        model="gemini-test", retrieval="bm25"))
    st.cache_data.clear()
    st.cache_resource.clear()
    at = AppTest.from_file(str(config.ROOT / "app" / "views" / "ask.py"), default_timeout=30).run()
    assert not at.exception and not at.warning                    # key present: no warning
    at.text_area(key="question").input("what is anova").run()
    at.button[0].click().run()
    assert not at.exception
    page = "".join(h.proto.body for h in at.get("html"))
    assert '<a href="#src-1"' in page and "[3?]" in page and "<b>means</b>" in page
    assert "&lt;b&gt;" in page                                   # source text is escaped
    assert any("[3]" in c.value for c in at.caption)               # invalid citation flagged
    monkeypatch.setattr(rag, "api_key", lambda: None)
    st.cache_data.clear()
    at2 = AppTest.from_file(str(config.ROOT / "app" / "views" / "ask.py"), default_timeout=30).run()
    assert at2.warning and "GEMINI_API_KEY" in at2.warning[0].value
    st.cache_resource.clear()
    sys.modules.pop("app_common", None)


def test_model_name_default_and_override(monkeypatch):
    monkeypatch.setattr(rag, "_load_env", lambda: None)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert rag.model_name() == rag.DEFAULT_MODEL
    monkeypatch.setenv("GEMINI_MODEL", "gemini-x")
    assert rag.model_name() == "gemini-x"
