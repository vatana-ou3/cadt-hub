"""Phase 5: metrics (hand-computed cases + cross-check against ir_measures) and qrels I/O."""
import math

import pytest

from cadthub.evaluation import metrics as M
from cadthub.evaluation.qrels import agreement_pairs, cohen_kappa, load_qrels, save_qrels, set_judgment

RELS = {"a": 2, "b": 0, "c": 1, "d": 2, "e": 0}     # 3 relevant: a, c, d
RUN = ["b", "a", "x", "c", "e", "y", "z", "d"]      # x, y, z unjudged


def test_precision_recall_f1_by_hand():
    assert M.precision_at(RUN, RELS, 5) == 2 / 5
    assert M.recall_at(RUN, RELS, 5) == 2 / 3
    assert M.f1_at(RUN, RELS, 5) == pytest.approx(2 * 0.4 * (2 / 3) / (0.4 + 2 / 3))
    assert M.precision_at([], RELS, 10) == 0 and M.recall_at(RUN, {}, 10) == 0


def test_ap_rr_ndcg_by_hand():
    # relevant at ranks 2, 4, 8 -> AP = (1/2 + 2/4 + 3/8) / 3
    assert M.average_precision(RUN, RELS) == pytest.approx((0.5 + 0.5 + 0.375) / 3)
    assert M.reciprocal_rank(RUN, RELS) == 0.5
    assert M.reciprocal_rank(["b", "e"], RELS) == 0.0
    dcg = 2 / math.log2(3) + 1 / math.log2(5) + 2 / math.log2(9)
    idcg = 2 / math.log2(2) + 2 / math.log2(3) + 1 / math.log2(4)
    assert M.ndcg_at(RUN, RELS, 10) == pytest.approx(dcg / idcg)
    assert M.ndcg_at(["a", "d", "c"], RELS, 10) == pytest.approx(1.0)    # ideal order


def test_judged_and_set_scores():
    assert M.judged_at(RUN, RELS, 8) == 5 / 8
    p, r, f = M.set_scores({"a", "b", "x"}, RELS)
    assert (p, r) == (pytest.approx(1 / 3), pytest.approx(1 / 3)) and f == pytest.approx(1 / 3)
    assert M.set_scores(set(), RELS) == (0.0, 0.0, 0.0)


def test_metrics_match_ir_measures():
    ir = pytest.importorskip("ir_measures")
    qrels = {"q1": RELS, "q2": {"a": 1, "m": 2, "n": 1, "o": 0}, "q3": {"k": 2}}
    runs = {"q1": RUN, "q2": ["n", "o", "a", "p", "m"], "q3": ["z", "y"]}
    run_scores = {q: {d: float(len(r) - i) for i, d in enumerate(r)} for q, r in runs.items()}
    ours = M.mean_scores(M.evaluate_run(runs, qrels))
    theirs = ir.calc_aggregate([ir.P @ 5, ir.P @ 10, ir.R @ 10, ir.RR @ 10, ir.AP @ 100, ir.nDCG @ 10],
                               qrels, run_scores)
    assert ours["P@5"] == pytest.approx(theirs[ir.P @ 5])
    assert ours["P@10"] == pytest.approx(theirs[ir.P @ 10])
    assert ours["R@10"] == pytest.approx(theirs[ir.R @ 10])
    assert ours["MRR@10"] == pytest.approx(theirs[ir.RR @ 10])
    assert ours["MAP"] == pytest.approx(theirs[ir.AP @ 100])
    assert ours["nDCG@10"] == pytest.approx(theirs[ir.nDCG @ 10])


def test_randomization_test():
    same = [0.5, 0.2, 0.9, 0.4]
    assert M.randomization_test(same, same) == 1.0
    better = [0.9] * 20
    worse = [0.1] * 20
    assert M.randomization_test(better, worse, trials=2000) < 0.01


def test_qrels_roundtrip_and_override(tmp_path):
    path = tmp_path / "qrels.tsv"
    save_qrels({"q2": {"b": 1}, "q1": {"a": 2}}, {("q1", "a"): "claude", ("q2", "b"): "claude"}, path)
    assert path.read_text(encoding="utf-8").splitlines()[:2] == ["qid\tdoc_id\trel\tassessor", "q1\ta\t2\tclaude"]
    set_judgment("q1", "a", 0, "vatana", path)
    qrels, assessors = load_qrels(path, with_assessor=True)
    assert qrels == {"q1": {"a": 0}, "q2": {"b": 1}} and assessors[("q1", "a")] == "vatana"
    with pytest.raises(ValueError):
        set_judgment("q1", "a", 3, "x", path)


def test_agreement_from_log_and_kappa(tmp_path):
    path = tmp_path / "qrels.tsv"
    save_qrels({"q1": {"a": 2, "b": 0, "c": 1}},
               {("q1", "a"): "claude", ("q1", "b"): "claude", ("q1", "c"): "claude"}, path)
    set_judgment("q1", "a", 2, "dara", path)          # confirmation = agreement
    set_judgment("q1", "b", 1, "dara", path)          # disagreement
    set_judgment("q1", "b", 0, "sok", path)           # a second human keeps claude's original label
    pairs = sorted(agreement_pairs(tmp_path / "judgment_log.tsv"))
    assert pairs == [(0, 0), (2, 2)]                  # c was never reviewed
    assert cohen_kappa([(0, 0), (1, 1), (2, 2)]) == 1.0
    assert cohen_kappa([(0, 1), (1, 0)]) < 0                          # worse than chance
    assert cohen_kappa([(0, 0), (0, 0), (1, 1), (2, 1)]) == pytest.approx((0.75 - 0.375) / (1 - 0.375))
    assert cohen_kappa([]) is None


# --- Evaluate page ------------------------------------------------------------------

@pytest.fixture
def eval_env(index, corpus_files, tmp_path, monkeypatch):
    st = pytest.importorskip("streamlit")
    import json
    import sys

    from streamlit.testing.v1 import AppTest

    from cadthub import config, search as search_mod, ui
    from cadthub.evaluation import pool as pool_mod, qrels as qrels_mod

    queries, qrels_path, pool_path = tmp_path / "queries.jsonl", tmp_path / "qrels.tsv", tmp_path / "pool.jsonl"
    queries.write_text(json.dumps({"qid": "q1", "query": "anova", "type": "topical"}) + "\n", encoding="utf-8")
    pool_path.write_text("".join(json.dumps({"qid": "q1", "query": "anova", "doc_id": d, "title": t,
                                             "course": "Stats", "file_type": "pdf", "runs": ["bm25"],
                                             "snippet": "about **anova**"}) + "\n"
                                 for d, t in (("d1", "ANOVA lecture"), ("d0", "Lab 06"))), encoding="utf-8")
    save_qrels({"q1": {"d1": 2}}, {("q1", "d1"): "claude"}, qrels_path)
    monkeypatch.setattr(qrels_mod, "QUERIES", queries)
    monkeypatch.setattr(qrels_mod, "QRELS", qrels_path)
    monkeypatch.setattr(pool_mod, "POOL", pool_path)
    monkeypatch.setattr(search_mod, "get_index", lambda cfg=None: index)
    monkeypatch.setattr(config, "DOCS_JSONL", corpus_files[0])
    monkeypatch.setattr(config, "CHUNKS_JSONL", corpus_files[1])
    monkeypatch.syspath_prepend(str(config.ROOT / "app"))
    st.cache_resource.clear()
    yield AppTest.from_file(str(config.ROOT / "app" / "views" / "evaluate.py"), default_timeout=30), qrels_path
    st.cache_resource.clear()
    sys.modules.pop("app_common", None)


def test_evaluate_page_saves_with_assessor(eval_env):
    at, qrels_path = eval_env
    at.run()
    assert not at.exception
    assert "1 unjudged" in at.selectbox(key="eval_query").options[0]
    assert at.button[0].disabled                                # no name yet -> can't save
    at.text_input(key="assessor").input("dara").run()
    at.radio(key="g-q1-d0").set_value(1).run()
    at.button[0].click().run()
    assert not at.exception
    qrels, assessors = load_qrels(qrels_path, with_assessor=True)
    assert qrels == {"q1": {"d1": 2, "d0": 1}}
    assert assessors[("q1", "d0")] == "dara" and assessors[("q1", "d1")] == "dara"   # confirmation recorded
    assert agreement_pairs(qrels_path.with_name("judgment_log.tsv")) == [(2, 2)]
