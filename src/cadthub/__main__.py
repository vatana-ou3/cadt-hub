"""Command line entry point: python -m cadthub <command>."""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Khmer titles on Windows consoles
    parser = argparse.ArgumentParser(prog="cadthub", description="CADT Hub pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ingest = sub.add_parser("ingest", help="extract, dedup and chunk moodle_data -> data/processed")
    p_ingest.add_argument("-q", "--quiet", action="store_true")
    sub.add_parser("datacard", help="re-render data/DATA_CARD.md from the last ingest report")

    p_index = sub.add_parser("index", help="build the inverted index -> data/index/")
    p_index.add_argument("--no-stem", action="store_true", help="disable Porter stemming")
    p_index.add_argument("--no-stopwords", action="store_true", help="keep stop-words")
    p_index.add_argument("--no-acronyms", action="store_true", help="don't join a/b -> ab (pre-fix behaviour)")
    p_index.add_argument("--all-variants", action="store_true",
                         help="build all stem/stop-word combinations plus the no-acronym variant (ablations)")

    p_search = sub.add_parser("search", help="query the index from the command line")
    p_search.add_argument("query")
    p_search.add_argument("-m", "--method", default="bm25", help="boolean | tfidf | bm25")
    p_search.add_argument("-k", type=int, default=10, help="results to show")
    p_search.add_argument("--explain", action="store_true", help="show per-term score contributions")
    p_search.add_argument("--no-stem", action="store_true")
    p_search.add_argument("--no-stopwords", action="store_true")

    p_cmp = sub.add_parser("compare", help="compare TF-IDF and BM25 rankings -> eval/ranking_comparison.md")
    p_cmp.add_argument("-k", type=int, default=10)

    p_embed = sub.add_parser("embed", help="build the dense (embedding) index -> data/index/dense-*.npz")
    p_embed.add_argument("--model", default=None, help="sentence-transformers model (default: CADTHUB_DENSE_MODEL)")
    p_ask = sub.add_parser("ask", help="answer a question from the collection with Gemini (RAG, cited)")
    p_ask.add_argument("question")
    p_ask.add_argument("-m", "--method", default=None, help="retrieval method (default: rerank if available)")
    sub.add_parser("graph", help="link graph + PageRank/HITS -> data/index/graph.json and eval/GRAPH_REPORT.md")
    sub.add_parser("pool", help="rebuild the judging pool (eval/pool.jsonl) and list unjudged documents")
    p_eval = sub.add_parser("eval", help="run all experiments -> eval/results/ and eval/REPORT.md")
    p_eval.add_argument("--no-cv", action="store_true", help="skip the BM25 tuning grid (faster)")
    args = parser.parse_args(argv)

    if args.cmd == "ingest":
        from cadthub.ingest import datacard, pipeline
        pipeline.run(verbose=not args.quiet)
        datacard.write()
    elif args.cmd == "datacard":
        from cadthub.ingest import datacard
        datacard.write()
    elif args.cmd == "index":
        _build_index(args)
    elif args.cmd == "search":
        return _search(args)
    elif args.cmd == "compare":
        from cadthub.rank import compare
        path = compare.write_report(k=args.k)
        print(f"wrote {path}")
    elif args.cmd == "embed":
        from cadthub.dense.index import DEFAULT_MODEL, DenseIndex, index_path
        from cadthub.search import get_index
        model = args.model or DEFAULT_MODEL
        dense = DenseIndex.build(get_index(), model)
        dense.save()
        print(f"wrote {index_path(model)} ({dense.chunk_vecs.shape[0]} passages × {dense.chunk_vecs.shape[1]} dims)")
    elif args.cmd == "ask":
        from cadthub.rag.answer import ask
        ans = ask(args.question, args.method)
        if ans.error == "no_key":
            print("No Gemini API key: set GEMINI_API_KEY in .env (see .env.example). The most relevant passages are:\n")
        elif ans.error:
            print(f"Gemini call failed: {ans.error}\nThe most relevant passages are:\n")
        else:
            print(ans.answer + "\n")
            if ans.invalid_citations:
                print(f"(warning: the answer cites sources that don't exist: {ans.invalid_citations})\n")
        for s in ans.sources:
            used = "*" if s.n in ans.cited else " "
            print(f"{used}[{s.n}] {s.title} · {s.course}{' · ' + s.location if s.location else ''}\n     {s.url or ''}")
        print(f"\nretrieval: {ans.retrieval} · model: {ans.model if ans.answer else '-'}")
    elif args.cmd == "graph":
        from cadthub.graph import report as graph_report
        out = graph_report.run()
        st = out["graph"]
        best = max(out["prior"]["rows"][1:], key=lambda r: r["nDCG@10"])
        print(f"graph: {len(st.nodes)} nodes, {len(set(st.edges))} edges · best prior Δ nDCG@10 "
              f"{best['nDCG@10'] - out['prior']['rows'][0]['nDCG@10']:+.3f} ({best['prior']}, λ={best['lambda']})")
        print(f"wrote {graph_report.GRAPH_JSON} and {graph_report.REPORT}")
    elif args.cmd == "pool":
        from cadthub.evaluation.pool import build_pool, unjudged, write_pool
        from cadthub.evaluation.qrels import load_qrels
        rows = build_pool()
        write_pool(rows)
        todo = unjudged(rows, load_qrels())
        print(f"{len(rows)} pooled (query, document) pairs; {len(todo)} still need a judgment"
              + (" -> judge them on the app's Evaluate page" if todo else ""))
    elif args.cmd == "eval":
        import time
        from cadthub.evaluation import experiments, report
        t0 = time.time()
        res = experiments.run_all(cv=not args.no_cv)
        experiments.write_csvs(res)
        figs = experiments.write_figures(res)
        report.write(res)
        m = res["means"]
        print(f"TF-IDF nDCG@10 {m['TF-IDF']['nDCG@10']:.3f} · BM25 {m['BM25']['nDCG@10']:.3f} · "
              f"Boolean F1 {res['boolean_mean']['F1']:.3f}  ({time.time() - t0:.0f}s)")
        print(f"wrote {report.REPORT}, {len(figs)} figures and CSVs in {experiments.RESULTS}")
    return 0


def _build_index(args) -> None:
    from cadthub.index.inverted_index import LexicalIndex
    from cadthub.index.text import AnalyzerConfig

    if args.all_variants:
        cfgs = [AnalyzerConfig(stem=s, stopwords=w) for s in (True, False) for w in (True, False)]
        cfgs.append(AnalyzerConfig(acronyms=False))
    else:
        cfgs = [AnalyzerConfig(stem=not args.no_stem, stopwords=not args.no_stopwords,
                               acronyms=not args.no_acronyms)]
    for cfg in cfgs:
        idx = LexicalIndex.build(cfg)
        path = idx.save()
        s = idx.stats()
        print(f"[index {s['analyzer']}] {s['documents']} docs, {s['passages']} passages, "
              f"vocab {s['vocabulary_body']:,} (+{s['vocabulary_meta']:,} meta), "
              f"{s['terms_indexed']:,} terms, avg {s['avg_passage_terms']} terms/passage, "
              f"{s['singleton_terms']:,} terms in 1 passage, built in {s['build_seconds']}s "
              f"-> {path.name} ({path.stat().st_size / 1e6:.1f} MB)")
        print("  top df: " + ", ".join(f"{t}({df})" for t, df in s["top_df_terms"]))


def _search(args) -> int:
    from cadthub.index.boolean import QuerySyntaxError
    from cadthub.index.text import AnalyzerConfig
    from cadthub.search import explain, search

    cfg = AnalyzerConfig(stem=not args.no_stem, stopwords=not args.no_stopwords)
    try:
        res = search(args.query, method=args.method, k=args.k, cfg=cfg)
    except (QuerySyntaxError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}")
        return 2
    print(f'{res.total} documents match {res.query!r} ({res.method})'
          + (f"  [ignored stop-words: {', '.join(res.ignored)}]" if res.ignored else ""))
    for h in res.hits:
        d = h.doc
        where = ""
        if h.units and h.units[0] > 0:
            kind = d["unit_kind"] if d["unit_kind"] != "file" else "part"
            where = f" · {kind} {h.units[0]}" + (f"–{h.units[1]}" if h.units[1] != h.units[0] else "")
        score = f" [{h.score:.3f}]" if h.score is not None else ""
        print(f"\n{h.rank:>2}. {d['title']}{score}  ({d['file_type']}{where})")
        print(f"    {d['course_title']}" + (f" · {', '.join(d['lecturers'])}" if d["lecturers"] else "")
              + (f" · {d['term']}" if d["term"] else ""))
        if h.snippet:
            print(f"    {h.snippet}")
        print(f"    {d['source_url'] or d['local_path']}")
        if args.explain and h.score is not None:
            ex = explain(h, res, cfg)
            fmt = lambda c: ", ".join(f"{t}={v:.3f}" for t, v in sorted(c.items(), key=lambda kv: -kv[1])) or "-"
            print(f"    explain: passage {h.body_score:.3f} [{fmt(ex['passage'])}]"
                  f" + {ex['meta_weight']} x title/course {h.meta_score:.3f} [{fmt(ex['meta'])}]")
    if res.total > len(res.hits):
        print(f"\n… {res.total - len(res.hits)} more (use -k)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
