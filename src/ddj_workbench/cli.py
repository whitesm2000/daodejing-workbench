"""ddj command line.

Milestone 1: fetch, build, stats, inspect <chapter>, diff <chapter>.
Milestone 2: search, ask, verify, eval, add-doc, list-docs, rm-doc, serve.
Milestone 3: build-train-data, eval-compare (heavy ML code lives in ddj_workbench.training / neural_retrieval).
Static Space: export-static (zero-server Hugging Face Static Space).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from . import align

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "processed" / "daodejing.sqlite"
SECONDARY_DB = ROOT / "data" / "local" / "secondary.sqlite"
EVAL_SET = ROOT / "data" / "eval" / "daodejing_eval_v1.jsonl"
EVAL_REPORT = ROOT / "data" / "eval" / "baseline_m2_report.json"
TRAIN_DIR = ROOT / "data" / "training"
ABLATION_REPORT = ROOT / "data" / "eval" / "m3_ablation_report.json"


def _conn(db: Path) -> sqlite3.Connection:
    if not db.exists():
        sys.exit(f"{db} not found; run 'ddj build' first")
    return sqlite3.connect(str(db))


def cmd_fetch(args) -> None:
    from . import fetch

    m = fetch.fetch_all()
    print(f"fetched {len(m)} pages into data/raw")


def cmd_build(args) -> None:
    from . import build_db

    m = build_db.build()
    for name, info in m["artifacts"].items():
        print(f"{name}: sha256={info['sha256']}")
    print("row_counts:", json.dumps(m["row_counts"], sort_keys=True))


def cmd_stats(args) -> None:
    conn = _conn(args.db)
    print("== witness chapters ==")
    q = ("SELECT witness_id, COUNT(*), COUNT(DISTINCT received_chapter), SUM(lacuna_count), "
         "SUM(clean_text='') FROM witness_chapters GROUP BY witness_id ORDER BY witness_id")
    print(f"{'witness':14} {'rows':>5} {'chapters':>8} {'lacunae':>8} {'empty':>6}")
    for w, n, d, lac, empty in conn.execute(q):
        print(f"{w:14} {n:5d} {d:8d} {lac:8d} {empty:6d}")
    print("== commentaries ==")
    q = ("SELECT tradition_id, COUNT(*), COUNT(DISTINCT received_chapter), "
         "SUM(clause_index IS NOT NULL), SUM(anchor_quote IS NOT NULL) FROM commentaries "
         "GROUP BY tradition_id ORDER BY tradition_id")
    print(f"{'tradition':14} {'rows':>5} {'chapters':>8} {'w/clause':>8} {'w/anchor':>8}")
    for t, n, d, c, a in conn.execute(q):
        print(f"{t:14} {n:5d} {d:8d} {c:8d} {a:8d}")
    print("== other ==")
    for t in ("sources", "canonical_clauses"):
        print(f"{t}: {conn.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]}")
    fk = conn.execute("PRAGMA foreign_key_check").fetchall()
    print(f"foreign_key_violations: {len(fk)}")


def cmd_inspect(args) -> None:
    conn = _conn(args.db)
    ch = args.chapter
    print(f"===== Chapter {ch} =====")
    print("-- canonical clauses (clause_id | Wang Bi | Heshang Gong | Fu Yi) --")
    for cid, wb, hsg, fy in conn.execute(
        "SELECT clause_id, wangbi_text, heshanggong_text, fuyi_text FROM canonical_clauses "
        "WHERE chapter=? ORDER BY clause_index", (ch,)):
        print(f"{cid} | {wb} | {hsg} | {fy}")
    print("-- witnesses --")
    for wid, title, order, section, bundle, lac, text in conn.execute(
        "SELECT witness_id, chapter_title, witness_order, section, bundle, lacuna_count, clean_text "
        "FROM witness_chapters WHERE received_chapter=? ORDER BY witness_id, witness_order", (ch,)):
        extra = f" bundle={bundle}" if bundle else ""
        print(f"[{wid}] order={order} section={section}{extra} lacunae={lac} title={title}")
        print(f"    {text}")
    print("-- commentaries (tradition: rows; first row) --")
    for t, in conn.execute("SELECT DISTINCT tradition_id FROM commentaries WHERE received_chapter=? "
                           "ORDER BY tradition_id", (ch,)):
        rows = conn.execute(
            "SELECT clause_index, anchor_quote, commentary_text FROM commentaries "
            "WHERE received_chapter=? AND tradition_id=? ORDER BY commentary_id", (ch, t)).fetchall()
        ci, aq, txt = rows[0]
        print(f"[{t}] {len(rows)} rows; first: clause={ci} anchor={aq!r}")
        print(f"    {txt[:120]}")


def cmd_diff_clauses(args) -> None:
    res = align.clause_diff_chapter(args.chapter, db_path=args.db)
    print(f"===== Chapter {args.chapter}: clause-aware diff against {res['base']} =====")
    ids = {c["base_index"]: c["clause_id"] for c in res["base_clauses"]}
    for wid, entries in res["witnesses"].items():
        counts: dict[str, int] = {}
        for e in entries:
            counts[e["status"]] = counts.get(e["status"], 0) + 1
        summary = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        print(f"[{wid}] clauses={len(entries)} {summary} taboo={sum(e['n_taboo'] for e in entries)}")
        for e in entries:
            b = ids.get(e["base_index"], f"#{e['base_index']}") if e["base_index"] else "(extra)"
            b = f"{b:<14}"
            o = f"#{e['other_index']}" if e["other_index"] else "-"
            moved = f" <- {wid} clause {o}" if e["status"].startswith("reordered") else ""
            print(f"  {b} {e['status']:19} {e['base_text'] or '-'} | {e['other_text'] or '-'}{moved}")
            for op in e["ops"]:
                flag = f"  <{op['variant_kind']}>" if op["known_variant"] else ("  <lacuna>" if op["lacuna"] else "")
                print(f"      {op['tag']:8} {res['base']}={op['base']!r} {wid}={op['other']!r}{flag}")


def cmd_diff(args) -> None:
    if getattr(args, "clauses", False):
        return cmd_diff_clauses(args)
    res = align.diff_chapter(args.chapter, db_path=args.db)
    print(f"===== Chapter {args.chapter}: diff against {res['base']} =====")
    for wid, d in res["witnesses"].items():
        print(f"[{wid}] similarity={d['ratio']} ops={d['n_ops']} known_variants={d['n_known_variants']} "
              f"taboo={d['n_taboo']}")
        for o in d["ops"]:
            flag = ""
            if o["known_variant"]:
                flag = f"  <{o['variant_kind']}: {o['explanation']}>"
            elif o["lacuna"]:
                flag = "  <lacuna>"
            print(f"    {o['tag']:8} {res['base']}={o['base']!r} {wid}={o['other']!r}{flag}")


# --------------------------------------------------------------------------
# Milestone 2 commands
# --------------------------------------------------------------------------
def _secondary_db(args) -> Path | None:
    p = args.secondary_db
    return p if p and Path(p).exists() else None


def cmd_search(args) -> None:
    from .retrieval import LexicalHybridRetriever

    _conn(args.db).close()
    r = LexicalHybridRetriever(args.db, _secondary_db(args))
    hits = r.retrieve(args.query, args.top_k, kind=args.kind, witnesses=args.witness or None,
                      traditions=args.tradition or None, chapters=args.chapter or None,
                      include_secondary=args.secondary)
    if args.json:
        print(json.dumps([h.to_dict(300) for h in hits], ensure_ascii=False, indent=2))
        return
    for i, h in enumerate(hits, start=1):
        loc = f"ch{h.chapter}" if h.chapter is not None else f"p{h.page}"
        print(f"{i:2d}. {h.score:8.3f}  {h.kind:10} {h.source_name:12} {loc:5} {h.citation_tag}")
        if h.matched_terms:
            print(f"        matched: {', '.join(h.matched_terms[:6])}")
    if not hits:
        print("no results")


def cmd_ask(args) -> None:
    from .synthesize import LLMUnavailable, Synthesizer

    _conn(args.db).close()
    synth = Synthesizer(args.db, _secondary_db(args))
    try:
        res = synth.answer(args.query, mode=args.mode, top_k=args.top_k, include_secondary=args.secondary,
                           provider=args.provider, chapters=args.chapter or None)
    except LLMUnavailable as exc:
        sys.exit(f"error: {exc}")
    finally:
        synth.close()
    if args.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(res.answer)
        rep = res.report
        badge = "VERIFIED" if res.verified else "NOT VERIFIED"
        retry = "; repair retry used" if res.retried else ""
        print(f"[citation verifier: {badge}; {rep.n_verified}/{rep.n_citations} citations verified; "
              f"{len(rep.uncited_quotes)} uncited quotes; mode={res.mode}{retry}]")
        if not res.verified:
            for ln in rep.failure_lines():
                print("  FAILED:", ln)
    if not res.verified:
        sys.exit(3)


def cmd_verify(args) -> None:
    from .verifier import verify_answer

    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    elif args.text:
        text = " ".join(args.text)
    else:
        text = sys.stdin.read()
    rep = verify_answer(text, args.db, _secondary_db(args), strict=not args.no_strict)
    if args.json:
        print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
    else:
        for c in rep.citations:
            mark = "OK  " if c.status == "verified" else "FAIL"
            extra = "" if c.status == "verified" else f"  {c.reason}: {c.detail or ''}"
            print(f"{mark} {c.raw}{extra}")
        for u in rep.uncited_quotes:
            print(f"FAIL uncited quotation: {u['text']}")
        print(f"passed={rep.passed} strict={rep.strict} citations={rep.n_citations} verified={rep.n_verified} "
              f"failed={rep.n_failed} uncited={len(rep.uncited_quotes)}")
    if not rep.passed:
        sys.exit(1)


def cmd_eval(args) -> None:
    from . import eval_harness as E

    _conn(args.db).close()
    report = E.run_eval(args.db, args.eval_set)
    out = E.write_report(report, args.output)
    print(E.format_table(report))
    print(f"\nreport written to {out}")
    s, h = report["synthesis"], report["hallucination_suite"]
    if s["citation_exact_match_rate"] < 1.0 or h["catch_rate"] < 1.0 or s["false_premise_abstention_rate"] < 0.95:
        sys.exit(1)


def cmd_add_doc(args) -> None:
    from . import secondary

    info = secondary.add_document(args.path, args.secondary_db, title=args.title, author=args.author,
                                  doc_id=args.doc_id)
    print(f"{info['status']}: doc_id={info['doc_id']} title={info['title']!r} pages={info['page_count']} "
          f"chunks={info['n_chunks']}")


def cmd_list_docs(args) -> None:
    from . import secondary

    for d in secondary.list_documents(args.secondary_db):
        print(f"{d['doc_id']:30} pages={d['page_count']:4d} chunks={d['n_chunks']:4d} {d['title']}")


def cmd_rm_doc(args) -> None:
    from . import secondary

    print("deleted" if secondary.delete_document(args.doc_id, args.secondary_db) else "not found")


def cmd_serve(args) -> None:
    import uvicorn

    from .web import create_app

    _conn(args.db).close()
    app = create_app(args.db, args.secondary_db, read_only=True if getattr(args, "read_only", False) else None)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


# --------------------------------------------------------------------------
# Milestone 3 commands
# --------------------------------------------------------------------------
def cmd_build_train_data(args) -> None:
    from .training import build_dataset

    _conn(args.db).close()
    m = build_dataset.build(args.output_dir, args.db, args.eval_set, verbose=True)
    for name, info in m["files"].items():
        print(f"{name}: rows={info['rows']} sha256={info['sha256']}")
    print("leakage_audit:", json.dumps(m["leakage_audit"], sort_keys=True))
    print(f"manifest written to {Path(args.output_dir) / 'manifest.json'}")


def cmd_eval_compare(args) -> None:
    from .training import ablation

    comparison, md = ablation.compare_files(args.baseline, args.candidates, args.output)
    print(md)
    if args.output:
        print(f"comparison written to {args.output}")


def cmd_export_static(args) -> None:
    from . import static_export

    if args.export_db is not None:
        db = args.export_db
    elif args.db != DB:
        if not args.db.exists():
            raise FileNotFoundError(f"database not found: {args.db}")
        db = args.db
    else:
        db = args.db if args.db.exists() else None
    r = static_export.export_static(args.out, db)
    print(f"static site written to {r['out_dir']}: {', '.join(r['files'])}")
    print(f"corpus.json: {r['corpus_json_bytes']} bytes, {r['chapters']} chapters, "
          f"{r['witness_rows']} witness rows, {r['commentary_rows']} commentary rows")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="ddj")
    ap.add_argument("--db", type=Path, default=DB)
    ap.add_argument("--secondary-db", type=Path, default=SECONDARY_DB)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch").set_defaults(fn=cmd_fetch)
    sub.add_parser("build").set_defaults(fn=cmd_build)
    sub.add_parser("stats").set_defaults(fn=cmd_stats)
    p = sub.add_parser("inspect")
    p.add_argument("chapter", type=int)
    p.set_defaults(fn=cmd_inspect)
    p = sub.add_parser("diff")
    p.add_argument("chapter", type=int)
    p.add_argument("--clauses", action="store_true", help="clause-aware alignment (handles reordered passages)")
    p.set_defaults(fn=cmd_diff)

    p = sub.add_parser("search", help="retrieve witness / commentary / clause evidence")
    p.add_argument("query")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--kind", choices=["witness", "commentary", "clause", "secondary"])
    p.add_argument("--witness", action="append", help="restrict witness hits (repeatable)")
    p.add_argument("--tradition", action="append", help="restrict commentary hits (repeatable)")
    p.add_argument("--chapter", type=int, action="append")
    p.add_argument("--secondary", action="store_true", help="include the local secondary library")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_search)

    p = sub.add_parser("ask", help="stratified answer behind the citation verifier")
    p.add_argument("query")
    p.add_argument("--mode", choices=["extractive", "llm"], default="extractive")
    p.add_argument("--provider", choices=["anthropic", "openai", "gemini"])
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--chapter", type=int, action="append")
    p.add_argument("--secondary", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("verify", help="check every [W:..]/[C:..]/[DDJ:..]/[S:..] citation in a text")
    p.add_argument("text", nargs="*", help="text to verify (or --file, or stdin)")
    p.add_argument("--file")
    p.add_argument("--no-strict", action="store_true", help="do not fail on uncited Chinese quotations")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("eval", help="run the 100-question benchmark and the hallucination suite")
    p.add_argument("--output", type=Path, default=EVAL_REPORT)
    p.add_argument("--eval-set", type=Path, default=EVAL_SET)
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("add-doc", help="add a PDF / Markdown / text file to the local secondary library")
    p.add_argument("path", type=Path)
    p.add_argument("--title")
    p.add_argument("--author")
    p.add_argument("--doc-id")
    p.set_defaults(fn=cmd_add_doc)
    sub.add_parser("list-docs", help="list the local secondary library").set_defaults(fn=cmd_list_docs)
    p = sub.add_parser("rm-doc", help="delete a document from the local secondary library")
    p.add_argument("doc_id")
    p.set_defaults(fn=cmd_rm_doc)

    p = sub.add_parser("serve", help="local web workbench")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--read-only", action="store_true", help="public demo mode (same as DDJ_READ_ONLY=1)")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("build-train-data", help="build the leak-free M3 retrieval + citation-SFT datasets")
    p.add_argument("--output-dir", type=Path, default=TRAIN_DIR)
    p.add_argument("--eval-set", type=Path, default=EVAL_SET)
    p.set_defaults(fn=cmd_build_train_data)

    p = sub.add_parser("eval-compare", help="compare candidate eval reports against the M2 baseline")
    p.add_argument("--baseline", type=Path, default=EVAL_REPORT)
    p.add_argument("--candidates", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, default=ABLATION_REPORT)
    p.set_defaults(fn=cmd_eval_compare)

    p = sub.add_parser("export-static", help="export the Hugging Face Static Space (index.html, corpus.json, README.md)")
    p.add_argument("--out", type=Path, required=True, help="output directory")
    p.add_argument("--db", dest="export_db", type=Path, default=None,
                   help="corpus database (default: the global --db, built on the fly when absent)")
    p.set_defaults(fn=cmd_export_static)

    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args.fn(args)


if __name__ == "__main__":
    main()
