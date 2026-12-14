"""Head-to-head comparison of candidate eval reports against the frozen Milestone 2 baseline.

``compare_reports(baseline, candidates)`` computes exact metric deltas (chapter recall@5, recall@10, MRR,
target-hit@10; overall and per category) and, when present, the synthesis / generation metrics, and
``format_markdown`` renders the side-by-side table. Reports are the JSON written by
``ddj eval`` / :func:`ddj_workbench.eval_harness.run_eval` (retrieval reports) or by
``verifiable_rft eval-mlx`` (generation reports).

    python -m ddj_workbench.training.ablation run --retriever hybrid-lexical \\
        --reranker-adapter runs/m3/reranker_lora/adapter --output runs/m3/eval/hybrid.json
    python -m ddj_workbench.training.ablation compare --candidates runs/m3/eval/hybrid.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASELINE = ROOT / "data" / "eval" / "baseline_m2_report.json"
EVAL_SET = ROOT / "data" / "eval" / "daodejing_eval_v1.jsonl"
DEFAULT_COMPARE_OUT = ROOT / "data" / "eval" / "m3_ablation_report.json"
CATEGORIES = ["variant", "commentary", "cross_lingual", "ambiguity"]
RETRIEVAL_METRICS = [("chapter_recall_at_5", "R@5"), ("chapter_recall_at_10", "R@10"), ("chapter_mrr", "MRR"),
                     ("target_hit_at_10", "Tgt@10")]
SYNTH_METRICS = ["citation_exact_match_rate", "answers_fully_verified_rate", "false_premise_abstention_rate"]
GEN_EXTRA = ["graph_mismatch_count", "uncited_quote_count"]


def load_report(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _delta(a, b):
    if a is None or b is None:
        return None
    return round(b - a, 4)


def _retrieval_block(base: dict, cand: dict) -> dict:
    out: dict = {}
    scopes = [("overall", base["overall"], cand["overall"])]
    for c in CATEGORIES:
        if c in base["per_category"] and c in cand["per_category"]:
            scopes.append((c, base["per_category"][c], cand["per_category"][c]))
    for name, b, c in scopes:
        out[name] = {"n": b["n"]}
        for key, short in RETRIEVAL_METRICS:
            out[name][key] = {"baseline": b.get(key), "candidate": c.get(key), "delta": _delta(b.get(key), c.get(key))}
    return out


def _scalar_block(base: dict, cand: dict, keys: list[str]) -> dict:
    return {k: {"baseline": base.get(k), "candidate": cand.get(k), "delta": _delta(base.get(k), cand.get(k))}
            for k in keys if k in cand}


def compare_reports(baseline_report: dict, candidate_reports: dict[str, dict] | list[dict]) -> dict:
    """-> ``{"baseline": label, "candidates": {name: {"retrieval": .., "synthesis": .., "generation": ..}}}``.

    ``candidate_reports`` is ``{name: report}`` or a list (names taken from ``label`` / ``retriever``).
    A retrieval report (has ``retrieval``) yields retrieval + synthesis deltas; a generation report
    (``kind == "generation_eval"``) yields generation deltas against the baseline's synthesis block.
    """
    if isinstance(candidate_reports, list):
        named = {}
        for i, r in enumerate(candidate_reports):
            base_name = r.get("label") or r.get("retriever") or f"candidate_{i + 1}"
            name, n = base_name, 2
            while name in named:
                name, n = f"{base_name}#{n}", n + 1
            named[name] = r
        candidate_reports = named
    out = {"baseline": baseline_report.get("retriever", "baseline"),
           "benchmark": baseline_report.get("benchmark"), "candidates": {}}
    for name, rep in candidate_reports.items():
        entry: dict = {"retriever": rep.get("retriever")}
        if "retrieval" in rep:
            entry["retrieval"] = _retrieval_block(baseline_report["retrieval"], rep["retrieval"])
        if "synthesis" in rep:
            entry["synthesis"] = _scalar_block(baseline_report["synthesis"], rep["synthesis"], SYNTH_METRICS)
        if rep.get("kind") == "generation_eval":
            entry["generation"] = _scalar_block(baseline_report["synthesis"], rep, SYNTH_METRICS)
            entry["generation"].update({k: {"baseline": None, "candidate": rep.get(k), "delta": None}
                                        for k in GEN_EXTRA if k in rep})
            entry["model"] = rep.get("model")
        out["candidates"][name] = entry
    return out


def _fmt(v, signed=False) -> str:
    if v is None:
        return "-"
    return f"{v:+.3f}" if signed else f"{v:.3f}"


def format_markdown(comparison: dict) -> str:
    lines: list[str] = []
    for name, c in comparison["candidates"].items():
        lines.append(f"### {name} vs {comparison['baseline']}")
        lines.append("")
        if "retrieval" in c:
            lines.append("| category | n | R@5 | ΔR@5 | R@10 | ΔR@10 | MRR | ΔMRR | Tgt@10 | ΔTgt@10 |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for scope, m in c["retrieval"].items():
                cells = []
                for key, _ in RETRIEVAL_METRICS:
                    cells += [_fmt(m[key]["candidate"]), _fmt(m[key]["delta"], True)]
                lines.append(f"| {scope} | {m['n']} | " + " | ".join(cells) + " |")
            lines.append("")
        for block in ("synthesis", "generation"):
            if block in c and c[block]:
                lines.append(f"| {block} metric | baseline | candidate | delta |")
                lines.append("|---|---:|---:|---:|")
                for k, m in c[block].items():
                    base = "-" if m["baseline"] is None else f"{m['baseline']:.4f}" if isinstance(m["baseline"], float) else str(m["baseline"])
                    cand = "-" if m["candidate"] is None else f"{m['candidate']:.4f}" if isinstance(m["candidate"], float) else str(m["candidate"])
                    lines.append(f"| {k} | {base} | {cand} | {_fmt(m['delta'], True)} |")
                lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def compare_files(baseline: str | Path, candidates: list[str | Path], output: str | Path | None = None) -> tuple[dict, str]:
    base = load_report(baseline)
    reports = {}
    for p in candidates:
        rep = load_report(p)
        name = rep.get("label") or rep.get("retriever") or Path(p).stem
        if name in reports:
            name = Path(p).stem
        base_name, n = name, 2
        while name in reports:
            name = f"{base_name}#{n}"
            n += 1
        reports[name] = rep
    comparison = compare_reports(base, reports)
    md = format_markdown(comparison)
    comparison["markdown"] = md
    if output:
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(comparison, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8",
                       newline="\n")
    return comparison, md


# ---------------------------------------------------------------------------
# Producing a retrieval candidate report with a neural retriever
# ---------------------------------------------------------------------------
def run_candidate(args) -> dict:
    from .. import eval_harness as E
    from ..neural_retrieval import build_retriever

    retriever = build_retriever(args.retriever, args.db, embedding_adapter=args.embedding_adapter,
                                reranker_adapter=args.reranker_adapter, cache_dir=args.cache_dir,
                                device=args.device, stage1_k=args.stage1_k, alpha=args.alpha)
    report = E.run_eval(args.db, args.eval_set, retriever=retriever)
    if args.label:
        report["label"] = args.label
    E.write_report(report, args.output)
    print(E.format_table(report))
    print(f"\nreport written to {args.output}")
    return report


def main(argv=None):
    from ..retrieval import DEFAULT_DB

    ap = argparse.ArgumentParser(prog="ablation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="run the 100-question eval with a neural retriever and write its report")
    p.add_argument("--retriever", default="hybrid-lexical",
                   choices=["lexical", "embedding", "hybrid-lexical", "hybrid-rrf"])
    p.add_argument("--embedding-adapter", type=Path)
    p.add_argument("--reranker-adapter", type=Path)
    p.add_argument("--cache-dir", type=Path, default=ROOT / "runs" / "m3" / "cache")
    p.add_argument("--device", default="auto")
    p.add_argument("--stage1-k", type=int, default=30)
    p.add_argument("--alpha", type=float, default=0.75)
    p.add_argument("--label")
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--eval-set", type=Path, default=EVAL_SET)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(fn=run_candidate)
    p = sub.add_parser("compare", help="compare candidate reports against the M2 baseline")
    p.add_argument("--baseline", type=Path, default=BASELINE)
    p.add_argument("--candidates", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, default=DEFAULT_COMPARE_OUT)
    p.set_defaults(fn=lambda a: print(compare_files(a.baseline, a.candidates, a.output)[1]))
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    main()
