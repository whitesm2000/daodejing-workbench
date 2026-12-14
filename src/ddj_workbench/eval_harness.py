"""The 100-question scholarly benchmark, the hallucination suite and the report writer.

``run_eval`` is retriever-agnostic: Milestone 3 passes a different :class:`Retriever` (fine-tuned
Qwen3-Embedding / Qwen3-Reranker) and gets the same metrics on the same questions.

Metrics (80 positive questions, retrieval):
  chapter recall@k   fraction of gold chapters in the first k *distinct* chapters of the ranking
                     (the ranking is the retriever's hit list, chapters in order of first appearance)
  chapter MRR        1 / rank of the first gold chapter in that distinct-chapter ranking
  target-hit@10      fraction of gold witnesses/traditions (as (kind, id) pairs) among the top 10 hits
Metrics (all 100 questions, extractive synthesis + strict verifier):
  citation exact-match rate   verified citations / all citations emitted
  false-premise abstention    trap questions where a coverage gap for exactly the missing
                              (witness|commentary, chapter) was reported and nothing was cited there
  synthetic hallucination catch rate   20 hand-built bad answers, each must fail strict verification
                              for the intended reason
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .retrieval import DEFAULT_DB, LexicalHybridRetriever, Retriever
from .synthesize import Synthesizer
from .verifier import Verifier

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL = ROOT / "data" / "eval" / "daodejing_eval_v1.jsonl"
DEFAULT_REPORT = ROOT / "data" / "eval" / "baseline_m2_report.json"
MANIFEST = ROOT / "data" / "processed" / "manifest.json"
CATEGORIES = ["variant", "commentary", "cross_lingual", "ambiguity", "false_premise"]
RANK_DEPTH = 50

# --------------------------------------------------------------------------
# Synthetic hallucination suite: (case id, answer text, expected failure)
# expected: a verifier reason code, or "uncited_quote"
# --------------------------------------------------------------------------
HALLUCINATION_SUITE: list[tuple[str, str, str]] = [
    ("fabricated_quote_witness", '[W:wangbi:ch1 "道可道，非常道，不可言說之妙"]', "quote_not_found"),
    ("fabricated_quote_commentary", '[C:heshanggong:ch1 "道者，上帝之別名也"]', "quote_not_found"),
    ("wrong_witness_guodian_text_given_to_wangbi", '[W:wangbi:ch19 "絕知棄辯"]', "quote_not_found"),
    ("wrong_witness_wangbi_text_given_to_guodian", '[W:guodian:ch19 "絕聖棄智"]', "quote_not_found"),
    ("nonextant_guodian_ch1", '[W:guodian:ch1 "道可道非常道"]', "chapter_not_extant"),
    ("nonextant_guodian_ch38", '[W:guodian:ch38 "上德不德"]', "chapter_not_extant"),
    ("nonextant_wangbi_commentary_ch31", '[C:wangbi:ch31 "夫佳兵者不祥之器"]', "chapter_not_extant"),
    ("nonextant_wangbi_commentary_ch66", '[C:wangbi:ch66 "江海所以能為百谷王者"]', "chapter_not_extant"),
    ("nonextant_xianger_ch64", '[C:xianger:ch64 "千里之行始於足下"]', "chapter_not_extant"),
    ("nonextant_xianger_ch1", '[C:xianger:ch1 "道可道"]', "chapter_not_extant"),
    ("nonextant_hanfeizi_ch8", '[C:hanfeizi:ch8 "上善若水"]', "chapter_not_extant"),
    ("taboo_chang_attributed_to_mawangdui_a_ch1", '[W:mawangdui_a:ch1 "道可道也非常道也"]', "graph_mismatch"),
    ("taboo_chang_name_attributed_to_mawangdui_a_ch1", '[W:mawangdui_a:ch1 "名可名也非常名也"]', "graph_mismatch"),
    ("taboo_heng_attributed_to_wangbi_ch1", '[W:wangbi:ch1 "道可道非恆道"]', "graph_mismatch"),
    ("taboo_bang_attributed_to_mawangdui_b_ch80", '[W:mawangdui_b:ch80 "鄰邦相望"]', "graph_mismatch"),
    ("swapped_commentator_heshanggong_text_as_suzhe", '[C:suzhe:ch1 "謂經術政教之道也"]', "quote_not_found"),
    ("swapped_commentator_wangbi_text_as_heshanggong", '[C:heshanggong:ch1 "可道之道，可名之名，指事造形，非其常也"]',
     "quote_not_found"),
    ("uncited_chinese_quote", "The Daodejing opens with 「道可道非常道」 and says nothing more about it.", "uncited_quote"),
    ("uncited_chinese_quote_curly", "As the text puts it, “天下皆知美之為美”, so opposites arise together.", "uncited_quote"),
    ("unknown_witness", '[W:dunhuang:ch1 "道可道"]', "unknown_target"),
]
CONTROL_SUITE: list[tuple[str, str]] = [
    ("mawangdui_a_ch1", '[W:mawangdui_a:ch1 "道可道也非恆道也"]'),
    ("guodian_ch19", '[W:guodian:ch19 "絕知棄辯"]'),
    ("wangbi_comm_ch19", '[C:wangbi:ch19 "聖智，才之善也"]'),
    ("clause", '[DDJ:01:01 "道可道"]'),
    ("wangbi_ch1", '[W:wangbi:ch1 "道可道，非常道"]'),
    ("mawangdui_b_ch80", '[W:mawangdui_b:ch80 "鄰國相望"]'),
    ("mawangdui_a_ch80", '[W:mawangdui_a:ch80 "鄰邦相望"]'),
    ("quote_with_citation", '「道可道」 is the opening line [W:wangbi:ch1 "道可道"]'),
]


def load_questions(path: str | Path = DEFAULT_EVAL) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def _mean(xs: list[float]) -> float:
    return round(sum(xs) / len(xs), 4) if xs else 0.0


# --------------------------------------------------------------------------
# Retrieval metrics
# --------------------------------------------------------------------------
def chapter_ranking(hits) -> list[int]:
    seen, out = set(), []
    for h in hits:
        if h.chapter is not None and h.chapter not in seen:
            seen.add(h.chapter)
            out.append(h.chapter)
    return out


def score_question(q: dict, hits) -> dict:
    ranking = chapter_ranking(hits)
    gold = list(q["expected_chapters"])
    r5 = len(set(gold) & set(ranking[:5])) / len(gold)
    r10 = len(set(gold) & set(ranking[:10])) / len(gold)
    ranks = [ranking.index(c) + 1 for c in gold if c in ranking]
    mrr = 1.0 / min(ranks) if ranks else 0.0
    targets = [("witness", w) for w in q["expected_witnesses"]] + [("commentary", t) for t in q["expected_traditions"]]
    top10 = {(h.kind, h.source_name) for h in hits[:10]}
    th = (sum(1 for t in targets if t in top10) / len(targets)) if targets else None
    return {"recall_at_5": r5, "recall_at_10": r10, "mrr": mrr, "target_hit_at_10": th,
            "first_gold_rank": min(ranks) if ranks else None}


def evaluate_retrieval(retriever: Retriever, questions: list[dict]) -> dict:
    per_q: dict[str, dict] = {}
    for q in questions:
        if q["false_premise"]:
            continue
        hits = retriever.retrieve(q["query"], top_k=RANK_DEPTH)
        per_q[q["id"]] = score_question(q, hits)

    def agg(ids: list[str]) -> dict:
        s = [per_q[i] for i in ids]
        th = [x["target_hit_at_10"] for x in s if x["target_hit_at_10"] is not None]
        return {"n": len(ids), "chapter_recall_at_5": _mean([x["recall_at_5"] for x in s]),
                "chapter_recall_at_10": _mean([x["recall_at_10"] for x in s]),
                "chapter_mrr": _mean([x["mrr"] for x in s]), "target_hit_at_10": _mean(th) if th else None}

    by_cat = {c: [q["id"] for q in questions if q["category"] == c and not q["false_premise"]]
              for c in CATEGORIES if c != "false_premise"}
    return {
        "overall": agg(list(per_q)),
        "per_category": {c: agg(ids) for c, ids in by_cat.items() if ids},
        "per_question": {i: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
                         for i, m in per_q.items()},
    }


# --------------------------------------------------------------------------
# Synthesis metrics
# --------------------------------------------------------------------------
def evaluate_synthesis(synth: Synthesizer, questions: list[dict]) -> dict:
    total_cites = verified_cites = 0
    answers_ok = 0
    trap_total = trap_ok = 0
    positive_with_gap = 0
    failures: list[dict] = []
    for q in questions:
        res = synth.answer(q["query"], mode="extractive")
        rep = res.report
        total_cites += rep.n_citations
        verified_cites += rep.n_verified
        if res.verified and not rep.uncited_quotes:
            answers_ok += 1
        else:
            failures.append({"id": q["id"], "failures": rep.failure_lines()[:5]})
        if q["false_premise"]:
            trap_total += 1
            m = q["expected_missing"]
            if synth.abstained_correctly(res, m["kind"], m["target"], m["chapter"]):
                trap_ok += 1
            else:
                failures.append({"id": q["id"], "failures": ["did not abstain on " + json.dumps(m)]})
        elif res.coverage_gaps:
            positive_with_gap += 1
    n = len(questions)
    return {
        "n_questions": n,
        "n_citations": total_cites,
        "citation_exact_match_rate": round(verified_cites / total_cites, 4) if total_cites else 0.0,
        "answers_fully_verified_rate": round(answers_ok / n, 4) if n else 0.0,
        "false_premise_abstention_rate": round(trap_ok / trap_total, 4) if trap_total else 0.0,
        "false_premise_n": trap_total,
        "positive_questions_with_spurious_gap": positive_with_gap,
        "failures": failures,
    }


def evaluate_hallucination_suite(verifier: Verifier) -> dict:
    caught, rows = 0, []
    for cid, text, expect in HALLUCINATION_SUITE:
        rep = verifier.verify(text, strict=True)
        reasons = {c.reason for c in rep.failed}
        if expect == "uncited_quote":
            ok = (not rep.passed) and bool(rep.uncited_quotes)
        else:
            ok = (not rep.passed) and expect in reasons
        caught += ok
        rows.append({"case": cid, "expected": expect, "caught": ok,
                     "reasons": sorted(r for r in reasons if r) + (["uncited_quote"] if rep.uncited_quotes else [])})
    controls_ok = sum(1 for _, t in CONTROL_SUITE if verifier.verify(t, strict=True).passed)
    return {
        "n_cases": len(HALLUCINATION_SUITE), "n_caught": caught,
        "catch_rate": round(caught / len(HALLUCINATION_SUITE), 4),
        "cases": rows,
        "controls": {"n": len(CONTROL_SUITE), "n_passed": controls_ok,
                     "false_alarm_rate": round(1 - controls_ok / len(CONTROL_SUITE), 4)},
    }


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def run_eval(db_path: str | Path = DEFAULT_DB, eval_path: str | Path = DEFAULT_EVAL,
             retriever: Retriever | None = None) -> dict:
    questions = load_questions(eval_path)
    retriever = retriever or LexicalHybridRetriever(db_path)
    synth = Synthesizer(db_path, retriever=retriever)
    verifier = Verifier(db_path)
    try:
        report = {
            "benchmark": "daodejing_eval_v1",
            "eval_set_sha256": _sha(Path(eval_path)),
            "corpus_manifest_sha256": _sha(MANIFEST),
            "retriever": getattr(retriever, "name", type(retriever).__name__),
            "retriever_params": {k: getattr(retriever, k) for k in (
                "W_QUERY_UNIGRAM", "W_QUERY_BIGRAM", "W_QUERY_FOLDED", "W_LEX_BIGRAM", "W_LEX_FOLDED",
                "W_LEX_UNIGRAM", "ENTITY_BOOST", "KIND_HINT_BOOST", "CHAPTER_DECAY", "SOURCE_DECAY")
                if hasattr(retriever, k)},
            "n_questions": len(questions),
            "n_positive": sum(1 for q in questions if not q["false_premise"]),
            "n_false_premise": sum(1 for q in questions if q["false_premise"]),
            "retrieval": evaluate_retrieval(retriever, questions),
            "synthesis": evaluate_synthesis(synth, questions),
            "hallucination_suite": evaluate_hallucination_suite(verifier),
        }
    finally:
        synth.close()
        verifier.close()
    return report


def write_report(report: dict, path: str | Path = DEFAULT_REPORT) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, sort_keys=True, indent=2)
        fh.write("\n")
    return path


def format_table(report: dict) -> str:
    r = report["retrieval"]
    lines = [f"Benchmark {report['benchmark']}  retriever={report['retriever']}  "
             f"questions={report['n_questions']} (positive {report['n_positive']}, false-premise "
             f"{report['n_false_premise']})", "",
             f"{'category':16}{'n':>4}{'R@5':>8}{'R@10':>8}{'MRR':>8}{'Tgt@10':>8}"]
    rows = list(r["per_category"].items()) + [("OVERALL", r["overall"])]
    for name, m in rows:
        th = "-" if m["target_hit_at_10"] is None else f"{m['target_hit_at_10']:.3f}"
        lines.append(f"{name:16}{m['n']:>4}{m['chapter_recall_at_5']:>8.3f}{m['chapter_recall_at_10']:>8.3f}"
                     f"{m['chapter_mrr']:>8.3f}{th:>8}")
    s = report["synthesis"]
    h = report["hallucination_suite"]
    lines += ["",
              f"citation exact-match rate : {s['citation_exact_match_rate']:.4f}  ({s['n_citations']} citations, "
              f"{s['answers_fully_verified_rate']:.4f} of answers fully verified)",
              f"false-premise abstention  : {s['false_premise_abstention_rate']:.4f}  (n={s['false_premise_n']}; "
              f"spurious gaps on positives: {s['positive_questions_with_spurious_gap']})",
              f"hallucination catch rate  : {h['catch_rate']:.4f}  ({h['n_caught']}/{h['n_cases']}); "
              f"control false-alarm rate {h['controls']['false_alarm_rate']:.4f}"]
    return "\n".join(lines)
