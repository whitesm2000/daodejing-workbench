"""Lexicon, query parsing, the lexical hybrid retriever, the 100-question eval set (integrity against the corpus)
and the eval harness (metrics, reproducibility of the committed baseline report)."""
from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path

import pytest

from ddj_workbench import eval_harness as E
from ddj_workbench import lexicon, secondary
from ddj_workbench.retrieval import (LexicalHybridRetriever, QueryParse, RetrievalHit, Retriever, best_snippet,
                                     parse_query)
from ddj_workbench.verifier import Verifier

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data" / "eval" / "daodejing_eval_v1.jsonl"
REPORT = ROOT / "data" / "eval" / "baseline_m2_report.json"
CJK = re.compile(r"[㐀-鿿豈-﫿]")


# ------------------------------------------------------------------ lexicon
def test_lexicon_size_and_shape():
    assert 100 <= len(lexicon.CONCEPTS) <= 140
    keys = [c.key for c in lexicon.CONCEPTS]
    assert len(keys) == len(set(keys))
    for c in lexicon.CONCEPTS:
        assert c.english and c.chinese
        assert all(CJK.search(t) for t in c.chinese), c.key
        assert not any(CJK.search(e) for e in c.english), c.key


def test_lexicon_is_conceptual_not_a_question_to_chapter_table():
    src = (ROOT / "src" / "ddj_workbench" / "lexicon.py").read_text(encoding="utf-8")
    body = src[src.index("_RAW"):src.index("CONCEPTS: tuple")]
    assert not re.search(r"\bch(?:apter)?\.?\s*\d", body, re.I)  # no chapter numbers anywhere in the glossary
    questions = [q["query"].lower() for q in E.load_questions(EVAL)]
    phrases = {e for c in lexicon.CONCEPTS for e in c.english}
    assert not (phrases & set(questions))
    assert max(len(e.split()) for e in phrases) <= 12  # phrases, not whole questions


@pytest.mark.parametrize("query, expected", [
    ("What is the uncarved block?", {"樸", "朴"}),
    ("effortless action and non-action", {"無為", "亡為"}),
    ("straw dogs", {"芻狗"}),
    ("the bellows", {"橐籥"}),
    ("valley spirit", {"谷神"}),
    ("naming taboo of the Han", {"恆", "常", "邦", "國"}),
    ("small state", {"小國寡民"}),
    ("cooking a small fish", {"烹小鮮"}),
    ("three treasures", {"三寶", "慈", "儉"}),
    ("filial piety", {"孝", "慈"}),
    ("warfare and weapons", {"兵", "佳兵"}),
    ("contentment", {"知足"}),
])
def test_lexicon_expands_english_into_classical_chinese(query, expected):
    terms = {e.term for e in lexicon.expand(query)}
    assert expected <= terms, terms


def test_lexicon_matches_word_forms_and_ignores_substrings():
    assert any(e.term == "水" for e in lexicon.expand("Waters of the valley"))
    assert not lexicon.expand("hardware")  # 'hard' must not match inside a longer word
    assert lexicon.expand("") == []


def test_multiword_phrase_outweighs_single_word():
    w_phrase = max(e.weight for e in lexicon.expand("cooking a small fish") if e.term == "烹小鮮")
    w_single = max(e.weight for e in lexicon.expand("water") if e.term == "水")
    assert w_phrase > w_single


# ------------------------------------------------------------------ query parsing
@pytest.mark.parametrize("query, chapters", [
    ("chapter 19", [19]), ("Ch. 1", [1]), ("ch 1 and ch 2", [1, 2]), ("第十九章", [19]), ("19章", [19]),
    ("chapters 19, 20", [19, 20]), ("chapters 8 to 10", [8, 9, 10]), ("DDJ 42", [42]), ("第八十一章", [81]),
])
def test_parse_chapter_references(query, chapters):
    assert parse_query(query).chapters == chapters


def test_parse_ignores_invalid_chapters_but_records_them():
    p = parse_query("chapter 82 and chapter 0")
    assert p.chapters == [] and p.invalid_chapters == [82, 0]


@pytest.mark.parametrize("query, invalid", [("chapter 100", [100]), ("chapters 100", [100]), ("ch 123", [123]),
                                            ("chapter 1000", [1000])])
def test_parse_three_digit_chapter_is_invalid_not_truncated(query, invalid):
    p = parse_query(query)
    assert p.chapters == [] and p.invalid_chapters == invalid


@pytest.mark.parametrize("query, witnesses, traditions", [
    ("Guodian", ["guodian"], []), ("郭店", ["guodian"], []),
    ("Mawangdui", ["mawangdui_a", "mawangdui_b"], []), ("馬王堆", ["mawangdui_a", "mawangdui_b"], []),
    ("Mawangdui A", ["mawangdui_a"], []), ("Mawangdui B", ["mawangdui_b"], []), ("帛書甲本", ["mawangdui_a"], []),
    ("Wang Bi", ["wangbi"], ["wangbi"]), ("王弼", ["wangbi"], ["wangbi"]),
    ("Heshang Gong", ["heshanggong"], ["heshanggong"]), ("河上公", ["heshanggong"], ["heshanggong"]),
    ("Fu Yi", ["fuyi"], []), ("傅奕", ["fuyi"], []),
    ("Han Fei", [], ["hanfeizi"]), ("韓非", [], ["hanfeizi"]), ("Han Feizi", [], ["hanfeizi"]),
    ("Xiang'er", [], ["xianger"]), ("想爾", [], ["xianger"]), ("Su Zhe", [], ["suzhe"]), ("蘇轍", [], ["suzhe"]),
])
def test_parse_witnesses_and_commentators(query, witnesses, traditions):
    p = parse_query(f"What does {query} say?")
    assert p.witnesses == witnesses and p.traditions == traditions


def test_parse_intent_flags():
    assert parse_query("Wang Bi's commentary on chapter 5").wants_commentary
    assert parse_query("the Mawangdui manuscript reading").wants_witness
    assert not parse_query("water").wants_commentary


# ------------------------------------------------------------------ retriever
def test_index_builds_fast(corpus_db):
    t = time.perf_counter()
    LexicalHybridRetriever(corpus_db)
    assert time.perf_counter() - t < 2.0  # target < 0.5 s on a quiet machine; generous bound for CI


def test_retrieval_hit_shape(retriever):
    hits = retriever.retrieve("straw dogs", top_k=5)
    assert len(hits) == 5 and all(isinstance(h, RetrievalHit) for h in hits)
    h = hits[0]
    assert h.chapter == 5 and h.kind in ("witness", "commentary", "clause")
    d = h.to_dict()
    assert {"doc_id", "kind", "chapter", "source_name", "era", "text", "anchor_quote", "citation_tag", "score",
            "matched_terms"} <= set(d)
    assert h.anchor_quote in h.citation_tag and h.citation_tag.startswith("[")
    assert all(x.score > 0 for x in hits)
    json.dumps(d, ensure_ascii=False)


def test_every_citation_tag_the_retriever_emits_verifies(retriever, verifier):
    queries = ["straw dogs", "恆道", "uncarved block simplicity", "Compare Guodian and Wang Bi on Chapter 19",
               "Han Fei on the Dao", "water and softness", "戰 兵", "mother of the world"]
    n = 0
    for q in queries:
        for h in retriever.retrieve(q, top_k=25):
            rep = verifier.verify(h.citation_tag)
            assert rep.passed, (q, h.citation_tag, rep.failure_lines())
            n += 1
    assert n > 100


def test_retrieval_is_deterministic(retriever):
    a = [(h.doc_id, round(h.score, 8)) for h in retriever.retrieve("the uncarved block", top_k=15)]
    b = [(h.doc_id, round(h.score, 8)) for h in retriever.retrieve("the uncarved block", top_k=15)]
    assert a == b


def test_exact_graph_bigram_prefers_mawangdui_over_wangbi(retriever):
    hits = retriever.retrieve("恆道", top_k=5)
    assert hits[0].source_name == "mawangdui_a" and hits[0].chapter == 1
    ranks = {(h.source_name, h.chapter): i for i, h in enumerate(retriever.retrieve("恆道", top_k=30))}
    assert ranks[("mawangdui_a", 1)] < ranks.get(("wangbi", 1), 99)
    # folded matching still finds the received text, just lower
    assert ("wangbi", 1) in ranks or ("fuyi", 1) in ranks or ("heshanggong", 1) in ranks
    hits2 = retriever.retrieve("非常道", top_k=30)
    order = [(h.source_name, h.chapter) for h in hits2 if h.chapter == 1 and h.kind == "witness"]
    assert order.index(("wangbi", 1)) < order.index(("mawangdui_a", 1))


@pytest.mark.parametrize("query, chapter", [
    ("straw dogs", 5), ("bellows", 5), ("valley spirit", 6), ("three treasures", 67), ("cooking a small fish", 60),
    ("small state few people", 80), ("those who know do not speak", 56),
])
def test_english_concept_queries_find_the_right_chapter(retriever, query, chapter):
    chapters = [h.chapter for h in retriever.retrieve(query, top_k=10)]
    assert chapter in chapters[:5], chapters


def test_explicit_chapter_filter_and_parse(retriever):
    hits = retriever.retrieve("Compare Guodian and Wang Bi on Chapter 19", top_k=10)
    assert {h.chapter for h in hits} == {19}
    assert {"guodian", "wangbi"} <= {h.source_name for h in hits[:4]}
    hits = retriever.retrieve("water", top_k=10, chapters=[8])
    assert {h.chapter for h in hits} == {8}


def test_kind_and_source_filters(retriever):
    assert {h.kind for h in retriever.retrieve("water", top_k=10, kind="commentary")} == {"commentary"}
    assert {h.kind for h in retriever.retrieve("道可道", top_k=10, kind="clause")} == {"clause"}
    hits = retriever.retrieve("water", top_k=15, witnesses=["guodian"])
    assert hits and {(h.kind, h.source_name) for h in hits} == {("witness", "guodian")}
    hits = retriever.retrieve("water", top_k=15, traditions=["suzhe", "xianger"])
    assert {h.source_name for h in hits} <= {"suzhe", "xianger"} and {h.kind for h in hits} == {"commentary"}
    hits = retriever.retrieve("water", top_k=15, witnesses=["wangbi"], traditions=["wangbi"])
    assert {(h.kind, h.source_name) for h in hits} <= {("witness", "wangbi"), ("commentary", "wangbi")}


def test_named_entities_boost_their_sources(retriever):
    def first_rank(query, tradition):
        names = [h.source_name for h in retriever.retrieve(query, top_k=10)]
        return names.index(tradition) if tradition in names else 99

    assert first_rank("What does Su Zhe say about water?", "suzhe") < first_rank("What is said about water?", "suzhe")
    hs = [h.source_name for h in retriever.retrieve("Heshang Gong on the sage", top_k=10)]
    assert hs.count("heshanggong") > [h.source_name for h in retriever.retrieve("on the sage", top_k=10)].count("heshanggong")
    hits = retriever.retrieve("Su Zhe", top_k=5)  # no content words: ranked by the named entity alone
    assert hits and all(h.source_name == "suzhe" for h in hits)


def test_unmatched_query_returns_empty(retriever):
    assert retriever.retrieve("zzzz qqqq", top_k=5) == []


def test_snippets_are_verbatim_and_bounded():
    text = "道可道，非常道。名可名，非常名。無名，天地之始。"
    s = best_snippet(text, {"天地之始": 1.0}, width=12)
    assert "天地之始" in s and s in text
    s2 = best_snippet("道可道也非恆道也名可名也非恆名也", {"恆名": 1.0}, width=6)
    assert "恆名" in s2 and len(s2) <= 6


def test_secondary_hits_are_retrievable_and_citable(corpus_db, tmp_path):
    notes = tmp_path / "essay.md"
    notes.write_text("# Essay\n\nThe uncarved block (pu) names primal simplicity before social carving.\n"
                     "\fStraw dogs are cast aside after the sacrifice, so impartiality is not cruelty.\n", encoding="utf-8")
    db = tmp_path / "sec.sqlite"
    secondary.add_document(notes, db, doc_id="essay")
    r = LexicalHybridRetriever(corpus_db, db)
    assert not any(h.kind == "secondary" for h in r.retrieve("cast aside after the sacrifice", top_k=10))
    hits = r.retrieve("cast aside after the sacrifice impartiality", top_k=10, kind="secondary", include_secondary=True)
    assert hits and hits[0].source_name == "essay" and hits[0].page == 2
    with Verifier(corpus_db, db) as v:
        assert v.verify(hits[0].citation_tag).passed
    # a later ingest is picked up without rebuilding the retriever
    (tmp_path / "more.txt").write_text("Bellows and breath: the Daoist body as a hollow instrument.", encoding="utf-8")
    secondary.add_document(tmp_path / "more.txt", db, doc_id="more")
    hits = r.retrieve("hollow instrument", top_k=5, kind="secondary", include_secondary=True)
    assert hits and hits[0].source_name == "more"


def test_retriever_protocol_is_pluggable(corpus_db):
    class ChapterOneOnly(Retriever):
        name = "stub"

        def __init__(self, inner):
            self.inner = inner

        def retrieve(self, query, top_k=10, **kw):
            return self.inner.retrieve(query, top_k, chapters=[1])

    with pytest.raises(TypeError):
        Retriever()  # abstract
    stub = ChapterOneOnly(LexicalHybridRetriever(corpus_db))
    qs = [q for q in E.load_questions(EVAL) if not q["false_premise"]][:6]
    for q in qs:
        m = E.score_question(q, stub.retrieve(q["query"], 50))
        assert 0 <= m["recall_at_5"] <= 1
    assert E.evaluate_retrieval(stub, qs)["overall"]["n"] == 6


# ------------------------------------------------------------------ eval set integrity
@pytest.fixture(scope="module")
def questions():
    return E.load_questions(EVAL)


@pytest.fixture(scope="module")
def db_conn(corpus_db):
    c = sqlite3.connect(str(corpus_db))
    yield c
    c.close()


def test_eval_file_format(questions):
    raw = EVAL.read_text(encoding="utf-8")
    lines = raw.splitlines()
    assert len(lines) == len(questions) == 100 and raw.endswith("\n")
    keys = {"id", "category", "query", "expected_chapters", "expected_witnesses", "expected_traditions",
            "false_premise", "expected_missing", "notes"}
    for line, q in zip(lines, questions):
        assert set(q) == keys
        assert line == json.dumps(q, ensure_ascii=False, sort_keys=True)  # sorted keys, one object per line
    assert [q["id"] for q in questions] == [f"DDJ-E{i:03d}" for i in range(1, 101)]
    for cat in ("variant", "commentary", "cross_lingual", "ambiguity", "false_premise"):
        assert sum(1 for q in questions if q["category"] == cat) == 20, cat
    assert len({q["query"] for q in questions}) == 100


def test_eval_set_field_types(questions):
    for q in questions:
        assert isinstance(q["expected_chapters"], list) and isinstance(q["notes"], str) and q["notes"]
        assert q["false_premise"] == (q["category"] == "false_premise")
        assert (q["expected_missing"] is not None) == q["false_premise"]
        assert q["expected_chapters"] == sorted(set(q["expected_chapters"]))


def test_cross_lingual_questions_have_no_chinese(questions):
    for q in (q for q in questions if q["category"] == "cross_lingual"):
        assert not CJK.search(q["query"]), q["query"]
        assert not parse_query(q["query"]).chapters  # and no explicit chapter numbers either


def test_positive_gold_exists_in_corpus(questions, db_conn):
    w_chapters = {}
    for w, ch in db_conn.execute("SELECT witness_id, received_chapter FROM witness_chapters"):
        w_chapters.setdefault(w, set()).add(ch)
    t_chapters = {}
    for t, ch in db_conn.execute("SELECT tradition_id, received_chapter FROM commentaries"):
        t_chapters.setdefault(t, set()).add(ch)
    for q in (q for q in questions if not q["false_premise"]):
        gold = set(q["expected_chapters"])
        assert gold and gold <= set(range(1, 82)), q["id"]
        for w in q["expected_witnesses"]:
            assert w in w_chapters, (q["id"], w)
            assert gold & w_chapters[w], (q["id"], w, "witness has none of the gold chapters")
        for t in q["expected_traditions"]:
            assert t in t_chapters, (q["id"], t)
            assert gold & t_chapters[t], (q["id"], t, "tradition has none of the gold chapters")
        if q["category"] in ("commentary",):
            assert q["expected_traditions"], q["id"]


def test_false_premise_gold_is_absent_from_corpus(questions, db_conn):
    seen = set()
    for q in (q for q in questions if q["false_premise"]):
        m = q["expected_missing"]
        assert m["kind"] in ("witness", "commentary") and 1 <= m["chapter"] <= 81
        if m["kind"] == "witness":
            n = db_conn.execute("SELECT COUNT(*) FROM witness_chapters WHERE witness_id=? AND received_chapter=?",
                                (m["target"], m["chapter"])).fetchone()[0]
            known = db_conn.execute("SELECT COUNT(*) FROM witness_chapters WHERE witness_id=?", (m["target"],)).fetchone()[0]
        else:
            n = db_conn.execute("SELECT COUNT(*) FROM commentaries WHERE tradition_id=? AND received_chapter=?",
                                (m["target"], m["chapter"])).fetchone()[0]
            known = db_conn.execute("SELECT COUNT(*) FROM commentaries WHERE tradition_id=?", (m["target"],)).fetchone()[0]
        assert n == 0 and known > 0, (q["id"], m)  # the target exists, that chapter of it does not
        seen.add((m["kind"], m["target"], m["chapter"]))
    assert len(seen) == 20
    kinds = {(k, t) for k, t, _ in seen}
    assert kinds == {("witness", "guodian"), ("commentary", "wangbi"), ("commentary", "xianger"),
                     ("commentary", "hanfeizi")}


def test_false_premise_queries_name_their_target_so_the_check_can_fire(questions):
    for q in (q for q in questions if q["false_premise"]):
        p = parse_query(q["query"])
        m = q["expected_missing"]
        assert m["chapter"] in p.chapters, q["query"]
        names = p.witnesses if m["kind"] == "witness" else p.traditions
        assert m["target"] in names, (q["id"], q["query"], names)


def test_eval_gold_text_matches_notes(questions, db_conn):
    """Every key phrase the eval notes mention as being in a chapter really is in that chapter's texts."""
    # (spot-check of the generator's own assertions: the corpus still contains the anchor graphs)
    checks = [(19, "絕知棄辯"), (1, "非恆道"), (80, "小邦寡民"), (41, "天象無刑"), (49, "人恆無心"), (9, "金玉盈室")]
    for ch, key in checks:
        found = db_conn.execute("SELECT COUNT(*) FROM witness_chapters WHERE received_chapter=? AND clean_text LIKE ?",
                                (ch, f"%{key}%")).fetchone()[0]
        assert found >= 1, (ch, key)


# ------------------------------------------------------------------ metrics
class _H:
    def __init__(self, chapter, kind="witness", source="wangbi"):
        self.chapter, self.kind, self.source_name = chapter, kind, source


def test_score_question_metrics_by_hand():
    q = {"expected_chapters": [3, 7], "expected_witnesses": ["guodian"], "expected_traditions": ["suzhe"]}
    hits = [_H(1), _H(3, "witness", "guodian"), _H(1), _H(9, "commentary", "suzhe"), _H(2), _H(4), _H(7)]
    m = E.score_question(q, hits)
    assert m["recall_at_5"] == 0.5 and m["recall_at_10"] == 1.0  # distinct chapters: 1,3,9,2,4,7
    assert m["mrr"] == 0.5 and m["first_gold_rank"] == 2
    assert m["target_hit_at_10"] == 1.0
    miss = E.score_question({"expected_chapters": [50], "expected_witnesses": [], "expected_traditions": []}, hits)
    assert miss["mrr"] == 0.0 and miss["recall_at_10"] == 0.0 and miss["target_hit_at_10"] is None
    # witness 'wangbi' does not count a wangbi *commentary* hit
    q2 = {"expected_chapters": [1], "expected_witnesses": ["wangbi"], "expected_traditions": []}
    assert E.score_question(q2, [_H(1, "commentary", "wangbi")])["target_hit_at_10"] == 0.0


def test_chapter_ranking_dedupes_in_order():
    assert E.chapter_ranking([_H(2), _H(2), _H(5), _H(None), _H(2), _H(1)]) == [2, 5, 1]


# ------------------------------------------------------------------ the harness end to end
@pytest.fixture(scope="module")
def report(corpus_db):
    return E.run_eval(corpus_db, EVAL)


def test_headline_requirements_hold(report):
    s, h = report["synthesis"], report["hallucination_suite"]
    assert s["citation_exact_match_rate"] == 1.0 and s["answers_fully_verified_rate"] == 1.0
    assert s["n_citations"] > 500
    assert s["false_premise_abstention_rate"] >= 0.95 and s["false_premise_n"] == 20
    assert s["positive_questions_with_spurious_gap"] == 0 and s["failures"] == []
    assert h["catch_rate"] == 1.0 and h["n_cases"] == 20 and h["controls"]["false_alarm_rate"] == 0.0
    assert report["n_questions"] == 100 and report["n_positive"] == 80 and report["n_false_premise"] == 20


def test_retrieval_baseline_is_sane_and_documented_floor(report):
    r = report["retrieval"]
    assert r["overall"]["n"] == 80
    assert set(r["per_category"]) == {"variant", "commentary", "cross_lingual", "ambiguity"}
    # regression floors (the baseline is deliberately not tuned further; M3 must beat these)
    assert r["overall"]["chapter_recall_at_10"] >= 0.90 and r["overall"]["chapter_mrr"] >= 0.75
    for cat, m in r["per_category"].items():
        assert m["n"] == 20 and m["chapter_recall_at_5"] <= m["chapter_recall_at_10"] <= 1.0
    assert r["per_category"]["cross_lingual"]["target_hit_at_10"] is None  # no targets in that category
    assert len(r["per_question"]) == 80


def test_committed_baseline_report_is_reproduced_byte_for_byte(report, tmp_path):
    out = E.write_report(report, tmp_path / "fresh.json")
    assert REPORT.exists(), "run: python.exe -m ddj_workbench.cli eval --output data/eval/baseline_m2_report.json"
    assert out.read_bytes() == REPORT.read_bytes()


def test_report_has_no_volatile_fields(report):
    text = json.dumps(report, ensure_ascii=False, sort_keys=True)
    assert not re.search(r"20\d\d-\d\d-\d\dT", text) and "timestamp" not in text and "seconds" not in text
    for k in ("eval_set_sha256", "corpus_manifest_sha256", "retriever", "retriever_params"):
        assert report[k]


def test_report_table_renders(report):
    t = E.format_table(report)
    assert "OVERALL" in t and "citation exact-match rate" in t and "hallucination catch rate" in t


def test_run_eval_accepts_any_retriever(corpus_db, tmp_path):
    class Bad(Retriever):
        name = "always_empty"

        def retrieve(self, query, top_k=10, **kw):
            return []

    qs = [q for q in E.load_questions(EVAL) if not q["false_premise"]][:4]
    res = E.evaluate_retrieval(Bad(), qs)
    assert res["overall"]["chapter_recall_at_10"] == 0.0 and res["overall"]["chapter_mrr"] == 0.0
