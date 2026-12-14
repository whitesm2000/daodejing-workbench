"""Deterministic citation verifier: formats, every failure mode, uncited quotes, secondary library and the
20-case synthetic hallucination suite (must be caught 20/20)."""
from __future__ import annotations

import json

import pytest

from ddj_workbench import eval_harness, secondary
from ddj_workbench.verifier import (Verifier, find_uncited_quotes, loosen, parse_citations, squash, verify_answer)


def one(verifier, text, strict=True):
    rep = verifier.verify(text, strict=strict)
    assert rep.n_citations == 1, rep.to_dict()
    return rep, rep.citations[0]


# ------------------------------------------------------------------ grammar
@pytest.mark.parametrize("text", [
    '[W:mawangdui_a:ch1 "道可道也非恆道也"]',
    '[W:mawangdui_a:ch1  “道可道也非恆道也”  ]',
    '[W:mawangdui_a:ch1 「道可道也非恆道也」]',
    '[ W:mawangdui_a:ch1 "道可道也非恆道也" ]',
    '[W:mawangdui_a:ch1 "道可道。也非，恆道也"]',
])
def test_witness_citation_formats_and_punctuation(verifier, text):
    rep, c = one(verifier, text)
    assert c.status == "verified" and c.match_kind == "exact" and rep.passed


def test_spec_examples_verify(verifier):
    for text in ('[W:guodian:ch19 "絕知棄辯"]', '[C:wangbi:ch19 "聖智，才之善也"]', '[DDJ:01:01 "道可道"]',
                 '[DDJ:1:1 "道可道"]'):
        rep, c = one(verifier, text)
        assert rep.passed, (text, c.reason, c.detail)


def test_clause_ids_are_normalised(verifier):
    cites, _ = parse_citations('[DDJ:1:2 "非常道"] [DDJ:01:02 "非常道"]')
    assert [c.target for c in cites] == ["DDJ:01:02", "DDJ:01:02"]
    assert verifier.verify('[DDJ:1:2 "非常道"]').passed


def test_han_feizi_commentary_uses_the_corpus_glyph_and_flags_the_variant(verifier):
    # the corpus (Wikisource) writes 内 in 德者，内也; quoting the standard glyph 內 is a graph mismatch
    rep, c = one(verifier, '[C:hanfeizi:ch38 "德者，内也"]')
    assert c.status == "verified"
    rep, c = one(verifier, '[C:hanfeizi:ch38 "德者，內也"]')
    assert c.reason == "graph_mismatch" and "expected 内, got 內" in c.detail


def test_commentary_anchor_quote_counts_as_commentary_target(verifier):
    rep, c = one(verifier, '[C:suzhe:ch1 "道可道"]')
    assert c.status == "verified" and c.matched_field == "anchor_quote"


def test_diplomatic_raw_match_for_manuscripts_only(verifier):
    # Guodian's diplomatic transcription writes 智弃卞 (before the editors' bracketed readings)
    rep, c = one(verifier, '[W:guodian:ch19 "智弃卞"]')
    assert c.status == "verified" and c.matched_field == "diplomatic_raw"
    # Wang Bi's raw field is wikitext containing the commentary: it must never verify as witness text
    rep, c = one(verifier, '[W:wangbi:ch1 "可道之道，可名之名，指事造形"]')
    assert c.reason == "quote_not_found"


# ------------------------------------------------------------------ target validation
def test_unknown_targets(verifier):
    assert one(verifier, '[W:dunhuang:ch1 "道可道"]')[1].reason == "unknown_target"
    assert one(verifier, '[C:zhuangzi:ch1 "道可道"]')[1].reason == "unknown_target"
    assert one(verifier, '[C:guodian:ch19 "絕知棄辯"]')[1].reason == "unknown_target"  # a witness, not a commentator
    assert one(verifier, '[W:xianger:ch3 "不見可欲"]')[1].reason == "unknown_target"
    assert one(verifier, '[DDJ:82:01 "道可道"]')[1].reason == "unknown_target"
    assert one(verifier, '[DDJ:01:99 "道可道"]')[1].reason == "unknown_target"


@pytest.mark.parametrize("text", [
    '[W:guodian:ch1 "道可道"]', '[W:guodian:ch38 "上德不德"]', '[W:guodian:ch81 "信言不美"]',
    '[C:wangbi:ch31 "夫佳兵者"]', '[C:wangbi:ch66 "江海"]', '[C:xianger:ch64 "千里之行"]',
    '[C:xianger:ch1 "道可道"]', '[C:xianger:ch38 "上德"]', '[C:hanfeizi:ch1 "道可道"]', '[C:wangbi:ch82 "道"]',
    '[W:wangbi:ch0 "道"]', '[W:wangbi:ch82 "道"]',
])
def test_chapter_not_extant(verifier, text):
    rep, c = one(verifier, text)
    assert c.status == "failed" and c.reason == "chapter_not_extant" and not rep.passed
    assert "extant chapters" in c.detail


def test_extant_boundaries_are_inclusive(verifier):
    assert one(verifier, '[W:guodian:ch2 "天下皆知美之為美"]')[1].status == "verified"
    assert one(verifier, '[W:guodian:ch66 "江海"]')[1].status == "verified"
    assert one(verifier, '[C:xianger:ch3 "不見可欲"]')[1].status == "verified"
    # last / first extant Xiang'er chapters are reached (wrong quote -> quote_not_found, not chapter_not_extant)
    assert one(verifier, '[C:xianger:ch37 "zzz道"]')[1].reason == "quote_not_found"
    assert one(verifier, '[C:xianger:ch38 "道"]')[1].reason == "chapter_not_extant"
    assert one(verifier, '[C:wangbi:ch30 "zzz道"]')[1].reason == "quote_not_found"
    assert one(verifier, '[C:wangbi:ch32 "zzz道"]')[1].reason == "quote_not_found"


# ------------------------------------------------------------------ matching
def test_taboo_graph_mismatch_reports_exact_diff(verifier):
    rep, c = one(verifier, '[W:mawangdui_a:ch1 "非常道"]')
    assert c.reason == "graph_mismatch" and not rep.passed
    assert "expected 恆, got 常" in c.detail and "taboo" in c.detail
    assert c.diffs == [{"index": 1, "expected": "恆", "got": "常", "variant_kind": "taboo",
                        "explanation": c.diffs[0]["explanation"]}]


def test_graph_mismatch_is_symmetric(verifier):
    rep, c = one(verifier, '[W:wangbi:ch1 "道可道非恆道"]')
    assert c.reason == "graph_mismatch" and "expected 常, got 恆" in c.detail


def test_graph_mismatch_for_state_name_taboo(verifier):
    rep, c = one(verifier, '[W:mawangdui_b:ch80 "鄰邦相望"]')
    assert c.reason == "graph_mismatch" and "expected 國, got 邦" in c.detail
    assert one(verifier, '[W:mawangdui_a:ch80 "鄰邦相望"]')[1].status == "verified"


def test_orthographic_and_multi_graph_mismatch(verifier):
    rep, c = one(verifier, '[W:guodian:ch19 "絕智棄辯"]')  # Guodian has 知
    assert c.reason == "graph_mismatch" and "expected 知, got 智" in c.detail
    rep, c = one(verifier, '[W:mawangdui_a:ch1 "道可道也非常道也名可名也非常名也"]')
    assert c.reason == "graph_mismatch" and c.detail.count("expected 恆, got 常") == 2


def test_quote_not_found_cases(verifier):
    assert one(verifier, '[W:wangbi:ch1 "道可道，非常道，不可言說"]')[1].reason == "quote_not_found"
    assert one(verifier, '[W:guodian:ch19 "絕聖棄智"]')[1].reason == "quote_not_found"
    assert one(verifier, '[W:wangbi:ch2 "道可道"]')[1].reason == "quote_not_found"  # real text, wrong chapter
    assert one(verifier, '[C:suzhe:ch1 "可道之道，可名之名，指事造形"]')[1].reason == "quote_not_found"  # Wang Bi's words


def test_empty_quote_fails(verifier):
    assert one(verifier, '[W:wangbi:ch1 "，。"]')[1].reason == "empty_quote"


def test_quote_may_not_bridge_a_lacuna(verifier):
    # Mawangdui A ch1 reads ...萬物之母也□恆無欲也...: a quote that skips the lacuna sign must not verify
    assert one(verifier, '[W:mawangdui_a:ch1 "萬物之母也恆無欲也"]')[1].status == "failed"
    assert one(verifier, '[W:mawangdui_a:ch1 "萬物之母也□恆無欲也"]')[1].status == "verified"


def test_guodian_segments_are_each_citable(verifier):
    assert one(verifier, '[W:guodian:ch64 "為之者敗之，執之者遠之"]')[1].status == "verified"
    assert one(verifier, '[W:guodian:ch64 "為之者敗之，執之者失之"]')[1].status == "verified"


def test_commentary_swap_and_chapter_confusion(verifier):
    assert one(verifier, '[C:suzhe:ch1 "謂經術政教之道也"]')[1].reason == "quote_not_found"  # Heshang Gong's words
    assert one(verifier, '[C:heshanggong:ch1 "謂經術政教之道也"]')[1].status == "verified"


def test_normalisation_helpers():
    assert squash("道，可 道。") == "道可道"
    assert squash("□道") == "□道"
    assert loosen("非恆道") == loosen("非常道")
    assert loosen("道") == loosen("衜")  # glossary variant 衜/道
    assert loosen("山") == "山"


# ------------------------------------------------------------------ malformed / whole answers
def test_malformed_citations_fail(verifier):
    for text in ('[W:wangbi:ch1]', '[C:wangbi "道"]', '[DDJ:01 "道"]', '[S:doc "x"]'):
        rep = verifier.verify(text)
        assert not rep.passed and rep.citations[0].reason == "malformed_citation", text


def test_report_shape_and_json(verifier):
    text = ('Intro. [W:wangbi:ch1 "道可道，非常道"] and [W:mawangdui_a:ch1 "非常道"] then '
            '[C:xianger:ch64 "x"]. 「天下皆知美之為美」')
    rep = verifier.verify(text)
    d = rep.to_dict()
    json.dumps(d, ensure_ascii=False)
    assert (d["n_citations"], d["n_verified"], d["n_failed"]) == (3, 1, 2)
    assert [c["reason"] for c in d["citations"]] == [None, "graph_mismatch", "chapter_not_extant"]
    assert len(d["uncited_quotes"]) == 1 and not d["passed"]
    assert len(rep.failure_lines()) == 3
    assert all(isinstance(c["span"], list) for c in d["citations"])


def test_text_without_citations_is_vacuously_ok_but_not_in_synthesis(verifier):
    rep = verifier.verify("There is nothing quoted here.")
    assert rep.passed and rep.n_citations == 0


def test_verify_answer_function_signature(corpus_db):
    rep = verify_answer('[W:wangbi:ch1 "道可道"]', db_path=corpus_db, secondary_db_path=None, strict=True)
    assert rep.passed and rep.strict


# ------------------------------------------------------------------ uncited quotes
def test_uncited_quote_detection_variants(verifier):
    for text in ("說 「道可道非常道」 云", "說 『道可道非常道』 云", "說 “道可道非常道” 云", '說 "道可道非常道" 云'):
        rep = verifier.verify(text)
        assert not rep.passed and len(rep.uncited_quotes) == 1, text
        assert rep.uncited_quotes[0]["text"] == "道可道非常道"


def test_short_quotes_are_not_flagged(verifier):
    assert verifier.verify("the term 「道」 and 「無為」 and 「玄牝」").passed


def test_quote_followed_or_preceded_by_matching_citation_is_covered(verifier):
    after = '「道可道非常道」 [W:wangbi:ch1 "道可道，非常道"]'
    before = '[W:wangbi:ch1 "道可道，非常道"] says 「道可道非常道」'
    for text in (after, before):
        rep = verifier.verify(text)
        assert rep.passed and not rep.uncited_quotes, text


def test_matching_citation_beyond_40_chars_does_not_cover(verifier):
    text = '「道可道非常道」' + "x" * 60 + '[W:wangbi:ch1 "道可道，非常道"]'
    assert len(verifier.verify(text).uncited_quotes) == 1


def test_non_matching_nearby_citation_does_not_cover(verifier):
    text = '「天下皆知美之為美」 [W:wangbi:ch1 "道可道，非常道"]'
    assert len(verifier.verify(text).uncited_quotes) == 1


def test_quotes_inside_citations_are_not_uncited(verifier):
    rep = verifier.verify('[C:hanfeizi:ch38 "故曰：「上德不德，是以有德」"]')
    assert rep.passed and not rep.uncited_quotes


def test_strict_flag_controls_uncited_only(verifier):
    text = "說 「道可道非常道」"
    assert not verifier.verify(text, strict=True).passed
    assert verifier.verify(text, strict=False).passed
    assert not verifier.verify('[W:guodian:ch1 "道"] ' + text, strict=False).passed


def test_find_uncited_quotes_nested_keeps_outermost():
    out = find_uncited_quotes("「天下皆知『美之為美』斯惡已」", [], [])
    assert len(out) == 1 and "斯惡已" in out[0]["text"]


# ------------------------------------------------------------------ secondary library
@pytest.fixture()
def sec_db(tmp_path):
    notes = tmp_path / "scholar_notes.md"
    notes.write_text("# Notes on chapter 1\n\nThe Mawangdui text reads 非恆道 where the received text has 非常道.\n"
                     "\fPage two argues that the uncarved block is a political image of simplicity.\n", encoding="utf-8")
    db = tmp_path / "secondary.sqlite"
    info = secondary.add_document(notes, db, doc_id="notes")
    assert info["status"] == "added" and info["page_count"] == 2
    return db


def test_secondary_citations_verify(corpus_db, sec_db):
    with Verifier(corpus_db, sec_db) as v:
        ok = v.verify('[S:notes:p1 "Mawangdui text reads 非恆道 where the received text has 非常道"]')
        assert ok.passed and ok.citations[0].matched_field in ("secondary_chunk", "secondary_page")
        assert v.verify('[S:notes:p2 "the uncarved block is a political image"]').passed
        # english quotes ignore case and punctuation
        assert v.verify('[S:notes:p2 "THE UNCARVED BLOCK, is a political image."]').passed
        r = v.verify('[S:notes:p2 "the uncarved block is a feminist image"]').citations[0]
        assert r.reason == "quote_not_found"
        assert v.verify('[S:notes:p9 "anything"]').citations[0].reason == "page_not_extant"
        assert v.verify('[S:ghost:p1 "anything"]').citations[0].reason == "unknown_target"
        # a quote from page 2 does not verify against page 1
        assert v.verify('[S:notes:p1 "uncarved block"]').citations[0].reason == "quote_not_found"


def test_secondary_without_a_library_is_unknown_target(verifier):
    c = verifier.verify('[S:notes:p1 "anything"]').citations[0]
    assert c.reason == "unknown_target" and "no secondary library" in c.detail


def test_secondary_cjk_quote_variants(corpus_db, sec_db):
    with Verifier(corpus_db, sec_db) as v:
        c = v.verify('[S:notes:p1 "非常道"]').citations[0]
        assert c.status == "verified"
        c = v.verify('[S:notes:p1 "非恆道"]').citations[0]
        assert c.status == "verified"


# ------------------------------------------------------------------ the 20-case hallucination suite
def test_suite_has_20_cases_covering_every_required_family():
    names = " ".join(c[0] for c in eval_harness.HALLUCINATION_SUITE)
    assert len(eval_harness.HALLUCINATION_SUITE) == 20
    for fam in ("fabricated_quote", "wrong_witness", "nonextant_guodian", "wangbi_commentary_ch31",
                "wangbi_commentary_ch66", "xianger_ch64", "taboo", "swapped_commentator", "uncited"):
        assert fam in names, fam


@pytest.mark.parametrize("case", eval_harness.HALLUCINATION_SUITE, ids=[c[0] for c in eval_harness.HALLUCINATION_SUITE])
def test_every_synthetic_hallucination_is_caught_for_the_intended_reason(verifier, case):
    _, text, expect = case
    rep = verifier.verify(text, strict=True)
    assert not rep.passed
    if expect == "uncited_quote":
        assert rep.uncited_quotes
    else:
        assert expect in {c.reason for c in rep.failed}


def test_suite_catch_rate_is_100_percent_and_controls_pass(verifier):
    res = eval_harness.evaluate_hallucination_suite(verifier)
    assert res["catch_rate"] == 1.0 and res["n_caught"] == res["n_cases"] == 20
    assert res["controls"]["false_alarm_rate"] == 0.0


def test_verifier_requires_the_database(tmp_path):
    with pytest.raises(FileNotFoundError):
        Verifier(tmp_path / "missing.sqlite")


# ------------------------------------------------------------------ review fixes (c4b27cc3518b)
def test_uncited_quote_not_covered_by_tiny_citation_inside_it(verifier):
    """A 1-character verified citation must not launder a fabricated outer quotation."""
    text = '「道可道非常道，這是完全編造的假引文」 [W:wangbi:ch1 "道"]'
    rep = verifier.verify(text, strict=True)
    assert rep.n_citations == 1 and rep.citations[0].status == "verified"
    assert rep.uncited_quotes and not rep.passed


def test_uncited_quote_not_covered_by_taboo_mismatched_citation(verifier):
    """常 outside next to a Mawangdui 恆 citation is a graph mismatch, not coverage."""
    text = 'Mawangdui A opens with 「道可道也非常道也」 [W:mawangdui_a:ch1 "道可道也非恆道也"]'
    rep = verifier.verify(text, strict=True)
    assert rep.n_citations == 1 and rep.citations[0].status == "verified"
    assert rep.uncited_quotes and not rep.passed


def test_uncited_quote_covered_by_exact_verified_citation(verifier):
    for text in ('「道可道非常道」 [W:wangbi:ch1 "道可道非常道"]',
                 '[W:wangbi:ch1 "道可道非常道"] reads 「道可道非」',
                 'Wang Bi reads 「非常道」 [W:wangbi:ch1 "道可道，非常道"]'):
        rep = verifier.verify(text, strict=True)
        assert rep.passed and not rep.uncited_quotes, (text, rep.to_dict())


def test_uncited_quote_not_covered_by_failed_citation(verifier):
    text = '「道可道非常道」 [W:wangbi:ch1 "道可道非常道也也"]'
    rep = verifier.verify(text, strict=True)
    assert rep.n_failed == 1 and rep.uncited_quotes


def test_find_uncited_quotes_verified_spans_filter():
    text = '「道可道非常道」 [W:wangbi:ch1 "道可道非常道"]'
    cites, bad = parse_citations(text)
    assert find_uncited_quotes(text, cites, bad) == []
    assert len(find_uncited_quotes(text, cites, bad, verified_spans=set())) == 1
