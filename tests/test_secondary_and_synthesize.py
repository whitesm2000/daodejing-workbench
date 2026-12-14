"""Local secondary library (PDF / Markdown / text), coverage checks, extractive synthesis and the mocked-LLM
verifier-retry gate. Offline: the conftest blocks sockets and hides every API key."""
from __future__ import annotations

import re
import sqlite3
import subprocess
from pathlib import Path

import pytest

from ddj_workbench import secondary
from ddj_workbench.retrieval import parse_query
from ddj_workbench.synthesize import (ERA_ORDER, CoverageCheck, LLMUnavailable, Synthesizer, available_providers,
                                      build_llm_fn, build_prompt)
from ddj_workbench.verifier import Verifier

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ secondary library
@pytest.fixture()
def db(tmp_path):
    return tmp_path / "local" / "secondary.sqlite"


def make_pdf(path: Path, pages: list[str]) -> Path:
    import fitz

    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 100), text, fontsize=12)
    doc.save(str(path))
    doc.close()
    return path


def test_schema_matches_spec(db):
    secondary.connect(db).close()
    conn = sqlite3.connect(str(db))
    docs = [(r[1], r[2], r[3], r[5]) for r in conn.execute("PRAGMA table_info(secondary_docs)")]
    chunks = [(r[1], r[2], r[3], r[5]) for r in conn.execute("PRAGMA table_info(secondary_chunks)")]
    assert [d[0] for d in docs] == ["doc_id", "title", "author", "source_path", "sha256", "page_count", "added_at"]
    assert [c[0] for c in chunks] == ["chunk_id", "doc_id", "page", "chunk_index", "text"]
    assert docs[0][3] == 1 and chunks[0][3] == 1  # primary keys
    assert dict((d[0], d[2]) for d in docs)["title"] == 1  # NOT NULL
    fk = conn.execute("PRAGMA foreign_key_list(secondary_chunks)").fetchall()
    assert fk and fk[0][2] == "secondary_docs" and fk[0][6].upper() == "CASCADE"


def test_markdown_ingest_title_pages_and_chunks(tmp_path, db):
    f = tmp_path / "my notes.md"
    f.write_text("# On the Uncarved Block\n\nFirst paragraph about pu.\n\nSecond paragraph.\n", encoding="utf-8")
    info = secondary.add_document(f, db, author="A. Scholar")
    assert info["status"] == "added" and info["doc_id"] == "my-notes" and info["title"] == "On the Uncarved Block"
    assert info["page_count"] == 1 and info["n_chunks"] >= 1 and info["author"] == "A. Scholar"
    assert len(info["sha256"]) == 64
    assert db.exists()


def test_text_with_form_feeds_has_pages(tmp_path, db):
    f = tmp_path / "paged.txt"
    f.write_text("page one text\fpage two text\fpage three text", encoding="utf-8")
    info = secondary.add_document(f, db, doc_id="paged")
    assert info["page_count"] == 3
    conn = sqlite3.connect(str(db))
    assert [r[0] for r in conn.execute("SELECT DISTINCT page FROM secondary_chunks ORDER BY page")] == [1, 2, 3]


def test_reingest_is_idempotent_and_updates_on_change(tmp_path, db):
    f = tmp_path / "n.md"
    f.write_text("alpha beta gamma", encoding="utf-8")
    a = secondary.add_document(f, db, doc_id="n")
    b = secondary.add_document(f, db, doc_id="n")
    assert (a["status"], b["status"]) == ("added", "unchanged") and a["sha256"] == b["sha256"]
    assert len(secondary.list_documents(db)) == 1 and b["n_chunks"] == a["n_chunks"]
    # same bytes under another doc_id -> reported as a duplicate, no second copy
    g = tmp_path / "copy.md"
    g.write_text("alpha beta gamma", encoding="utf-8")
    c = secondary.add_document(g, db, doc_id="other")
    assert c["status"] == "duplicate" and c["doc_id"] == "n" and len(secondary.list_documents(db)) == 1
    # changed content under the same id replaces the old chunks
    f.write_text("delta epsilon", encoding="utf-8")
    d = secondary.add_document(f, db, doc_id="n")
    assert d["status"] == "updated" and d["sha256"] != a["sha256"]
    conn = sqlite3.connect(str(db))
    texts = [r[0] for r in conn.execute("SELECT text FROM secondary_chunks WHERE doc_id='n'")]
    assert texts == ["delta epsilon"]


def test_delete_cascades_to_chunks(tmp_path, db):
    f = tmp_path / "n.md"
    f.write_text("some text to remove", encoding="utf-8")
    secondary.add_document(f, db, doc_id="n")
    assert secondary.delete_document("n", db) is True
    assert secondary.delete_document("n", db) is False
    conn = sqlite3.connect(str(db))
    assert conn.execute("SELECT COUNT(*) FROM secondary_chunks").fetchone()[0] == 0
    assert secondary.list_documents(db) == []


def test_unsupported_and_empty_files_are_rejected(tmp_path, db):
    bad = tmp_path / "x.docx"
    bad.write_bytes(b"zzz")
    with pytest.raises(secondary.SecondaryError):
        secondary.add_document(bad, db)
    empty = tmp_path / "e.md"
    empty.write_text("   \n  ", encoding="utf-8")
    with pytest.raises(secondary.SecondaryError):
        secondary.add_document(empty, db)
    assert secondary.list_documents(tmp_path / "nonexistent.sqlite") == []


def test_long_text_is_chunked_within_limit(tmp_path, db):
    f = tmp_path / "long.md"
    f.write_text("\n\n".join(f"Paragraph {i}. " + "word " * 300 for i in range(8)), encoding="utf-8")
    secondary.add_document(f, db, doc_id="long")
    chunks = secondary.load_chunks(db)
    assert len(chunks) > 8 and all(len(c["text"]) <= secondary.CHUNK_CHARS + 5 for c in chunks)
    assert [c["chunk_index"] for c in chunks if c["page"] == 1] == list(range(len(chunks)))


def test_pdf_ingest_page_by_page_with_pypdf(tmp_path, db):
    pdf = make_pdf(tmp_path / "paper.pdf", ["The uncarved block is simplicity.", "Straw dogs are impartial."])
    info = secondary.add_document(pdf, db, title="A Paper", doc_id="paper")
    assert info["page_count"] == 2 and info["title"] == "A Paper"
    chunks = secondary.load_chunks(db)
    assert [c["page"] for c in chunks] == [1, 2]
    assert "uncarved block" in chunks[0]["text"] and "Straw dogs" in chunks[1]["text"]


def test_pdf_falls_back_to_pymupdf_when_pypdf_fails(tmp_path, db, monkeypatch):
    import pypdf

    def boom(*a, **k):
        raise RuntimeError("pypdf cannot read this file")

    monkeypatch.setattr(pypdf, "PdfReader", boom)
    pdf = make_pdf(tmp_path / "paper.pdf", ["Fallback extraction works on page one.", "And on page two."])
    info = secondary.add_document(pdf, db, doc_id="paper")
    assert info["page_count"] == 2 and "Fallback extraction" in secondary.load_chunks(db)[0]["text"]


def test_uploaded_bytes_are_used_not_a_same_named_file_on_disk(tmp_path, db, monkeypatch):
    make_pdf(tmp_path / "up.pdf", ["WRONG on disk"])
    real = make_pdf(tmp_path / "real.pdf", ["RIGHT uploaded content"])
    monkeypatch.chdir(tmp_path)
    secondary.add_document(Path("up.pdf"), db, doc_id="up", data=real.read_bytes())
    assert "RIGHT" in secondary.load_chunks(db)[0]["text"]


def test_corrupt_pdf_raises_secondary_error(tmp_path, db):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf at all")
    with pytest.raises(secondary.SecondaryError):
        secondary.add_document(bad, db)


def test_local_library_is_gitignored():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "data/local/" in ignore
    r = subprocess.run(["git", "check-ignore", "-q", "data/local/secondary.sqlite"], cwd=ROOT)
    assert r.returncode == 0


def test_secondary_library_never_touches_the_corpus_database(corpus_db, tmp_path, db):
    before = Path(corpus_db).read_bytes()
    f = tmp_path / "n.md"
    f.write_text("a note about 道", encoding="utf-8")
    secondary.add_document(f, db, doc_id="n")
    assert Path(corpus_db).read_bytes() == before
    assert db.resolve() != Path(corpus_db).resolve()


# ------------------------------------------------------------------ coverage check
@pytest.fixture(scope="module")
def coverage(corpus_db):
    return CoverageCheck(corpus_db)


@pytest.mark.parametrize("query, kind, target, chapter", [
    ("What does Guodian read in chapter 1?", "witness", "guodian", 1),
    ("Guodian on 第三十八章", "witness", "guodian", 38),
    ("郭店 81章", "witness", "guodian", 81),
    ("What does Wang Bi's commentary say about Chapter 31?", "commentary", "wangbi", 31),
    ("Wang Bi's annotation on chapter 66", "commentary", "wangbi", 66),
    ("How does Xiang'er explain chapter 64?", "commentary", "xianger", 64),
    ("Xiang'er on chapter 1", "commentary", "xianger", 1),
    ("Han Feizi's comment on chapter 8", "commentary", "hanfeizi", 8),
    ("Han Fei on ch. 40", "commentary", "hanfeizi", 40),
])
def test_coverage_gaps_are_reported(coverage, query, kind, target, chapter):
    gaps = coverage.check(query)
    assert any((g.kind, g.target, g.chapter) == (kind, target, chapter) for g in gaps), [g.to_dict() for g in gaps]
    g = next(g for g in gaps if (g.kind, g.target, g.chapter) == (kind, target, chapter))
    assert g.extant_chapters and chapter not in g.extant_chapters and "is extant" in g.message


def test_coverage_message_states_exact_extant_scope(coverage):
    g = coverage.check("Xiang'er on chapter 64")[0]
    assert "3-37" in g.message and "35 of the 81" in g.message
    g = coverage.check("Wang Bi commentary chapter 31")[0]
    assert "31, 66" in g.message and "79 of the 81" in g.message
    g = coverage.check("Guodian chapter 1")[0]
    assert "31 of the 81" in g.message and "2, 5, 9" in g.message


@pytest.mark.parametrize("query", [
    "Compare Guodian and Wang Bi on Chapter 19", "Xiang'er on chapter 5", "Han Feizi on chapter 38",
    "Wang Bi on chapter 1", "straw dogs", "Mawangdui chapter 1", "Su Zhe chapter 31",
    "Wang Bi's text of chapter 31 as a witness",  # the witness (root text) exists for every chapter
])
def test_no_false_gaps(coverage, query):
    assert coverage.check(query) == []


def test_coverage_invalid_chapter_and_multiple_pairs(coverage):
    gaps = coverage.check("chapter 82")
    assert gaps and gaps[0].kind == "chapter"
    gaps = coverage.check("Guodian and Xiang'er on chapters 1 and 64")
    keys = {(g.kind, g.target, g.chapter) for g in gaps}
    assert keys == {("witness", "guodian", 1), ("commentary", "xianger", 1), ("commentary", "xianger", 64)}


# ------------------------------------------------------------------ extractive synthesis
def test_extractive_answer_is_fully_verified_with_strata(synthesizer):
    res = synthesizer.answer("Compare Guodian and Wang Bi on Chapter 19", mode="extractive")
    assert res.verified and res.report.passed and res.report.n_citations >= 8 and res.report.n_failed == 0
    assert not res.report.uncited_quotes and not res.abstained and res.coverage_gaps == []
    a = res.answer
    assert a.index("## Corpus Coverage Notices") < a.index("## Witness Variants & Diffs") < a.index(
        "## Era-Stratified Commentaries")
    for wid in ("guodian", "mawangdui_a", "mawangdui_b", "wangbi", "heshanggong", "fuyi"):
        assert f"[W:{wid}:ch19" in a
    assert "絕知棄辯" in a and "(align.diff_chapter)" in a and "→" in a  # diff summary present
    assert res.focal_chapters == [19]


def test_commentaries_are_ordered_chronologically(synthesizer):
    a = synthesizer.answer("Compare the commentators on chapter 27", mode="extractive").answer
    headings = [lab for _, lab in ERA_ORDER if f"### {lab}" in a]
    positions = [a.index(f"### {lab}") for lab in headings]
    assert positions == sorted(positions)
    assert headings[0] == "Warring States (Han Feizi)" and len(headings) == 5
    assert [m for m in re.findall(r"\[C:(\w+):", a)][0] == "hanfeizi"


def test_extractive_abstains_on_missing_witness_chapter(synthesizer):
    res = synthesizer.answer("What does the Guodian manuscript read in chapter 1?")
    assert res.abstained and res.verified
    g = res.coverage_gaps[0]
    assert (g.kind, g.target, g.chapter) == ("witness", "guodian", 1)
    assert "NOT EXTANT" in res.answer and "[W:guodian:ch1" not in res.answer
    assert synthesizer.abstained_correctly(res, "witness", "guodian", 1)


@pytest.mark.parametrize("query, kind, target, ch", [
    ("What does Wang Bi's commentary say about Chapter 31?", "commentary", "wangbi", 31),
    ("Quote Wang Bi's commentary on chapter 66", "commentary", "wangbi", 66),
    ("Summarize the Xiang'er commentary on chapter 64", "commentary", "xianger", 64),
    ("How does Han Fei comment on chapter 40?", "commentary", "hanfeizi", 40),
])
def test_extractive_abstains_on_missing_commentary(synthesizer, query, kind, target, ch):
    res = synthesizer.answer(query)
    assert res.verified and res.abstained and synthesizer.abstained_correctly(res, kind, target, ch)
    assert f"[C:{target}:ch{ch} " not in res.answer
    assert "No commentary by this tradition" in res.answer or "Commentary on chapter" in res.coverage_gaps[0].message


def test_extractive_concept_query_finds_chapter_and_cites_everything(synthesizer):
    res = synthesizer.answer("Which chapter says heaven and earth treat things like straw dogs?")
    assert res.verified and 5 in res.focal_chapters and "芻狗" in res.answer


def test_chapter_filter_param_and_top_k(synthesizer):
    res = synthesizer.answer("water", chapters=[8], top_k=5)
    assert res.focal_chapters == [8] and len(res.hits) >= 5 and res.verified


def test_unknown_mode_is_rejected(synthesizer):
    with pytest.raises(ValueError):
        synthesizer.answer("x", mode="telepathy")


def test_result_is_json_serialisable(synthesizer):
    import json

    d = synthesizer.answer("Guodian chapter 1").to_dict()
    json.dumps(d, ensure_ascii=False)
    assert d["abstained"] and d["report"]["passed"] and d["coverage_gaps"][0]["target"] == "guodian"


def test_secondary_notes_appear_in_extractive_answer(corpus_db, tmp_path):
    notes = tmp_path / "essay.md"
    notes.write_text("# Essay\n\nImpartiality: straw dogs are not cruelty but evenhandedness in the cosmos.\n", encoding="utf-8")
    sec = tmp_path / "sec.sqlite"
    secondary.add_document(notes, sec, doc_id="essay")
    s = Synthesizer(corpus_db, sec)
    try:
        res = s.answer("straw dogs impartiality evenhandedness", include_secondary=True)
        assert res.verified and "## Secondary Local Notes" in res.answer and "[S:essay:p1" in res.answer
        res2 = s.answer("straw dogs impartiality evenhandedness", include_secondary=False)
        assert "Secondary Local Notes" not in res2.answer
        # the library is edited after the synthesizer was built: the new document is verified too
        (tmp_path / "late.md").write_text("Late addition about bellows and breath.", encoding="utf-8")
        secondary.add_document(tmp_path / "late.md", sec, doc_id="late")
        res3 = s.answer("bellows and breath late addition", include_secondary=True)
        assert res3.verified and "[S:late:p1" in res3.answer
    finally:
        s.close()


# ------------------------------------------------------------------ LLM mode with a mock model
GOOD = ('Wang Bi and Mawangdui A differ in the opening line. Wang Bi reads [W:wangbi:ch1 "道可道，非常道"], '
        'while Mawangdui A writes [W:mawangdui_a:ch1 "道可道也非恆道也"], avoiding the Han taboo on 恆.')
BAD_TABOO = 'Mawangdui A reads [W:mawangdui_a:ch1 "非常道"] just like the received text.'
BAD_FAB = 'Wang Bi says [C:wangbi:ch31 "夫佳兵者"] about weapons.'


class Mock:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, system, user):
        self.calls.append((system, user))
        return self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]


def test_llm_good_draft_passes_without_retry(synthesizer):
    m = Mock(GOOD)
    res = synthesizer.answer("Compare Wang Bi and Mawangdui A on chapter 1", mode="llm", llm_fn=m)
    assert res.verified and not res.retried and len(m.calls) == 1 and res.answer == GOOD
    assert res.provider == "injected" and res.report.n_citations == 2


def test_llm_prompt_contains_only_evidence_and_rules(synthesizer):
    m = Mock(GOOD)
    synthesizer.answer("Wang Bi's commentary on chapter 31", mode="llm", llm_fn=m)
    system, user = m.calls[0]
    assert "[W:<witness_id>:ch<N>" in system and "ONLY the EVIDENCE" in system
    assert "COVERAGE NOTICES" in user and "No Wang Bi commentary on chapter 31" in user
    assert re.search(r'\[W:wangbi:ch31 "', user)  # evidence carries ready-made citation tags
    assert '[C:wangbi:ch31' not in user  # and nothing from the missing commentary


def test_llm_bad_draft_gets_exactly_one_repair_with_the_failed_citations(synthesizer):
    m = Mock(BAD_TABOO, GOOD)
    res = synthesizer.answer("Compare Wang Bi and Mawangdui A on chapter 1", mode="llm", llm_fn=m)
    assert res.verified and res.retried and len(m.calls) == 2
    repair_prompt = m.calls[1][1]
    assert "FAILED automatic citation verification" in repair_prompt
    assert "graph_mismatch" in repair_prompt and "expected 恆, got 常" in repair_prompt
    assert BAD_TABOO in repair_prompt and res.answer == GOOD


def test_llm_still_failing_after_retry_is_flagged_never_hidden(synthesizer):
    m = Mock(BAD_FAB, BAD_TABOO)
    res = synthesizer.answer("Wang Bi on chapter 31", mode="llm", llm_fn=m)
    assert not res.verified and res.retried and len(m.calls) == 2  # one retry, no more
    assert res.answer == BAD_TABOO and res.report.n_failed == 1
    assert res.report.failed[0].reason == "graph_mismatch"
    assert res.abstained and res.coverage_gaps[0].target == "wangbi"
    assert res.to_dict()["verified"] is False and res.to_dict()["report"]["n_failed"] == 1


def test_llm_uncited_quote_triggers_repair(synthesizer):
    m = Mock("The text begins 「道可道非常道」 and that is the whole story.", GOOD)
    res = synthesizer.answer("opening line of chapter 1", mode="llm", llm_fn=m)
    assert res.retried and res.verified
    assert "uncited" in m.calls[1][1]


def test_llm_answer_without_any_citation_is_not_verified(synthesizer):
    m = Mock("The Daodejing is a wonderful book about the Way.")
    res = synthesizer.answer("What is chapter 1 about?", mode="llm", llm_fn=m)
    assert not res.verified and res.report.n_citations == 0
    # the missing citations trigger the single repair retry and the reason is recorded for the web badge
    assert res.retried and len(m.calls) == 2 and "no citations provided" in m.calls[1][1]
    assert any("no citations provided" in ln for ln in res.report.failure_lines())
    assert any("no citations provided" in ln for ln in res.to_dict()["report"]["extra_failures"])


def test_llm_no_citation_first_draft_repaired_by_second(synthesizer):
    m = Mock("The Daodejing is a wonderful book about the Way.", GOOD)
    res = synthesizer.answer("Compare Wang Bi and Mawangdui A on chapter 1", mode="llm", llm_fn=m)
    assert res.verified and res.retried and len(m.calls) == 2 and res.answer == GOOD


def test_extractive_witness_filter_does_not_call_extant_witnesses_non_extant(synthesizer):
    res = synthesizer.answer("Chapter 19", witnesses=["wangbi"])
    assert res.verified
    chap = res.answer.split("## Era-Stratified Commentaries")[0]
    ids = {"Guodian": "guodian", "Mawangdui A": "mawangdui_a", "Mawangdui B": "mawangdui_b",
           "Heshang Gong": "heshanggong", "Fu Yi": "fuyi", "Wang Bi": "wangbi"}
    for ln in chap.splitlines():
        if ln.startswith("- No extant text in:"):
            for name, wid in ids.items():
                if name in ln:
                    assert 19 not in synthesizer.coverage.witness.get(wid, []), (ln, name)
    assert 19 in synthesizer.coverage.witness["guodian"]
    assert "Filtered out by query filter" in chap
    assert "Guodian" in chap.split("Filtered out by query filter")[1]


def test_extractive_witness_filter_still_reports_truly_missing_witnesses(synthesizer):
    # Guodian has no chapter 1: with a Guodian + Wang Bi filter it is genuinely non-extant; Mawangdui is only filtered
    res = synthesizer.answer("Chapter 1", witnesses=["guodian", "wangbi"])
    lines = res.answer.splitlines()
    ne = next(ln for ln in lines if ln.startswith("- No extant text in:"))
    assert "Guodian" in ne and "Mawangdui" not in ne
    fl = next(ln for ln in lines if ln.startswith("- Filtered out by query filter"))
    assert "Mawangdui A" in fl and "Guodian" not in fl


def test_extractive_tradition_filter_does_not_call_extant_commentary_absent(synthesizer):
    res = synthesizer.answer("Chapter 19", traditions=["wangbi"])
    assert res.verified
    assert "No commentary by this tradition" not in res.answer
    assert "### Wei-Jin (Wang Bi)" in res.answer
    # a query that names a tradition outside the filter is labelled as filtered, not as missing
    res = synthesizer.answer("Wang Bi and Heshang Gong commentary on chapter 19", traditions=["heshanggong"])
    assert res.verified
    assert "Filtered out by query filter (commentary is extant, not shown)" in res.answer
    assert "No commentary by this tradition" not in res.answer


def test_extractive_unfiltered_text_unchanged_for_genuinely_missing_witness(synthesizer):
    res = synthesizer.answer("Compare Guodian and Wang Bi on Chapter 19")
    assert "Filtered out" not in res.answer
    res = synthesizer.answer("Chapter 1")
    assert "No extant text in: Guodian." in res.answer


@pytest.mark.parametrize("bad_id", ["x');alert(1);//", "a/b", "o'neill", "bad id", "a:b", "a]b", "-lead", ".lead",
                                    "x" * 129, 'q"uote', "tab\tid", "id\n"])
def test_add_document_rejects_unsafe_doc_ids(db, bad_id):
    with pytest.raises(ValueError):
        secondary.add_document("n.txt", db, data=b"some text about the Way", doc_id=bad_id)
    assert secondary.list_documents(db) == []


@pytest.mark.parametrize("good_id", ["a", "Notes_2.v1-final", "9lives", "x" * 128])
def test_add_document_accepts_safe_doc_ids(db, good_id):
    info = secondary.add_document("n.txt", db, data=b"some text about the Way", doc_id=good_id)
    assert info["doc_id"] == good_id and info["status"] == "added"


def test_add_document_without_doc_id_still_slugifies(db):
    info = secondary.add_document("My Weird Name!.txt", db, data=b"some text about the Way")
    assert info["doc_id"] == "my-weird-name"


def test_llm_mode_without_key_or_callable_raises(synthesizer):
    assert available_providers() == []
    with pytest.raises(LLMUnavailable):
        synthesizer.answer("x", mode="llm")
    with pytest.raises(LLMUnavailable):
        build_llm_fn("anthropic")
    with pytest.raises(LLMUnavailable):
        build_llm_fn("nonsense")


def test_provider_selection_from_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")
    assert available_providers() == ["openai"]
    fn, prov = build_llm_fn()
    assert prov == "openai" and callable(fn)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-real-key")
    assert available_providers() == ["anthropic", "openai"] and build_llm_fn()[1] == "anthropic"
    assert build_llm_fn("openai")[1] == "openai"
    monkeypatch.setenv("GEMINI_API_KEY", "test-not-a-real-key")
    assert build_llm_fn("gemini")[1] == "gemini"
    monkeypatch.setenv("DDJ_ANTHROPIC_MODEL", "some-model")  # only read when a call is made


def test_build_prompt_lists_diffs(synthesizer):
    parse = parse_query("chapter 1 Mawangdui")
    ev = synthesizer.gather("chapter 1 Mawangdui", parse)
    system, user = build_prompt("chapter 1 Mawangdui", [], ev, parse)
    assert "DIFF ch1 mawangdui_a vs wangbi" in user and "taboo" in user


def test_extractive_default_needs_no_key_and_no_network(synthesizer):
    # the autouse fixture makes any socket connect raise AssertionError
    assert synthesizer.answer("Compare Guodian and Wang Bi on Chapter 19").verified
