"""End-to-end integrity tests against the real fetched snapshots and the built corpus.

The sqlite file is a local build product (git-ignored); the fixture rebuilds it from the
committed ``data/raw`` snapshots when it is missing, so these tests never skip.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path

import pytest

from ddj_workbench import align, build_db
from ddj_workbench import sources as S

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
DB = PROCESSED / "daodejing.sqlite"


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    """The local sqlite build when present, else a throwaway build in a temp dir (never
    overwrites the tracked JSONL/manifest under data/processed)."""
    if DB.exists():
        return DB
    out = tmp_path_factory.mktemp("processed")
    build_db.build(RAW, out)
    return out / "daodejing.sqlite"


@pytest.fixture(scope="module")
def conn(db_path):
    c = sqlite3.connect(str(db_path))
    c.execute("PRAGMA foreign_keys=ON")
    yield c
    c.close()


def q(conn, sql, *args):
    return conn.execute(sql, args).fetchall()


def chapters_of(conn, witness):
    return [r[0] for r in q(conn, "SELECT received_chapter FROM witness_chapters WHERE witness_id=? "
                                  "ORDER BY witness_order", witness)]


# ---------------------------------------------------------------- schema / sources
def test_schema_matches_spec(conn):
    def cols(t):
        return [(r[1], r[2], r[3], r[5]) for r in conn.execute(f"PRAGMA table_info({t})")]

    assert [c[0] for c in cols("sources")] == [
        "source_id", "page_title", "fetch_mode", "revid", "timestamp", "url", "license", "sha256"]
    assert [c[0] for c in cols("witness_chapters")] == [
        "id", "witness_id", "witness_name", "era", "received_chapter", "witness_order", "section",
        "chapter_title", "diplomatic_raw", "clean_text", "lacuna_count", "bundle", "source_id"]
    assert [c[0] for c in cols("canonical_clauses")] == [
        "clause_id", "chapter", "clause_index", "wangbi_text", "heshanggong_text", "fuyi_text"]
    assert [c[0] for c in cols("commentaries")] == [
        "commentary_id", "tradition_id", "author", "era", "school", "work_title", "received_chapter",
        "clause_index", "anchor_quote", "commentary_text", "alignment_method", "source_id"]


def test_sources_are_complete_and_hash_to_raw_files(conn):
    rows = q(conn, "SELECT source_id, fetch_mode, revid, url, license, sha256 FROM sources")
    assert {r[0] for r in rows} == {s.source_id for s in S.SOURCES}
    for sid, mode, revid, url, lic, sha in rows:
        src = S.SOURCE_BY_ID[sid]
        assert mode == src.fetch_mode and revid > 0 and lic
        assert url.startswith("https://zh.wikisource.org/wiki/")
        assert hashlib.sha256((RAW / src.filename).read_bytes()).hexdigest() == sha
    assert {s.fetch_mode for s in S.SOURCES if s.source_id in ("mawangdui_a", "mawangdui_b")} == {"parse_html"}


def test_zero_foreign_key_violations(conn):
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    assert q(conn, "SELECT COUNT(*) FROM witness_chapters w LEFT JOIN sources s USING(source_id) "
                   "WHERE s.source_id IS NULL")[0][0] == 0
    assert q(conn, "SELECT COUNT(*) FROM commentaries c LEFT JOIN sources s USING(source_id) "
                   "WHERE s.source_id IS NULL")[0][0] == 0


def test_no_null_or_empty_clean_text(conn):
    assert q(conn, "SELECT COUNT(*) FROM witness_chapters WHERE clean_text IS NULL OR clean_text=''")[0][0] == 0
    assert q(conn, "SELECT COUNT(*) FROM witness_chapters WHERE diplomatic_raw IS NULL OR diplomatic_raw=''")[0][0] == 0
    assert q(conn, "SELECT COUNT(*) FROM commentaries WHERE commentary_text IS NULL OR commentary_text=''")[0][0] == 0
    assert q(conn, "SELECT COUNT(*) FROM canonical_clauses WHERE wangbi_text=''")[0][0] == 0


# ---------------------------------------------------------------- Wang Bi / Heshang Gong / Fu Yi
def test_wangbi_root_and_commentary(conn):
    assert sorted(chapters_of(conn, "wangbi")) == list(range(1, 82))
    com_ch = {r[0] for r in q(conn, "SELECT DISTINCT received_chapter FROM commentaries WHERE tradition_id='wangbi'")}
    assert len(com_ch) >= 75
    # Wikisource carries no Wang Bi commentary for these two chapters; anything else missing is a parser bug
    assert set(range(1, 82)) - com_ch <= {31, 66}


def test_heshanggong_root_titles_and_commentary(conn):
    assert sorted(chapters_of(conn, "heshanggong")) == list(range(1, 82))
    titles = dict(q(conn, "SELECT received_chapter, chapter_title FROM witness_chapters WHERE witness_id='heshanggong'"))
    assert all(titles[c] and len(titles[c]) == 2 for c in range(1, 82))
    assert titles[1] == "體道" and titles[2] == "養身" and titles[81] == "顯質"
    com_ch = {r[0] for r in q(conn, "SELECT DISTINCT received_chapter FROM commentaries WHERE tradition_id='heshanggong'")}
    assert com_ch == set(range(1, 82))
    # every Heshang Gong comment is mapped onto a canonical clause of its chapter
    bad = q(conn, "SELECT COUNT(*) FROM commentaries c WHERE tradition_id='heshanggong' AND "
                  "(clause_index IS NULL OR clause_index > (SELECT MAX(clause_index) FROM canonical_clauses "
                  "WHERE chapter=c.received_chapter))")
    assert bad[0][0] == 0


def test_fuyi_root_without_wordcount_prefix(conn):
    assert sorted(chapters_of(conn, "fuyi")) == list(range(1, 82))
    for ch, raw, clean in q(conn, "SELECT received_chapter, diplomatic_raw, clean_text FROM witness_chapters "
                                  "WHERE witness_id='fuyi'"):
        assert clean and not re.search(r"第.{1,3}章", clean) and "言。" not in clean[:20]
        assert re.search(r"第.{1,3}章[零〇一二三四五六七八九十百]+言", raw)
    first = q(conn, "SELECT diplomatic_raw, clean_text FROM witness_chapters WHERE id='fuyi:001'")[0]
    assert "第一章五十九言" in first[0] and first[1].startswith("道可道")


# ---------------------------------------------------------------- Mawangdui
@pytest.mark.parametrize("wid", ["mawangdui_a", "mawangdui_b"])
def test_mawangdui_order_sections_and_markers(conn, wid):
    rows = q(conn, "SELECT received_chapter, witness_order, section, clean_text, lacuna_count, diplomatic_raw "
                   "FROM witness_chapters WHERE witness_id=? ORDER BY witness_order", wid)
    assert len(rows) >= 75 and len({r[0] for r in rows}) == len(rows) == 81
    assert rows[0][:3] == (38, 1, "de")
    assert [r[0] for r in rows[:4]] == [38, 39, 41, 40]  # the authentic manuscript order
    sections = [r[2] for r in rows]
    assert sections == ["de"] * 44 + ["dao"] * 37  # De before Dao
    assert rows[44][0] == 1 and rows[-1][0] == 37
    assert sum(r[4] for r in rows) > 100
    for ch, order, sec, clean, lac, raw in rows:
        assert clean.count("□") == lac
        assert not re.search(r"[0-9​]", clean), f"page marker left in chapter {ch}"
        assert not re.search(r"[∠∟‧﹦《》]", clean)
        assert "□" in raw or lac == 0


# ---------------------------------------------------------------- Guodian
def test_guodian_bundles_and_chapters(conn):
    rows = q(conn, "SELECT id, received_chapter, bundle, witness_order, diplomatic_raw, clean_text "
                   "FROM witness_chapters WHERE witness_id='guodian' ORDER BY witness_order")
    assert {r[2] for r in rows} == {"A", "B", "C"}
    assert len({r[1] for r in rows}) >= 25
    assert len({r[0] for r in rows}) == len(rows)  # chapter 64 occurs in A and C: ids stay unique
    assert [r[3] for r in rows] == list(range(1, len(rows) + 1))
    assert [r[2] for r in rows] == sorted(r[2] for r in rows)  # A, then B, then C
    by = {}
    for r in rows:
        by.setdefault(r[1], []).append(r)
    # chapter 19: diplomatic text keeps slip numbers and inline Chu glosses
    d19 = by[19][0]
    assert d19[2] == "A" and "○（绝）智（知）弃卞（辩）" in d19[4]
    assert re.search(r"\d", d19[4])
    assert d19[5].startswith("絕知棄辯")  # resolved reading, Traditional
    # chapter 66
    d66 = by[66][0]
    assert "江海所以為百谷王" in d66[5] and "江○（海）所以为百浴（谷）王" in d66[4]
    for r in rows:
        assert not re.search(r"[0-9（）〈〉]", r[5]), "glosses/slip numbers must be resolved in clean_text"
    # the JSONL additionally carries the Simplified glossed reading
    gl = [json.loads(ln) for ln in (PROCESSED / "witnesses.jsonl").read_text(encoding="utf-8").splitlines()
          if '"witness_id": "guodian"' in ln]
    assert any(g["received_chapter"] == 19 and g["glossed_reading"].startswith("绝知弃辩") for g in gl)


# ---------------------------------------------------------------- commentaries
def test_xianger(conn):
    rows = q(conn, "SELECT received_chapter, anchor_quote, commentary_text FROM commentaries "
                   "WHERE tradition_id='xianger'")
    assert len({r[0] for r in rows}) >= 30
    assert all(3 <= r[0] <= 37 for r in rows)
    for ch, anchor, text in rows:
        assert anchor and text and "“" not in anchor and "'''" not in text
        assert len(anchor) <= 80, "anchor_quote must be the quoted root text, not commentary"


def test_hanfeizi(conn):
    rows = q(conn, "SELECT received_chapter, anchor_quote, alignment_method, work_title FROM commentaries "
                   "WHERE tradition_id='hanfeizi'")
    chapters = {r[0] for r in rows}
    assert len(chapters) >= 12
    assert 38 in chapters and 46 in chapters
    assert any(r[0] == 38 and "上德不德" in r[1] for r in rows)
    assert any(r[0] == 46 and ("却走馬以糞" in r[1] or "戎馬生於郊" in r[1]) for r in rows)
    assert all(r[1] and r[2] for r in rows)
    assert {r[3] for r in rows} == {"韓非子·解老", "韓非子·喻老"}


def test_suzhe_all_81_chapters(conn):
    rows = q(conn, "SELECT received_chapter, anchor_quote, commentary_text, source_id FROM commentaries "
                   "WHERE tradition_id='suzhe'")
    assert {r[0] for r in rows} == set(range(1, 82))
    assert all(r[3] == "suzhe_shang" for r in rows if r[0] <= 37)
    assert all(r[3] == "suzhe_xia" for r in rows if r[0] >= 38)
    for ch, anchor, text, _ in rows:
        assert anchor and text
        assert "章第" not in text[-12:] and "{{" not in text and "SK anchor" not in text
        assert "子由題" not in text and "題老子道德經後" not in text
    assert "SKchar" not in "".join(r[2] for r in rows)


# ---------------------------------------------------------------- canonical grid
def test_canonical_grid_covers_all_chapters_and_witnesses(conn):
    assert {r[0] for r in q(conn, "SELECT DISTINCT chapter FROM canonical_clauses")} == set(range(1, 82))
    assert q(conn, "SELECT COUNT(*) FROM canonical_clauses WHERE heshanggong_text IS NULL OR fuyi_text IS NULL")[0][0] == 0
    ids = [r[0] for r in q(conn, "SELECT clause_id FROM canonical_clauses ORDER BY chapter, clause_index")]
    assert ids[0] == "DDJ:01:01" and re.fullmatch(r"DDJ:\d{2}:\d{2}", ids[-1])
    # the grid rebuilds the Wang Bi chapter text exactly
    for ch in (1, 19, 66):
        grid = "".join(r[0] for r in q(conn, "SELECT wangbi_text FROM canonical_clauses WHERE chapter=? "
                                             "ORDER BY clause_index", ch))
        wb = q(conn, "SELECT clean_text FROM witness_chapters WHERE id=?", f"wangbi:{ch:03d}")[0][0]
        assert grid == re.sub(r"[^一-鿿]", "", wb)


# ---------------------------------------------------------------- diff engine on the real corpus
def test_diff_chapter_1_finds_han_taboo_variant(db_path):
    res = align.diff_chapter(1, db_path=db_path)
    assert {"mawangdui_a", "mawangdui_b", "heshanggong", "fuyi", "guodian"} >= set(res["witnesses"]) - {"x"}
    for wid in ("mawangdui_a", "mawangdui_b"):
        taboo = [o for o in res["witnesses"][wid]["ops"] if o["variant_kind"] == "taboo"]
        assert any((o["base"], o["other"]) == ("常", "恆") for o in taboo), wid
    # Heshang Gong and Fu Yi keep 常 like Wang Bi: no taboo variant against them
    assert res["witnesses"]["heshanggong"]["n_taboo"] == 0
    assert res["witnesses"]["fuyi"]["n_taboo"] == 0


def test_diff_chapter_19_finds_guodian_divergence(db_path):
    res = align.diff_chapter(19, db_path=db_path)
    pairs = {(o["base"], o["other"]) for o in res["witnesses"]["guodian"]["ops"] if o["tag"] == "replace"}
    assert ("聖", "知") in pairs and ("智", "辯") in pairs  # 絕知棄辯 vs 絕聖棄智
    # Heshang Gong agrees with Wang Bi on 絕聖棄智; Mawangdui B reads 絕聖棄知
    assert res["witnesses"]["heshanggong"]["n_ops"] == 0
    b_pairs = {(o["base"], o["other"]) for o in res["witnesses"]["mawangdui_b"]["ops"]}
    assert ("智", "知") in b_pairs


def test_diff_chapter_is_deterministic(db_path):
    assert align.diff_chapter(19, db_path=db_path) == align.diff_chapter(19, db_path=db_path)


# ---------------------------------------------------------------- reproducibility
def test_processed_manifest_matches_artifacts():
    m = json.loads((PROCESSED / "manifest.json").read_text(encoding="utf-8"))
    for name, info in m["artifacts"].items():
        if name.endswith(".sqlite"):
            continue  # local, git-ignored build product; checked in test_build_is_idempotent...
        assert hashlib.sha256((PROCESSED / name).read_bytes()).hexdigest() == info["sha256"], name
    assert m["row_counts"]["witness_chapters"] == len(
        (PROCESSED / "witnesses.jsonl").read_text(encoding="utf-8").splitlines())


def test_build_is_idempotent_and_byte_identical(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    ma = build_db.build(RAW, a)
    mb = build_db.build(RAW, b)
    for name in ("witnesses.jsonl", "commentaries.jsonl"):
        assert ma["artifacts"][name]["sha256"] == mb["artifacts"][name]["sha256"]
        assert (a / name).read_bytes() == (b / name).read_bytes()
    assert ma["row_counts"] == mb["row_counts"]
    assert (a / "manifest.json").read_bytes() == (b / "manifest.json").read_bytes()
    # and the on-disk corpus equals a fresh rebuild
    for name in ("witnesses.jsonl", "commentaries.jsonl"):
        assert (PROCESSED / name).read_bytes() == (a / name).read_bytes()
    counts = {}
    for d in (a, b):
        c = sqlite3.connect(str(d / "daodejing.sqlite"))
        counts[d.name] = {t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                          for t in ("sources", "witness_chapters", "canonical_clauses", "commentaries")}
        c.close()
    assert counts["a"] == counts["b"]


def test_jsonl_rows_are_valid_sorted_utf8():
    for name in ("witnesses.jsonl", "commentaries.jsonl"):
        raw = (PROCESSED / name).read_bytes()
        assert b"\r\n" not in raw and raw.endswith(b"\n")
        for ln in raw.decode("utf-8").splitlines():
            row = json.loads(ln)
            assert list(row) == sorted(row)


# ---------------------------------------------------------------- licence hygiene
def test_no_non_open_source_references():
    needle = "ctext" + ".org"
    hits = []
    for base in (ROOT / "src", ROOT / "tests", ROOT / "data", ROOT / "docs"):
        for p in base.rglob("*"):
            if p.is_file() and p.suffix not in (".sqlite", ".pyc") and "__pycache__" not in p.parts:
                if needle in p.read_text(encoding="utf-8", errors="ignore").lower():
                    hits.append(str(p))
    for name in ("README.md", "pyproject.toml", "LICENSE"):
        p = ROOT / name
        if p.exists() and needle in p.read_text(encoding="utf-8").lower():
            hits.append(name)
    assert hits == []
    assert S.API_URL.startswith("https://zh.wikisource.org/w/api.php")
    assert all(s.url.startswith("https://zh.wikisource.org/wiki/") for s in S.SOURCES)
