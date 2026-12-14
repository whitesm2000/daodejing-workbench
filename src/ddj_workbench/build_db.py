"""Idempotent builder: data/raw -> data/processed (sqlite + JSONL + manifest)."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path

from . import align
from . import sources as S
from .parsers import fuyi, guodian, hanfeizi, heshanggong, mawangdui, suzhe, wangbi, xianger
from .parsers.common import fold, keep_chars, map_positions

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"

WITNESS_ORDER = ["guodian", "mawangdui_a", "mawangdui_b", "wangbi", "heshanggong", "fuyi"]
TRADITION_ORDER = ["hanfeizi", "heshanggong", "xianger", "wangbi", "suzhe"]

SCHEMA = """
CREATE TABLE sources(
  source_id TEXT PRIMARY KEY, page_title TEXT NOT NULL, fetch_mode TEXT NOT NULL,
  revid INTEGER NOT NULL, timestamp TEXT, url TEXT NOT NULL, license TEXT NOT NULL,
  sha256 TEXT NOT NULL);
CREATE TABLE witness_chapters(
  id TEXT PRIMARY KEY, witness_id TEXT NOT NULL, witness_name TEXT NOT NULL, era TEXT NOT NULL,
  received_chapter INTEGER NOT NULL, witness_order INTEGER NOT NULL, section TEXT NOT NULL,
  chapter_title TEXT, diplomatic_raw TEXT NOT NULL, clean_text TEXT NOT NULL,
  lacuna_count INTEGER NOT NULL DEFAULT 0, bundle TEXT,
  source_id TEXT NOT NULL REFERENCES sources(source_id));
CREATE TABLE canonical_clauses(
  clause_id TEXT PRIMARY KEY, chapter INTEGER NOT NULL, clause_index INTEGER NOT NULL,
  wangbi_text TEXT NOT NULL, heshanggong_text TEXT, fuyi_text TEXT);
CREATE TABLE commentaries(
  commentary_id TEXT PRIMARY KEY, tradition_id TEXT NOT NULL, author TEXT NOT NULL,
  era TEXT NOT NULL, school TEXT NOT NULL, work_title TEXT NOT NULL,
  received_chapter INTEGER NOT NULL, clause_index INTEGER, anchor_quote TEXT,
  commentary_text TEXT NOT NULL, alignment_method TEXT NOT NULL,
  source_id TEXT NOT NULL REFERENCES sources(source_id));
CREATE INDEX idx_wc_chapter ON witness_chapters(received_chapter);
CREATE INDEX idx_com_chapter ON commentaries(received_chapter);
"""

WITNESS_COLS = ["id", "witness_id", "witness_name", "era", "received_chapter", "witness_order",
                "section", "chapter_title", "diplomatic_raw", "clean_text", "lacuna_count",
                "bundle", "source_id"]
COMMENTARY_COLS = ["commentary_id", "tradition_id", "author", "era", "school", "work_title",
                   "received_chapter", "clause_index", "anchor_quote", "commentary_text",
                   "alignment_method", "source_id"]
CLAUSE_COLS = ["clause_id", "chapter", "clause_index", "wangbi_text", "heshanggong_text", "fuyi_text"]
SOURCE_COLS = ["source_id", "page_title", "fetch_mode", "revid", "timestamp", "url", "license", "sha256"]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def jsonl_bytes(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")


def section_for(chapter: int) -> str:
    return "dao" if chapter <= 37 else "de"


def _read(raw_dir: Path, source_id: str) -> str:
    return (raw_dir / S.SOURCE_BY_ID[source_id].filename).read_text(encoding="utf-8")


# --------------------------------------------------------------------------
def build_rows(raw_dir: Path = RAW_DIR) -> dict:
    manifest = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    source_rows = []
    for sid in sorted(manifest):
        m = manifest[sid]
        source_rows.append({k: m.get(k) for k in SOURCE_COLS})

    # ---- witnesses -------------------------------------------------------
    wit: list[dict] = []

    def wrow(wid, wcode_id, ch, order, section, title, raw, clean, lac, bundle, source_id):
        name, era = S.WITNESSES[wid]
        return {
            "id": wcode_id, "witness_id": wid, "witness_name": name, "era": era,
            "received_chapter": ch, "witness_order": order, "section": section,
            "chapter_title": title, "diplomatic_raw": raw, "clean_text": clean,
            "lacuna_count": lac, "bundle": bundle, "source_id": source_id,
        }

    wb = wangbi.parse(_read(raw_dir, "wangbi"))
    hsg = (heshanggong.parse(_read(raw_dir, "heshanggong_shang"), 1)
           + heshanggong.parse(_read(raw_dir, "heshanggong_de"), 38))
    fy = fuyi.parse(_read(raw_dir, "fuyi"))
    mwa = mawangdui.parse(_read(raw_dir, "mawangdui_a"))
    mwb = mawangdui.parse(_read(raw_dir, "mawangdui_b"))

    for c in wb:
        wit.append(wrow("wangbi", f"wangbi:{c['chapter']:03d}", c["chapter"], c["chapter"],
                        section_for(c["chapter"]), None, c["diplomatic_raw"], c["clean_text"], 0, None, "wangbi"))
    for c in hsg:
        sid = "heshanggong_shang" if c["chapter"] <= 37 else "heshanggong_de"
        wit.append(wrow("heshanggong", f"heshanggong:{c['chapter']:03d}", c["chapter"], c["chapter"],
                        section_for(c["chapter"]), c["title"], c["diplomatic_raw"], c["clean_text"], 0, None, sid))
    for c in fy:
        wit.append(wrow("fuyi", f"fuyi:{c['chapter']:03d}", c["chapter"], c["chapter"],
                        section_for(c["chapter"]), c["title"], c["diplomatic_raw"], c["clean_text"], 0, None, "fuyi"))
    for wid, rows in (("mawangdui_a", mwa), ("mawangdui_b", mwb)):
        for c in rows:
            title = c["title"].split("-", 1)[-1].strip()
            wit.append(wrow(wid, f"{wid}:{c['chapter']:03d}", c["chapter"], c["witness_order"], c["section"],
                            title, c["diplomatic_raw"], c["clean_text"], c["lacuna_count"], None, wid))

    # reference text per received chapter (never includes Guodian or any commentary)
    reference: dict[int, str] = {}
    for r in wit:
        reference[r["received_chapter"]] = reference.get(r["received_chapter"], "") + r["clean_text"]

    gd = guodian.parse(_read(raw_dir, "guodian"), reference)
    gd_glossed = {}
    for c in gd:
        rid = f"guodian:{c['chapter']:03d}:{c['bundle']}{c['segment']:02d}"
        gd_glossed[rid] = c["glossed_reading"]
        wit.append(wrow("guodian", rid, c["chapter"], c["witness_order"], section_for(c["chapter"]),
                        None, c["diplomatic_raw"], c["clean_text"], c["lacuna_count"], c["bundle"], "guodian"))

    worder = {w: i for i, w in enumerate(WITNESS_ORDER)}
    wit.sort(key=lambda r: (worder[r["witness_id"]], r["witness_order"], r["id"]))
    witness_jsonl = []
    for r in wit:
        d = dict(r)
        if r["id"] in gd_glossed:
            d["glossed_reading"] = gd_glossed[r["id"]]
        witness_jsonl.append(d)

    # ---- canonical clause grid -------------------------------------------
    wb_by = {c["chapter"]: c for c in wb}
    hsg_by = {c["chapter"]: c for c in hsg}
    fy_by = {c["chapter"]: c for c in fy}
    clauses: list[dict] = []
    clause_lists: dict[int, list[str]] = {}
    for ch in range(1, 82):
        grid = align.clause_grid(wb_by[ch]["clean_text"],
                                 hsg_by[ch]["clean_text"] if ch in hsg_by else None,
                                 fy_by[ch]["clean_text"] if ch in fy_by else None)
        clause_lists[ch] = [g["wangbi_text"] for g in grid]
        for g in grid:
            clauses.append({
                "clause_id": f"DDJ:{ch:02d}:{g['clause_index']:02d}", "chapter": ch,
                "clause_index": g["clause_index"], "wangbi_text": g["wangbi_text"],
                "heshanggong_text": g["heshanggong_text"], "fuyi_text": g["fuyi_text"],
            })

    # ---- commentaries ------------------------------------------------------
    com: list[dict] = []
    counters: dict[tuple[str, int], int] = {}

    def add(tradition, ch, clause_index, anchor, text, method, source_id, work_title=None):
        author, era, school, work = S.TRADITIONS[tradition]
        n = counters.get((tradition, ch), 0) + 1
        counters[(tradition, ch)] = n
        com.append({
            "commentary_id": f"{tradition}:{ch:02d}:{n:03d}", "tradition_id": tradition,
            "author": author, "era": era, "school": school, "work_title": work_title or work,
            "received_chapter": ch, "clause_index": clause_index, "anchor_quote": anchor,
            "commentary_text": text, "alignment_method": method, "source_id": source_id,
        })

    # Wang Bi: commentary glosses the root line it follows.
    for c in wb:
        ch = c["chapter"]
        bounds = align.clause_bounds(c["clean_text"])
        for cm in c["comments"]:
            li = cm["line_index"]
            if li < 0:
                continue
            off = len(keep_chars("".join(c["root_lines"][:li])))
            add("wangbi", ch, align.clause_of_offset(bounds, off), c["root_lines"][li], cm["text"],
                "adjacent_root_line", "wangbi")
    # Heshang Gong: same layout; root lines are mapped onto the Wang Bi clause grid.
    for c in hsg:
        ch = c["chapter"]
        wbc = wb_by[ch]["clean_text"]
        bounds = align.clause_bounds(wbc)
        wb_fold = fold(keep_chars(wbc))
        hsg_flat = keep_chars(c["clean_text"])
        pos = map_positions(fold(hsg_flat), wb_fold)
        sid = "heshanggong_shang" if ch <= 37 else "heshanggong_de"
        for cm in c["comments"]:
            li = cm["line_index"]
            if li < 0:
                continue
            off = len(keep_chars("".join(c["root_lines"][:li])))
            add("heshanggong", ch, align.clause_of_offset(bounds, pos[min(off, len(pos) - 1)]),
                c["root_lines"][li], cm["text"], "adjacent_root_line", sid)

    def locate(ch, anchor):
        return align.locate_clause(anchor, clause_lists.get(ch, []))

    for r in xianger.parse(_read(raw_dir, "xianger"), reference):
        add("xianger", r["chapter"], locate(r["chapter"], r["anchor_quote"]), r["anchor_quote"],
            r["commentary_text"], r["alignment_method"], "xianger")
    for sid, title in (("hanfeizi_jielao", "韓非子·解老"), ("hanfeizi_yulao", "韓非子·喻老")):
        for r in hanfeizi.parse(_read(raw_dir, sid), reference):
            add("hanfeizi", r["chapter"], locate(r["chapter"], r["anchor_quote"]), r["anchor_quote"],
                r["commentary_text"], r["alignment_method"], sid, work_title=title)
    for sid in ("suzhe_shang", "suzhe_xia"):
        for r in suzhe.parse(_read(raw_dir, sid), reference):
            add("suzhe", r["chapter"], locate(r["chapter"], r["anchor_quote"]), r["anchor_quote"],
                r["commentary_text"], r["alignment_method"], sid)

    torder = {t: i for i, t in enumerate(TRADITION_ORDER)}
    com.sort(key=lambda r: (torder[r["tradition_id"]], r["received_chapter"], r["commentary_id"]))
    clauses.sort(key=lambda r: (r["chapter"], r["clause_index"]))
    return {"sources": source_rows, "witnesses": wit, "witness_jsonl": witness_jsonl,
            "clauses": clauses, "commentaries": com}


# --------------------------------------------------------------------------
def write_sqlite(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    for p in (tmp, Path(str(tmp) + "-journal")):
        if p.exists():
            p.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(tmp))
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(SCHEMA)
        conn.executemany(f"INSERT INTO sources VALUES ({','.join('?' * len(SOURCE_COLS))})",
                         [[r[c] for c in SOURCE_COLS] for r in data["sources"]])
        conn.executemany(f"INSERT INTO witness_chapters VALUES ({','.join('?' * len(WITNESS_COLS))})",
                         [[r[c] for c in WITNESS_COLS] for r in data["witnesses"]])
        conn.executemany(f"INSERT INTO canonical_clauses VALUES ({','.join('?' * len(CLAUSE_COLS))})",
                         [[r[c] for c in CLAUSE_COLS] for r in data["clauses"]])
        conn.executemany(f"INSERT INTO commentaries VALUES ({','.join('?' * len(COMMENTARY_COLS))})",
                         [[r[c] for c in COMMENTARY_COLS] for r in data["commentaries"]])
        conn.commit()
        bad = conn.execute("PRAGMA foreign_key_check").fetchall()
        if bad:
            raise RuntimeError(f"foreign key violations: {bad[:5]}")
    finally:
        conn.close()
    os.replace(tmp, path)


def build(raw_dir: Path = RAW_DIR, out_dir: Path = OUT_DIR) -> dict:
    data = build_rows(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wj = jsonl_bytes(data["witness_jsonl"])
    cj = jsonl_bytes(data["commentaries"])
    atomic_write(out_dir / "witnesses.jsonl", wj)
    atomic_write(out_dir / "commentaries.jsonl", cj)
    write_sqlite(out_dir / "daodejing.sqlite", data)
    sq = (out_dir / "daodejing.sqlite").read_bytes()

    raw_manifest = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest = {
        "artifacts": {
            "witnesses.jsonl": {"sha256": sha256_bytes(wj), "rows": len(data["witness_jsonl"])},
            "commentaries.jsonl": {"sha256": sha256_bytes(cj), "rows": len(data["commentaries"])},
            "daodejing.sqlite": {"sha256": sha256_bytes(sq), "bytes": len(sq)},
        },
        "row_counts": {
            "sources": len(data["sources"]),
            "witness_chapters": len(data["witnesses"]),
            "canonical_clauses": len(data["clauses"]),
            "commentaries": len(data["commentaries"]),
        },
        "raw_sources": {sid: {"revid": m["revid"], "sha256": m["sha256"]} for sid, m in sorted(raw_manifest.items())},
        "license": S.LICENSE,
    }
    atomic_write(out_dir / "manifest.json",
                 (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return manifest
