"""Hugging Face Static Space exporter.

``ddj export-static --out <dir>`` writes three files:

* ``corpus.json``  the whole read-only corpus (6 witnesses, 5 commentary traditions, the precomputed
  clause-aligned witness diff for chapters 1-81, the variant tables the verifier needs and the bilingual
  concept lexicon),
* ``index.html``   a self-contained page (HTML + CSS + vanilla ES6, no CDN, no external font or script)
  that renders the chapters, runs the deterministic citation verifier and a bilingual search in the browser,
* ``README.md``    the Space card (``sdk: static``).

Nothing here needs a network, a server or a dependency outside the standard library, and the output is
byte-identical from one run to the next (no timestamps, sorted keys, LF line endings, UTF-8 without BOM).
"""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from pathlib import Path

from . import align, build_db, lexicon, verifier
from . import sources as S

SPACE_URL = "https://huggingface.co/spaces/whitesm2000/daodejing-workbench"
GITHUB_URL = "https://github.com/whitesm2000/daodejing-workbench"
DATASET_URL = "https://huggingface.co/datasets/whitesm2000/daodejing-stratified-philology"
RERANKER_URL = "https://huggingface.co/whitesm2000/daodejing-qwen3-reranker-0.6b-lora"
RFT_URL = "https://huggingface.co/whitesm2000/daodejing-qwen3-4b-citation-rft-mlx"
BUNDLE_VERSION = 1

_MANUSCRIPTS = ("guodian", "mawangdui_a", "mawangdui_b")  # witnesses whose diplomatic transcription is stored
_PREPARED_EXTRA = ("\u25a1", "\u25cb")  # lacuna signs kept by align.prepare_for_diff


# --------------------------------------------------------------------------
# Marks (same logic as the local web workbench, re-implemented because web.py needs FastAPI)
# --------------------------------------------------------------------------
def _op_code(op: dict) -> str:
    if op["tag"] == "lacuna":
        return "l"
    if op.get("variant_kind") == "taboo":
        return "t"
    if op.get("variant_kind") == "orthographic":
        return "o"
    return "s"


def _inline_marks(other_text: str, ops: list[dict]) -> list[tuple[str, str]]:
    prepared = align.prepare_for_diff(other_text)
    codes = ["."] * len(prepared)
    for o in ops:
        if o["tag"] in ("replace", "insert", "lacuna"):
            for i in range(o["other_pos"], min(len(prepared), o["other_pos"] + len(o["other"]))):
                codes[i] = _op_code(o)
    return list(zip(prepared, codes))


def _clause_native_marks(entries: list[dict] | None) -> list[tuple[str, str]] | None:
    """Marks computed per clause in the witness's own clause order (None when there is no usable alignment)."""
    entries = entries or []
    if any(e.get("other_index") is not None for e in entries):
        own = sorted((e for e in entries if e.get("other_index") is not None), key=lambda e: e["other_index"])
    else:  # unpunctuated witness: clauses are projected onto the base grid, already in base order
        own = [e for e in entries if e.get("other_text")]
    if not own:
        return None
    return [m for e in own for m in _inline_marks(e["other_text"], e["ops"])]


def _witness_marks(base_text: str, text: str, entries: list[dict] | None) -> list[tuple[str, str]]:
    prepared = align.prepare_for_diff(text)
    marks = _clause_native_marks(entries)
    if marks is not None and "".join(c for c, _ in marks) == prepared:
        return marks
    return _inline_marks(text, align.diff_texts(base_text, text))


def _runs(marks: list[tuple[str, str]]) -> list[str]:
    """Run-length form: each run is one mark code ('.', t, o, s, l) followed by its characters."""
    out: list[str] = []
    cur_code, cur = None, ""
    for ch, code in marks:
        if code != cur_code and cur:
            out.append(cur_code + cur)
            cur = ""
        cur_code = code
        cur += ch
    if cur:
        out.append(cur_code + cur)
    return out


def _lean_op(o: dict) -> dict:
    d = {"tag": o["tag"], "base": o["base"], "other": o["other"], "pos": o["other_pos"]}
    if o.get("variant_kind"):
        d["variant_kind"] = o["variant_kind"]
    if o.get("explanation"):
        d["note"] = o["explanation"]
    return d


def _lean_cell(e: dict) -> dict:
    d = {"status": e["status"], "other_index": e["other_index"], "other_text": e["other_text"]}
    if e["ops"]:
        d["ops"] = [_lean_op(o) for o in e["ops"]]
    for k in ("n_taboo", "n_orthographic", "n_substantive", "n_lacuna"):
        if e[k]:
            d[k] = e[k]
    return d


# --------------------------------------------------------------------------
# Bundle
# --------------------------------------------------------------------------
def _glossed_readings(jsonl: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not jsonl.exists():
        return out
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("glossed_reading"):
            out[r["id"]] = r["glossed_reading"]
    return out


def _build_from_db(db: Path, witnesses_jsonl: Path) -> dict:
    glossed = _glossed_readings(witnesses_jsonl)
    conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
    try:
        wrows = conn.execute(
            "SELECT id, witness_id, witness_name, era, received_chapter, witness_order, section, bundle, "
            "chapter_title, lacuna_count, diplomatic_raw, clean_text FROM witness_chapters "
            "ORDER BY received_chapter, witness_id, witness_order, id").fetchall()
        crows = conn.execute(
            "SELECT tradition_id, received_chapter, clause_index, anchor_quote, commentary_text FROM commentaries "
            "ORDER BY tradition_id, received_chapter, commentary_id").fetchall()
        clrows = conn.execute(
            "SELECT chapter, clause_index, wangbi_text, heshanggong_text, fuyi_text FROM canonical_clauses "
            "ORDER BY chapter, clause_index").fetchall()
        srows = conn.execute("SELECT source_id, page_title, revid, url, license FROM sources "
                             "ORDER BY source_id").fetchall()
    finally:
        conn.close()

    witness_names = {}
    chapters: list[dict] = [{"n": n, "w": {}, "c": {}, "ddj": []} for n in range(1, 82)]
    texts: list[dict[str, str]] = [{} for _ in range(81)]
    wit_stats = {w: {"rows": 0, "chapters": set(), "lacunae": 0} for w in build_db.WITNESS_ORDER}
    for rid, wid, wname, era, ch, order, section, bundle, title, lac, raw, clean in wrows:
        witness_names[wid] = (wname, era)
        seg = {"order": order, "section": section, "text": clean}
        if bundle:
            seg["bundle"] = bundle
        if title:
            seg["title"] = title
        if lac:
            seg["lacuna"] = lac
        if wid in _MANUSCRIPTS:
            seg["raw"] = raw
        if rid in glossed:
            seg["glossed"] = glossed[rid]
        chapters[ch - 1]["w"].setdefault(wid, []).append(seg)
        texts[ch - 1][wid] = texts[ch - 1].get(wid, "") + clean
        st = wit_stats[wid]
        st["rows"] += 1
        st["chapters"].add(ch)
        st["lacunae"] += lac

    com_stats = {t: {"rows": 0, "chapters": set(), "chars": 0} for t in build_db.TRADITION_ORDER}
    for tid, ch, clause, anchor, text in crows:
        entry = {"text": text}
        if clause is not None:
            entry["clause"] = clause
        if anchor:
            entry["lemma"] = anchor
        chapters[ch - 1]["c"].setdefault(tid, []).append(entry)
        st = com_stats[tid]
        st["rows"] += 1
        st["chapters"].add(ch)
        st["chars"] += len(text)

    for ch, idx, wb, hsg, fy in clrows:
        chapters[ch - 1]["ddj"].append([idx, wb or "", hsg or "", fy or ""])

    # clause-aligned diff (the spec'd engine: clause_diff_chapter + clause_alignment_rows)
    for n in range(1, 82):
        res = align.clause_diff_chapter(n, db)
        rows = align.clause_alignment_rows(res)
        ch = chapters[n - 1]
        ch["rows"] = [
            {"base_index": r["base_index"], "clause_id": r["clause_id"], "base_text": r["base_text"],
             "cells": {wid: _lean_cell(e) for wid, e in sorted(r["cells"].items()) if e is not None}}
            for r in rows
        ]
        base_text = texts[n - 1]["wangbi"]
        for wid, segs in sorted(ch["w"].items()):
            if wid == "wangbi":
                marks = [(c, ".") for c in align.prepare_for_diff(texts[n - 1][wid])]
            else:
                marks = _witness_marks(base_text, texts[n - 1][wid], res["witnesses"].get(wid))
            pos = 0
            for seg in segs:
                k = len(align.prepare_for_diff(seg["text"]))
                seg["runs"] = _runs(marks[pos:pos + k])
                pos += k

    variants = sorted([a, b, kind, why] for (a, b), (kind, why) in align.KNOWN_VARIANTS.items())
    witnesses_meta = [{
        "id": wid, "name": witness_names[wid][0], "era": witness_names[wid][1],
        "rows": wit_stats[wid]["rows"], "chapters": sorted(wit_stats[wid]["chapters"]),
        "lacunae": wit_stats[wid]["lacunae"],
    } for wid in build_db.WITNESS_ORDER]
    traditions_meta = []
    for tid in build_db.TRADITION_ORDER:
        author, era, school, work = S.TRADITIONS[tid]
        traditions_meta.append({
            "id": tid, "author": author, "era": era, "school": school, "work": work,
            "rows": com_stats[tid]["rows"], "chapters": sorted(com_stats[tid]["chapters"]),
            "chars": com_stats[tid]["chars"],
        })
    return {
        "bundle_version": BUNDLE_VERSION,
        "meta": {
            "n_chapters": 81,
            "witness_rows": len(wrows),
            "commentary_rows": len(crows),
            "clauses": len(clrows),
            "license": S.LICENSE,
            "sources": [{"id": a, "title": b, "revid": c, "url": d} for a, b, c, d, _ in srows],
            "links": {"github": GITHUB_URL, "dataset": DATASET_URL, "reranker": RERANKER_URL,
                      "rft": RFT_URL, "space": SPACE_URL},
        },
        "witnesses": witnesses_meta,
        "traditions": traditions_meta,
        "known_variants": variants,
        "loose": dict(sorted(verifier._LOOSE.items())),
        "lexicon": [[k, e.split("|"), c.split(",")] for k, e, c in lexicon._RAW],
        "chapters": chapters,
    }


def build_static_bundle(db_path: str | Path | None = None) -> dict:
    """The ``corpus.json`` payload. With no ``db_path`` the default ``daodejing.sqlite`` is used; when it has not
    been built yet it is built (by ``build_db.build``) in a throw-away directory so ``data/processed`` is never
    modified."""
    if db_path is not None:
        db = Path(db_path)
        if not db.exists():
            raise FileNotFoundError(f"corpus database not found: {db}")
        jsonl = db.with_name("witnesses.jsonl")
        if not jsonl.exists():
            jsonl = build_db.OUT_DIR / "witnesses.jsonl"
        return _build_from_db(db, jsonl)
    if align.DEFAULT_DB.exists():
        return _build_from_db(align.DEFAULT_DB, build_db.OUT_DIR / "witnesses.jsonl")
    with tempfile.TemporaryDirectory(prefix="ddj_static_") as tmp:
        build_db.build(build_db.RAW_DIR, Path(tmp))
        return _build_from_db(Path(tmp) / "daodejing.sqlite", Path(tmp) / "witnesses.jsonl")


def bundle_json(bundle: dict) -> str:
    return json.dumps(bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


# --------------------------------------------------------------------------
# README.md of the Space
# --------------------------------------------------------------------------
def render_space_readme() -> str:
    return f"""---
title: Daodejing Stratified Philology Workbench
emoji: 📜
colorFrom: yellow
colorTo: gray
sdk: static
app_file: index.html
license: mit
short_description: 6 witnesses, 5 era commentaries, clause diff & citation verifier
---

# Daodejing Stratified Philology Workbench

A read-only, zero-server edition of [daodejing-workbench]({GITHUB_URL}) that runs entirely in your browser
(Hugging Face Static Space: no cold start, no backend, no external requests).

* **6 aligned witnesses** for all 81 chapters: Guodian bamboo slips, Mawangdui silk A and B (in their original
  *De-Dao* order), Wang Bi, Heshang Gong and Fu Yi, with lacunae, Han naming taboos and the clause-aligned diff
  (reordered clauses are traced, e.g. Guodian Ch. 19).
* **5 era-stratified commentaries**: Han Feizi, Heshang Gong, Xiang'er, Wang Bi and Su Zhe.
* **Deterministic citation verifier** in JavaScript with exact parity to `verifier.py`: paste
  `[W:mawangdui_a:ch1 "..."]`, `[C:wangbi:ch31 "..."]` or `[DDJ:01:03 "..."]` citations and each one is checked
  against the corpus (graph mismatches, taboo variants, non-extant chapters, uncited quotations).
* **Bilingual search** (English concepts and Classical Chinese) across every witness and commentary.

Source texts are public-domain works as hosted on Chinese Wikisource (CC BY-SA 4.0).

## Links

* Code and benchmark: [{GITHUB_URL}]({GITHUB_URL})
* Dataset: [{DATASET_URL}]({DATASET_URL})
* Retrieval reranker LoRA: [{RERANKER_URL}]({RERANKER_URL})
* Citation RFT MLX LoRA: [{RFT_URL}]({RFT_URL})

Regenerate this Space with `python -m ddj_workbench.cli export-static --out <dir>`.
"""


# --------------------------------------------------------------------------
# index.html
# --------------------------------------------------------------------------
_CSS = r"""
:root{--paper:#faf7f0;--card:#fffdf8;--ink:#2b2620;--muted:#6b6358;--rule:#d9cfba;--accent:#8b3a2b;
--taboo:#b45309;--ortho:#475569;--subst:#b3262e;--lac:#9ca3af;--reord:#4b3b8f;--ok:#2f6b3a;--bad:#a1232a}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--paper);color:var(--ink);overflow-x:hidden;
font:17px/1.65 "Songti SC","Noto Serif CJK TC","PMingLiU",Georgia,serif}
a{color:var(--accent)}
header.top{background:var(--ink);color:var(--paper);padding:.7rem 1.2rem;display:flex;gap:.4rem 1.4rem;align-items:baseline;flex-wrap:wrap}
header.top .brand{font-weight:700;font-size:1.1rem}
header.top a{color:var(--paper);text-decoration:none;border-bottom:1px solid transparent}
header.top a:hover,header.top a.active{border-color:var(--paper)}
main{max-width:1240px;margin:0 auto;padding:1rem 1.2rem 3rem;min-width:0}
h1{font-size:1.7rem;margin:.6rem 0 .3rem}
h2{border-bottom:1px solid var(--rule);padding-bottom:.2rem;margin-top:1.8rem;font-size:1.3rem}
h3{font-size:1.05rem;margin:.2rem 0}
.card{background:var(--card);border:1px solid var(--rule);border-radius:6px;padding:.8rem 1rem;margin:.8rem 0}
.muted{color:var(--muted)}
.small{font-size:.88rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:.8rem}
.showcase{display:flex;flex-direction:column;gap:.4rem;margin:0}
.showcase p{margin:0;font-size:.93rem;color:var(--muted)}
.showcase .num{font:700 .8rem system-ui,sans-serif;color:var(--accent);letter-spacing:.04em;text-transform:uppercase}
button,.btn{font:inherit;font-size:.95rem;background:var(--accent);color:#fff;border:0;border-radius:4px;padding:.4rem .9rem;cursor:pointer;text-decoration:none;display:inline-block}
button.secondary,.btn.secondary{background:#fff;color:var(--accent);border:1px solid var(--accent)}
button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible,textarea:focus-visible{outline:2px solid var(--taboo);outline-offset:2px}
input[type=text],input[type=search],select,textarea{font:inherit;padding:.4rem .5rem;border:1px solid var(--rule);background:#fff;border-radius:4px;max-width:100%}
textarea{width:100%;min-height:7.5rem;font-family:"Songti SC","Noto Serif CJK TC","PMingLiU",Georgia,serif}
label{font-size:.92rem;color:var(--muted)}
.row{display:flex;gap:.6rem;align-items:center;flex-wrap:wrap}
.badge,.pill{display:inline-block;padding:.08rem .55rem;border-radius:999px;font:600 .78rem/1.5 system-ui,sans-serif;color:#fff;vertical-align:middle;white-space:nowrap}
.badge.ok{background:var(--ok)}.badge.bad{background:var(--bad)}.badge.n{background:#6b5f4b}
.badge.taboo{background:var(--taboo)}.badge.orthographic{background:var(--ortho)}.badge.substantive{background:var(--subst)}
.badge.lacuna{background:var(--lac);color:#1f2933}.badge.reordered,.pill.reordered{background:var(--reord)}
.pill.divergent{background:#8a5a2b}.pill.absent,.pill.extra{background:#6b5f4b}
.mk-t{background:#f6d9ae;border-bottom:2px solid var(--taboo)}
.mk-o{background:#dde3ea;border-bottom:2px solid var(--ortho)}
.mk-s{background:#f4cfd1;border-bottom:2px solid var(--subst)}
.mk-l{background:#e5e7eb;color:#4b5563}
.legend{display:flex;gap:.4rem;flex-wrap:wrap;margin:.4rem 0}
.tablewrap{overflow-x:auto;max-width:100%;border:1px solid var(--rule);border-radius:6px;background:var(--card)}
table{border-collapse:collapse;width:100%}
th,td{border:1px solid var(--rule);padding:.3rem .5rem;text-align:left;vertical-align:top;font-size:.95rem}
th{background:#f1ead9;font-weight:600}
table.clauses td.txt{min-width:9rem;overflow-wrap:anywhere}
table.clauses td.cid{font-size:.78rem;color:var(--muted);white-space:nowrap}
table.clauses td.base{min-width:8rem}
.wit{display:grid;grid-template-columns:minmax(0,15rem) minmax(0,1fr);gap:.4rem .8rem;padding:.6rem 0;border-bottom:1px dotted var(--rule)}
.wit .txt{overflow-wrap:anywhere;min-width:0}
.wit .seg{margin:.15rem 0}
sup.slip{font:600 .65rem system-ui,sans-serif;color:var(--accent);margin:0 1px}
nav.chapters{display:flex;flex-wrap:wrap;gap:2px;margin:.6rem 0}
nav.chapters a{min-width:2rem;text-align:center;padding:.05rem .3rem;border:1px solid var(--rule);border-radius:3px;text-decoration:none;font-size:.85rem;background:var(--card)}
nav.chapters a.active{background:var(--ink);color:var(--paper);border-color:var(--ink);font-weight:700}
.era{border-left:4px solid var(--accent);padding-left:.8rem;margin:1rem 0}
.era .c{margin:.5rem 0;overflow-wrap:anywhere}
.lemma{color:var(--muted);font-size:.9rem}
.verdict{border:1px solid var(--rule);border-left-width:5px;border-radius:4px;padding:.5rem .8rem;margin:.5rem 0;background:var(--card);overflow-wrap:anywhere}
.verdict.ok{border-left-color:var(--ok);background:#eef6ea}.verdict.bad{border-left-color:var(--bad);background:#fbebea}
.verdict code{font-family:ui-monospace,Consolas,monospace;font-size:.88rem;background:rgba(0,0,0,.05);padding:0 .25rem;border-radius:3px}
.annot{white-space:pre-wrap;overflow-wrap:anywhere;padding:.5rem .7rem;background:var(--card);border:1px solid var(--rule);border-radius:4px}
.cite.ok{background:#dfeedb;border-bottom:2px solid var(--ok)}.cite.bad{background:#f4d4d3;border-bottom:2px solid var(--bad)}
.hit{background:#fde68a}
.result{border-bottom:1px dotted var(--rule);padding:.5rem 0;overflow-wrap:anywhere}
.result code{font-family:ui-monospace,Consolas,monospace;font-size:.82rem}
.chips{display:flex;gap:.5rem;flex-wrap:wrap;margin:.4rem 0}
.chip{background:var(--card);border:1px solid var(--rule);border-radius:999px;padding:.1rem .7rem;font-size:.88rem}
.stat b{display:block;font-size:1.5rem;color:var(--accent)}
.err{border-left:5px solid var(--bad);background:#fbebea;padding:.7rem 1rem;border-radius:4px}
footer{margin-top:2rem;padding-top:.8rem;border-top:1px solid var(--rule);font-size:.88rem;color:var(--muted)}
@media(max-width:820px){.wit{grid-template-columns:minmax(0,1fr)}main{padding:.8rem .8rem 3rem}h1{font-size:1.45rem}}
"""

_BODY = r"""
<header class="top"><span class="brand">&#x9053;&#x5FB7;&#x7D93; Daodejing Workbench</span>
<nav id="topnav" aria-label="Main"><a href="#home" data-r="home">Home &amp; Verifier</a> &nbsp;
<a href="#chapter/1" data-r="chapter">Chapters</a> &nbsp;
<a href="#search" data-r="search">Search</a> &nbsp;
<a href="#about" data-r="about">Corpus &amp; Results</a></nav>
<span class="badge n">Read-only static edition</span></header>
<main id="app"><p id="loading" class="muted" role="status">Loading corpus&hellip;</p></main>
<noscript><main><div class="err">This page needs JavaScript: the verifier, search and chapter views all run in your browser.</div></main></noscript>
"""

_JS = r"""
"use strict";
(function () {
const G = typeof window !== "undefined" ? window : globalThis;
const LINKS = {
  github: "https://github.com/whitesm2000/daodejing-workbench",
  dataset: "https://huggingface.co/datasets/whitesm2000/daodejing-stratified-philology",
  reranker: "https://huggingface.co/whitesm2000/daodejing-qwen3-reranker-0.6b-lora",
  rft: "https://huggingface.co/whitesm2000/daodejing-qwen3-4b-citation-rft-mlx",
  space: "https://huggingface.co/spaces/whitesm2000/daodejing-workbench"
};

// ---------------------------------------------------------------- corpus state
const S = { corpus: null, w: null, c: null, ddj: null, loose: null, known: null, wIds: [], cIds: [],
            wChapters: {}, cChapters: {}, wName: {}, tName: {}, tMeta: {} };

function setCorpus(corpus) {
  S.corpus = corpus;
  S.loose = new Map(Object.entries(corpus.loose));
  S.known = new Map();
  for (const [a, b, kind, why] of corpus.known_variants) S.known.set(a + "\u0000" + b, [kind, why]);
  S.w = new Map(); S.c = new Map(); S.ddj = new Map();
  S.wChapters = Object.create(null); S.cChapters = Object.create(null);
  for (const wm of corpus.witnesses) { S.wName[wm.id] = wm.name; S.wChapters[wm.id] = wm.chapters; }
  for (const tm of corpus.traditions) { S.tMeta[tm.id] = tm; S.tName[tm.id] = tm.author + " " + tm.work; S.cChapters[tm.id] = tm.chapters; }
  S.wIds = Object.keys(S.wChapters).sort();
  S.cIds = Object.keys(S.cChapters).sort();
  for (const ch of corpus.chapters) {
    for (const [wid, segs] of Object.entries(ch.w)) S.w.set(wid + ":" + ch.n, segs);
    for (const [tid, rows] of Object.entries(ch.c)) S.c.set(tid + ":" + ch.n, rows);
    for (const r of ch.ddj) {
      S.ddj.set("DDJ:" + String(ch.n).padStart(2, "0") + ":" + String(r[0]).padStart(2, "0"), r);
    }
  }
}

// ---------------------------------------------------------------- text helpers (parity with verifier.py)
const ALNUM = /[\p{L}\p{N}]/u;
function squash(s) {
  let o = "";
  for (const ch of s) if (ALNUM.test(ch) || ch === "\u25a1" || ch === "\u25cb") o += ch;
  return o.toLowerCase();
}
function loosen(s) {
  let o = "";
  for (const ch of s) { const r = S.loose.get(ch); o += r === undefined ? ch : r; }
  return o;
}
function isCjk(ch) {
  const cp = ch.codePointAt(0);
  return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x20000 && cp <= 0x2FA1F) ||
         (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0xE000 && cp <= 0xF8FF);
}
function cjkCount(s) { let n = 0; for (const ch of s) if (isCjk(ch)) n++; return n; }
function prepared(s) { let o = ""; for (const ch of s) if (isCjk(ch) || ch === "\u25a1" || ch === "\u25cb") o += ch; return o; }
const PAREN_RE = /[\uff08(][^\uff09)]*[\uff09)]|\u3008[^\u3009]*\u3009/g;
function compress(nums) {
  const a = Array.from(new Set(nums)).sort((x, y) => x - y), out = [];
  let i = 0;
  while (i < a.length) {
    let j = i;
    while (j + 1 < a.length && a[j + 1] === a[j] + 1) j++;
    out.push(i === j ? String(a[i]) : a[i] + "-" + a[j]);
    i = j + 1;
  }
  return out.join(", ");
}
function classifyPair(base, other) { return S.known.get(base + "\u0000" + other) || null; }

// ---------------------------------------------------------------- citation grammar
const QUOTE = String.raw`\s*(?:"(?<q1>.*?)"|\u201c(?<q2>.*?)\u201d|\u300c(?<q3>.*?)\u300d|\u300e(?<q4>.*?)\u300f)\s*\]`;
const CITATION_SRC = String.raw`\[\s*(?:(?<k1>[WC])\s*:\s*(?<id1>[A-Za-z0-9_\-]+)\s*:\s*ch\.?\s*(?<n1>\d+)` +
  String.raw`|(?<k2>DDJ)\s*:\s*(?<ch2>\d+)\s*:\s*(?<cl2>\d+)` +
  String.raw`|(?<k3>S)\s*:\s*(?<id3>[^\s:\]"\u201c\u300c\u300e]+)\s*:\s*p\.?\s*(?<n3>\d+))` + QUOTE;
const MALFORMED_SRC = String.raw`\[\s*(?:W|C|DDJ|S)\s*:[^\[\]]*\]`;
const QUOTED_SPANS = [/\u300c(.*?)\u300d/gs, /\u300e(.*?)\u300f/gs, /\u201c(.*?)\u201d/gs, /"(.*?)"/gs];
const UNCITED_MIN_CJK = 4, UNCITED_WINDOW = 40;

function parseCitations(text) {
  const cites = [];
  for (const m of text.matchAll(new RegExp(CITATION_SRC, "gis"))) {
    const g = m.groups;
    let quote = "";
    for (const k of ["q1", "q2", "q3", "q4"]) if (g[k] !== undefined) { quote = g[k]; break; }
    let kind, target, chapter = null, page = null;
    if (g.k1) { kind = g.k1.toUpperCase(); target = g.id1.toLowerCase(); chapter = parseInt(g.n1, 10); }
    else if (g.k2) {
      kind = "DDJ"; chapter = parseInt(g.ch2, 10);
      target = "DDJ:" + String(chapter).padStart(2, "0") + ":" + String(parseInt(g.cl2, 10)).padStart(2, "0");
    } else { kind = "S"; target = g.id3; page = parseInt(g.n3, 10); }
    cites.push({ kind, target, chapter, page, quote, raw: m[0], start: m.index, end: m.index + m[0].length });
  }
  const bad = [];
  for (const m of text.matchAll(new RegExp(MALFORMED_SRC, "gi"))) {
    const s = m.index, e = m.index + m[0].length;
    if (!cites.some(c => c.start <= s && e <= c.end)) bad.push({ start: s, end: e, raw: m[0] });
  }
  return { cites, bad };
}

// ---------------------------------------------------------------- candidate texts
function witnessCandidates(wid, ch) {
  const segs = S.w.get(wid + ":" + ch) || [];
  const out = segs.map(s => ["clean_text", s.text]);
  if (wid === "guodian" || wid === "mawangdui_a" || wid === "mawangdui_b") {
    for (const s of segs) out.push(["diplomatic_raw", (s.raw || "").replace(PAREN_RE, "")]);
  }
  return out;
}
function commentaryCandidates(tid, ch) {
  const rows = S.c.get(tid + ":" + ch) || [], out = rows.map(r => ["commentary_text", r.text]);
  for (const r of rows) if (r.lemma) for (const part of r.lemma.split("\uff5c")) out.push(["anchor_quote", part]);
  return out;
}
function clauseCandidates(id) {
  const r = S.ddj.get(id);
  if (!r) return null;
  const names = ["wangbi_text", "heshanggong_text", "fuyi_text"], out = [];
  for (let i = 0; i < 3; i++) if (r[i + 1]) out.push([names[i], r[i + 1]]);
  return out;
}

function matchQuote(quote, cands) {
  const q = squash(quote);
  const sq = cands.map(([f, t]) => [f, squash(t)]);
  for (const [f, t] of sq) if (q && t.includes(q)) return { outcome: "exact", field: f, detail: null, diffs: [] };
  const ql = loosen(q);
  for (const [f, t] of sq) {
    const tl = loosen(t);
    const i = ql ? tl.indexOf(ql) : -1;
    if (i >= 0) {
      const cpi = Array.from(tl.slice(0, i)).length, qa = Array.from(q);
      const seg = Array.from(t).slice(cpi, cpi + qa.length), diffs = [];
      for (let k = 0; k < Math.min(seg.length, qa.length); k++) {
        const exp = seg[k], got = qa[k];
        if (exp !== got) {
          const info = classifyPair(exp, got) || classifyPair(got, exp);
          diffs.push({ index: k, expected: exp, got, variant_kind: info ? info[0] : null, explanation: info ? info[1] : null });
        }
      }
      let detail = diffs.map(d => "expected " + d.expected + ", got " + d.got).join("; ") + " (target reads " + seg.join("") + ")";
      const kinds = Array.from(new Set(diffs.filter(d => d.variant_kind).map(d => d.variant_kind))).sort();
      if (kinds.length) detail += " [" + kinds.join(", ") + " variant]";
      return { outcome: "graph_mismatch", field: f, detail, diffs };
    }
  }
  return { outcome: "quote_not_found", field: null, detail: null, diffs: [] };
}

function verifyCitation(c) {
  const res = { raw: c.raw, kind: c.kind, target: c.target, chapter: c.chapter, page: c.page, quote: c.quote,
                status: "failed", reason: null, match_kind: null, matched_field: null, detail: null, diffs: [],
                span: [c.start, c.end] };
  const fail = (reason, detail) => { res.reason = reason; res.detail = detail === undefined ? null : detail; return res; };
  if (!squash(c.quote)) return fail("empty_quote", "the quoted text is empty");
  let cands;
  if (c.kind === "W") {
    if (!S.wChapters[c.target]) return fail("unknown_target", "unknown witness '" + c.target + "'; known: " + S.wIds.join(", "));
    if (!S.wChapters[c.target].includes(c.chapter))
      return fail("chapter_not_extant", "witness " + c.target + " has no chapter " + c.chapter + "; extant chapters: " + compress(S.wChapters[c.target]));
    cands = witnessCandidates(c.target, c.chapter);
  } else if (c.kind === "C") {
    if (!S.cChapters[c.target]) return fail("unknown_target", "unknown commentary tradition '" + c.target + "'; known: " + S.cIds.join(", "));
    if (!S.cChapters[c.target].includes(c.chapter))
      return fail("chapter_not_extant", "commentary tradition " + c.target + " has no comment on chapter " + c.chapter + "; extant chapters: " + compress(S.cChapters[c.target]));
    cands = commentaryCandidates(c.target, c.chapter);
  } else if (c.kind === "DDJ") {
    cands = clauseCandidates(c.target);
    if (cands === null) return fail("unknown_target", "no canonical clause " + c.target);
  } else {
    return fail("unknown_target", "no secondary library is configured");
  }
  const m = matchQuote(c.quote, cands);
  if (m.outcome === "exact") { res.status = "verified"; res.match_kind = "exact"; res.matched_field = m.field; return res; }
  if (m.outcome === "graph_mismatch") { res.matched_field = m.field; res.diffs = m.diffs; return fail("graph_mismatch", m.detail); }
  return fail("quote_not_found", "the quotation does not occur in the cited text");
}

function findUncited(text, cites, bad, okSpans) {
  const spansIn = cites.map(c => [c.start, c.end]).concat(bad.map(b => [b.start, b.end]));
  // masking works on UTF-16 units, the same units every regex index below uses
  const units = text.split("");
  for (const [s, e] of spansIn) for (let i = s; i < e; i++) units[i] = "\u0000";
  const outside = units.join("");
  let spans = [];
  for (const rx0 of QUOTED_SPANS) {
    const rx = new RegExp(rx0.source, rx0.flags);
    for (const m of outside.matchAll(rx)) {
      const inner = m[1].split("\u0000").join("");
      if (cjkCount(inner) >= UNCITED_MIN_CJK) spans.push({ s: m.index, e: m.index + m[0].length, inner });
    }
  }
  spans = spans.filter(s => !spans.some(o => o !== s && o.s <= s.s && s.e <= o.e && (o.s !== s.s || o.e !== s.e)));
  const seen = new Set(), uniq = [];
  for (const s of spans) { const k = s.s + "|" + s.e + "|" + s.inner; if (!seen.has(k)) { seen.add(k); uniq.push(s); } }
  uniq.sort((a, b) => a.s - b.s || a.e - b.e || (a.inner < b.inner ? -1 : a.inner > b.inner ? 1 : 0));
  const out = [];
  for (const sp of uniq) {
    const qs = squash(sp.inner);
    let covered = false;
    for (const c of cites) {
      if (okSpans && !okSpans.has(c.start + "," + c.end)) continue;
      const near = (c.start - sp.e >= 0 && c.start - sp.e <= UNCITED_WINDOW) || (sp.s - c.end >= 0 && sp.s - c.end <= UNCITED_WINDOW);
      if (!near) continue;
      const cq = squash(c.quote);
      if (cq && qs && cq.includes(qs)) { covered = true; break; }
    }
    if (!covered) out.push({ text: sp.inner, start: sp.s, end: sp.e });
  }
  return out;
}

function verify(text, strict) {
  if (strict === undefined) strict = true;
  const { cites, bad } = parseCitations(text);
  const results = cites.map(verifyCitation);
  for (const b of bad) results.push({ raw: b.raw, kind: "?", target: "?", chapter: null, page: null, quote: "", status: "failed",
    reason: "malformed_citation", match_kind: null, matched_field: null,
    detail: "bracket does not follow [W:id:chN \"..\"], [C:id:chN \"..\"], [DDJ:NN:CC \"..\"] or [S:doc:pN \"..\"]", diffs: [], span: [b.start, b.end] });
  results.sort((a, b) => a.span[0] - b.span[0] || a.span[1] - b.span[1]);
  const ok = new Set(results.filter(r => r.status === "verified").map(r => r.span[0] + "," + r.span[1]));
  const uncited = findUncited(text, cites, bad, ok);
  const nFailed = results.filter(r => r.status !== "verified").length;
  return { passed: nFailed === 0 && (!strict || uncited.length === 0), strict, citations: results, uncited_quotes: uncited,
           n_citations: results.length, n_verified: results.length - nFailed, n_failed: nFailed };
}

// ---------------------------------------------------------------- DOM helpers (textContent only)
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  if (attrs) for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.appendChild(typeof kid === "string" || typeof kid === "number" ? document.createTextNode(String(kid)) : kid);
  }
  return el;
}
const badge = (cls, text) => h("span", { class: "badge " + cls }, text);
function ext(href, text) { return h("a", { href, target: "_blank", rel: "noopener noreferrer" }, text); }

const MARK_CLASS = { t: "mk-t", o: "mk-o", s: "mk-s", l: "mk-l" };
function renderRuns(runs) {
  const frag = document.createDocumentFragment();
  for (const r of runs) {
    const code = r[0], txt = r.slice(1);
    frag.appendChild(MARK_CLASS[code] ? h("span", { class: MARK_CLASS[code] }, txt) : document.createTextNode(txt));
  }
  return frag;
}
function renderCell(cell) {
  const chars = Array.from(prepared(cell.other_text || "")), cls = new Array(chars.length).fill("");
  for (const o of cell.ops || []) {
    if (o.tag === "replace" || o.tag === "insert" || o.tag === "lacuna") {
      const code = o.tag === "lacuna" ? "mk-l" : o.variant_kind === "taboo" ? "mk-t" : o.variant_kind === "orthographic" ? "mk-o" : "mk-s";
      const n = Array.from(o.other).length;
      for (let i = o.pos; i < Math.min(chars.length, o.pos + n); i++) cls[i] = code;
    }
  }
  const frag = document.createDocumentFragment();
  let i = 0;
  while (i < chars.length) {
    let j = i, buf = "";
    while (j < chars.length && cls[j] === cls[i]) buf += chars[j++];
    frag.appendChild(cls[i] ? h("span", { class: cls[i] }, buf) : document.createTextNode(buf));
    i = j;
  }
  return frag;
}
function slipText(raw) {
  const frag = document.createDocumentFragment();
  for (const part of raw.split(/(\d+)/)) {
    if (/^\d+$/.test(part)) frag.appendChild(h("sup", { class: "slip", title: "bamboo slip " + part }, part));
    else if (part) frag.appendChild(document.createTextNode(part));
  }
  return frag;
}

const legend = () => h("div", { class: "legend" }, badge("taboo", "Han taboo"), badge("orthographic", "orthographic"),
  badge("substantive", "substantive"), badge("lacuna", "lacuna"), badge("reordered", "reordered \u2190 #N"));

// ---------------------------------------------------------------- views
const app = () => document.getElementById("app");
let pendingScroll = null;
function mount(nodes) {
  const root = app(); root.textContent = "";
  for (const n of [].concat(nodes)) root.appendChild(n);
  window.scrollTo(0, 0);
  if (pendingScroll) { const el = document.getElementById(pendingScroll); pendingScroll = null; if (el) el.scrollIntoView(); }
}

const SHOWCASE = [
  { n: "1", title: "Han taboo caught (Ch. 1)", cls: "taboo",
    text: "Mawangdui A writes \u6046 where every received text writes \u5E38. Quote the received form and the verifier names the exact graphs.",
    action: "Run in verifier", run: true,
    input: '[W:mawangdui_a:ch1 "\u975E\u5E38\u9053"]\n[W:mawangdui_a:ch1 "\u975E\u6046\u9053"]' },
  { n: "2", title: "Guodian clause reordering (Ch. 19)", text: "Guodian reads \u7D55\u77E5\u68C4\u8FAF where Wang Bi has \u7D55\u8056\u68C4\u667A, and moves \u7D55\u5DE7\u68C4\u5229: the clause diff traces each clause to its position.",
    action: "Open clause diff", route: "chapter/19/clauses" },
  { n: "3", title: "Non-extant scope guard (Ch. 31)", text: "Guodian has no Ch. 1 and Wang Bi's commentary skips Ch. 31: the verifier answers with the exact extant scope instead of guessing.",
    action: "Run in verifier", run: true,
    input: '[W:guodian:ch1 "\u9053\u53EF\u9053"]\n[C:wangbi:ch31 "\u592B\u4F73\u5175\u8005"]' },
  { n: "4", title: "Five-era commentary timeline (Ch. 38)", text: "Han Feizi (Jielao, Warring States) \u2192 Heshang Gong \u2192 Wang Bi (Xuanxue) \u2192 Su Zhe (Song), side by side on one chapter.",
    action: "Open timeline", route: "chapter/38/commentary" }
];

let pendingVerify = null;
function renderVerdicts(out, text, strict) {
  out.textContent = "";
  const rep = verify(text, strict);
  out.appendChild(h("div", { class: "verdict " + (rep.passed ? "ok" : "bad"), id: "verify-summary" },
    badge(rep.passed ? "ok" : "bad", rep.passed ? "ALL CITATIONS VERIFIED" : "NOT VERIFIED"), " ",
    rep.n_citations + " citation" + (rep.n_citations === 1 ? "" : "s") + ": " + rep.n_verified + " verified, " + rep.n_failed + " failed" +
    (strict ? "; " + rep.uncited_quotes.length + " uncited quotation" + (rep.uncited_quotes.length === 1 ? "" : "s") : "")));
  if (rep.n_citations === 0 && text.trim()) out.appendChild(h("p", { class: "muted" }, "No bracketed citation was found. Use [W:witness:chN \"quote\"], [C:tradition:chN \"quote\"] or [DDJ:NN:CC \"quote\"]."));
  for (const c of rep.citations) {
    const ok = c.status === "verified";
    const box = h("div", { class: "verdict " + (ok ? "ok" : "bad"), "data-status": c.status, "data-reason": c.reason || "" },
      badge(ok ? "ok" : "bad", ok ? "verified" : "failed"), " ", h("code", null, c.raw));
    if (ok) box.appendChild(h("div", { class: "small muted" }, "exact graph match in " + c.matched_field));
    else {
      box.appendChild(h("div", null, h("b", null, c.reason), c.detail ? ": " + c.detail : ""));
      for (const d of c.diffs) box.appendChild(h("div", { class: "small" },
        "graph " + (d.index + 1) + ": expected ", h("b", null, d.expected), ", got ", h("b", null, d.got), " ",
        d.variant_kind ? badge(d.variant_kind === "taboo" ? "taboo" : "orthographic", d.variant_kind + " variant") : badge("substantive", "not a known variant"),
        d.explanation ? " " + d.explanation : ""));
    }
    out.appendChild(box);
  }
  for (const u of rep.uncited_quotes) out.appendChild(h("div", { class: "verdict bad", "data-reason": "uncited_quote" },
    badge("bad", "uncited quotation"), " ", h("code", null, u.text),
    h("div", { class: "small" }, "uncited Classical Chinese quotation without a matching citation: " + u.text)));
  // annotated text
  const ann = h("div", { class: "annot", id: "verify-annotated", "aria-label": "annotated text" });
  let pos = 0;
  for (const c of rep.citations.slice().sort((a, b) => a.span[0] - b.span[0])) {
    if (c.span[0] < pos) continue;
    ann.appendChild(document.createTextNode(text.slice(pos, c.span[0])));
    const ok = c.status === "verified";
    ann.appendChild(h("span", { class: "cite " + (ok ? "ok" : "bad"), title: ok ? "verified" : c.reason + ": " + (c.detail || "") }, text.slice(c.span[0], c.span[1])));
    pos = c.span[1];
  }
  ann.appendChild(document.createTextNode(text.slice(pos)));
  if (text.trim()) out.appendChild(ann);
  return rep;
}

function viewHome() {
  const c = S.corpus;
  const ta = h("textarea", { id: "verify-input", spellcheck: "false", "aria-label": "Text containing citations to verify",
    placeholder: '[W:wangbi:ch1 "\u9053\u53EF\u9053\u975E\u5E38\u9053"]  [C:wangbi:ch38 "..."]  [DDJ:01:01 "..."]' });
  const strict = h("input", { type: "checkbox", id: "verify-strict", checked: true });
  const out = h("div", { id: "verify-out", "aria-live": "polite" });
  const run = () => renderVerdicts(out, ta.value, strict.checked);
  const cards = SHOWCASE.map(s => {
    const btn = h("button", { type: "button", "data-showcase": s.n }, s.action);
    btn.addEventListener("click", () => {
      if (s.run) { ta.value = s.input; run(); document.getElementById("verifier").scrollIntoView(); }
      else location.hash = "#" + s.route;
    });
    return h("div", { class: "card showcase", id: "showcase-" + s.n },
      h("span", { class: "num" }, "Flagship " + s.n), h("h3", null, s.title), h("p", null, s.text), h("div", null, btn));
  });
  const chips = h("div", { class: "chips" },
    h("span", { class: "chip" }, c.witnesses.length + " witnesses"), h("span", { class: "chip" }, c.traditions.length + " era commentaries"),
    h("span", { class: "chip" }, c.meta.n_chapters + " chapters"), h("span", { class: "chip" }, c.meta.witness_rows + " witness rows"),
    h("span", { class: "chip" }, c.meta.commentary_rows + " commentary rows"));
  const verifierCard = h("section", { class: "card", id: "verifier" },
    h("h2", { style: "margin-top:0" }, "Citation verifier"),
    h("p", { class: "muted small" }, "Deterministic, runs in your browser with the same rules as ", h("code", null, "verifier.py"),
      ": a quote verifies only on an exact graph match (punctuation ignored, lacuna signs kept); a variant-only match is reported as a graph mismatch with the differing graphs."),
    ta,
    h("div", { class: "row", style: "margin-top:.5rem" }, h("button", { type: "button", id: "verify-btn", onclick: run }, "Verify citations"),
      h("label", null, strict, " strict (fail on uncited Classical Chinese quotations)"),
      h("button", { type: "button", class: "secondary", onclick: () => { ta.value = ""; out.textContent = ""; } }, "Clear")),
    out);
  const nav = h("nav", { class: "chapters", "aria-label": "Chapters" });
  for (let n = 1; n <= 81; n++) nav.appendChild(h("a", { href: "#chapter/" + n }, String(n)));
  mount([
    h("h1", null, "Daodejing stratified philology workbench"),
    h("p", { class: "muted" }, "Six aligned witnesses, five era-stratified commentaries, a clause-aligned diff and a deterministic citation verifier. Static, offline-capable and read-only."),
    chips, h("h2", null, "Flagship examples"), h("div", { class: "grid" }, cards), verifierCard,
    h("h2", null, "Browse chapters"), nav, footer()
  ]);
  if (pendingVerify) {
    ta.value = pendingVerify; pendingVerify = null; run();
    const target = document.getElementById("verifier");
    if (target && target.scrollIntoView) target.scrollIntoView();
  }
}

function footer() {
  return h("footer", null, "Texts: public-domain works from Chinese Wikisource (CC BY-SA 4.0). Code: MIT. ",
    ext(LINKS.github, "GitHub"), " \u00b7 ", ext(LINKS.dataset, "Dataset"), " \u00b7 ", ext(LINKS.reranker, "Reranker LoRA"), " \u00b7 ", ext(LINKS.rft, "Citation RFT LoRA"));
}

function viewChapter(n, sub) {
  n = Math.max(1, Math.min(81, n));
  const ch = S.corpus.chapters[n - 1];
  const nav = h("nav", { class: "chapters", "aria-label": "Chapters" });
  if (n > 1) nav.appendChild(h("a", { href: "#chapter/" + (n - 1) }, "\u2190"));
  for (let k = 1; k <= 81; k++) nav.appendChild(h("a", Object.assign({ href: "#chapter/" + k }, k === n ? { class: "active", "aria-current": "page" } : {}), String(k)));
  if (n < 81) nav.appendChild(h("a", { href: "#chapter/" + (n + 1) }, "\u2192"));
  const nodes = [h("h1", null, "Chapter " + n), nav, legend(), h("h2", null, "Witnesses")];

  const wit = h("div", { id: "witnesses" });
  for (const wm of S.corpus.witnesses) {
    const segs = ch.w[wm.id];
    const nameCol = h("div", null, h("b", null, wm.name), h("br"), h("span", { class: "muted small" }, wm.era), h("br"));
    const txt = h("div", { class: "txt" });
    if (!segs) {
      txt.appendChild(h("span", { class: "muted" }, "Not extant: " + wm.name + " has no chapter " + n + ". Extant chapters: " + compress(wm.chapters) + "."));
      wit.appendChild(h("div", { class: "wit", "data-witness": wm.id, "data-extant": "no" }, nameCol, txt));
      continue;
    }
    const lac = segs.reduce((a, s) => a + (s.lacuna || 0), 0);
    if (lac) nameCol.appendChild(badge("lacuna", lac + " lacuna" + (lac === 1 ? "" : "s") + " "));
    if (wm.id === "wangbi") nameCol.appendChild(badge("n", "base"));
    if (wm.id === "mawangdui_a" || wm.id === "mawangdui_b") {
      const o = segs[0];
      nameCol.appendChild(badge("reordered", "De\u2013Dao order"));
      nameCol.appendChild(h("div", { class: "small muted" }, "ch. " + n + " stands at position " + o.order + " of 81 in the manuscript (" + (o.section === "de" ? "De section, written first" : "Dao section, written second") + ")"));
    }
    let mode = "marked";
    const body = h("div", { class: "bodytxt" });
    const draw = () => {
      body.textContent = "";
      for (const s of segs) {
        const row = h("div", { class: "seg" });
        if (s.bundle) row.appendChild(h("span", { class: "muted small" }, "bundle " + s.bundle + "  "));
        if (wm.id === "guodian" && mode === "diplomatic") row.appendChild(slipText(s.raw));
        else if (wm.id === "guodian" && mode === "glossed") row.appendChild(document.createTextNode(s.glossed || s.text));
        else row.appendChild(renderRuns(s.runs));
        body.appendChild(row);
      }
    };
    if (wm.id === "guodian") {
      const sel = h("select", { "aria-label": "Guodian reading", id: "guodian-mode" },
        h("option", { value: "marked" }, "Reading (marked)"), h("option", { value: "diplomatic" }, "Diplomatic (slip numbers)"), h("option", { value: "glossed" }, "Glossed reading"));
      sel.addEventListener("change", () => { mode = sel.value; draw(); });
      nameCol.appendChild(h("div", null, sel));
    }
    draw();
    txt.appendChild(body);
    wit.appendChild(h("div", { class: "wit", "data-witness": wm.id, "data-extant": "yes" }, nameCol, txt));
  }
  nodes.push(wit);

  // clause matrix
  const others = S.corpus.witnesses.filter(w => w.id !== "wangbi" && ch.w[w.id]);
  nodes.push(h("h2", { id: "clause-matrix" }, "Clause-aligned witness diff against Wang Bi"));
  nodes.push(h("p", { class: "muted small" }, "Every Wang Bi clause is matched to its best counterpart in each witness, so a clause a witness moves sits beside its base clause with its position in that witness (reordered \u2190 #N)."));
  const head = h("tr", null, h("th", null, "#"), h("th", null, "Wang Bi (base)"), others.map(w => h("th", null, w.name)));
  const tbl = h("table", { class: "clauses", id: "clause-table" }, head);
  for (const r of ch.rows) {
    const tr = h("tr", null, h("td", { class: "cid" }, r.clause_id || "+"), h("td", { class: "txt base" }, r.base_text));
    for (const w of others) {
      const cell = r.cells[w.id], td = h("td", { class: "txt", "data-witness": w.id });
      if (!cell) td.appendChild(h("span", { class: "muted" }, "\u2014"));
      else {
        if (cell.other_text) td.appendChild(renderCell(cell)); else td.appendChild(h("span", { class: "muted" }, "\u2014"));
        if (cell.status === "reordered" || cell.status === "reordered_divergent") td.appendChild(document.createTextNode(" ")), td.appendChild(h("span", { class: "pill reordered" }, "reordered \u2190 #" + cell.other_index));
        if (cell.status === "divergent" || cell.status === "reordered_divergent") td.appendChild(document.createTextNode(" ")), td.appendChild(h("span", { class: "pill divergent" }, "divergent"));
        if (cell.status === "absent" || cell.status === "extra") td.appendChild(document.createTextNode(" ")), td.appendChild(h("span", { class: "pill " + cell.status }, cell.status));
      }
      tr.appendChild(td);
    }
    tbl.appendChild(tr);
  }
  nodes.push(others.length ? h("div", { class: "tablewrap" }, tbl) : h("p", { class: "muted" }, "No other witness is extant for this chapter."));

  // commentary timeline
  nodes.push(h("h2", { id: "commentary" }, "Commentary timeline"));
  const tl = h("div", { id: "timeline" });
  for (const tm of S.corpus.traditions) {
    const rows = ch.c[tm.id];
    const era = h("div", { class: "era", "data-tradition": tm.id }, h("h3", null, tm.author + " \u00b7 " + tm.work), h("div", { class: "muted small" }, tm.era + " \u00b7 " + tm.school));
    if (!rows) era.appendChild(h("p", { class: "muted" }, "No " + tm.id + " commentary on chapter " + n + " in this corpus (extant chapters: " + compress(tm.chapters) + ")."));
    else for (const r of rows) era.appendChild(h("div", { class: "c" }, r.lemma ? h("div", { class: "lemma" }, "on: " + r.lemma) : null, r.text));
    tl.appendChild(era);
  }
  nodes.push(tl, footer());
  pendingScroll = sub === "clauses" ? "clause-matrix" : sub === "commentary" ? "commentary" : null;
  mount(nodes);
}

// ---------------------------------------------------------------- search
let searchIndex = null;
const CONCEPT_PATTERNS = [];
function conceptPatterns() {
  if (CONCEPT_PATTERNS.length) return CONCEPT_PATTERNS;
  for (const [key, eng, zh] of S.corpus.lexicon) {
    const alts = eng.map(e => { let o = ""; for (const ch of e) o += ch === "-" ? "[\\s\\-]" : ch === " " ? "[\\s\\-]+" : ch.replace(/[.*+?^${}()|[\]\\\/]/g, "\\$&"); return o; })
      .sort((a, b) => b.length - a.length);
    CONCEPT_PATTERNS.push({ key, zh, rx: new RegExp("(?<![a-z'])(?:" + alts.join("|") + ")(?:s|es|ed|d|ing|ly)?(?![a-z])", "g") });
  }
  return CONCEPT_PATTERNS;
}
function expandQuery(query) {
  const q = query.toLowerCase(), out = [], seen = new Set();
  for (const p of conceptPatterns()) {
    let best = null;
    p.rx.lastIndex = 0;
    for (const m of q.matchAll(p.rx)) if (best === null || m[0].split(/\s+/).length > best.split(/\s+/).length) best = m[0];
    if (best === null) continue;
    const mult = best.split(/[\s\-]+/).length > 1 ? 1.25 : 1.0;
    p.zh.forEach((term, i) => {
      const k = p.key + "|" + term;
      if (seen.has(k)) return;
      seen.add(k);
      out.push({ term, weight: Math.round((i === 0 ? 1 : 0.8) * mult * 10000) / 10000, concept: p.key, matched: best });
    });
  }
  return out;
}
function buildIndex() {
  if (searchIndex) return searchIndex;
  const docs = [];
  for (const ch of S.corpus.chapters) {
    for (const [wid, segs] of Object.entries(ch.w)) for (const s of segs) docs.push({ kind: "witness", id: wid, n: ch.n, text: s.text });
    for (const [tid, rows] of Object.entries(ch.c)) for (const r of rows) docs.push({ kind: "commentary", id: tid, n: ch.n, text: r.text });
  }
  for (const d of docs) { d.sq = Array.from(squash(d.text)); d.lo = loosen(d.sq.join("")); }
  searchIndex = docs;
  return docs;
}
function search(query, opts) {
  opts = opts || {};
  const terms = new Map(), concepts = [];
  for (const tok of query.split(/\s+/)) {
    const zh = Array.from(tok).filter(isCjk).join("");
    if (zh) terms.set(loosen(zh), Math.max(terms.get(loosen(zh)) || 0, 1.5));
  }
  for (const e of expandQuery(query)) {
    concepts.push(e);
    const t = loosen(e.term);
    terms.set(t, Math.max(terms.get(t) || 0, e.weight));
  }
  const hits = [];
  for (const d of buildIndex()) {
    if (opts.kind && opts.kind !== "all" && d.kind !== opts.kind) continue;
    if (opts.witness && opts.witness !== "all" && d.kind === "witness" && d.id !== opts.witness) continue;
    if (opts.witness && opts.witness !== "all" && d.kind === "commentary") continue;
    if (opts.tradition && opts.tradition !== "all" && d.kind === "commentary" && d.id !== opts.tradition) continue;
    if (opts.tradition && opts.tradition !== "all" && d.kind === "witness") continue;
    let score = 0, first = null;
    for (const [t, w] of terms) {
      const i = d.lo.indexOf(t);
      if (i < 0) continue;
      const cpi = Array.from(d.lo.slice(0, i)).length, len = Array.from(t).length;
      let count = 0, from = 0;
      while ((from = d.lo.indexOf(t, from)) >= 0 && count < 3) { count++; from += t.length; }
      score += w * Math.min(len, 4) + 0.1 * count;
      if (first === null || w > first.w) first = { cpi, len, w };
    }
    if (first) {
      const a = Math.max(0, first.cpi - 4), b = Math.min(d.sq.length, first.cpi + first.len + 4);
      hits.push({ doc: d, score, before: d.sq.slice(a, first.cpi).join(""), hit: d.sq.slice(first.cpi, first.cpi + first.len).join(""),
                  after: d.sq.slice(first.cpi + first.len, b).join(""), quote: d.sq.slice(a, b).join("") });
    }
  }
  hits.sort((x, y) => y.score - x.score || x.doc.n - y.doc.n || (x.doc.kind < y.doc.kind ? -1 : x.doc.kind > y.doc.kind ? 1 : 0) || (x.doc.id < y.doc.id ? -1 : x.doc.id > y.doc.id ? 1 : 0));
  return { hits, concepts, nTerms: terms.size };
}
function citationTag(hit) {
  const d = hit.doc;
  return "[" + (d.kind === "witness" ? "W" : "C") + ":" + d.id + ":ch" + d.n + ' "' + hit.quote + '"]';
}

function viewSearch(initial) {
  const q = h("input", { type: "search", id: "search-q", placeholder: "wu wei, water, uncarved block, \u5C0F\u570B\u5BE1\u6C11 ...", "aria-label": "Search query", style: "width:100%;font-size:1.05rem" });
  q.value = initial || "";
  const kind = h("select", { id: "search-kind", "aria-label": "Kind" }, h("option", { value: "all" }, "witnesses + commentaries"), h("option", { value: "witness" }, "witnesses only"), h("option", { value: "commentary" }, "commentaries only"));
  const wsel = h("select", { id: "search-witness", "aria-label": "Witness" }, h("option", { value: "all" }, "any witness"), S.corpus.witnesses.map(w => h("option", { value: w.id }, w.name)));
  const tsel = h("select", { id: "search-tradition", "aria-label": "Tradition" }, h("option", { value: "all" }, "any tradition"), S.corpus.traditions.map(t => h("option", { value: t.id }, t.author + " (" + t.id + ")")));
  const out = h("div", { id: "search-out", "aria-live": "polite" });
  const go = () => {
    out.textContent = "";
    const text = q.value.trim();
    if (!text) { out.appendChild(h("p", { class: "muted" }, "Type an English concept (e.g. \"sage\", \"soft and weak\") or Classical Chinese graphs.")); return; }
    const r = search(text, { kind: kind.value, witness: wsel.value, tradition: tsel.value });
    if (r.concepts.length) {
      const byC = new Map();
      for (const c of r.concepts) { if (!byC.has(c.concept)) byC.set(c.concept, { m: c.matched, zh: [] }); byC.get(c.concept).zh.push(c.term); }
      out.appendChild(h("div", { class: "chips" }, h("span", { class: "muted small" }, "lexicon:"), Array.from(byC, ([k, v]) => h("span", { class: "chip", "data-concept": k }, v.m + " \u2192 " + v.zh.join(" "))), ));
    }
    if (!r.nTerms) { out.appendChild(h("p", { class: "muted" }, "No Classical Chinese graph and no known English concept in that query.")); return; }
    out.appendChild(h("p", { class: "muted small", id: "search-count" }, r.hits.length + " passage" + (r.hits.length === 1 ? "" : "s") + (r.hits.length > 60 ? " (showing the first 60)" : "")));
    for (const hit of r.hits.slice(0, 60)) {
      const d = hit.doc, tag = citationTag(hit);
      const who = d.kind === "witness" ? S.wName[d.id] : S.tName[d.id];
      const copy = h("button", { type: "button", class: "secondary" }, "Copy");
      copy.addEventListener("click", () => { if (navigator.clipboard) navigator.clipboard.writeText(tag).then(() => { copy.textContent = "Copied"; }, () => {}); });
      const ver = h("button", { type: "button", class: "secondary" }, "Verify");
      ver.addEventListener("click", () => { pendingVerify = tag; location.hash = "#home"; });
      out.appendChild(h("div", { class: "result", "data-kind": d.kind },
        badge(d.kind === "witness" ? "n" : "orthographic", d.kind), " ", h("b", null, who), " ", h("a", { href: "#chapter/" + d.n }, "ch. " + d.n), " ",
        h("div", null, "\u2026" + hit.before, h("span", { class: "hit" }, hit.hit), hit.after + "\u2026"),
        h("div", { class: "row" }, h("code", null, tag), copy, ver)));
    }
  };
  let timer = null;
  const later = () => { clearTimeout(timer); timer = setTimeout(go, 120); };
  q.addEventListener("input", later); for (const s of [kind, wsel, tsel]) s.addEventListener("change", go);
  mount([h("h1", null, "Bilingual search"),
    h("p", { class: "muted" }, "English scholarly concepts are expanded through the bilingual lexicon; Classical Chinese is matched variant-insensitively (\u5E38/\u6046, \u90A6/\u570B ...). Every result carries a citation tag the verifier can check."),
    h("div", { class: "card" }, q, h("div", { class: "row", style: "margin-top:.5rem" }, kind, wsel, tsel)), out, footer()]);
  go();
}

// ---------------------------------------------------------------- about
function viewAbout() {
  const c = S.corpus;
  const wt = h("table", null, h("tr", null, ["Witness", "Era", "Rows", "Chapters", "Lacunae"].map(x => h("th", null, x))),
    c.witnesses.map(w => h("tr", null, h("td", null, w.name), h("td", null, w.era), h("td", null, String(w.rows)), h("td", null, String(w.chapters.length)), h("td", null, String(w.lacunae)))));
  const ct = h("table", null, h("tr", null, ["Commentary", "Era / school", "Rows", "Chapters"].map(x => h("th", null, x))),
    c.traditions.map(t => h("tr", null, h("td", null, t.author + " \u00b7 " + t.work), h("td", null, t.era + " \u00b7 " + t.school), h("td", null, String(t.rows)), h("td", null, String(t.chapters.length)))));
  const row = (a, b, d) => h("tr", null, h("td", null, a), h("td", null, b), h("td", null, d));
  mount([
    h("h1", null, "Corpus & M3 lab results"),
    h("div", { class: "grid" },
      h("div", { class: "card stat" }, h("b", null, String(c.witnesses.length)), "aligned witnesses"),
      h("div", { class: "card stat" }, h("b", null, String(c.traditions.length)), "era-stratified commentaries"),
      h("div", { class: "card stat" }, h("b", null, String(c.meta.witness_rows)), "witness rows"),
      h("div", { class: "card stat" }, h("b", null, String(c.meta.commentary_rows)), "commentary rows"),
      h("div", { class: "card stat" }, h("b", null, String(c.meta.clauses)), "canonical clauses")),
    h("h2", null, "Witnesses"), h("div", { class: "tablewrap" }, wt),
    h("h2", null, "Commentaries"), h("div", { class: "tablewrap" }, ct),
    h("h2", null, "100-question held-out benchmark and M3 lab"),
    h("p", { class: "muted" }, "The M2 lexical baseline (BM25 + bilingual lexicon) scores overall MRR 0.844 and cross-lingual MRR 0.762 on the 80 positive questions, with 20/20 false-premise abstentions. Zero leakage between training data and the 100 benchmark questions was audited programmatically."),
    h("div", { class: "tablewrap" }, h("table", { id: "m3-table" },
      h("tr", null, ["Experiment", "Baseline", "Result"].map(x => h("th", null, x))),
      row("Reranker LoRA (BM25 + LoRA Qwen3-Reranker-0.6B), overall MRR", "0.844", "0.911"),
      row("Cross-lingual MRR (RRF: BM25 + LoRA embedding + LoRA reranker)", "0.762", "0.953"),
      row("Verifiable-reward RFT (Qwen3-4B), citation exact-match", "0.745", "0.925"),
      row("RFT graph / taboo mismatches", "2", "0"),
      row("RFT false-premise abstention", "13/20", "20/20 (100%)"))),
    h("h2", null, "Links"),
    h("ul", null,
      h("li", null, "GitHub: ", ext(LINKS.github, LINKS.github)),
      h("li", null, "HF Dataset: ", ext(LINKS.dataset, LINKS.dataset)),
      h("li", null, "HF Reranker LoRA: ", ext(LINKS.reranker, LINKS.reranker)),
      h("li", null, "HF Citation RFT MLX LoRA: ", ext(LINKS.rft, LINKS.rft)),
      h("li", null, "This Space: ", ext(LINKS.space, LINKS.space))),
    h("h2", null, "Provenance"),
    h("p", { class: "muted small" }, c.meta.license + ". Every page is pinned by Wikisource revision id:"),
    h("ul", { class: "small" }, c.meta.sources.map(s => h("li", null, s.title + " (rev " + s.revid + ")"))),
    footer()]);
}

// ---------------------------------------------------------------- router / boot
function route() {
  const hash = (location.hash || "#home").slice(1);
  const parts = hash.split("/");
  for (const a of document.querySelectorAll("#topnav a")) a.classList.toggle("active", a.dataset.r === parts[0]);
  if (!S.corpus) return;
  if (parts[0] === "chapter") viewChapter(parseInt(parts[1], 10) || 1, parts[2]);
  else if (parts[0] === "search") viewSearch(decodeURIComponent(parts.slice(1).join("/")));
  else if (parts[0] === "about") viewAbout();
  else viewHome();
}
function boot() {
  fetch("./corpus.json").then(r => { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); }).then(data => {
    setCorpus(data);
    window.addEventListener("hashchange", route);
    route();
  }).catch(err => {
    const root = app(); root.textContent = "";
    root.appendChild(h("div", { class: "err", role: "alert" }, "Could not load corpus.json (" + (err && err.message ? err.message : err) + "). ",
      "Serve this folder over HTTP (for example python -m http.server) or open the hosted Space: ", ext(LINKS.space, LINKS.space)));
  });
}
G.DDJ = { setCorpus, verify, parseCitations, search, expandQuery, squash, loosen, compress };
if (typeof document !== "undefined") boot();
})();
"""


def render_static_html() -> str:
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>Daodejing Stratified Philology Workbench</title>\n"
        '<meta name="description" content="6 Daodejing witnesses, 5 era-stratified commentaries, a clause-aligned '
        'diff and a deterministic citation verifier, running entirely in your browser.">\n'
        "<style>" + _CSS.strip() + "</style>\n</head>\n<body>\n" + _BODY.strip() +
        "\n<script>\n" + _JS.strip() + "\n</script>\n</body>\n</html>\n"
    )


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------
def _atomic_write(path: Path, text: str) -> None:
    data = text.replace("\r\n", "\n").encode("utf-8")  # UTF-8, no BOM, LF
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def export_static(out_dir: str | Path, db_path: str | Path | None = None) -> dict:
    """Write ``index.html``, ``corpus.json`` and ``README.md`` into ``out_dir`` and return summary stats."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bundle = build_static_bundle(db_path)
    corpus = bundle_json(bundle)
    _atomic_write(out / "corpus.json", corpus)
    _atomic_write(out / "index.html", render_static_html())
    _atomic_write(out / "README.md", render_space_readme())
    return {
        "out_dir": str(out),
        "files": ["README.md", "corpus.json", "index.html"],
        "corpus_json_bytes": len(corpus.encode("utf-8")),
        "chapters": len(bundle["chapters"]),
        "witness_rows": bundle["meta"]["witness_rows"],
        "commentary_rows": bundle["meta"]["commentary_rows"],
    }
