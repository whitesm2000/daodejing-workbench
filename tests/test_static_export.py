"""Hugging Face Static Space exporter: files, determinism, corpus integrity, CLI, and (when ``node`` is
installed) a real JavaScript run of the in-browser citation verifier checked against ``verifier.py``."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ddj_workbench import static_export

ROOT = Path(__file__).resolve().parents[1]
NEEDLE = "ctext" + ".org"
PRIVATE_MARKERS = ("C:\\Users\\", "C:/Users/", "/Users/", "/home/", "AppData", "Documents\\", "Documents/")
NODE = shutil.which("node")


@pytest.fixture(scope="module")
def site(tmp_path_factory, corpus_db):
    out = tmp_path_factory.mktemp("static_site")
    stats = static_export.export_static(out, corpus_db)
    return out, stats


@pytest.fixture(scope="module")
def corpus(site):
    return json.loads((site[0] / "corpus.json").read_text(encoding="utf-8"))


def _frontmatter(text: str) -> dict:
    assert text.startswith("---\n")
    block = text.split("\n---\n", 1)[0][4:]
    out = {}
    for line in block.splitlines():
        k, _, v = line.partition(":")
        out[k.strip()] = v.strip()
    return out


# ---------------------------------------------------------------- files
def test_export_writes_three_files_with_space_frontmatter(site):
    out, stats = site
    assert sorted(p.name for p in out.iterdir()) == ["README.md", "corpus.json", "index.html"]
    assert stats["files"] == ["README.md", "corpus.json", "index.html"]
    assert (stats["chapters"], stats["witness_rows"], stats["commentary_rows"]) == (81, 438, 1964)
    assert stats["corpus_json_bytes"] == (out / "corpus.json").stat().st_size
    fm = _frontmatter((out / "README.md").read_text(encoding="utf-8"))
    assert fm == {
        "title": "Daodejing Stratified Philology Workbench", "emoji": "📜", "colorFrom": "yellow",
        "colorTo": "gray", "sdk": "static", "app_file": "index.html", "license": "mit",
        "short_description": "6 witnesses, 5 era commentaries, clause diff & citation verifier"}
    readme = (out / "README.md").read_text(encoding="utf-8")
    for url in (static_export.GITHUB_URL, static_export.DATASET_URL, static_export.RERANKER_URL,
                static_export.RFT_URL):
        assert url in readme


def test_no_external_requests_and_no_forbidden_references(site):
    out, _ = site
    for name in ("index.html", "corpus.json", "README.md"):
        text = (out / name).read_text(encoding="utf-8")
        low = text.lower()
        assert NEEDLE not in low
        for marker in PRIVATE_MARKERS:
            assert marker not in text, (name, marker)
    html = (out / "index.html").read_text(encoding="utf-8")
    low = html.lower()
    for bad in ('<script src="http', "<script src='http", '<link href="http', "<link href='http", "fonts.googleapis",
                "fonts.gstatic", "@import", "url(http", "<link ", "<img", "<iframe", "cdn."):
        assert bad not in low, bad
    assert re.search(r"<script[^>]*\ssrc=", low) is None
    # XSS hygiene: corpus / verifier / search strings are only ever inserted as text nodes
    for bad in (".innerhtml", "document.write", "eval(", "insertadjacenthtml", "new function"):
        assert bad not in low, bad
    for marker in ("Han taboo caught (Ch. 1)", "Guodian clause reordering (Ch. 19)",
                   "Non-extant scope guard (Ch. 31)", "Five-era commentary timeline (Ch. 38)",
                   "#home", "chapter/", "#search", "#about", "#faf7f0", "#fffdf8", "#2b2620", "#8b3a2b",
                   "#b45309", "#475569", "#9ca3af", "./corpus.json"):
        assert marker.lower() in low or marker in html, marker
    for url in (static_export.GITHUB_URL, static_export.DATASET_URL, static_export.RERANKER_URL,
                static_export.RFT_URL):
        assert url in html


def test_output_is_utf8_without_bom_and_lf(site):
    for name in ("index.html", "corpus.json", "README.md"):
        raw = (site[0] / name).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf")
        assert b"\r" not in raw
        raw.decode("utf-8")


def test_export_is_byte_identical_across_runs(site, corpus_db, tmp_path):
    first = site[0]
    stats = static_export.export_static(tmp_path / "again", corpus_db)
    assert stats["corpus_json_bytes"] > 0
    for name in ("index.html", "corpus.json", "README.md"):
        assert (first / name).read_bytes() == (tmp_path / "again" / name).read_bytes(), name


def test_missing_explicit_db_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        static_export.build_static_bundle(tmp_path / "nope.sqlite")


# ---------------------------------------------------------------- corpus integrity
def test_corpus_counts_and_scopes(site, corpus):
    assert len(corpus["chapters"]) == 81
    assert [c["n"] for c in corpus["chapters"]] == list(range(1, 82))
    assert corpus["meta"]["witness_rows"] == 438 and corpus["meta"]["commentary_rows"] == 1964
    assert sum(len(segs) for c in corpus["chapters"] for segs in c["w"].values()) == 438
    assert sum(len(rows) for c in corpus["chapters"] for rows in c["c"].values()) == 1964
    assert [w["id"] for w in corpus["witnesses"]] == [
        "guodian", "mawangdui_a", "mawangdui_b", "wangbi", "heshanggong", "fuyi"]
    assert [t["id"] for t in corpus["traditions"]] == ["hanfeizi", "heshanggong", "xianger", "wangbi", "suzhe"]
    wit = {w["id"]: w for w in corpus["witnesses"]}
    assert len(wit["guodian"]["chapters"]) == 31 and 1 not in wit["guodian"]["chapters"]
    assert all(len(wit[w]["chapters"]) == 81 for w in wit if w != "guodian")
    wb = next(t for t in corpus["traditions"] if t["id"] == "wangbi")
    assert 31 not in wb["chapters"] and 66 not in wb["chapters"] and len(wb["chapters"]) == 79
    assert "wangbi" not in corpus["chapters"][30]["c"] and "wangbi" not in corpus["chapters"][65]["c"]
    assert "guodian" not in corpus["chapters"][0]["w"]
    assert 0 < (site[0] / "corpus.json").stat().st_size < 6 * 1024 * 1024


def test_guodian_chapter_19_reordering_is_precomputed(corpus):
    rows = corpus["chapters"][18]["rows"]
    cells = {r["base_text"]: r["cells"].get("guodian") for r in rows}
    cell = cells["絕巧棄利，"]
    assert cell["status"] == "reordered" and cell["other_index"] == 3 and "絕巧棄利" in cell["other_text"]
    assert cells["絕聖棄智，"]["other_text"].startswith("絕知棄辯")
    seg = corpus["chapters"][18]["w"]["guodian"][0]
    assert "以1为" in seg["raw"] and seg["glossed"].startswith("绝知弃辩")


def test_mawangdui_taboo_and_manuscript_order_in_chapter_1(corpus):
    ch = corpus["chapters"][0]
    seg = ch["w"]["mawangdui_a"][0]
    assert "恆" in seg["text"] and seg["lacuna"] == 2 and seg["order"] == 45 and seg["section"] == "dao"
    taboo = [op for r in ch["rows"] for op in r["cells"]["mawangdui_a"].get("ops", [])
             if op.get("variant_kind") == "taboo"]
    assert taboo and all(op["base"] == "常" and op["other"] == "恆" and "Han taboo" in op["note"] for op in taboo)
    assert any(run.startswith("t恆") for run in seg["runs"])


def test_corpus_embeds_verifier_tables(corpus):
    from ddj_workbench import align, lexicon, verifier

    assert len(corpus["known_variants"]) == len(align.KNOWN_VARIANTS)
    assert ["常", "恆", "taboo", align.KNOWN_VARIANTS[("常", "恆")][1]] in corpus["known_variants"]
    assert corpus["loose"] == dict(verifier._LOOSE)
    assert len(corpus["lexicon"]) == len(lexicon._RAW)


# ---------------------------------------------------------------- CLI
def test_cli_export_static_exits_zero(tmp_path, corpus_db):
    out = tmp_path / "cli_site"
    proc = subprocess.run([sys.executable, "-m", "ddj_workbench.cli", "export-static", "--out", str(out),
                           "--db", str(corpus_db)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert "corpus.json" in proc.stdout
    assert sorted(p.name for p in out.iterdir()) == ["README.md", "corpus.json", "index.html"]


def test_cli_global_missing_db_is_an_error(tmp_path):
    out = tmp_path / "never"
    proc = subprocess.run([sys.executable, "-m", "ddj_workbench.cli", "--db", str(tmp_path / "nope.sqlite"),
                           "export-static", "--out", str(out)], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", timeout=300)
    assert proc.returncode != 0
    assert not out.exists()


def test_search_verify_button_uses_dedicated_pending_slot(site):
    html = (site[0] / "index.html").read_text(encoding="utf-8")
    assert "pendingVerify = tag" in html and "verifierBox" not in html


# ---------------------------------------------------------------- real JavaScript verifier
HARNESS = r"""
const fs = require("fs"), vm = require("vm");
const [htmlPath, corpusPath, casesPath] = process.argv.slice(2);
const html = fs.readFileSync(htmlPath, "utf8");
const m = html.match(/<script>\n([\s\S]*?)\n<\/script>/);
const ctx = { window: {}, console };
ctx.globalThis = ctx;
vm.createContext(ctx);
vm.runInContext(m[1], ctx);
const DDJ = ctx.window.DDJ;
DDJ.setCorpus(JSON.parse(fs.readFileSync(corpusPath, "utf8")));
const cases = JSON.parse(fs.readFileSync(casesPath, "utf8"));
const out = cases.map(c => JSON.parse(JSON.stringify(DDJ.verify(c.text, c.strict))));
const search = DDJ.search("sage", {kind: "all"}).hits.slice(0, 15).map(h => "[" + (h.doc.kind === "witness" ? "W" : "C") + ":" + h.doc.id + ":ch" + h.doc.n + ' "' + h.quote + '"]');
process.stdout.write(JSON.stringify({results: out, search}));
"""

CASES = [
    ('[W:mawangdui_a:ch1 "非恆道"]', True),
    ('[W:mawangdui_a:ch1 "非常道"]', True),
    ('[W:guodian:ch1 "道可道"]', True),
    ('[C:wangbi:ch31 "夫佳兵者"]', True),
    ('[W:wangbi:ch1 "不存在的句子"]', True),
    ('他說「道可道非常道」。', True),
    ('他說「道可道非常道」。', False),
    ('"道可道非常道" [W:wangbi:ch1 "道可道，非常道"]', True),
    ('[W:foo:ch1 "道"] [C:bar:ch2 "道"] [W:wangbi:ch1 ""] [W:wangbi:ch99 "道"]', True),
    ('[DDJ:01:01 "道可道"] [DDJ:01:99 "道"] [DDJ:19:05 "絕巧棄利"]', True),
    ('[W:wangbi:ch1 \u201c道可道\u201d] [W:wangbi:ch1 \u300c道可道\u300d] [W:wangbi:ch1 \u300e道可道\u300f] '
     '[W:WANGBI:CH.1 "道可道"]', True),
    ('[W:wangbi:ch1 道可道] [W:badthing] [S:doc:p1 "道"]', True),
    ('[W:guodian:ch19 "絕知棄辯"] [W:guodian:ch19 "絕聖棄智"] [W:mawangdui_b:ch1 "非常名"]', True),
    ('[C:hanfeizi:ch38 "道"] [C:xianger:ch38 "道"] [C:hanfeizi:ch1 "道"]', True),
    ('「絕聖棄智」[W:wangbi:ch19 "絕聖棄智，民利百倍"] 又 『民復孝慈』', True),
    ('[W:wangbi:ch16 "致虛極，守靜篤"] [W:heshanggong:ch2 "天下皆知美之為美"] [W:fuyi:ch3 "不尚賢"]', True),
    ('[W:mawangdui_a:ch1 "□恆無欲"] [W:mawangdui_a:ch1 "故恆無欲"] [W:mawangdui_a:ch1 "以觀其妙"]', True),
    ('[W:mawangdui_b:ch2 "天下皆知美之為美"] [W:mawangdui_a:ch1 "同胃"] [W:mawangdui_a:ch1 "同謂"]', True),
    ('[W:constructor:ch1 "道"] [C:__proto__:ch1 "道"] [W:toString:ch1 "道"]', True),
]


def _norm(d: dict) -> dict:
    return {
        "passed": d["passed"], "counts": (d["n_citations"], d["n_verified"], d["n_failed"]),
        "citations": [(c["raw"], c["kind"], c["target"], c["chapter"], c["quote"], c["status"], c["reason"],
                       c["match_kind"], c["matched_field"], c["detail"],
                       [(x["index"], x["expected"], x["got"], x["variant_kind"], x["explanation"])
                        for x in c["diffs"]], tuple(c["span"])) for c in d["citations"]],
        "uncited": [(u["text"], u["start"], u["end"]) for u in d["uncited_quotes"]],
    }


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_js_verifier_matches_verifier_py(site, verifier, tmp_path):
    harness = tmp_path / "harness.js"
    harness.write_text(HARNESS, encoding="utf-8")
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([{"text": t, "strict": s} for t, s in CASES], ensure_ascii=False), encoding="utf-8")
    proc = subprocess.run([NODE, str(harness), str(site[0] / "index.html"), str(site[0] / "corpus.json"), str(cases)],
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    js = payload["results"]
    assert len(js) == len(CASES)
    for (text, strict), got in zip(CASES, js):
        assert _norm(got) == _norm(verifier.verify(text, strict=strict).to_dict()), text

    by_text = {t: r for (t, s), r in zip(CASES, js) if s}
    ok = by_text['[W:mawangdui_a:ch1 "非恆道"]']
    assert ok["passed"] and ok["citations"][0]["status"] == "verified"
    taboo = by_text['[W:mawangdui_a:ch1 "非常道"]']["citations"][0]
    assert taboo["status"] == "failed" and taboo["reason"] == "graph_mismatch"
    assert "恆" in taboo["detail"] and "常" in taboo["detail"] and "taboo" in taboo["detail"]
    for text, scope in (('[W:guodian:ch1 "道可道"]', "extant chapters: 2, 5, 9"),
                        ('[C:wangbi:ch31 "夫佳兵者"]', "extant chapters: 1-30, 32-65, 67-81")):
        c = by_text[text]["citations"][0]
        assert c["status"] == "failed" and c["reason"] == "chapter_not_extant" and scope in c["detail"]
    nf = by_text['[W:wangbi:ch1 "不存在的句子"]']["citations"][0]
    assert nf["status"] == "failed" and nf["reason"] == "quote_not_found"
    strict_uncited = by_text['他說「道可道非常道」。']
    assert not strict_uncited["passed"] and strict_uncited["uncited_quotes"][0]["text"] == "道可道非常道"
    lenient = next(r for (t, s), r in zip(CASES, js) if t == '他說「道可道非常道」。' and not s)
    assert lenient["passed"]

    # every search hit carries a citation tag that the verifier accepts
    assert payload["search"]
    for tag in payload["search"]:
        assert verifier.verify(tag, strict=True).passed, tag
