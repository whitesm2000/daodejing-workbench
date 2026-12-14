"""Milestone 4: clause-aware witness diff, read-only hosted demo mode, /healthz, showcase and packaging files."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ddj_workbench import align, cli, secondary
from ddj_workbench.web import create_app

ROOT = Path(__file__).resolve().parents[1]

SHOWCASE_LINKS = (
    "/?q=Compare+Guodian+and+Wang+Bi+on+Chapter+19", "/chapter/19",
    "/?q=Compare+Mawangdui+A+and+Wang+Bi+on+Chapter+1", "/chapter/1",
    "/?q=What+does+Wang+Bi%27s+commentary+say+about+Chapter+31%3F", "/chapter/31",
    "/?q=Compare+Han+Feizi%2C+Heshang+Gong%2C+Wang+Bi%2C+and+Su+Zhe+on+Chapter+38", "/chapter/38",
)


def by_base(entries: list[dict]) -> dict[int, dict]:
    return {e["base_index"]: e for e in entries if e["base_index"] is not None}


# ------------------------------------------------------------------ clause-aware diff engine
def test_clause_diff_chapter_19_guodian_reordering(corpus_db):
    res = align.clause_diff_chapter(19, corpus_db)
    assert res["base"] == "wangbi" and res["chapter"] == 19
    assert [c["clause_id"] for c in res["base_clauses"]][:3] == ["DDJ:19:01", "DDJ:19:02", "DDJ:19:03"]
    g = by_base(res["witnesses"]["guodian"])
    assert len(g) == 10

    # 絕巧棄利: Guodian clause 3, moved ahead of 民復孝慈; no character differences
    assert g[5]["base_text"].startswith("絕巧棄利") and g[5]["other_text"].startswith("絕巧棄利")
    assert (g[5]["other_index"], g[5]["status"], g[5]["ops"]) == (3, "reordered", [])
    # 盜賊無有 / 盜賊亡有: reordered, one known orthographic op and nothing substantive
    assert g[6]["other_text"].startswith("盜賊亡有") and g[6]["other_index"] == 4 and g[6]["status"] == "reordered"
    assert [(o["base"], o["other"], o["variant_kind"]) for o in g[6]["ops"]] == [("無", "亡", "orthographic")]
    assert (g[6]["n_orthographic"], g[6]["n_substantive"], g[6]["n_taboo"], g[6]["n_lacuna"]) == (1, 0, 0, 0)
    # 民復孝慈: Guodian clause 6, no character differences
    assert g[4]["other_text"].startswith("民復孝慈") and g[4]["other_index"] == 6 and g[4]["ops"] == []
    assert g[4]["status"] in ("exact", "reordered")
    # divergent clauses pair with their true partners, not with 巧利 / 仁義 by accident
    assert g[1]["other_text"].startswith("絕知棄辯") and g[1]["other_index"] == 1
    assert g[3]["base_text"].startswith("絕仁棄義") and g[3]["other_text"].startswith("絕偽棄○")
    assert g[3]["other_index"] == 5 and g[3]["status"] in ("divergent", "reordered_divergent")
    assert g[3]["n_lacuna"] == 1
    # every Guodian clause is used exactly once
    used = [e["other_index"] for e in res["witnesses"]["guodian"] if e["other_index"] is not None]
    assert sorted(used) == list(range(1, 11))


def test_clause_diff_is_deterministic_and_keeps_global_diff_intact(corpus_db):
    a = align.clause_diff_chapter(19, corpus_db)
    b = align.clause_diff_chapter(19, corpus_db)
    assert a == b
    d = align.diff_chapter(19, corpus_db)  # legacy keys untouched
    assert {"ratio", "ops", "n_ops", "n_known_variants", "n_lacuna", "n_taboo"} <= set(d["witnesses"]["guodian"])


def test_clause_diff_chapter_1_mawangdui_taboo(corpus_db):
    res = align.clause_diff_chapter(1, corpus_db)
    ma = res["witnesses"]["mawangdui_a"]
    assert len(ma) == len(res["base_clauses"]) and all(e["other_index"] is None for e in ma)
    assert sum(e["n_taboo"] for e in ma) == 4
    taboo_clauses = [e for e in ma if e["n_taboo"]]
    assert {e["base_text"].strip("，。；：") for e in taboo_clauses} >= {"非常道", "非常名", "常有欲"}
    for e in taboo_clauses:
        assert all((o["base"], o["other"]) == ("常", "恆") for o in e["ops"] if o["variant_kind"] == "taboo")
    assert any(e["status"] == "lacuna" and e["n_lacuna"] for e in ma)  # □ stays inside the damaged clause


def test_chapter_1_mawangdui_clause_boundaries(corpus_db):
    """The sentence-final 也 of 萬物之母也 stays with its own clause, not the damaged 故 clause after it."""
    ma = by_base(align.clause_diff_chapter(1, corpus_db)["witnesses"]["mawangdui_a"])
    assert ma[8]["base_text"].strip("，。；：") == "萬物之母" and ma[8]["other_text"] == "萬物之母也"
    assert ma[9]["other_text"].startswith("□") and not ma[9]["other_text"].startswith("也")
    assert ma[9]["n_taboo"] == 1 and ma[9]["n_lacuna"] == 1
    assert [ma[k]["other_text"] for k in (1, 2, 3, 4)] == ["道可道也", "非恆道也", "名可名也", "非恆名也"]


def test_clause_ids_match_canonical_format(corpus_db):
    import sqlite3
    con = sqlite3.connect(str(corpus_db))
    canon = {r[0]: r[1] for r in con.execute("SELECT clause_id, wangbi_text FROM canonical_clauses WHERE chapter IN (1, 19)")}
    con.close()
    for ch in (1, 19):
        res = align.clause_diff_chapter(ch, corpus_db)
        for c in res["base_clauses"]:
            assert c["clause_id"] in canon, c["clause_id"]
            assert canon[c["clause_id"]].strip("，。；：") == c["text"].strip("，。；：")
    assert align.clause_diff_chapter(1, corpus_db)["base_clauses"][1]["clause_id"] == "DDJ:01:02"
    # another witness' own clauses never borrow the canonical Wang Bi ids
    gd = align.clause_diff_chapter(19, corpus_db, base="guodian")
    assert all(c["clause_id"].startswith("guodian:19:") for c in gd["base_clauses"])
    # an unpunctuated base projected on the Wang Bi grid keeps its own witness prefix, never the canonical DDJ id
    mw = align.clause_diff_chapter(19, corpus_db, base="mawangdui_a")
    assert mw["base_clauses"][0]["clause_id"] == "mawangdui_a:19:01"
    assert all(c["clause_id"].startswith("mawangdui_a:19:") for c in mw["base_clauses"])


def test_clause_diff_witness_unit_cases():
    out = align.clause_diff_witness("甲乙丙，丁戊己。", "丁戊己，甲乙丙。")
    assert [(e["base_index"], e["other_index"], e["status"]) for e in out] == [(1, 2, "exact"), (2, 1, "reordered")]
    out = align.clause_diff_witness("道可道，非常道。", "道可道，非恆道。")
    assert out[1]["status"] == "variant" and out[1]["n_taboo"] == 1 and out[0]["status"] == "exact"
    # unpunctuated witness: base boundaries projected, lacuna kept
    out = align.clause_diff_witness("道可道，非常道。", "道可道非恆□")
    assert [e["status"] for e in out] == ["exact", "lacuna"] and out[1]["n_taboo"] == 1 and out[1]["n_lacuna"] == 1
    assert align.clause_diff_witness("", "道可道，非常道。") == []


def test_project_clauses_keeps_exact_aligned_leading_ye():
    base = align.split_clauses("甲，乙也丙")
    assert align.project_clauses(base, "甲也丙") == ["甲", "也丙"]


def test_clause_diff_absent_and_extra_clauses():
    out = align.clause_diff_witness("天地不仁，以萬物為芻狗；聖人不仁", "天地不仁，以萬物為芻狗，水善利萬物而不爭")
    statuses = [e["status"] for e in out]
    assert "extra" in statuses or "divergent" in statuses
    assert out[0]["status"] == "exact"
    extra = [e for e in out if e["status"] == "extra"]
    assert all(e["base_index"] is None and e["other_index"] for e in extra)


def test_clause_diff_chapter_unpunctuated_base_uses_wangbi_grid(corpus_db):
    res = align.clause_diff_chapter(19, corpus_db, base="mawangdui_a")
    assert len(res["base_clauses"]) == 10 and "wangbi" in res["witnesses"]
    assert "mawangdui_a" not in res["witnesses"]
    assert sum(1 for e in res["witnesses"]["wangbi"] if e["status"] in ("exact", "reordered")) >= 3
    with pytest.raises(KeyError):
        align.clause_diff_chapter(1, corpus_db, base="guodian")


def test_cli_diff_clauses(corpus_db, capsys):
    cli.main(["--db", str(corpus_db), "diff", "19", "--clauses"])
    out = capsys.readouterr().out
    assert "clause-aware diff against wangbi" in out and "[guodian]" in out
    assert "reordered" in out and "絕巧棄利" in out and "DDJ:19:05" in out
    cli.main(["--db", str(corpus_db), "diff", "19"])  # legacy output unchanged
    assert "diff against wangbi" in capsys.readouterr().out


# ------------------------------------------------------------------ read-only demo mode
@pytest.fixture(scope="module")
def ro_client(corpus_db, tmp_path_factory):
    sec = tmp_path_factory.mktemp("ro_local") / "secondary.sqlite"
    with TestClient(create_app(corpus_db, sec, read_only=True)) as c:
        yield c


@pytest.fixture(scope="module")
def rw_client(corpus_db, tmp_path_factory):
    sec = tmp_path_factory.mktemp("rw_local") / "secondary.sqlite"
    with TestClient(create_app(corpus_db, sec, read_only=False)) as c:
        yield c


def no_external_links(html: str) -> None:
    assert not re.search(r'(?:src|href)\s*=\s*"(?:https?:)?//', html, re.I)
    assert not re.search(r"url\(\s*['\"]?(?:https?:)?//", html, re.I)
    assert "<link" not in html.lower() and "@import" not in html.lower()


def test_healthz_read_only(ro_client):
    r = ro_client.get("/healthz")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok" and d["chapters"] == 81 and d["read_only"] is True
    assert d["witness_rows"] > 400 and d["commentary_rows"] > 1000


def test_healthz_default_is_not_read_only(rw_client):
    d = rw_client.get("/healthz").json()
    assert d["read_only"] is False and d["chapters"] == 81


@pytest.mark.parametrize("value,expected", [("1", True), ("true", True), ("YES", True), ("0", False), ("", False),
                                            ("no", False)])
def test_read_only_env_var(corpus_db, tmp_path, monkeypatch, value, expected):
    monkeypatch.setenv("DDJ_READ_ONLY", value)
    app = create_app(corpus_db, tmp_path / "s.sqlite")
    assert app.state.read_only is expected
    monkeypatch.setenv("DDJ_READ_ONLY", "0" if expected else "1")  # explicit argument beats the environment
    assert create_app(corpus_db, tmp_path / "s.sqlite", read_only=expected).state.read_only is expected


def test_read_only_pages_and_apis_work(ro_client):
    for path in ("/", "/chapter/19", "/chapter/1", "/library"):
        r = ro_client.get(path)
        assert r.status_code == 200, path
        assert "Read-Only Demo" in r.text
        no_external_links(r.text)
    assert ro_client.post("/api/ask", json={"query": "Compare Guodian and Wang Bi on Chapter 19"}).status_code == 200
    r = ro_client.post("/api/verify", json={"text": '[W:mawangdui_a:ch1 "道可道也非恆道也"]'})
    assert r.status_code == 200 and r.json()["passed"] is True


def test_read_only_blocks_upload_and_delete(ro_client):
    msg = "Public read-only demo: document upload and deletion are disabled. Run locally to index your own PDFs."
    r = ro_client.post("/library/upload", files={"file": ("n.md", b"# note\nhello", "text/markdown")})
    assert r.status_code == 403 and r.json()["detail"] == msg
    assert ro_client.post("/library/upload").status_code == 403
    r = ro_client.delete("/library/foo")
    assert r.status_code == 403 and r.json()["detail"] == msg


def test_read_only_hides_upload_ui(ro_client, rw_client):
    lib = ro_client.get("/library").text
    assert 'type="file"' not in lib and "/library/upload" not in lib and "Delete" not in lib
    assert "Public read-only demo" in lib
    assert "include local library" not in ro_client.get("/").text
    assert "include local library" in rw_client.get("/").text
    assert 'type="file"' in rw_client.get("/library").text and "Read-Only Demo" not in rw_client.get("/").text


@pytest.fixture(scope="module")
def library_clients(corpus_db, tmp_path_factory):
    """Local and read-only clients over the same populated secondary library (built before the offline guard)."""
    db = tmp_path_factory.mktemp("populated_local") / "secondary.sqlite"
    secondary.add_document(Path("note.md"), db, title="Private note", author=None, doc_id="zebradoc77",
                           data=("# note" + chr(10) * 2 + "zebrafish private research note about 道可道 and zebrafish").encode("utf-8"))
    with TestClient(create_app(corpus_db, db, read_only=False)) as rw,             TestClient(create_app(corpus_db, db, read_only=True)) as ro:
        yield rw, ro, secondary.list_documents(db)


def test_read_only_never_exposes_local_library(library_clients):
    rw, ro, docs = library_clients
    assert docs
    hits = rw.get("/api/search", params={"q": "zebrafish", "include_secondary": "true"}).json()["hits"]
    assert any(h["kind"] == "secondary" for h in hits)  # sanity: local mode can see the document
    assert "Private note" in rw.get("/library").text
    for params in ({"q": "zebrafish", "include_secondary": "true"},
                   {"q": "zebrafish", "include_secondary": "true", "kind": "secondary"}):
        hits = ro.get("/api/search", params=params).json()["hits"]
        assert not any(h["kind"] == "secondary" for h in hits)
    lib = ro.get("/library").text
    assert "Private note" not in lib and docs[0]["doc_id"] not in lib
    assert ro.get("/api/stats").json()["secondary_docs"] == 0
    res = ro.post("/api/ask", json={"query": "zebrafish", "include_secondary": True}).json()
    assert not any(h["kind"] == "secondary" for h in res["hits"])
    ro_home = ro.get("/", params={"q": "zebrafish", "secondary": "1"}).text
    rw_home = rw.get("/", params={"q": "zebrafish", "secondary": "1"}).text
    # the query string is echoed in the search box, so check the document's own title, id and body phrase instead
    for private in ("Private note", docs[0]["doc_id"], "private research note"):
        assert private not in ro_home
    # local mode renders both the document title and the note body in the evidence
    assert "Private note" in rw_home and "private research note" in rw_home


def test_read_only_rejects_uploads_before_parsing_body(ro_client):
    msg = "Public read-only demo: document upload and deletion are disabled. Run locally to index your own PDFs."
    # malformed multipart (no boundary / garbage body) must still be a clean 403, never a 400/422 parse error
    r = ro_client.post("/library/upload", content=b"garbage", headers={"content-type": "multipart/form-data"})
    assert r.status_code == 403 and r.json()["detail"] == msg
    r = ro_client.post("/library/upload", content=b"--x" + bytes([13, 10]) + b"broken", headers={"content-type": "multipart/form-data; boundary=x"})
    assert r.status_code == 403 and r.json()["detail"] == msg
    assert ro_client.put("/library/foo").status_code == 403


def test_index_has_interactive_citation_verifier(ro_client):
    t = ro_client.get("/").text
    assert 'id="verify-form"' in t and "/api/verify" in t and "fetch(" in t
    no_external_links(t)
    ok = ro_client.post("/api/verify", json={"text": '[W:wangbi:ch1 "道可道非常道"]'})
    assert ok.status_code == 200 and ok.json()["n_citations"] == 1


def test_verifier_zero_citation_input_is_neutral(ro_client):
    t = ro_client.get("/").text
    assert "No citations found" in t and "d.n_citations===0" in t
    res = ro_client.post("/api/verify", json={"text": "plain prose with no tags at all"})
    assert res.status_code == 200
    d = res.json()
    assert d["n_citations"] == 0 and not d["uncited_quotes"]
    assert "VERIFIED: 0/0" not in res.text and "VERIFIED: 0/0" not in t


def test_showcase_grid_on_index(ro_client, rw_client):
    for client in (ro_client, rw_client):
        t = client.get("/").text
        for link in SHOWCASE_LINKS:
            assert f'href="{link}"' in t, link
        assert "Flagship examples" in t and 'id="showcase"' in t
        assert "Mawangdui preserves 恆" in t and "avoiding the personal name of Emperor Wen" in t
        no_external_links(t)
    answered = rw_client.get("/", params={"q": "straw dogs"}).text
    assert 'id="showcase"' not in answered  # the grid is only for the empty-query landing page


def test_chapter_19_clause_table_and_collapsed_raw_diff(ro_client):
    t = ro_client.get("/chapter/19").text
    assert 'id="clause-table"' in t and "Clause-by-Clause Parallel Alignment" in t
    assert "DDJ:19:05" in t and "DDJ:19:01" in t
    assert re.search(r'<span class="pill reordered">reordered &larr; #3</span>', t)
    assert 'id="clause-legend"' in t
    assert re.search(r"<details class=\"raw\"><summary>Full global character diff ops \(\d+\)</summary>\s*<table id=\"diff-table\"", t)
    assert 'nav class="chapters"' in t and re.search(r'<a href="/chapter/19\?base=wangbi" class="active"', t)
    assert t.count('class="active"') == 1
    no_external_links(t)


def test_chapter_19_overview_uses_clause_aligned_marks(ro_client):
    from ddj_workbench.web import clause_native_marks
    t = ro_client.get("/chapter/19").text
    overview = t[t.index('<div class="matrix">'):t.index("Clause-by-Clause")]
    # Guodian's reordered but exact clauses stay unmarked in the overview (not painted as global-diff substitutions)
    start = overview.index("Guodian")
    gd = overview[start:overview.index('class="wit"', start)] if 'class="wit"' in overview[start:] else overview[start:]
    for clause in ("絕巧棄利", "民復孝慈"):
        assert clause in gd, clause  # contiguous raw HTML: no highlight span between its characters
    fallback = [("甲", "substantive")]
    assert clause_native_marks(fallback, None) == fallback
    assert clause_native_marks(fallback, []) == fallback


def test_clause_native_marks_uses_projected_entries_without_other_index():
    from ddj_workbench.web import clause_native_marks, inline_marks
    entries = [
        {"other_index": None, "other_text": "甲乙", "ops": [{"tag": "replace", "other_pos": 1, "other": "乙",
                                                          "variant_kind": "taboo"}]},
        {"other_index": None, "other_text": "", "ops": []},
        {"other_index": None, "other_text": "丙", "ops": []},
    ]
    global_marks = [("甲", "substantive"), ("乙", ""), ("丙", "substantive")]  # same chars, distinct classes
    out = clause_native_marks(global_marks, entries)
    assert out == [("甲", ""), ("乙", "taboo"), ("丙", "")]
    assert out != global_marks
    assert out == [m for e in entries if e["other_text"] for m in inline_marks(e["other_text"], e["ops"])]
    # character mismatch still falls back to the global marks
    assert clause_native_marks([("甲", "")], entries) == [("甲", "")]


def test_chapter_1_mawangdui_overview_uses_projected_clause_marks(ro_client):
    t = ro_client.get("/chapter/1").text
    overview = t[t.index('<div class="matrix">'):t.index("Clause-by-Clause")]
    assert '<span class="taboo">恆</span>' in overview


def test_chapter_64_guodian_segments_are_highlighted_per_bundle(ro_client):
    t = ro_client.get("/chapter/64").text
    overview = t[t.index('<div class="matrix">'):t.index("Clause-by-Clause")]
    start = overview.index("Guodian")
    gd = overview[start:overview.index('class="wit"', start)] if 'class="wit"' in overview[start:] else overview[start:]
    assert re.search(r'<span class="(taboo|orthographic|substantive|lacuna)">', gd)
    assert gd.count("bundle A") == 2 and gd.count("bundle C") == 1  # 3 segments, bundle labels preserved
    # every segment carries its own share of the highlights (none left plain)
    segs = [x for x in gd.split("bundle ")[1:]]
    assert len(segs) == 3 and all(re.search(r'<span class="(taboo|orthographic|substantive|lacuna)">', x) for x in segs)


def test_chapter_1_clause_table_marks_taboo(ro_client):
    t = ro_client.get("/chapter/1").text
    assert 'id="clause-table"' in t and t.count('<span class="taboo">恆</span>') >= 8  # matrix + clause table
    assert "DDJ:01:02" in t


def test_api_chapter_exposes_clause_alignment(rw_client):
    d = rw_client.get("/api/chapter/19").json()
    ca = d["clause_alignment"]
    assert ca["base"] == "wangbi" and len(ca["base_clauses"]) == 10 and "guodian" in ca["witnesses"]
    g = [e for e in ca["witnesses"]["guodian"] if e["base_index"] == 5][0]
    assert g["status"] == "reordered" and g["ops"] == []
    assert "diff" in d and "guodian" in d["diff"]  # legacy key unchanged
    d = rw_client.get("/api/chapter/1", params={"base": "mawangdui_a"}).json()
    assert d["clause_alignment"]["base"] == "mawangdui_a" and len(d["clause_alignment"]["base_clauses"]) == 17


def test_all_chapters_render_clause_tables(rw_client):
    for ch in range(1, 82):
        r = rw_client.get(f"/chapter/{ch}")
        assert r.status_code == 200 and 'id="clause-table"' in r.text, ch


# ------------------------------------------------------------------ hosted demo packaging
def test_dockerfile_render_yaml_dockerignore():
    docker = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert docker.startswith("FROM python:3.11-slim") or "\nFROM python:3.11-slim" in docker
    for needle in ("DDJ_READ_ONLY=1", "PORT=7860", "EXPOSE 7860", "ddj_workbench.cli build", "ddj_workbench.cli serve",
                   "--host 0.0.0.0", "fastapi", "uvicorn", "jinja2", "python-multipart", "numpy"):
        assert needle in docker, needle
    instructions = "\n".join(ln for ln in docker.lower().splitlines() if not ln.lstrip().startswith("#"))
    assert "torch" not in instructions and "mlx" not in instructions and "pymupdf" not in instructions
    render_yaml = (ROOT / "render.yaml").read_text(encoding="utf-8")
    assert "/healthz" in render_yaml and "DDJ_READ_ONLY" in render_yaml and '"1"' in render_yaml
    assert "env: docker" in render_yaml
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    for entry in (".git", ".pytest_cache", "__pycache__", "data/local", "runs", "*.sqlite*", "specs", "docs", "tests"):
        assert entry in ignore, entry
