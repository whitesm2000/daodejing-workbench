"""FastAPI workbench end to end through TestClient: every HTML page and JSON route, the library upload / delete
flow, verifier badge rendering, offline / zero-CDN guarantees."""
from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from ddj_workbench.web import answer_html, create_app, op_class


@pytest.fixture(scope="module")
def sec_db(tmp_path_factory):
    return tmp_path_factory.mktemp("web_local") / "secondary.sqlite"


@pytest.fixture(scope="module")
def client(corpus_db, sec_db):
    with TestClient(create_app(corpus_db, sec_db)) as c:
        yield c


def assert_self_contained(html: str):
    assert not re.search(r'(?:src|href)\s*=\s*"(?:https?:)?//', html, re.I)
    assert not re.search(r"url\(\s*['\"]?(?:https?:)?//", html, re.I)
    assert "<link" not in html.lower() and "@import" not in html.lower()
    assert not re.search(r"<script[^>]+src=", html, re.I)


# ------------------------------------------------------------------ HTML pages
def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    for needle in ("Stratified research query", "Extractive (offline)", "Frontier LLM", 'name="q"', 'name="chapter"',
                   'name="witness"', 'name="tradition"', "include local library"):
        assert needle in r.text
    assert_self_contained(r.text)


def test_index_answers_with_verifier_badge_and_evidence_cards(client):
    r = client.get("/", params={"q": "Compare Guodian and Wang Bi on Chapter 19"})
    assert r.status_code == 200
    assert 'id="verifier-badge"' in r.text and "CITATIONS VERIFIED" in r.text and "verifier ok" in r.text
    assert "Corpus Coverage Notices" in r.text and "Era-Stratified Commentaries" in r.text
    assert 'class="cite ok"' in r.text and 'class="cite bad"' not in r.text
    assert 'class="ev"' in r.text and "Retrieved evidence" in r.text
    assert "絕知棄辯" in r.text
    assert_self_contained(r.text)


def test_index_shows_coverage_gap_for_false_premise(client):
    r = client.get("/", params={"q": "What does Wang Bi's commentary say about Chapter 31?"})
    assert r.status_code == 200 and "coverage gap" in r.text and "NOT EXTANT" in r.text
    assert "CITATIONS VERIFIED" in r.text  # the abstaining answer itself is still fully verified


def test_index_filters_are_applied(client):
    r = client.get("/", params={"q": "water", "chapter": 8, "witness": ["guodian"], "tradition": ["suzhe"]})
    assert r.status_code == 200
    assert "[W:guodian" not in r.text.replace("&quot;", '"') or "ch8" in r.text


def test_index_llm_mode_without_a_key_shows_a_clear_error(client):
    r = client.get("/", params={"q": "chapter 1", "mode": "llm"})
    assert r.status_code == 200 and "ANTHROPIC_API_KEY" in r.text and 'id="verifier-badge"' not in r.text


def test_index_escapes_hostile_input(client):
    r = client.get("/", params={"q": '<script>alert(1)</script> "chapter 1"'})
    assert r.status_code == 200 and "<script>alert(1)</script>" not in r.text


def test_chapter_page_1_witness_matrix_and_timeline(client):
    r = client.get("/chapter/1")
    assert r.status_code == 200
    t = r.text
    order = [t.index(label) for label in ("Mawangdui silk A", "Mawangdui silk B", "Wang Bi text", "Heshang Gong text",
                                         "Fu Yi text")]
    assert order == sorted(order)  # authentic witness order
    assert "Guodian bamboo slips" in t and "No text for this chapter" in t  # Guodian lacks chapter 1
    assert re.search(r"\d+ lacunas?", t)  # lacuna badges
    assert 'class="taboo"' in t and 'badge taboo' in t and "恆" in t
    assert "Base witness" in t and 'value="wangbi" selected' in t
    assert "Commentary timeline" in t and "Warring States (Han Feizi)" in t and "Northern Song (Su Zhe)" in t
    assert "No Han Feizi commentary on chapter 1" in t  # an honest gap, not a blank
    assert 'id="diff-table"' in t
    assert_self_contained(t)


def test_chapter_page_19_has_all_witnesses_and_commentary_eras(client):
    t = client.get("/chapter/19").text
    for label in ("Guodian bamboo slips", "Mawangdui silk A", "Mawangdui silk B", "Wang Bi text", "Heshang Gong text",
                  "Fu Yi text"):
        assert label in t
    assert 'class="substantive"' in t
    assert "聖智，才之善也" in t
    assert "絕知棄辯" not in t  # Guodian text is rendered char by char with diff marks, so it is split by <span>s
    assert re.search(r'<span class="substantive">知</span>', t)
    for era in ("Han/Six Dynasties (Heshang Gong)", "Late Han (Xiang&#39;er)", "Wei-Jin (Wang Bi)"):
        assert era in t


def test_chapter_page_base_switch(client):
    r = client.get("/chapter/1", params={"base": "mawangdui_a"})
    assert r.status_code == 200 and 'value="mawangdui_a" selected' in r.text
    assert "Differences against Mawangdui A" in r.text
    r = client.get("/chapter/19", params={"base": "heshanggong"})
    assert r.status_code == 200 and 'value="heshanggong" selected' in r.text
    r = client.get("/chapter/19", params={"base": "guodian"})
    assert r.status_code == 200 and 'value="guodian" selected' in r.text


@pytest.mark.parametrize("ch", [2, 31, 38, 64, 66, 81])
def test_chapter_pages_render_for_edge_chapters(client, ch):
    r = client.get(f"/chapter/{ch}")
    assert r.status_code == 200 and f"Chapter {ch}" in r.text


def test_chapter_commentary_gaps_for_31_and_66(client):
    assert "No Wang Bi commentary on chapter 31 in this corpus" in client.get("/chapter/31").text
    assert "No Wang Bi commentary on chapter 66 in this corpus" in client.get("/chapter/66").text


@pytest.mark.parametrize("path", ["/chapter/0", "/chapter/82", "/chapter/-1", "/api/chapter/0", "/api/chapter/82"])
def test_chapter_out_of_range(client, path):
    assert client.get(path).status_code in (404, 422)


def test_chapter_bad_or_missing_base(client):
    assert client.get("/chapter/1", params={"base": "guodian"}).status_code == 400  # Guodian lacks ch.1
    assert client.get("/chapter/1", params={"base": "nonsense"}).status_code == 400
    assert client.get("/api/chapter/1", params={"base": "nonsense"}).status_code == 400


# ------------------------------------------------------------------ JSON API
def test_api_stats(client):
    d = client.get("/api/stats").json()
    assert d["witnesses"]["wangbi"]["chapters"] == 81 and d["witnesses"]["guodian"]["chapters"] == 31
    assert d["commentaries"]["xianger"]["chapters"] == 35 and d["commentaries"]["wangbi"]["chapters"] == 79
    assert d["canonical_clauses"] > 1000 and d["llm_providers"] == []
    assert d["baseline"]["catch_rate"] == 1.0 and d["baseline"]["retriever"] == "lexical_hybrid_bm25"


def test_api_chapter(client):
    d = client.get("/api/chapter/1").json()
    assert d["chapter"] == 1 and d["base"] == "wangbi" and "mawangdui_a" in d["witnesses"]
    assert d["missing_witnesses"] == ["guodian"]
    taboo = [o for o in d["diff"]["mawangdui_a"]["ops"] if o["variant_kind"] == "taboo"]
    assert taboo and (taboo[0]["base"], taboo[0]["other"]) == ("常", "恆")
    assert d["missing_commentaries"] == ["hanfeizi", "xianger"] or set(d["missing_commentaries"]) >= {"hanfeizi", "xianger"}
    d = client.get("/api/chapter/1", params={"base": "mawangdui_a"}).json()
    assert d["base"] == "mawangdui_a" and "wangbi" in d["diff"] and "mawangdui_a" not in d["diff"]
    d = client.get("/api/chapter/31").json()
    assert "wangbi" not in d["commentary"] or d["commentary"]["wangbi"] == []


def test_api_search(client):
    d = client.get("/api/search", params={"q": "straw dogs", "top_k": 4}).json()
    assert d["query"] == "straw dogs" and len(d["hits"]) == 4 and d["hits"][0]["chapter"] == 5
    assert {"citation_tag", "score", "matched_terms", "kind"} <= set(d["hits"][0])
    d = client.get("/api/search", params={"q": "water", "kind": "commentary", "tradition": ["suzhe"], "top_k": 5}).json()
    assert d["hits"] and {h["source_name"] for h in d["hits"]} == {"suzhe"}
    d = client.get("/api/search", params={"q": "water", "chapter": 8, "witness": ["wangbi"], "kind": "witness"}).json()
    assert [(h["source_name"], h["chapter"]) for h in d["hits"]] == [("wangbi", 8)]
    assert client.get("/api/search", params={"q": "x", "kind": "poem"}).status_code == 400
    assert client.get("/api/search").status_code == 422
    assert len(client.get("/api/search", params={"q": "道", "top_k": 1000}).json()["hits"]) <= 100


def test_api_ask_extractive(client):
    r = client.post("/api/ask", json={"query": "Compare Guodian and Wang Bi on Chapter 19",
                                      "mode": "extractive", "include_secondary": False})
    assert r.status_code == 200
    d = r.json()
    assert d["verified"] is True and d["abstained"] is False and d["mode"] == "extractive"
    assert d["report"]["n_failed"] == 0 and d["report"]["n_citations"] >= 8 and d["focal_chapters"] == [19]
    assert d["coverage_gaps"] == [] and d["hits"] and "citation_tag" in d["hits"][0]


def test_api_ask_false_premise_abstains(client):
    d = client.post("/api/ask", json={"query": "What does Wang Bi's commentary say about Chapter 31?"}).json()
    assert d["abstained"] and d["verified"] and d["coverage_gaps"][0]["target"] == "wangbi"
    assert d["coverage_gaps"][0]["chapter"] == 31 and "[C:wangbi:ch31" not in d["answer"]
    d = client.post("/api/ask", json={"query": "What does the Guodian text say in chapter 1?"}).json()
    assert d["abstained"] and d["coverage_gaps"][0]["target"] == "guodian" and "[W:guodian:ch1" not in d["answer"]


def test_api_ask_defaults_and_errors(client):
    assert client.post("/api/ask", json={"query": "straw dogs"}).json()["mode"] == "extractive"
    r = client.post("/api/ask", json={"query": "x", "mode": "llm"})
    assert r.status_code == 400 and "API_KEY" in r.json()["detail"]
    assert client.post("/api/ask", json={"query": "x", "mode": "bogus"}).status_code == 400
    assert client.post("/api/ask", json={}).status_code == 422


def test_api_verify(client):
    r = client.post("/api/verify", json={"text": '[W:mawangdui_a:ch1 "道可道也非恆道也"]', "strict": True})
    assert r.status_code == 200 and r.json()["passed"] is True
    d = client.post("/api/verify", json={"text": '[W:mawangdui_a:ch1 "非常道"] and [W:guodian:ch1 "道"]'}).json()
    assert d["passed"] is False and [c["reason"] for c in d["citations"]] == ["graph_mismatch", "chapter_not_extant"]
    assert "expected 恆, got 常" in d["citations"][0]["detail"]
    d = client.post("/api/verify", json={"text": "「道可道非常道」"}).json()
    assert d["passed"] is False and len(d["uncited_quotes"]) == 1
    d = client.post("/api/verify", json={"text": "「道可道非常道」", "strict": False}).json()
    assert d["passed"] is True and d["strict"] is False
    assert client.post("/api/verify", json={"strict": True}).status_code == 422


# ------------------------------------------------------------------ library
def test_library_page_empty(client):
    r = client.get("/library")
    assert r.status_code == 200 and "Local secondary library" in r.text and "No documents yet" in r.text
    assert 'enctype="multipart/form-data"' in r.text and "data/local/secondary.sqlite" in r.text
    assert_self_contained(r.text)


def test_library_upload_use_and_delete_flow(client, corpus_db, sec_db):
    md = ("# Scholar's Notes\n\nThe Mawangdui reading 恆 is not a simplification: it is a deliberate avoidance.\n"
          "Impartial heaven treats creatures as straw dogs, a ritual object discarded after use.").encode("utf-8")
    r = client.post("/library/upload", files={"file": ("scholar notes.md", md, "text/markdown")},
                    data={"title": "", "author": "R. Reader"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("/library")
    page = client.get("/library").text
    assert "scholar-notes" in page and "Scholar&#39;s Notes" in page and "R. Reader" in page
    assert sec_db.exists()
    # idempotent re-upload
    r = client.post("/library/upload", files={"file": ("scholar notes.md", md, "text/markdown")},
                    headers={"accept": "application/json"})
    assert r.status_code == 200 and r.json()["status"] == "unchanged" and r.json()["doc_id"] == "scholar-notes"
    # retrievable and answerable with the local library on, verified with S citations
    d = client.get("/api/search", params={"q": "ritual object discarded after use", "kind": "secondary",
                                          "include_secondary": True}).json()
    assert d["hits"] and d["hits"][0]["source_name"] == "scholar-notes" and d["hits"][0]["page"] == 1
    a = client.post("/api/ask", json={"query": "straw dogs ritual object discarded", "include_secondary": True}).json()
    assert a["verified"] and "## Secondary Local Notes" in a["answer"] and "[S:scholar-notes:p1" in a["answer"]
    v = client.post("/api/verify", json={"text": '[S:scholar-notes:p1 "a ritual object discarded after use"]'}).json()
    assert v["passed"] is True
    assert client.get("/api/stats").json()["secondary_docs"] == 1
    # delete
    assert client.delete("/library/scholar-notes").json() == {"deleted": "scholar-notes"}
    assert client.delete("/library/scholar-notes").status_code == 404
    assert "No documents yet" in client.get("/library").text
    v = client.post("/api/verify", json={"text": '[S:scholar-notes:p1 "a ritual object discarded after use"]'}).json()
    assert v["passed"] is False and v["citations"][0]["reason"] == "unknown_target"


def test_library_rejects_bad_uploads(client):
    r = client.post("/library/upload", files={"file": ("macro.docx", b"zzz", "application/octet-stream")})
    assert r.status_code == 400 and "unsupported" in r.json()["detail"]
    r = client.post("/library/upload", files={"file": ("empty.txt", b"   ", "text/plain")})
    assert r.status_code == 400
    r = client.post("/library/upload", files={"file": ("bad.pdf", b"%PDF-1.4 not really", "application/pdf")})
    assert r.status_code == 400
    assert client.post("/library/upload").status_code == 422


def test_library_pdf_upload(client):
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), "Pdf page about the valley spirit and the mysterious female.", fontsize=12)
    data = doc.tobytes()
    doc.close()
    r = client.post("/library/upload", files={"file": ("valley.pdf", data, "application/pdf")},
                    headers={"accept": "application/json"})
    assert r.status_code == 200 and r.json()["page_count"] == 1 and r.json()["status"] == "added"
    v = client.post("/api/verify", json={"text": '[S:valley:p1 "valley spirit and the mysterious female"]'}).json()
    assert v["passed"] is True
    assert client.delete("/library/valley").status_code == 200


# ------------------------------------------------------------------ helpers
def test_answer_html_marks_pass_and_fail_citations():
    from ddj_workbench.verifier import verify_answer

    text = '## Head\n- ok [W:wangbi:ch1 "道可道"]\n- bad [W:mawangdui_a:ch1 "非常道"]\nplain <b>'
    rep = verify_answer(text)
    out = str(answer_html(text, rep))
    assert "<h3>Head</h3>" in out and out.count('class="cite ok"') == 1 and out.count('class="cite bad"') == 1
    assert "graph_mismatch" in out and "&lt;b&gt;" in out and "<b>" not in out


def test_op_class_mapping():
    assert op_class({"tag": "lacuna"}) == "lacuna"
    assert op_class({"tag": "replace", "variant_kind": "taboo"}) == "taboo"
    assert op_class({"tag": "replace", "variant_kind": "orthographic"}) == "orthographic"
    assert op_class({"tag": "replace", "variant_kind": None}) == "substantive"


def test_create_app_requires_the_database(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_app(tmp_path / "missing.sqlite", tmp_path / "s.sqlite")


# ------------------------------------------------------------------ review fixes (c4b27cc3518b)
def test_index_blank_chapter_field_is_accepted(client):
    """The form always submits ``chapter=`` when the optional box is empty: that must not be a 422."""
    r = client.get("/?q=Compare+Guodian+and+Wang+Bi+on+Chapter+19&mode=extractive&chapter=")
    assert r.status_code == 200
    assert "CITATIONS VERIFIED" in r.text and "絕知棄辯" in r.text
    r = client.get("/", params={"q": "Compare Guodian and Wang Bi on Chapter 19", "chapter": "  "})
    assert r.status_code == 200 and "CITATIONS VERIFIED" in r.text
    r = client.get("/", params={"q": "water", "chapter": "8"})
    assert r.status_code == 200 and 'value="8"' in r.text and 'id="verifier-badge"' in r.text


@pytest.mark.parametrize("bad", ["99", "0", "abc", "-3", "1.5", "82"])
def test_index_invalid_chapter_shows_form_error_not_422(client, bad):
    r = client.get("/", params={"q": "Compare Guodian and Wang Bi on Chapter 19", "chapter": bad})
    assert r.status_code == 200
    assert "Chapter must be a whole number from 1 to 81" in r.text
    assert 'id="verifier-badge"' not in r.text


def test_library_delete_button_uses_data_attribute_not_js_interpolation(client, sec_db):
    from ddj_workbench import secondary

    try:
        secondary.add_document("note.txt", sec_db, data="A harmless note about the uncarved block.".encode(),
                               doc_id="safe-note.1")
        page = client.get("/library").text
        assert 'data-doc-id="safe-note.1"' in page
        assert 'onclick="del(this.dataset.docId)"' in page
        assert "del('" not in page
        assert "encodeURIComponent(id)" in page
    finally:
        secondary.delete_document("safe-note.1", sec_db)


def test_library_upload_cap_reads_at_most_limit_plus_one(client, monkeypatch):
    import ddj_workbench.web as web

    monkeypatch.setattr(web, "MAX_UPLOAD", 10)
    r = client.post("/library/upload", files={"file": ("big.txt", b"x" * 11, "text/plain")})
    assert r.status_code == 413
    r = client.post("/library/upload", files={"file": ("okfile.txt", b"y" * 10, "text/plain")},
                    headers={"accept": "application/json"})
    assert r.status_code == 200
    client.delete("/library/okfile")


def test_create_app_closes_synthesizer_on_shutdown(corpus_db, tmp_path, monkeypatch):
    # a fresh asyncio loop needs a loopback socketpair, which the offline guard in conftest refuses
    monkeypatch.undo()
    closed = []
    app = create_app(corpus_db, tmp_path / "s.sqlite")
    real_close = app.state.synth.close

    def spy():
        closed.append(True)
        real_close()

    app.state.synth.close = spy
    with TestClient(app) as c:
        assert c.get("/api/stats").status_code == 200
        assert not closed
    assert closed == [True]
