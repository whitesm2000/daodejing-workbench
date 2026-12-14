"""Local research workbench: FastAPI + Jinja2, one self-contained page style, zero CDN requests.

Run with ``python.exe -m ddj_workbench.cli serve`` (binds 127.0.0.1 by default).
"""
from __future__ import annotations

import html
import json
import os
import re
import sqlite3
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from jinja2 import DictLoader, Environment, select_autoescape
from markupsafe import Markup
from pydantic import BaseModel

from . import align, secondary
from .retrieval import DEFAULT_DB, LexicalHybridRetriever
from .secondary import DEFAULT_SECONDARY_DB
from .synthesize import (ERA_ORDER, TRADITION_NAME, WITNESS_LABEL, WITNESS_NAME, WITNESS_ORDER, LLMUnavailable,
                         Synthesizer, available_providers)
from .verifier import Verifier, VerificationReport, parse_citations

MAX_UPLOAD = 50 * 1024 * 1024
ERA_LABEL = dict(ERA_ORDER)

# --------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------


def answer_html(text: str, report: VerificationReport | None) -> Markup:
    """Escape the answer, wrap each citation in a status-coloured span, render ## / ### / - lines."""
    status = {}
    if report is not None:
        for c in report.citations:
            status[c.span] = c
    cites, bad = parse_citations(text)
    spans = sorted([(c.start, c.end) for c in cites] + [(s, e) for s, e, _ in bad])

    def render_inline(seg_start: int, seg_end: int) -> str:
        out, pos = [], seg_start
        for s, e in spans:
            if e <= seg_start or s >= seg_end:
                continue
            out.append(html.escape(text[pos:s]))
            c = status.get((s, e))
            ok = c is not None and c.status == "verified"
            title = "verified" if ok else (f"{c.reason}: {c.detail or ''}" if c else "unchecked")
            out.append(f'<span class="cite {"ok" if ok else "bad"}" title="{html.escape(title, quote=True)}">'
                       f"{html.escape(text[s:e])}</span>")
            pos = e
        out.append(html.escape(text[pos:seg_end]))
        return "".join(out)

    html_lines, in_ul, offset = [], False, 0
    for line in text.split("\n"):
        start, end = offset, offset + len(line)
        offset = end + 1
        if line.startswith("- "):
            if not in_ul:
                html_lines.append("<ul>")
                in_ul = True
            html_lines.append(f"<li>{render_inline(start + 2, end)}</li>")
            continue
        if in_ul:
            html_lines.append("</ul>")
            in_ul = False
        if line.startswith("### "):
            html_lines.append(f"<h4>{render_inline(start + 4, end)}</h4>")
        elif line.startswith("## "):
            html_lines.append(f"<h3>{render_inline(start + 3, end)}</h3>")
        elif line.strip():
            html_lines.append(f"<p>{render_inline(start, end)}</p>")
    if in_ul:
        html_lines.append("</ul>")
    return Markup("\n".join(html_lines))


def op_class(op: dict) -> str:
    if op["tag"] == "lacuna":
        return "lacuna"
    if op.get("variant_kind") == "taboo":
        return "taboo"
    if op.get("variant_kind") == "orthographic":
        return "orthographic"
    return "substantive"


def inline_marks(other_text: str, ops: list[dict]) -> list[tuple[str, str]]:
    """(char, css class) for the witness text, marking characters that participate in a diff op."""
    prepared = align.prepare_for_diff(other_text)
    cls = [""] * len(prepared)
    for o in ops:
        if o["tag"] in ("replace", "insert", "lacuna"):
            for i in range(o["other_pos"], min(len(prepared), o["other_pos"] + len(o["other"]))):
                cls[i] = op_class(o)
    return list(zip(prepared, cls))


def clause_native_marks(marks: list[tuple[str, str]], entries: list[dict] | None) -> list[tuple[str, str]]:
    """Inline marks for a punctuated witness computed per clause, in the witness's own clause order, from the
    clause-aligned within-clause ops (so a merely reordered exact clause is not painted as a global-diff
    substitution). Falls back to ``marks`` (global diff ops) when there is no clause alignment."""
    entries = entries or []
    if any(e.get("other_index") is not None for e in entries):
        own = sorted((e for e in entries if e.get("other_index") is not None), key=lambda e: e["other_index"])
    else:  # unpunctuated witness: clauses are projected onto the base grid, already in base order
        own = [e for e in entries if e.get("other_text")]
    if not own:
        return marks
    clause_marks = [m for e in own for m in inline_marks(e["other_text"], e["ops"])]
    if [c for c, _ in clause_marks] != [c for c, _ in marks]:
        return marks
    return clause_marks


# --------------------------------------------------------------------------
# Templates (inline: one stylesheet, no external requests)
# --------------------------------------------------------------------------
CSS = """
:root{--paper:#f4ecd8;--paper2:#ece1c6;--ink:#2b2118;--muted:#6f6350;--rule:#cdbf9d;--accent:#7a2e1d;
--taboo:#e7a727;--ortho:#7d8a99;--subst:#b3262e;--lac:#9b9b9b;--ok:#2f6b3a;--bad:#a1232a}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:17px/1.65 "Noto Serif CJK TC","Source Han Serif TC","Songti TC","PMingLiU","Georgia","Times New Roman",serif}
a{color:var(--accent)}
header.top{background:var(--ink);color:var(--paper);padding:.7rem 1.2rem;display:flex;gap:1.4rem;align-items:baseline;flex-wrap:wrap}
header.top a{color:var(--paper);text-decoration:none;border-bottom:1px solid transparent}
header.top a:hover{border-color:var(--paper)}
header.top .brand{font-size:1.2rem;letter-spacing:.04em}
main{max-width:1100px;margin:0 auto;padding:1.2rem}
h1,h2,h3,h4{font-weight:600;line-height:1.25}
h2{border-bottom:1px solid var(--rule);padding-bottom:.2rem;margin-top:1.8rem}
.card{background:#fbf6e8;border:1px solid var(--rule);border-radius:6px;padding:.8rem 1rem;margin:.8rem 0}
label{font-size:.9rem;color:var(--muted)}
input[type=text],input[type=number],select,textarea{font:inherit;padding:.4rem .5rem;border:1px solid var(--rule);background:#fffdf5;border-radius:4px}
input.q{width:100%}
button,.btn{font:inherit;background:var(--accent);color:#fff;border:0;border-radius:4px;padding:.45rem 1rem;cursor:pointer;text-decoration:none;display:inline-block}
button.secondary{background:#6b5f4b}
.row{display:flex;gap:1rem;flex-wrap:wrap;align-items:center;margin:.5rem 0}
fieldset{border:1px solid var(--rule);border-radius:4px;padding:.3rem .8rem}
fieldset legend{font-size:.85rem;color:var(--muted)}
.badge{display:inline-block;padding:.12rem .6rem;border-radius:999px;font-size:.82rem;color:#fff;font-family:system-ui,sans-serif}
.badge.ok{background:var(--ok)}.badge.bad{background:var(--bad)}
.badge.taboo{background:var(--taboo);color:#2b2118}.badge.orthographic{background:var(--ortho)}
.badge.substantive{background:var(--subst)}.badge.lacuna{background:var(--lac)}
.badge.n{background:#6b5f4b}
.verifier{font-size:1.05rem;padding:.7rem 1rem;border-radius:6px;border:2px solid;margin:.8rem 0}
.verifier.ok{border-color:var(--ok);background:#e7f1e3}.verifier.bad{border-color:var(--bad);background:#f6e0df}
.cite{font-family:"Noto Serif CJK TC","Source Han Serif TC","PMingLiU",serif;padding:0 .2rem;border-radius:3px;font-size:.93rem}
.cite.ok{background:#dfeedb;border-bottom:2px solid var(--ok)}.cite.bad{background:#f4d4d3;border-bottom:2px solid var(--bad)}
.notice{border-left:4px solid var(--taboo);background:#fbf0d3;padding:.4rem .8rem;margin:.4rem 0}
details.ev{border:1px solid var(--rule);border-radius:4px;margin:.3rem 0;background:#fffdf5}
details.ev summary{cursor:pointer;padding:.35rem .6rem;font-size:.92rem}
details.ev .body{padding:.3rem .8rem .6rem;border-top:1px dashed var(--rule)}
table{border-collapse:collapse;width:100%}
th,td{border:1px solid var(--rule);padding:.3rem .5rem;text-align:left;vertical-align:top;font-size:.95rem}
th{background:var(--paper2)}
.matrix .wit{display:grid;grid-template-columns:230px 1fr;gap:.6rem;padding:.5rem 0;border-bottom:1px dotted var(--rule)}
.matrix .name{font-size:.92rem}.matrix .txt{font-size:1.15rem;letter-spacing:.04em;word-break:break-all}
.matrix .txt .taboo{background:var(--taboo)}.matrix .txt .orthographic{background:#c4cbd3}
.matrix .txt .substantive{background:#f0b8bb;color:#6a0f15}.matrix .txt .lacuna{background:#dcdcdc}
.era{border-left:4px solid var(--accent);padding-left:.8rem;margin:1rem 0}
.era .c{margin:.5rem 0}.lemma{color:var(--muted);font-size:.9rem}
nav.chapters a{display:inline-block;min-width:2rem;text-align:center;padding:.1rem .3rem;margin:1px;border:1px solid var(--rule);border-radius:3px;text-decoration:none;font-size:.85rem;background:#fbf6e8}
.muted{color:var(--muted)}
nav.chapters a.active{background:var(--ink);color:var(--paper);border-color:var(--ink);font-weight:700}
.badge.ro{background:#2f5d8a}
.showcase{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.8rem;margin:.6rem 0}
.showcase .card{margin:0;display:flex;flex-direction:column;gap:.35rem}
.showcase h3{margin:0;font-size:1.02rem}.showcase p{margin:0;font-size:.93rem;color:var(--muted)}
.showcase .links{display:flex;gap:.5rem;flex-wrap:wrap;margin-top:auto}
.showcase .links a{font-size:.88rem;padding:.25rem .7rem}
.legend{display:flex;gap:.4rem;flex-wrap:wrap;align-items:center;margin:.4rem 0}
.pill{display:inline-block;padding:.05rem .5rem;border-radius:999px;font-size:.76rem;color:#fff;font-family:system-ui,sans-serif;white-space:normal;margin-left:.3rem}
.pill.reordered{background:#4b3b8f}.pill.divergent{background:#8a5a2b}.pill.absent,.pill.extra{background:#6b5f4b}
.badge.reordered{background:#4b3b8f}
table.clauses{table-layout:fixed}
table.clauses th,table.clauses td{overflow-wrap:anywhere;word-break:break-all}
table.clauses td.cid{font-size:.8rem;color:var(--muted);word-break:normal}
table.clauses td.txt{font-size:1.08rem;letter-spacing:.03em}
table.clauses .taboo{background:var(--taboo)}table.clauses .orthographic{background:#c4cbd3}
table.clauses .substantive{background:#f0b8bb;color:#6a0f15}table.clauses .lacuna{background:#dcdcdc}
details.raw{margin:.6rem 0}details.raw summary{cursor:pointer;font-size:.95rem;padding:.3rem 0}
.tablewrap{overflow-x:auto}
@media(max-width:700px){.matrix .wit{grid-template-columns:1fr}body{font-size:16px}.showcase{grid-template-columns:1fr}}
"""

BASE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{% block title %}Daodejing Workbench{% endblock %}</title>
<style>{{ css|safe }}</style></head><body>
<header class="top"><span class="brand">道德經 Workbench</span>
<a href="/">Research</a><a href="/chapter/1">Chapters</a><a href="/library">Library</a>
<a href="/api/stats">Stats (JSON)</a>{% if read_only %}<span class="badge ro">Read-Only Demo</span>{% endif %}</header>
<main>{% block body %}{% endblock %}</main></body></html>"""

INDEX = """{% extends "base" %}{% block body %}
<h1>Stratified research query</h1>
<form method="get" action="/" class="card">
 <input class="q" type="text" name="q" value="{{ q }}" placeholder="e.g. Compare Guodian and Wang Bi on Chapter 19" autofocus>
 <div class="row">
  <fieldset><legend>Mode</legend>
   <label><input type="radio" name="mode" value="extractive" {{ 'checked' if mode=='extractive' }}> Extractive (offline)</label>
   <label><input type="radio" name="mode" value="llm" {{ 'checked' if mode=='llm' }}> Frontier LLM
   {% if providers %}<span class="badge n">{{ providers|join(', ') }}</span>{% else %}<span class="badge n">no API key set</span>{% endif %}</label>
  </fieldset>
  <label>Chapter <input type="number" min="1" max="81" name="chapter" value="{{ chapter or '' }}" style="width:5rem"></label>
  {% if not read_only %}<label><input type="checkbox" name="secondary" value="1" {{ 'checked' if secondary }}> include local library</label>{% endif %}
 </div>
 <div class="row">
  <fieldset><legend>Witnesses</legend>{% for w in witness_ids %}
   <label><input type="checkbox" name="witness" value="{{ w }}" {{ 'checked' if w in sel_w }}> {{ wname[w] }}</label>{% endfor %}</fieldset>
  <fieldset><legend>Commentators</legend>{% for t, lab in eras %}
   <label><input type="checkbox" name="tradition" value="{{ t }}" {{ 'checked' if t in sel_t }}> {{ tname[t] }}</label>{% endfor %}</fieldset>
 </div>
 <button type="submit">Ask</button>
</form>
{% if error %}<div class="verifier bad">{{ error }}</div>{% endif %}
{% if result %}
 <div class="verifier {{ 'ok' if result.verified else 'bad' }}" id="verifier-badge">
  <span class="badge {{ 'ok' if result.verified else 'bad' }}">{{ 'CITATIONS VERIFIED' if result.verified else 'NOT VERIFIED' }}</span>
  {{ result.report.n_verified }}/{{ result.report.n_citations }} citations verified against the corpus,
  {{ result.report.uncited_quotes|length }} uncited quotations. mode: {{ result.mode }}{% if result.retried %} (one repair retry used){% endif %}
  {% if result.abstained %}<br><span class="badge taboo">coverage gap</span> part of the question asks about text that is not extant; see the notices.{% endif %}
  {% if not result.verified %}<ul>{% for ln in result.report.failure_lines() %}<li>{{ ln }}</li>{% endfor %}</ul>{% endif %}
 </div>
 <div class="card" id="answer">{{ answer_html }}</div>
 <h2>Retrieved evidence ({{ result.hits|length }})</h2>
 {% for h in result.hits %}
  <details class="ev"><summary><span class="badge n">{{ h.kind }}</span> {{ h.source_name }}{% if h.chapter %} ch{{ h.chapter }}{% endif %}{% if h.page %} p{{ h.page }}{% endif %}
   <span class="muted">score {{ '%.2f'|format(h.score) }}</span> <span class="cite">{{ h.anchor_quote[:48] }}</span></summary>
   <div class="body"><div class="lemma">{{ h.era }}{% if h.lemma %} · {{ 'document' if h.kind=='secondary' else 'lemma' }}: {{ h.lemma[:80] }}{% endif %}</div>
   <p>{{ h.text[:900] }}</p><code>{{ h.citation_tag }}</code></div></details>
 {% endfor %}
{% else %}
 {% if read_only %}<div class="card" id="readonly-note"><span class="badge ro">Read-Only Demo</span>
  This is a public, read-only demo of the corpus, retrieval and citation verifier. Document upload and deletion are disabled;
  run the workbench locally to index your own PDFs.</div>{% endif %}
 <h2>Flagship examples</h2>
 <div class="showcase" id="showcase">
  <div class="card"><h3>Ch. 19 &mdash; Excavated Guodian Reordering &amp; Divergence</h3>
   <p>Guodian places 絕巧棄利 and 盜賊亡有 before 民復孝慈; clause alignment shows the reordering instead of noisy substitutions.</p>
   <div class="links"><a class="btn" href="/?q=Compare+Guodian+and+Wang+Bi+on+Chapter+19">Ask</a><a class="btn secondary" href="/chapter/19">Chapter matrix</a></div></div>
  <div class="card"><h3>Ch. 1 &mdash; Han Naming Taboo (恆 vs 常)</h3>
   <p>Mawangdui preserves 恆; the received texts write 常 in its place, avoiding the personal name of Emperor Wen of Han.</p>
   <div class="links"><a class="btn" href="/?q=Compare+Mawangdui+A+and+Wang+Bi+on+Chapter+1">Ask</a><a class="btn secondary" href="/chapter/1">Chapter matrix</a></div></div>
  <div class="card"><h3>Ch. 31 &mdash; False-Premise Abstention Trap</h3>
   <p>No Wang Bi commentary exists for this chapter; the workbench abstains and reports the coverage gap instead of inventing one.</p>
   <div class="links"><a class="btn" href="/?q=What+does+Wang+Bi%27s+commentary+say+about+Chapter+31%3F">Ask</a><a class="btn secondary" href="/chapter/31">Chapter matrix</a></div></div>
  <div class="card"><h3>Ch. 38 &mdash; Four-Era Commentary Comparison</h3>
   <p>Han Feizi, Heshang Gong, Wang Bi and Su Zhe on one chapter, stratified by era.</p>
   <div class="links"><a class="btn" href="/?q=Compare+Han+Feizi%2C+Heshang+Gong%2C+Wang+Bi%2C+and+Su+Zhe+on+Chapter+38">Ask</a><a class="btn secondary" href="/chapter/38">Chapter matrix</a></div></div>
 </div>
 <form class="card" id="verify-form" onsubmit="return ddjVerify(event)">
  <span class="badge ok">citation verifier</span> Paste a cited passage; every <code>[W:..]</code> / <code>[C:..]</code> / <code>[DDJ:..]</code> citation is mechanically checked against the corpus.
  <div class="row"><input type="text" id="verify-text" style="flex:1;min-width:16rem" aria-label="text with citations"
   value="[W:wangbi:ch1 &quot;道可道非常道&quot;]"><button type="submit">Verify</button></div>
  <div id="verify-result" class="muted" aria-live="polite"></div></form>
 <script>
 async function ddjVerify(ev){ ev.preventDefault();
  const out=document.getElementById('verify-result'); out.textContent='checking...';
  try{ const r=await fetch('/api/verify',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({text:document.getElementById('verify-text').value})});
   const d=await r.json();
   if(r.ok && d.n_citations===0 && (!d.uncited_quotes || d.uncited_quotes.length===0)){
    out.textContent='No citations found — paste text containing [W:...] or [C:...] tags to verify.'; return false; }
   out.textContent=r.ok ? ((d.passed?'VERIFIED':'NOT VERIFIED')+': '+d.n_verified+'/'+d.n_citations+' citations verified') : ('error: '+(d.detail||r.status));
  }catch(e){ out.textContent='error: '+e; } return false; }
 </script>
 <p class="muted">Other things to try: <a href="/?q=straw+dogs+and+the+bellows">straw dogs and the bellows</a>.
 Machine-readable: <code>POST /api/verify</code>.</p>
{% endif %}
{% endblock %}"""

CHAPTER = """{% extends "base" %}{% block title %}Chapter {{ ch }}{% endblock %}{% block body %}
<h1>Chapter {{ ch }} <span class="muted" style="font-size:1rem">witness matrix and commentary timeline</span></h1>
<nav class="chapters">{% if ch>1 %}<a href="/chapter/{{ ch-1 }}?base={{ base }}">&larr;</a>{% endif %}
{% for n in range(1,82) %}<a href="/chapter/{{ n }}?base={{ base }}"{% if n==ch %} class="active" aria-current="page"{% endif %}>{{ n }}</a>{% endfor %}
{% if ch<81 %}<a href="/chapter/{{ ch+1 }}?base={{ base }}">&rarr;</a>{% endif %}</nav>
<form method="get" class="row"><label>Base witness
 <select name="base" onchange="this.form.submit()">{% for w in base_options %}<option value="{{ w }}" {{ 'selected' if w==base }}>{{ wname[w] }}</option>{% endfor %}</select></label>
 <span class="legend"><span class="badge taboo">taboo</span> <span class="badge orthographic">orthographic</span> <span class="badge substantive">substantive</span> <span class="badge lacuna">lacuna</span> <span class="badge reordered">reordered</span></span></form>
<h2>Witnesses</h2>
<div class="matrix">
{% for w in witnesses %}
 <div class="wit"><div class="name"><b>{{ w.name }}</b><br><span class="muted">{{ w.era }}</span><br>
  {% if w.lacuna_count %}<span class="badge lacuna">{{ w.lacuna_count }} lacuna{{ 's' if w.lacuna_count!=1 }}</span>{% endif %}
  {% if w.id==base %}<span class="badge n">base</span>{% endif %}</div>
  <div class="txt">{% for seg in w.segments %}<div>{% if seg.bundle %}<span class="muted" style="font-size:.8rem">bundle {{ seg.bundle }} </span>{% endif %}
   {% for c, cls in seg.marks %}{% if cls %}<span class="{{ cls }}">{{ c }}</span>{% else %}{{ c }}{% endif %}{% endfor %}</div>{% endfor %}</div></div>
{% endfor %}
{% for w in missing %}<div class="wit"><div class="name"><b>{{ w.name }}</b></div><div class="muted">No text for this chapter ({{ w.note }}).</div></div>{% endfor %}
</div>
<h2>Clause-by-Clause Parallel Alignment against {{ wname[base] }}</h2>
{% if clause_rows %}
<p class="muted">Each base clause is matched to its best counterpart in every witness, so a passage that a witness moves is shown
 next to its base clause and badged <span class="pill reordered">reordered</span> with its position in that witness.</p>
<div class="legend" id="clause-legend"><span class="badge taboo">taboo</span> <span class="badge orthographic">orthographic</span>
 <span class="badge substantive">substantive</span> <span class="badge lacuna">lacuna</span> <span class="badge reordered">reordered</span></div>
<div class="tablewrap"><table id="clause-table" class="clauses"><tr><th style="width:5.5rem">#</th><th>{{ wname[base] }}</th>
{% for w in clause_witnesses %}<th>{{ wname[w] }}</th>{% endfor %}</tr>
{% for r in clause_rows %}<tr><td class="cid">{{ r.clause_id or '+' }}</td><td class="txt">{{ r.base_text or '' }}</td>
{% for c in r.cells %}<td class="txt">{% if c.entry %}{% for ch_, cls in c.marks %}{% if cls %}<span class="{{ cls }}">{{ ch_ }}</span>{% else %}{{ ch_ }}{% endif %}{% endfor %}
{% if not c.marks %}<span class="muted">&mdash;</span>{% endif %}
{% if c.entry.status in ('reordered','reordered_divergent') %}<span class="pill reordered">reordered &larr; #{{ c.entry.other_index }}</span>{% endif %}
{% if c.entry.status in ('divergent','reordered_divergent') %}<span class="pill divergent">divergent</span>{% endif %}
{% if c.entry.status in ('absent','extra') %}<span class="pill {{ c.entry.status }}">{{ c.entry.status }}</span>{% endif %}
{% else %}<span class="muted">&mdash;</span>{% endif %}</td>{% endfor %}</tr>{% endfor %}</table></div>
{% else %}<p class="muted">No other witness is extant for this chapter.</p>{% endif %}
<h2>Differences against {{ wname[base] }}</h2>
<details class="raw"><summary>Full global character diff ops ({{ diff_rows|length }})</summary>
{% if diff_rows %}<table id="diff-table"><tr><th>witness</th><th>kind</th><th>{{ wname[base] }}</th><th>witness reads</th><th>note</th></tr>
{% for r in diff_rows %}<tr><td>{{ r.witness }}</td><td><span class="badge {{ r.cls }}">{{ r.cls }}</span></td>
<td>{{ r.base or '∅' }}</td><td>{{ r.other or '∅' }}</td><td>{{ r.explanation or '' }}</td></tr>{% endfor %}</table>
{% else %}<p class="muted">No differences.</p>{% endif %}</details>
<h2>Commentary timeline</h2>
{% for t, label in eras %}
 <div class="era"><h3>{{ label }}</h3>
 {% if comm[t] %}{% for c in comm[t] %}<div class="c">{% if c.lemma %}<div class="lemma">on: {{ c.lemma }}</div>{% endif %}{{ c.text }}</div>{% endfor %}
 {% else %}<p class="muted">No {{ tname[t] }} commentary on chapter {{ ch }} in this corpus.</p>{% endif %}</div>
{% endfor %}
{% endblock %}"""

LIBRARY = """{% extends "base" %}{% block body %}
<h1>Local secondary library</h1>
<p class="muted">PDFs, Markdown and text notes stay on this machine in <code>data/local/secondary.sqlite</code> (git-ignored).
Cite them as <code>[S:&lt;doc_id&gt;:p&lt;page&gt; "quote"]</code>.</p>
{% if read_only %}<div class="card" id="readonly-note"><span class="badge ro">Read-Only Demo</span>
 Public read-only demo: document upload and deletion are disabled. Run the workbench locally to index your own PDFs.</div>
{% else %}<form class="card" method="post" action="/library/upload" enctype="multipart/form-data">
 <div class="row"><input type="file" name="file" accept=".pdf,.md,.markdown,.txt" required>
 <input type="text" name="title" placeholder="title (optional)"><input type="text" name="author" placeholder="author (optional)">
 <button type="submit">Upload</button></div></form>{% endif %}
{% if message %}<div class="notice">{{ message }}</div>{% endif %}
<table id="docs"><tr><th>doc_id</th><th>title</th><th>author</th><th>pages</th><th>chunks</th><th>added</th><th></th></tr>
{% for d in docs %}<tr><td><code>{{ d.doc_id }}</code></td><td>{{ d.title }}</td><td>{{ d.author or '' }}</td><td>{{ d.page_count }}</td><td>{{ d.n_chunks }}</td><td>{{ d.added_at }}</td>
<td>{% if not read_only %}<button class="secondary" data-doc-id="{{ d.doc_id }}" onclick="del(this.dataset.docId)">Delete</button>{% endif %}</td></tr>
{% else %}<tr><td colspan="7" class="muted">No documents yet.</td></tr>{% endfor %}</table>
{% if not read_only %}<script>
async function del(id){ if(!confirm('Delete '+id+'?')) return;
 const r = await fetch('/library/'+encodeURIComponent(id), {method:'DELETE'});
 if(r.ok) location.reload(); else alert('delete failed'); }
</script>{% endif %}
{% endblock %}"""

_env = Environment(loader=DictLoader({"base": BASE, "index": INDEX, "chapter": CHAPTER, "library": LIBRARY}),
                   autoescape=select_autoescape(default=True, default_for_string=True))


def render(name: str, **ctx) -> HTMLResponse:
    return HTMLResponse(_env.get_template(name).render(css=CSS, **ctx))


# --------------------------------------------------------------------------
# API models
# --------------------------------------------------------------------------
class AskBody(BaseModel):
    query: str
    mode: str = "extractive"
    include_secondary: bool = False
    top_k: int = 10
    provider: str | None = None
    chapters: list[int] | None = None
    witnesses: list[str] | None = None
    traditions: list[str] | None = None


class VerifyBody(BaseModel):
    text: str
    strict: bool = True


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------
READ_ONLY_MESSAGE = ("Public read-only demo: document upload and deletion are disabled. "
                     "Run locally to index your own PDFs.")


def env_read_only() -> bool:
    """``DDJ_READ_ONLY`` = 1 / true / yes (case-insensitive) switches the public demo mode on."""
    return os.environ.get("DDJ_READ_ONLY", "").strip().lower() in ("1", "true", "yes")


def create_app(db_path: str | Path = DEFAULT_DB, secondary_db_path: str | Path = DEFAULT_SECONDARY_DB,
               read_only: bool | None = None) -> FastAPI:
    db_path, secondary_db_path = Path(db_path), Path(secondary_db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"corpus database not found: {db_path}")
    if read_only is None:
        read_only = env_read_only()
    # the public demo never opens the local secondary library: its documents are not part of the corpus
    synth = Synthesizer(db_path, None if read_only else secondary_db_path)

    def page(name: str, **ctx) -> HTMLResponse:
        return render(name, read_only=read_only, **ctx)

    def forbid_when_read_only() -> None:
        if read_only:
            raise HTTPException(403, READ_ONLY_MESSAGE)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            synth.close()

    app = FastAPI(title="Daodejing Workbench", docs_url=None, redoc_url=None, lifespan=lifespan)
    lock = threading.Lock()
    app.state.synth = synth
    app.state.read_only = read_only

    if read_only:
        @app.middleware("http")
        async def reject_library_mutations(request: Request, call_next):
            # answered before the router parses any (possibly large or malformed) multipart body
            if request.url.path.startswith("/library") and request.method not in ("GET", "HEAD", "OPTIONS"):
                return JSONResponse({"detail": READ_ONLY_MESSAGE}, status_code=403)
            return await call_next(request)

    def ro() -> sqlite3.Connection:
        return sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)

    def run_ask(body: AskBody):
        with lock:
            return synth.answer(body.query, mode=body.mode, top_k=body.top_k,
                                include_secondary=body.include_secondary and not read_only, provider=body.provider,
                                chapters=body.chapters, witnesses=body.witnesses, traditions=body.traditions)

    # -- chapter data ---------------------------------------------------------
    def chapter_data(ch: int, base: str) -> dict:
        conn = ro()
        try:
            rows = conn.execute(
                "SELECT witness_id, witness_name, era, witness_order, section, bundle, lacuna_count, chapter_title, "
                "clean_text FROM witness_chapters WHERE received_chapter=? ORDER BY witness_id, witness_order",
                (ch,)).fetchall()
            by_w: dict[str, list[dict]] = {}
            for wid, wname, era, order, section, bundle, lac, title, text in rows:
                by_w.setdefault(wid, []).append({"witness_order": order, "section": section, "bundle": bundle,
                                                 "lacuna_count": lac, "title": title, "clean_text": text,
                                                 "name": wname, "era": era})
            texts = {w: "".join(r["clean_text"] for r in v) for w, v in by_w.items()}
            if base not in texts:
                raise KeyError(base)
            diff = align.diff_witness_texts(texts, base=base)
            clause_res = align.clause_diff_texts(texts, chapter=ch, base=base)
            comm: dict[str, list[dict]] = {}
            for tid, author, era, clause, anchor, text in conn.execute(
                    "SELECT tradition_id, author, era, clause_index, anchor_quote, commentary_text FROM commentaries "
                    "WHERE received_chapter=? ORDER BY tradition_id, commentary_id", (ch,)):
                comm.setdefault(tid, []).append({"clause_index": clause, "lemma": anchor, "text": text,
                                                 "author": author, "era": era})
        finally:
            conn.close()
        return {"witnesses": by_w, "texts": texts, "diff": diff, "clause": clause_res, "commentary": comm}

    # -- HTML -------------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    def index(request: Request, q: str = "", mode: str = "extractive", chapter: str = "",
              witness: list[str] = Query(default=[]), tradition: list[str] = Query(default=[]),
              secondary: str = ""):
        chapter_raw = (chapter or "").strip()
        chapter_int: int | None = None
        chapter_error = None
        if chapter_raw:
            if chapter_raw.isascii() and chapter_raw.isdigit() and 1 <= int(chapter_raw) <= 81:
                chapter_int = int(chapter_raw)
            else:
                chapter_error = "Chapter must be a whole number from 1 to 81."
        ctx = dict(q=q, mode=mode if mode in ("extractive", "llm") else "extractive", chapter=chapter_int,
                   secondary=bool(secondary), sel_w=witness, sel_t=tradition, witness_ids=WITNESS_ORDER,
                   wname=WITNESS_NAME, tname=TRADITION_NAME, eras=ERA_ORDER, providers=available_providers(),
                   result=None, error=chapter_error, answer_html="")
        if q.strip() and chapter_error is None:
            body = AskBody(query=q, mode=ctx["mode"], include_secondary=bool(secondary),
                           chapters=[chapter_int] if chapter_int else None, witnesses=witness or None,
                           traditions=tradition or None)
            try:
                res = run_ask(body)
                ctx["result"] = res
                ctx["answer_html"] = answer_html(res.answer, res.report)
            except LLMUnavailable as exc:
                ctx["error"] = str(exc)
        return page("index", **ctx)

    @app.get("/chapter/{chapter}", response_class=HTMLResponse)
    def chapter_page(chapter: int, base: str = "wangbi"):
        if not 1 <= chapter <= 81:
            raise HTTPException(404, "chapters run from 1 to 81")
        try:
            data = chapter_data(chapter, base)
        except KeyError:
            raise HTTPException(400, f"base witness {base!r} has no text for chapter {chapter}")
        diff = data["diff"]["witnesses"]
        witnesses, missing, diff_rows = [], [], []
        for wid in WITNESS_ORDER:
            segs = data["witnesses"].get(wid)
            if not segs:
                missing.append({"id": wid, "name": WITNESS_LABEL[wid],
                                "note": "lacuna in the manuscript tradition" if wid == "guodian" else "not extant"})
                continue
            ops = diff.get(wid, {}).get("ops", [])
            marks_all = inline_marks(data["texts"][wid], ops) if wid != base else None
            if marks_all is not None:
                marks_all = clause_native_marks(marks_all, data["clause"]["witnesses"].get(wid))
            segments = []
            sizes = [len(align.prepare_for_diff(seg["clean_text"])) for seg in segs]
            split_marks = marks_all is not None and len(segs) > 1 and sum(sizes) == len(marks_all)
            pos = 0
            for seg, n in zip(segs, sizes):
                if wid == base or marks_all is None or (len(segs) > 1 and not split_marks):
                    segments.append({"bundle": seg["bundle"], "marks": [(c, "") for c in seg["clean_text"]]})
                elif len(segs) > 1:
                    segments.append({"bundle": seg["bundle"], "marks": marks_all[pos:pos + n]})
                    pos += n
                else:
                    segments.append({"bundle": seg["bundle"], "marks": marks_all})
            if wid != base:
                for o in ops:
                    diff_rows.append({"witness": WITNESS_NAME[wid], "cls": op_class(o), "base": o["base"],
                                      "other": o["other"], "explanation": o["explanation"]})
            witnesses.append({"id": wid, "name": WITNESS_LABEL[wid], "era": segs[0]["era"],
                              "lacuna_count": sum(s["lacuna_count"] for s in segs), "segments": segments})
        comm = {t: data["commentary"].get(t, []) for t, _ in ERA_ORDER}
        clause = data["clause"]
        clause_witnesses = [w for w in WITNESS_ORDER if w in clause["witnesses"]]
        clause_rows = []
        for row in align.clause_alignment_rows(clause):
            cells = []
            for wid in clause_witnesses:
                entry = row["cells"].get(wid)
                marks = inline_marks(entry["other_text"], entry["ops"]) if entry else []
                cells.append({"entry": entry, "marks": marks})
            clause_rows.append({"clause_id": row["clause_id"], "base_text": row["base_text"], "cells": cells})
        return page("chapter", ch=chapter, base=base, base_options=[w for w in WITNESS_ORDER if w in data["texts"]],
                    wname=WITNESS_NAME, tname=TRADITION_NAME, witnesses=witnesses, missing=missing,
                    diff_rows=diff_rows, eras=ERA_ORDER, comm=comm,
                    clause_rows=clause_rows if clause_witnesses else [], clause_witnesses=clause_witnesses)

    @app.get("/healthz")
    def healthz():
        conn = ro()
        try:
            chapters = conn.execute("SELECT COUNT(DISTINCT received_chapter) FROM witness_chapters").fetchone()[0]
            witness_rows = conn.execute("SELECT COUNT(*) FROM witness_chapters").fetchone()[0]
            commentary_rows = conn.execute("SELECT COUNT(*) FROM commentaries").fetchone()[0]
        finally:
            conn.close()
        return {"status": "ok", "chapters": chapters, "witness_rows": witness_rows,
                "commentary_rows": commentary_rows, "read_only": read_only}

    @app.get("/library", response_class=HTMLResponse)
    def library(message: str = ""):
        docs = [] if read_only else secondary.list_documents(secondary_db_path)
        return page("library", docs=docs, message="" if read_only else message)

    @app.post("/library/upload", dependencies=[Depends(forbid_when_read_only)])
    async def library_upload(request: Request, file: UploadFile = File(...), title: str = Form(""),
                             author: str = Form("")):
        data = await file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "file too large (50 MB limit)")
        name = Path(file.filename or "upload").name
        try:
            info = secondary.add_document(Path(name), secondary_db_path, title=title or None,
                                          author=author or None, data=data)
        except secondary.SecondaryError as exc:
            raise HTTPException(400, str(exc))
        if "application/json" in request.headers.get("accept", ""):
            return JSONResponse(info)
        return RedirectResponse(f"/library?message={info['status']}:+{info['doc_id']}", status_code=303)

    @app.delete("/library/{doc_id}", dependencies=[Depends(forbid_when_read_only)])
    def library_delete(doc_id: str):
        if not secondary.delete_document(doc_id, secondary_db_path):
            raise HTTPException(404, f"no document {doc_id!r}")
        return {"deleted": doc_id}

    # -- JSON API -----------------------------------------------------------------
    @app.get("/api/stats")
    def api_stats():
        conn = ro()
        try:
            wit = {w: {"rows": n, "chapters": d, "lacunae": lac or 0} for w, n, d, lac in conn.execute(
                "SELECT witness_id, COUNT(*), COUNT(DISTINCT received_chapter), SUM(lacuna_count) "
                "FROM witness_chapters GROUP BY witness_id ORDER BY witness_id")}
            com = {t: {"rows": n, "chapters": d} for t, n, d in conn.execute(
                "SELECT tradition_id, COUNT(*), COUNT(DISTINCT received_chapter) FROM commentaries "
                "GROUP BY tradition_id ORDER BY tradition_id")}
            clauses = conn.execute("SELECT COUNT(*) FROM canonical_clauses").fetchone()[0]
        finally:
            conn.close()
        docs = [] if read_only else secondary.list_documents(secondary_db_path)
        baseline = None
        rp = db_path.parents[1] / "eval" / "baseline_m2_report.json"
        if rp.exists():
            r = json.loads(rp.read_text(encoding="utf-8"))
            baseline = {"retriever": r["retriever"], "overall": r["retrieval"]["overall"],
                        "catch_rate": r["hallucination_suite"]["catch_rate"]}
        return {"witnesses": wit, "commentaries": com, "canonical_clauses": clauses,
                "secondary_docs": len(docs), "llm_providers": available_providers(), "baseline": baseline}

    @app.get("/api/chapter/{chapter}")
    def api_chapter(chapter: int, base: str = "wangbi"):
        if not 1 <= chapter <= 81:
            raise HTTPException(404, "chapters run from 1 to 81")
        try:
            data = chapter_data(chapter, base)
        except KeyError:
            raise HTTPException(400, f"base witness {base!r} has no text for chapter {chapter}")
        return {"chapter": chapter, "base": base,
                "witnesses": {w: v for w, v in data["witnesses"].items()},
                "diff": data["diff"]["witnesses"],
                "clause_alignment": data["clause"],
                "commentary": {t: data["commentary"].get(t, []) for t, _ in ERA_ORDER},
                "missing_witnesses": [w for w in WITNESS_ORDER if w not in data["witnesses"]],
                "missing_commentaries": [t for t, _ in ERA_ORDER if t not in data["commentary"]]}

    @app.get("/api/search")
    def api_search(q: str, top_k: int = 10, kind: str | None = None, include_secondary: bool = False,
                   chapter: list[int] = Query(default=[]), witness: list[str] = Query(default=[]),
                   tradition: list[str] = Query(default=[])):
        if kind is not None and kind not in ("witness", "commentary", "clause", "secondary"):
            raise HTTPException(400, "kind must be witness, commentary, clause or secondary")
        top_k = max(1, min(top_k, 100))
        with lock:
            hits = synth.retriever.retrieve(q, top_k, kind=kind, witnesses=witness or None,
                                            traditions=tradition or None, chapters=chapter or None,
                                            include_secondary=include_secondary and not read_only)
        return {"query": q, "hits": [h.to_dict() for h in hits]}

    @app.post("/api/ask")
    def api_ask(body: AskBody):
        if body.mode not in ("extractive", "llm"):
            raise HTTPException(400, "mode must be 'extractive' or 'llm'")
        try:
            res = run_ask(body)
        except LLMUnavailable as exc:
            raise HTTPException(400, str(exc))
        return res.to_dict()

    @app.post("/api/verify")
    def api_verify(body: VerifyBody):
        sec = secondary_db_path if (secondary_db_path.exists() and not read_only) else None
        with Verifier(db_path, sec) as v:
            return v.verify(body.text, strict=body.strict).to_dict()

    return app
