"""Su Zhe 老子解 (四庫全書本), 卷上 (ch. 1-37) and 卷下 (ch. 38-81).

Chapter headers are ``章第N`` markers, either inside a ``{{SK anchor|...章第N}}`` line or glued
to the end of the preceding commentary line. Inside a chapter, lines that are (nearly)
quotations of the root text are lemmas (``anchor_quote``); the other lines are Su Zhe's
commentary. The postscripts after chapter 81 are cut off.
"""
from __future__ import annotations

import re

from .common import (
    coverage,
    flat,
    parse_cn_number,
    ref_bigram_index,
    strip_templates,
)

_NUM = "一二三四五六七八九十"
_HEAD_RE = re.compile(rf"章第([{_NUM}]+)")
_ANCHOR_RE = re.compile(r"^\{\{SK anchor\|([^{}]*)\}\}$")
_INLINE_ANCHOR_RE = re.compile(r"\{\{SK anchor\|([^{}]*)\}\}")
_EDITORIAL_RE = re.compile(r"（[^（）]*）")
LEMMA_COVERAGE = 0.75
_POSTSCRIPT_MARK = "題老子道德經後"


def _prepare(wikitext: str) -> list[str]:
    m = re.search(r"<poem>(.*?)</poem>", wikitext, re.S)
    body = m.group(1) if m else wikitext
    body = re.sub(r"\{\{SK notes\|([^{}]*)\}\}", r"（\1）", body)
    body = re.sub(r"\{\{SKchar\|[^{}]*\}\}", "〓", body)
    body = re.sub(r"\{\{YL\|([^{}]*)\}\}", r"\1", body)
    lines = []
    for ln in body.split("\n"):
        s = ln.strip().strip("　").strip()
        if not s:
            continue
        a = _ANCHOR_RE.match(s)
        if a:
            lines.append("\x01" + a.group(1))  # anchor marker
        else:
            # inline anchors keep their lemma text (only the template wrapper is removed)
            lines.append(strip_templates(_INLINE_ANCHOR_RE.sub(r"\1", s)))
    return lines


def _cov(text: str, ref: set) -> float:
    """Lemma coverage, ignoring （一作…）-style editorial notes."""
    return coverage(_EDITORIAL_RE.sub("", text), ref)


def _split_glued_lemma(line: str, ref: set) -> list[str]:
    """A lemma written on the same line as its commentary -> [lemma, commentary].

    The cut is the prefix with the best running score (+1 per bigram found in the root
    text, -1.5 otherwise), which stops where the quotation turns into commentary.
    """
    if _cov(line, ref) >= LEMMA_COVERAGE or len(line) < 14:
        return [line]
    f = flat(line)
    if len(f) != len(line):  # punctuation/odd chars present: keep it simple
        return [line]
    best_n, best_score, run = 0, 0.0, 0.0
    for i in range(len(f) - 1):
        run += 1.0 if f[i : i + 2] in ref else -1.5
        if run > best_score:
            best_score, best_n = run, i + 2
    if best_n >= 6 and coverage(line[:best_n], ref) >= 0.85 and best_n < len(line) - 4:
        return [line[:best_n], line[best_n:]]
    return [line]


def parse(wikitext: str, reference: dict[int, str]) -> list[dict]:
    idx = ref_bigram_index(reference)
    lines = _prepare(wikitext)
    # 1. cut into chapters at 章第N markers
    chapters: list[dict] = []
    cur = None
    for k, ln in enumerate(lines):
        is_anchor = ln.startswith("\x01")
        text = ln[1:] if is_anchor else ln
        m = None
        for mm in _HEAD_RE.finditer(text):
            m = mm  # last marker on the line
        if m and (is_anchor and m.end() == len(text) or (not is_anchor and m.end() == len(text))):
            num = parse_cn_number(m.group(1))
            before = text[: m.start()]
            if is_anchor:
                head_only = True
            else:
                head_only = False
                # glued header: the title is the longest suffix of ``before`` that is a prefix
                # of the next line's text
                nxt = lines[k + 1] if k + 1 < len(lines) else ""
                nxt = nxt[1:] if nxt.startswith("\x01") else nxt
                title_len = 0
                for L in range(min(8, len(before)), 1, -1):
                    if flat(before[-L:]) and flat(nxt).startswith(flat(before[-L:])):
                        title_len = L
                        break
                if title_len:
                    before = before[:-title_len]
                if cur is not None and before:
                    cur["lines"].append(before)
            cur = {"chapter": num, "lines": []}
            chapters.append(cur)
            continue
        if cur is None:
            continue
        if re.fullmatch(r"老子解卷[上下]", text) or re.fullmatch(r"<[^>]*>", text):
            continue
        cur["lines"].append(text)
    # 2. cut postscripts after the last chapter
    for ch in chapters:
        cut = False
        kept = []
        for ln in ch["lines"]:
            if cut:
                continue
            if _POSTSCRIPT_MARK in ln:
                ln = ln.split(_POSTSCRIPT_MARK)[0]
                cut = True
            if ln:
                kept.append(ln)
        ch["lines"] = kept
    # 3. lemma / commentary units per chapter
    rows = []
    for ch in chapters:
        ref = idx.get(ch["chapter"], set())
        lemma: list[str] = []
        comm: list[str] = []
        units: list[tuple[list[str], list[str]]] = []

        def flush():
            if comm:
                units.append((list(lemma), list(comm)))

        expanded: list[str] = []
        for ln in ch["lines"]:
            expanded.extend(_split_glued_lemma(ln, ref))
        for ln in expanded:
            if _cov(ln, ref) >= LEMMA_COVERAGE:
                if comm:
                    flush()
                    lemma, comm = [], []
                lemma.append(ln)
            else:
                comm.append(ln)
        flush()
        for lem, com in units:
            rows.append(
                {
                    "chapter": ch["chapter"],
                    "anchor_quote": "".join(lem) if lem else None,
                    "commentary_text": "".join(com),
                    "alignment_method": "章第N_header+lemma_coverage",
                }
            )
    return rows
