"""Han Feizi 解老 and 喻老: paragraphs linked to received chapters via quoted Daodejing lines."""
from __future__ import annotations

import re

from .common import bigrams, flat, normalize_punct, ref_bigram_index, strip_wikitext

_QUOTE_RE = re.compile(r"「([^「」]+)」")
MIN_QUOTE_CHARS = 4
MIN_COVERAGE = 0.75


def paragraphs(wikitext: str) -> list[str]:
    body = re.sub(r"^\{\{header2.*?\n\}\}", "", wikitext, count=1, flags=re.S | re.I)
    body = body.replace("<onlyinclude>", "").replace("</onlyinclude>", "")
    body = strip_wikitext(body)
    return [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]


def match_quote(quote: str, idx: dict[int, set[str]], prefer_near: int | None = None):
    """Best received chapter for a quoted line, or None."""
    q = flat(quote)
    if len(q) < MIN_QUOTE_CHARS:
        return None
    bg = bigrams(q)
    best = []
    top = 0.0
    for ch, ref in idx.items():
        cov = len(bg & ref) / len(bg)
        if cov > top + 1e-9:
            top, best = cov, [ch]
        elif abs(cov - top) <= 1e-9:
            best.append(ch)
    if top < MIN_COVERAGE:
        return None
    if prefer_near is not None:
        return min(best, key=lambda c: (abs(c - prefer_near), c))
    return min(best)


def parse(wikitext: str, reference: dict[int, str]) -> list[dict]:
    idx = ref_bigram_index(reference)
    rows = []
    prev = None
    for para in paragraphs(wikitext):
        by_chapter: dict[int, list[str]] = {}
        for m in _QUOTE_RE.finditer(para):
            quote = normalize_punct(m.group(1)).strip("，。；：？！")
            ch = match_quote(quote, idx, prev)
            if ch is None:
                continue
            by_chapter.setdefault(ch, []).append(quote)
            prev = ch
        for ch in sorted(by_chapter):
            rows.append(
                {
                    "chapter": ch,
                    "anchor_quote": "｜".join(by_chapter[ch]),
                    "commentary_text": normalize_punct(para),
                    "alignment_method": "quoted_ddj_bigram",
                }
            )
    return rows
