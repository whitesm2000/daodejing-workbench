"""Xiang'er commentary (老子想爾注, Celestial Masters), chapters 3-37.

Layout on Wikisource: the quoted root text is written ``“'''...'''”`` and is followed by the
commentary up to the next quote. The page carries no chapter numbers, so every
(quote, commentary) unit is assigned to a received chapter (3..37) by a monotone dynamic
program scored by bigram overlap of the quote with the reference witnesses.
"""
from __future__ import annotations

import re

from .common import (
    bigrams,
    flat,
    monotone_assign,
    normalize_punct,
    ref_bigram_index,
    strip_wikitext,
)

FIRST_CHAPTER = 3
LAST_CHAPTER = 37

_QUOTE_RE = re.compile(r"“'''(.+?)'''”", re.S)
_EDITORIAL_RE = re.compile(r"（(?:原書為殘卷|下缺)[^）]*）")


def split_units(wikitext: str) -> tuple[str, list[tuple[str, str]]]:
    """Return (lead_fragment, [(quote, commentary), ...])."""
    body = wikitext.split("{{PD-old}}")[0]
    body = re.sub(r"^\{\{Header.*?\}\}", "", body, count=1, flags=re.S | re.I)
    body = strip_wikitext(body.replace("'''", "\x00")).replace("\x00", "'''")
    body = _EDITORIAL_RE.sub("", body)
    body = body.replace("老子想爾注", "", 1)
    matches = list(_QUOTE_RE.finditer(body))
    lead = normalize_punct(body[: matches[0].start()]) if matches else ""
    units = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        units.append((normalize_punct(m.group(1)), normalize_punct(body[m.end() : end])))
    return lead, units


def parse(wikitext: str, reference: dict[int, str]) -> list[dict]:
    lead, units = split_units(wikitext)
    chapters = [c for c in sorted(reference) if FIRST_CHAPTER <= c <= LAST_CHAPTER]
    idx = ref_bigram_index({c: reference[c] for c in chapters})
    mat = []
    for quote, _ in units:
        bg = bigrams(flat(quote))
        mat.append([float(len(bg & idx[c])) for c in chapters])
    seg = monotone_assign(mat)
    rows = []
    # ``lead`` (the fragment before the first surviving quote, a comment on a quote lost
    # with the missing opening of the scroll) has no anchor and is deliberately not emitted.
    for (quote, comm), s in zip(units, seg):
        if not comm:
            continue
        rows.append(
            {
                "chapter": chapters[s],
                "anchor_quote": quote,
                "commentary_text": comm,
                "alignment_method": "quote_bigram_monotone",
            }
        )
    return rows
