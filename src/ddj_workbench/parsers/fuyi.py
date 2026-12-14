"""Fu Yi edition (道德經古本篇): root text for 81 chapters (labels 44/45, 78/79 are swapped on the page)."""
from __future__ import annotations

import re

from .common import collapse_ws, normalize_punct, parse_cn_number, strip_wikitext

_NUM = "零〇一二三四五六七八九十廿卅百"
_HEAD_RE = re.compile(rf"^右?第([{_NUM}]+)章([{_NUM}]*)言?[。\.]?$")
_SKIP_RE = re.compile(r"^(唐太史令傅奕校定|道經古本篇上竟|德經古本篇下竟)$")


def parse(wikitext: str) -> list[dict]:
    chapters: list[dict] = []
    cur = None
    for line in wikitext.split("\n"):
        s = collapse_ws(line)
        if not s:
            continue
        m = _HEAD_RE.match(s)
        if m:
            cur = {
                "chapter": parse_cn_number(m.group(1)),
                "wordcount_prefix": s,
                "raw": [line.strip()],
                "lines": [],
            }
            chapters.append(cur)
            continue
        if cur is None or s.startswith("==") or s.startswith("{{") or _SKIP_RE.match(s):
            continue
        cur["raw"].append(line.strip())
        cur["lines"].append(normalize_punct(strip_wikitext(s)))
    # Fu Yi's own labels swap 44/45 and 78/79 relative to the received order, but the
    # *content* order is the received order. The received chapter is therefore the
    # position in the page; the page's own label is kept in ``title`` / diplomatic_raw.
    out = []
    for pos, ch in enumerate(chapters, start=1):
        out.append(
            {
                "chapter": pos,
                "label_chapter": ch["chapter"],
                "title": ch["wordcount_prefix"].split("章")[0].lstrip("右") + "章",
                "diplomatic_raw": "\n".join(ch["raw"]),
                "clean_text": "".join(ch["lines"]),
                "root_lines": ch["lines"],
                "comments": [],
            }
        )
    return out
