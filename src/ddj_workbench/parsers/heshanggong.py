"""Heshang Gong edition: root text (81 chapters, with chapter titles) + clause-level commentary.

Two Wikisource pages: .../上 (Dao, chapters 1-37) and .../德經 (De, chapters 38-81).
"""
from __future__ import annotations

import re

from .wangbi import parse_star_chapters

_TITLE_RE = re.compile(r"^==\s*([^=\s][^=]*?)\s*==\s*$")


def parse(wikitext: str, first_chapter: int) -> list[dict]:
    chapters = parse_star_chapters(wikitext, header_re=_TITLE_RE)
    out = []
    for i, ch in enumerate(chapters):
        out.append(
            {
                "chapter": first_chapter + i,
                "title": ch["title"].strip(),
                "diplomatic_raw": "\n".join(ch["raw_lines"]),
                "clean_text": "".join(ch["root_lines"]),
                "root_lines": ch["root_lines"],
                "comments": ch["comments"],
            }
        )
    return out
