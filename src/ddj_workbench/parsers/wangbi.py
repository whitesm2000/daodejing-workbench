"""Wang Bi edition: root text (81 chapters) + clause-level Wang Bi commentary."""
from __future__ import annotations

import re

from .common import normalize_punct, parse_cn_number, strip_wikitext, unwrap_star_template

_CH_RE = re.compile(r"^==\s*([零〇一二三四五六七八九十廿卅百]+)章\s*==\s*$")
_ANY_H_RE = re.compile(r"^=+[^=].*$")


def section_for(chapter: int) -> str:
    return "dao" if chapter <= 37 else "de"


def parse_star_chapters(wikitext: str, header_re=_CH_RE, number_from_title=None) -> list[dict]:
    """Shared parser for the ``root line`` + ``:{{*|comment}}`` layout.

    Returns [{chapter(None until numbered), title, raw_lines, root_lines, comments}].
    ``header_re`` must match level-2 chapter headings; any other heading ends a chapter.
    """
    chapters: list[dict] = []
    cur = None
    pending: list[str] | None = None  # multi-line comment accumulator
    last_root_idx = -1
    for line in wikitext.split("\n"):
        stripped = line.strip()
        if pending is not None:
            pending.append(stripped)
            if stripped.endswith("}}"):
                body = unwrap_star_template("\n".join(pending))
                cur["raw_lines"].append("\n".join(pending))
                if body is not None and cur is not None:
                    cur["comments"].append({"line_index": last_root_idx,
                                            "text": normalize_punct(strip_wikitext(body))})
                pending = None
            continue
        m = header_re.match(stripped)
        if m:
            cur = {"title": m.group(1), "raw_lines": [], "root_lines": [], "comments": []}
            chapters.append(cur)
            last_root_idx = -1
            continue
        if _ANY_H_RE.match(stripped) and stripped.startswith("="):
            cur = None  # a different heading (e.g. afterword) ends the chapter body
            continue
        if cur is None or not stripped:
            continue
        if stripped.startswith(":{{*|"):
            if stripped.endswith("}}"):
                body = unwrap_star_template(stripped)
                cur["raw_lines"].append(stripped)
                if body is not None:
                    cur["comments"].append({"line_index": last_root_idx,
                                            "text": normalize_punct(strip_wikitext(body))})
            else:
                pending = [stripped]
            continue
        if stripped.startswith(":"):
            continue  # attribution / indentation lines
        root = normalize_punct(strip_wikitext(stripped))
        if not root:
            continue
        cur["raw_lines"].append(stripped)
        cur["root_lines"].append(root)
        last_root_idx = len(cur["root_lines"]) - 1
    return chapters


def parse(wikitext: str) -> list[dict]:
    chapters = parse_star_chapters(wikitext)
    out = []
    for ch in chapters:
        num = parse_cn_number(ch["title"])
        out.append(
            {
                "chapter": num,
                "title": None,
                "diplomatic_raw": "\n".join(ch["raw_lines"]),
                "clean_text": "".join(ch["root_lines"]),
                "root_lines": ch["root_lines"],
                "comments": ch["comments"],
            }
        )
    return out
