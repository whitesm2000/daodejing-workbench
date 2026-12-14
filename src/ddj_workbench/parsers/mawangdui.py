"""Mawangdui silk manuscripts A and B, parsed from the *expanded* Wikisource HTML.

The Wikisource pages are built from ``{{transclude pages|...}}`` templates, so the raw
wikitext is useless; we parse the output of ``action=parse``. Chapters appear in the
manuscript's own order (De first: 38, 39, 41, 40, ...; then Dao). Editorial page/line
markers (``span.pagenum``) are dropped from ``clean_text``; lacuna signs (``□``) are
preserved and counted.
"""
from __future__ import annotations

import re
from html.parser import HTMLParser

from .common import LACUNA, parse_cn_number

_COLOPHON_RE = re.compile(r"《[德道]》[零〇一二三四五六七八九十廿卅百千]+")
_HEAD_RE = re.compile(r"^\s*(\d+)\s*-\s*章")
_SKIP_CLASSES = ("pagenum", "mw-editsection")


_VOID_TAGS = frozenset({"area", "base", "col", "embed", "hr", "img", "input", "link", "meta",
                        "param", "source", "track", "wbr"})


class _Extractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.events: list[tuple] = []
        self._stack: list[bool] = []  # per open tag: does it start a skip region?
        self._skip = 0
        self._heading: str | None = None
        self._buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "br":
            if self._heading is None and not self._skip:
                self.events.append(("br",))
            return
        if tag in _VOID_TAGS:  # never closed: must not unbalance the skip stack
            return
        cls = a.get("class", "") or ""
        skip = tag in ("style", "script") or any(c in cls for c in _SKIP_CLASSES)
        if cls and "toc" in cls.split():
            skip = True
        self._stack.append(skip)
        if skip:
            self._skip += 1
        if tag in ("h2", "h3") and not self._skip:
            self._heading = tag
            self._buf = []
            self._hid = a.get("id", "")

    def handle_endtag(self, tag):
        if tag == "br" or tag in _VOID_TAGS:
            return
        if tag in ("h2", "h3") and self._heading == tag:
            self.events.append((tag, "".join(self._buf).strip(), self._hid))
            self._heading = None
        if self._stack:
            skip = self._stack.pop()
            if skip:
                self._skip -= 1

    def handle_data(self, data):
        if self._skip:
            return
        if self._heading is not None:
            self._buf.append(data)
        else:
            self.events.append(("text", data))


def parse(html_text: str) -> list[dict]:
    ex = _Extractor()
    ex.feed(html_text)
    chapters: list[dict] = []
    section = None
    cur = None
    for ev in ex.events:
        kind = ev[0]
        if kind == "h2":
            section = {"德經": "de", "道經": "dao"}.get(ev[1])
            cur = None
        elif kind == "h3":
            m = _HEAD_RE.match(ev[1])
            if not m or section is None:
                cur = None
                continue
            cur = {"received_chapter": int(m.group(1)), "heading": ev[1], "section": section, "parts": []}
            chapters.append(cur)
        elif kind == "text" and cur is not None:
            cur["parts"].append(ev[1])
        elif kind == "br" and cur is not None:
            cur["parts"].append("\n")
    out = []
    for order, ch in enumerate(chapters, start=1):
        raw = "".join(ch["parts"]).replace("\u200b", "")
        raw_lines = [ln.strip() for ln in raw.split("\n")]
        raw_lines = [ln for ln in raw_lines if ln]
        diplomatic = "\n".join(raw_lines)
        clean = _COLOPHON_RE.sub("", "".join(raw_lines))
        clean = re.sub(r"[\s\u3000]+", "", clean)
        # editorial marks that are not graphs: paragraph/punctuation signs and ditto marks
        clean = re.sub(r"[\u2220\u221f\u2027\ufe66]", "", clean)
        out.append(
            {
                "chapter": ch["received_chapter"],
                "witness_order": order,
                "section": ch["section"],
                "title": ch["heading"],
                "diplomatic_raw": diplomatic,
                "clean_text": clean,
                "lacuna_count": clean.count(LACUNA),
            }
        )
    return out
