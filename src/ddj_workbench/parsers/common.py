"""Shared cleanup, normalization and splitting helpers for all parsers."""
from __future__ import annotations

import html
import re
from difflib import SequenceMatcher

# --------------------------------------------------------------------------
# Chinese numerals / chapter numbers
# --------------------------------------------------------------------------
_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
           "六": 6, "七": 7, "八": 8, "九": 9}


def parse_cn_number(s: str) -> int:
    """Parse '八十一' -> 81, '十二' -> 12, '二十' -> 20, '廿三' -> 23, '卅' -> 30, '一百三十一' -> 131."""
    s = s.strip()
    if not s:
        raise ValueError("empty numeral")
    if s.isdigit():
        return int(s)
    total = 0
    cur = 0
    seen = False
    for ch in s:
        if ch in _DIGITS:
            cur = _DIGITS[ch]
            seen = True
        elif ch == "十":
            total += (cur if cur else 1) * 10
            cur = 0
            seen = True
        elif ch == "廿":
            total += 20
            seen = True
        elif ch == "卅":
            total += 30
            seen = True
        elif ch == "百":
            total += (cur if cur else 1) * 100
            cur = 0
            seen = True
        else:
            raise ValueError(f"not a numeral: {s!r}")
    if not seen:
        raise ValueError(f"not a numeral: {s!r}")
    return total + cur


CN_NUM_CHARS = "零〇一二三四五六七八九十廿卅百"

# --------------------------------------------------------------------------
# Punctuation / character classes
# --------------------------------------------------------------------------
CLAUSE_PUNCT = "，。；：？！、﹕﹗﹖﹔﹐﹒,.;:?!"
OTHER_PUNCT = "「」『』“”‘’《》〈〉（）()[]【】—…·‧∠﹦=\"'"
LACUNA = "□"


def is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2FA1F
        or 0xF900 <= cp <= 0xFAFF
        or 0xE000 <= cp <= 0xF8FF  # private use (rare glyphs)
    )


def keep_chars(s: str, extra: str = "") -> str:
    """Only CJK ideographs (plus ``extra`` chars, e.g. the lacuna sign)."""
    return "".join(c for c in s if is_cjk(c) or c in extra)


# --------------------------------------------------------------------------
# Markup cleanup
# --------------------------------------------------------------------------
_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_REF_RE = re.compile(r"<ref[^>]*?/>|<ref[^>]*?>.*?</ref>", re.S)
_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_LINK_RE = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")
_CONVERTER_RE = re.compile(r"-\{(.*?)\}-", re.S)
_TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")


def strip_templates(text: str) -> str:
    """Remove (possibly nested) ``{{...}}`` templates."""
    prev = None
    while prev != text:
        prev = text
        text = _TEMPLATE_RE.sub("", text)
    return text


def strip_wikitext(text: str) -> str:
    text = _COMMENT_RE.sub("", text)
    text = _REF_RE.sub("", text)
    text = _LINK_RE.sub(r"\1", text)
    text = _CONVERTER_RE.sub(r"\1", text)  # language-converter markup -{谷}-
    text = strip_templates(text)
    text = _TAG_RE.sub("", text)
    text = text.replace("'''", "").replace("''", "")
    return html.unescape(text)


def unwrap_star_template(line: str) -> str | None:
    """``:{{*|text}}`` -> ``text`` (commentary line of Wang Bi / Heshang Gong)."""
    m = re.match(r"^:\s*\{\{\*\|(.*)\}\}\s*$", line.strip(), re.S)
    if m:
        return m.group(1).strip()
    return None


_PUNCT_NORM = str.maketrans({",": "，", "﹑": "、", ";": "；", ":": "：", "?": "？", "!": "！",
                             "﹗": "！", "﹕": "：", "﹔": "；", "﹖": "？", "﹐": "，"})


def normalize_punct(s: str) -> str:
    """Whitespace removal + ASCII/small-form punctuation -> full-width equivalents."""
    s = re.sub(r"[\s　​]+", "", s)
    return s.translate(_PUNCT_NORM)


def collapse_ws(s: str) -> str:
    return re.sub(r"[\s　​]+", "", s)


# --------------------------------------------------------------------------
# Variant folding (for matching / diffing only; never applied to stored text)
# --------------------------------------------------------------------------
# variant -> standard; one character -> one character, so positions are preserved.
FOLD = {
    "恆": "常", "恒": "常", "邦": "國", "弗": "不", "亡": "無", "无": "無",
    "爲": "為", "衆": "眾", "虚": "虛", "髙": "高", "逺": "遠", "徳": "德",
    "𤣥": "玄", "髪": "髮", "寳": "寶", "説": "說", "蚤": "早", "絶": "絕",
    "䘮": "喪", "彫": "雕", "强": "強", "脣": "唇", "麤": "粗", "鋭": "銳",
    "㣲": "微", "槖": "橐", "寜": "寧", "葢": "蓋", "灋": "法", "万": "萬",
    "耶": "邪", "隂": "陰", "僞": "偽", "噁": "惡", "乗": "乘", "谿": "溪",
    "霝": "靈", "愼": "慎", "啓": "啟", "歳": "歲", "于": "於", "汜": "氾", "汎": "氾", "槖": "橐", "籥": "龠", "逺": "遠", "户": "戶",
    "眞": "真", "疎": "疏", "没": "沒", "逹": "達", "孾": "嬰", "𩔖": "類", "脩": "修",
}
# Meaningful variants such as 聖/智 are intentionally NOT folded.


def fold(s: str) -> str:
    return "".join(FOLD.get(c, c) for c in s)


# --------------------------------------------------------------------------
# Clause splitting
# --------------------------------------------------------------------------
_SPLIT_RE = re.compile(r"([^" + re.escape(CLAUSE_PUNCT) + r"]+[" + re.escape(CLAUSE_PUNCT) + r"]*)")


def split_clauses(text: str) -> list[str]:
    """Split on clause punctuation, keeping the trailing punctuation on each clause."""
    out = []
    for m in _SPLIT_RE.finditer(text.replace("\n", "")):
        piece = m.group(1).strip()
        if keep_chars(piece):
            out.append(piece)
    return out


# --------------------------------------------------------------------------
# Position mapping between two strings (used by the clause grid)
# --------------------------------------------------------------------------
def map_positions(a: str, b: str) -> list[int]:
    """For each boundary 0..len(a) return the corresponding boundary in ``b``."""
    sm = SequenceMatcher(None, a, b, autojunk=False)
    ops = sm.get_opcodes()
    out = [0] * (len(a) + 1)
    for tag, i1, i2, j1, j2 in ops:
        for i in range(i1, i2 + 1):
            if i == i2 and i != len(a):
                continue  # boundary belongs to the following op
            if tag == "equal":
                out[i] = j1 + (i - i1)
            elif tag == "replace":
                out[i] = j1 + round((i - i1) * (j2 - j1) / (i2 - i1)) if i2 > i1 else j1
            elif tag == "delete":
                out[i] = j1
            else:  # insert (i1 == i2): boundary maps to the start of inserted text
                out[i] = j1
    if ops:
        out[len(a)] = len(b)
    return out


# --------------------------------------------------------------------------
# Monotone assignment DP (units -> ordered chapter list)
# --------------------------------------------------------------------------
def monotone_assign(scores: list[list[float]], nonempty: bool = False) -> list[int]:
    """Assign each unit u to a segment s(u) with s non-decreasing, maximizing the
    summed score. ``scores[u][s]``. With ``nonempty`` every segment gets >= 1 unit
    (requires len(units) >= len(segments)). Ties prefer the earliest segment, so the
    result is deterministic."""
    n = len(scores)
    if n == 0:
        return []
    m = len(scores[0])
    NEG = float("-inf")
    best = [[NEG] * m for _ in range(n)]
    back = [[0] * m for _ in range(n)]
    for s in range(m):
        if nonempty and s != 0:
            continue
        best[0][s] = scores[0][s]
    for u in range(1, n):
        for s in range(m):
            cands = []
            # stay in segment s
            if best[u - 1][s] > NEG:
                cands.append((best[u - 1][s], s))
            # advance from earlier segment(s)
            lo = s - 1 if nonempty else 0
            for p in range(lo, s):
                if p >= 0 and best[u - 1][p] > NEG:
                    cands.append((best[u - 1][p], p))
            if not cands:
                continue
            # prefer higher total; on ties prefer smaller previous segment index
            cands.sort(key=lambda t: (-t[0], t[1]))
            val, prev = cands[0]
            best[u][s] = val + scores[u][s]
            back[u][s] = prev
    end_s = m - 1 if nonempty else max(range(m), key=lambda s: (best[n - 1][s], -s))
    if best[n - 1][end_s] == NEG:
        raise ValueError("no feasible monotone assignment")
    seg = [0] * n
    s = end_s
    for u in range(n - 1, -1, -1):
        seg[u] = s
        s = back[u][s]
    return seg


def bigrams(s: str) -> set[str]:
    return {s[i : i + 2] for i in range(len(s) - 1)}


# --------------------------------------------------------------------------
# Reference-text matching helpers (shared by commentary parsers)
# --------------------------------------------------------------------------
def flat(s: str) -> str:
    """Folded ideographs only (for matching)."""
    return fold(keep_chars(s))


def ref_bigram_index(reference: dict[int, str]) -> dict[int, set[str]]:
    return {ch: bigrams(flat(t)) for ch, t in reference.items()}


def coverage(text: str, ref_bg: set[str]) -> float:
    """Fraction of ``text``'s bigrams that occur in the reference bigram set."""
    bg = bigrams(flat(text))
    if not bg:
        return 0.0
    return len(bg & ref_bg) / len(bg)
