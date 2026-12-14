"""Guodian Chu bamboo-slip Laozi (郭店楚墓竹簡 老子 甲/乙/丙), from Chinese Wikisource.

The Wikisource transcription is in *Simplified* Chinese, written as diplomatic graphs with
inline readings, e.g. ``○（绝）智（知）弃卞（辩）`` followed by slip numbers (``1``, ``2`` ...).
The page does not mark received-chapter boundaries, so each bundle is cut into segments
by a deterministic procedure:

1. split the bundle into sentence units (keeping slip numbers in the raw text);
2. resolve every unit's reading (``X（Y）`` -> ``Y``; ``X〈Y〉`` scribal emendation -> ``Y``);
3. assign units to the *known sequence* of received chapters in that bundle with a
   monotone dynamic program scored by bigram overlap with the reference witnesses.

The known Guodian concordance (which received chapters occur in which bundle, in order) is
the standard one in the scholarly literature; the *boundaries* come from the text itself.

Output fields per segment:
  diplomatic_raw   original Wikisource text incl. slip numbers and inline glosses
  glossed_reading  Simplified reading with glosses/emendations applied, e.g. 绝知弃辩
  clean_text       the same reading converted to Traditional (self-contained table below),
                   e.g. 絕知棄辯, so it can be diffed against the other witnesses
"""
from __future__ import annotations

import re

from .common import LACUNA, bigrams, fold, monotone_assign

# Order of received chapters (or chapter parts) as they appear in each bundle.
BUNDLE_SEQUENCE = {
    "A": [19, 66, 46, 30, 15, 64, 37, 63, 2, 32, 25, 5, 16, 64, 56, 57, 55, 44, 40, 9],
    "B": [59, 48, 20, 13, 41, 52, 45, 54],
    "C": [17, 18, 35, 31, 64],
}
BUNDLE_LABELS = {"甲": "A", "乙": "B", "丙": "C"}

# Simplified -> Traditional, restricted to characters that occur on the Guodian page.
_S2T_PAIRS = (
    "万萬 与與 严嚴 丧喪 丰豐 临臨 为為 义義 乐樂 乔喬 乡鄉 乱亂 争爭 于於 众眾 伪偽 佥僉 兑兌 "
    "兽獸 军軍 几幾 则則 动動 厌厭 发發 听聽 启啟 员員 啬嗇 国國 圣聖 堕墮 壮壯 声聲 备備 复復 "
    "孙孫 学學 宠寵 宾賓 将將 尔爾 尘塵 属屬 广廣 废廢 弃棄 弥彌 强強 忧憂 怿懌 恒恆 恶惡 惊驚 "
    "战戰 执執 损損 无無 旧舊 杀殺 极極 气氣 沧滄 浊濁 涣渙 热熱 爱愛 犹猶 独獨 盗盜 礼禮 祸禍 "
    "穷窮 笃篤 纪紀 纷紛 终終 绐紿 绝絕 缨纓 胜勝 脱脫 苍蒼 虚虛 虽雖 见見 观觀 视視 誉譽 讳諱 "
    "识識 诎詘 谋謀 谓謂 贞貞 败敗 货貨 贱賤 贵貴 费費 贼賊 赛賽 辅輔 辩辯 达達 过過 进進 远遠 "
    "遗遺 邻鄰 释釋 镇鎮 长長 门門 闭閉 间間 闷悶 闻聞 随隨 难難 静靜 韦韋 须須 颂頌 饵餌 骄驕 "
    "鸟鳥 后後 馀餘 恻惻 恶惡 豊禮 豆屬 专專 亲親 虫蟲"
).split()
S2T: dict[str, str] = {p[0]: p[1] for p in _S2T_PAIRS if len(p) == 2}
# 豊 (the graph for 禮) and 豆 (read 屬) are Chu graphs given without a gloss in a few places
# on the page; they are *not* Simplified forms, so they are left untouched.
S2T.pop("豊", None)
S2T.pop("豆", None)


def to_traditional(s: str) -> str:
    return "".join(S2T.get(c, c) for c in s)


# --------------------------------------------------------------------------
# reading resolution
# --------------------------------------------------------------------------
_GLOSS_STOP = "，。；：？！（）〈〉\n"


def _units(s: str) -> list[list[str]]:
    """Tokenize into [graph, reading] pairs, applying glosses and emendations."""
    out: list[list[str]] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "（" and out:
            j = i + 1
            while j < n and s[j] not in _GLOSS_STOP:
                j += 1
            content = s[i + 1 : j]
            if j < n and s[j] == "）" and 0 < len(content) <= 4:
                out[-1][1] = content.split("=")[-1]
                i = j + 1
            else:
                # stray parenthesis (a slip number swallowed the closing one): keep 1 char
                if i + 1 < n and s[i + 1] not in _GLOSS_STOP:
                    out[-1][1] = s[i + 1]
                i += 2
            continue
        if ch == "〈" and out:
            j = s.find("〉", i + 1)
            if j < 0:
                i += 1
                continue
            out[-1][1] = "".join(u[1] for u in _units(s[i + 1 : j]))
            i = j + 1
            continue
        if ch in "）〉":
            i += 1
            continue
        out.append([ch, ch])
        i += 1
    return out


def resolve_reading(raw: str) -> str:
    """Simplified, glossed reading: slip numbers removed, glosses applied, dittos dropped.

    ``……`` (text lost at a slip break) is written as the lacuna sign ``□``.
    """
    s = re.sub(r"\d+", "", raw)
    s = re.sub(r"[ \t　\n]+", "", s)
    s = s.replace("……", LACUNA).replace("…", LACUNA)
    s = "".join(u[1] for u in _units(s))
    return s.replace("=", "")


# --------------------------------------------------------------------------
# page parsing
# --------------------------------------------------------------------------
def extract_section(wikitext: str) -> str:
    m = re.search(r"^=\s*老子（甲乙丙）\s*=\s*$", wikitext, re.M)
    if not m:
        raise ValueError("Guodian Laozi section not found")
    rest = wikitext[m.end():]
    n = re.search(r"^=[^=\n][^\n]*=\s*$", rest, re.M)
    return rest[: n.start()] if n else rest


def split_bundles(section: str) -> dict[str, str]:
    bundles: dict[str, list[str]] = {}
    cur = None
    for line in section.split("\n"):
        s = line.strip()
        if s in BUNDLE_LABELS:
            cur = BUNDLE_LABELS[s]
            bundles[cur] = []
            continue
        if cur is not None and s:
            bundles[cur].append(s)
    return {k: "".join(v) for k, v in bundles.items()}


_UNIT_RE = re.compile(r"[^。？！；：]+?(?:……|[。？！；：]|$)\s*\d*")


def split_units(text: str) -> list[str]:
    """Sentence units; a trailing slip number stays with the unit it follows."""
    return [m.group(0) for m in _UNIT_RE.finditer(text) if m.group(0).strip()]


def _cjk(s: str) -> str:
    return "".join(c for c in s if "一" <= c <= "鿿")


def _score_matrix(units, chapters, ref_bigrams):
    mat = []
    for u in units:
        bg = bigrams(fold(_cjk(to_traditional(resolve_reading(u)))))
        mat.append([float(len(bg & ref_bigrams.get(ch, set()))) for ch in chapters])
    return mat


def parse(wikitext: str, reference: dict[int, str]) -> list[dict]:
    """``reference``: received chapter -> reference text (Traditional) used for scoring."""
    ref_bigrams = {ch: bigrams(fold(_cjk(t))) for ch, t in reference.items()}
    bundles = split_bundles(extract_section(wikitext))
    out: list[dict] = []
    order = 0
    for bundle in ("A", "B", "C"):
        if bundle not in bundles:
            continue
        units = split_units(bundles[bundle])
        seq = BUNDLE_SEQUENCE[bundle]
        seg = monotone_assign(_score_matrix(units, seq, ref_bigrams), nonempty=True)
        for k, ch in enumerate(seq):
            raw = "".join(u for u, s in zip(units, seg) if s == k).strip()
            reading = resolve_reading(raw)
            clean = to_traditional(reading)
            order += 1
            out.append(
                {
                    "chapter": ch,
                    "bundle": bundle,
                    "segment": k + 1,
                    "witness_order": order,
                    "diplomatic_raw": raw,
                    "glossed_reading": reading,
                    "clean_text": clean,
                    "lacuna_count": clean.count(LACUNA),
                }
            )
    return out
