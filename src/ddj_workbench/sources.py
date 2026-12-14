"""Declarative registry of every Chinese Wikisource page used by the corpus.

All text comes from the official MediaWiki API of zh.wikisource.org.
"""
from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import quote

API_URL = "https://zh.wikisource.org/w/api.php"
SITE_URL = "https://zh.wikisource.org/wiki/"
LICENSE = "CC BY-SA 4.0 (Wikisource); underlying text public domain"
USER_AGENT = (
    "DaodejingWorkbench/0.1 (https://github.com/jpark-research/daodejing-workbench; "
    "research) Python-urllib/3.11"
)
MIN_INTERVAL_SECONDS = 0.8

WIKITEXT = "wikitext"
PARSE_HTML = "parse_html"


@dataclass(frozen=True)
class Source:
    source_id: str
    page_title: str
    fetch_mode: str  # wikitext | parse_html
    kind: str  # witness | commentary
    group: str  # witness_id or tradition_id this page feeds

    @property
    def filename(self) -> str:
        return self.source_id + (".wiki.txt" if self.fetch_mode == WIKITEXT else ".parsed.html")

    @property
    def url(self) -> str:
        return SITE_URL + quote(self.page_title.replace(" ", "_"), safe="/:()_")


SOURCES: tuple[Source, ...] = (
    Source("guodian", "郭店楚墓竹簡", WIKITEXT, "witness", "guodian"),
    Source("mawangdui_a", "老子 (帛書甲本)", PARSE_HTML, "witness", "mawangdui_a"),
    Source("mawangdui_b", "老子 (帛書乙本)", PARSE_HTML, "witness", "mawangdui_b"),
    Source("wangbi", "道德經 (王弼本)", WIKITEXT, "witness", "wangbi"),
    Source("heshanggong_shang", "老子河上公章句/上", WIKITEXT, "witness", "heshanggong"),
    Source("heshanggong_de", "老子河上公章句/德經", WIKITEXT, "witness", "heshanggong"),
    Source("fuyi", "道德經古本篇", WIKITEXT, "witness", "fuyi"),
    Source("hanfeizi_jielao", "韓非子/解老", WIKITEXT, "commentary", "hanfeizi"),
    Source("hanfeizi_yulao", "韓非子/喻老", WIKITEXT, "commentary", "hanfeizi"),
    Source("xianger", "老子想爾注", WIKITEXT, "commentary", "xianger"),
    Source("suzhe_shang", "老子解 (四庫全書本)/卷上", WIKITEXT, "commentary", "suzhe"),
    Source("suzhe_xia", "老子解 (四庫全書本)/卷下", WIKITEXT, "commentary", "suzhe"),
)

SOURCE_BY_ID = {s.source_id: s for s in SOURCES}

# witness_id -> (display name, era)
WITNESSES = {
    "guodian": ("郭店楚簡《老子》", "Warring States, c. 300 BCE"),
    "mawangdui_a": ("馬王堆帛書甲本", "Early Han, c. 195-180 BCE"),
    "mawangdui_b": ("馬王堆帛書乙本", "Early Han, c. 180-168 BCE"),
    "wangbi": ("王弼本", "Wei, c. 240 CE"),
    "heshanggong": ("河上公本", "Han / Six Dynasties"),
    "fuyi": ("傅奕本 (道德經古本篇)", "Tang, c. 600 CE"),
}

# tradition_id -> (author, era, school, work_title)
TRADITIONS = {
    "hanfeizi": ("韓非", "Warring States, c. 250 BCE", "Legalist / statecraft", "韓非子·解老/喻老"),
    "heshanggong": ("河上公", "Han / Six Dynasties", "Cosmological / self-cultivation / governance", "老子河上公章句"),
    "xianger": ("(Celestial Masters)", "Late Han, c. 2nd-3rd c. CE", "Religious Daoism (Celestial Masters)", "老子想爾注"),
    "wangbi": ("王弼", "Wei-Jin, 226-249 CE", "Xuanxue (philosophical)", "老子注"),
    "suzhe": ("蘇轍", "Northern Song, c. 1090 CE", "Syncretic Daoist / Confucian / Buddhist", "老子解"),
}
