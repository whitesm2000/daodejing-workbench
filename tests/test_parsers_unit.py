"""Offline unit tests: small fixtures for every parser, the diff engine and the helpers."""
from __future__ import annotations

import pytest

from ddj_workbench import align
from ddj_workbench.parsers import (
    common,
    fuyi,
    guodian,
    hanfeizi,
    heshanggong,
    mawangdui,
    suzhe,
    wangbi,
    xianger,
)

# --------------------------------------------------------------------------
# common helpers
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,value",
    [("一", 1), ("十", 10), ("十二", 12), ("二十", 20), ("二十一", 21), ("八十一", 81),
     ("廿三", 23), ("卅", 30), ("一百三十一", 131), ("38", 38)],
)
def test_parse_cn_number(text, value):
    assert common.parse_cn_number(text) == value


def test_parse_cn_number_rejects_garbage():
    with pytest.raises(ValueError):
        common.parse_cn_number("abc")


def test_strip_wikitext_handles_markup():
    s = "道{{x|y}}可[[道德經|道]]<ref>note</ref>，-{谷}-'''神''' <!-- c -->"
    assert common.strip_wikitext(s) == "道可道，谷神 "


def test_normalize_punct():
    assert common.normalize_punct(" 天,地 ﹑人﹗ ") == "天，地、人！"


def test_split_clauses_keeps_punctuation():
    assert common.split_clauses("道可道，非常道。") == ["道可道，", "非常道。"]


def test_fold_is_position_preserving_and_keeps_meaningful_variants():
    assert common.fold("恆道") == "常道"
    assert common.fold("聖智") == "聖智"  # 聖/智 are a real variant and must not merge
    s = "邦恆弗亡abc"
    assert len(common.fold(s)) == len(s)


def test_monotone_assign_prefers_best_nondecreasing_path():
    scores = [[5, 0, 0], [0, 4, 0], [0, 0, 3], [1, 0, 0]]
    # the last unit weakly "wants" segment 0 but the path must not go backwards
    assert common.monotone_assign(scores) == [0, 1, 2, 2]


def test_monotone_assign_nonempty_covers_every_segment():
    scores = [[3, 0, 0], [3, 0, 0], [3, 0, 0], [0, 0, 1]]
    seg = common.monotone_assign(scores, nonempty=True)
    assert sorted(set(seg)) == [0, 1, 2]
    assert seg == sorted(seg)


def test_map_positions_projects_boundaries():
    pos = common.map_positions("天地之始", "天地始")
    assert pos[0] == 0 and pos[-1] == 3


# --------------------------------------------------------------------------
# Wang Bi / Heshang Gong / Fu Yi
# --------------------------------------------------------------------------
WANGBI = """{{header}}
=老子《道德經》上篇=
:華亭張氏原本
==一章==
道可道，非常道，
:{{*| 可道之道，指事造形。 }}
名可名，非常名；
:{{*|名之不可常。}}
==二章==
天下皆知美之為美，斯惡已。
:{{*|美者，人心之所進樂也；
惡者，人心之所惡疾也。}}
=熊克跋=
==老子道經音義==
不該被解析
"""


def test_wangbi_parse():
    rows = wangbi.parse(WANGBI)
    assert [r["chapter"] for r in rows] == [1, 2]
    r1 = rows[0]
    assert r1["clean_text"] == "道可道，非常道，名可名，非常名；"
    assert [c["line_index"] for c in r1["comments"]] == [0, 1]
    assert r1["comments"][0]["text"] == "可道之道，指事造形。"
    assert rows[1]["comments"][0]["text"].startswith("美者")  # multi-line comment joined


HSG = """{{header}}
<big>道經</big>
==體道==
道可道，
:{{*|謂經術政教之道也。}}
非常道。
:{{*|非自然生長之道也。}}

==養身==
天下皆知美之為美，
:{{*|自揚己美。}}
"""


def test_heshanggong_parse_titles_and_numbering():
    rows = heshanggong.parse(HSG, first_chapter=38)
    assert [(r["chapter"], r["title"]) for r in rows] == [(38, "體道"), (39, "養身")]
    assert rows[0]["clean_text"] == "道可道，非常道。"
    assert [c["line_index"] for c in rows[0]["comments"]] == [0, 1]
    assert "<big>" not in rows[0]["diplomatic_raw"]


FUYI = """{{道藏header|title=x}}
==道經古本篇上==

　　唐太史令傅奕校定

　　第一章五十九言。

　　道可道，非常道。名可名，非常名。

　　第二章九十三言。

　　天下皆知美之為美，斯惡已。

　　右第四十五章四十二言。

　　名與身，孰親。

　　右第四十四章三十九言。

　　大成若缺，其用不敝。

　　道經古本篇上竟
"""


def test_fuyi_parse_strips_wordcount_and_uses_page_position():
    rows = fuyi.parse(FUYI)
    assert [r["chapter"] for r in rows] == [1, 2, 3, 4]  # position, not the swapped label
    assert rows[0]["clean_text"] == "道可道，非常道。名可名，非常名。"
    assert "五十九言" not in rows[0]["clean_text"]
    assert "五十九言" in rows[0]["diplomatic_raw"]
    assert rows[2]["title"] == "第四十五章"  # the page's own label is preserved
    assert "竟" not in rows[3]["clean_text"]


# --------------------------------------------------------------------------
# Mawangdui (expanded HTML)
# --------------------------------------------------------------------------
def _pn(n: str) -> str:
    return (f'<span><span class="pagenum ws-pagenum" id="{n}" data-page-number="{n}">'
            f'<span class="pagenum-inner">&#8203;</span></span></span>')


MWD_HTML = (
    '<div class="mw-parser-output"><div id="toc" class="toc"><ul><li><a href="#x">'
    '<span>1.1</span> 38 - 章三十八</a></li></ul></div>'
    '<div class="mw-heading"><h2 id="德經">德經</h2></div>'
    '<div class="mw-heading"><h3 id="38_-_章三十八">38 - 章三十八</h3>'
    '<span class="mw-editsection"><a>编辑</a></span></div>'
    f"<p>{_pn('1')}□□德上德無□□無以為也<br />{_pn('2')}以為也上義為之﹦<br />"
    f"{_pn('5-38')}故去皮取此\n</p>"
    '<div class="mw-heading"><h3 id="39_-_章三十九">39 - 章三十九</h3></div>'
    f"<p>{_pn('5-39')}昔之得一者∠天得一以清‧</p>"
    '<div class="mw-heading"><h2 id="道經">道經</h2></div>'
    '<div class="mw-heading"><h3 id="1_-_章一">1 - 章一</h3></div>'
    f"<p>{_pn('9')}道可道也非恆道也<br />《道》二千四百廿六</p></div>"
)


def test_mawangdui_parse_order_sections_and_markers():
    rows = mawangdui.parse(MWD_HTML)
    assert [(r["witness_order"], r["chapter"], r["section"]) for r in rows] == [
        (1, 38, "de"), (2, 39, "de"), (3, 1, "dao")]
    r = rows[0]
    assert r["clean_text"] == "□□德上德無□□無以為也以為也上義為之故去皮取此"
    assert r["lacuna_count"] == 4
    assert "​" not in r["diplomatic_raw"] and "1" not in r["clean_text"]
    assert rows[1]["clean_text"] == "昔之得一者天得一以清"  # ∠ and ‧ editorial marks removed
    assert rows[2]["clean_text"] == "道可道也非恆道也"  # colophon dropped
    assert "《道》" in rows[2]["diplomatic_raw"]  # but kept in the diplomatic text


# --------------------------------------------------------------------------
# Guodian
# --------------------------------------------------------------------------
def test_guodian_resolve_reading():
    raw = "○（绝）智（知）弃卞（辩），民利百○（倍）。三言以1为○（辨）不足"
    assert guodian.resolve_reading(raw) == "绝知弃辩，民利百倍。三言以为辨不足"
    assert guodian.to_traditional("绝知弃辩，民利百倍") == "絕知棄辯，民利百倍"


def test_guodian_resolve_emendation_ditto_and_lacuna():
    assert guodian.resolve_reading("须〈寡〉欲") == "寡欲"
    assert guodian.resolve_reading("其既〈即（次）〉○（畏）之") == "其次畏之"
    assert guodian.resolve_reading("不=克=则") == "不克则"
    assert guodian.resolve_reading("是胃（谓）……1不") == "是谓□不"
    assert guodian.resolve_reading("○（将8军居左") == "将军居左"  # slip number ate the ）


def test_guodian_split_units_keeps_slip_numbers():
    units = guodian.split_units("天下皆智（知）之。1善者果而已，不以取强。2其事好")
    assert units == ["天下皆智（知）之。1", "善者果而已，不以取强。2", "其事好"]


GUODIAN_PAGE = """= 前面 =
x
= 老子（甲乙丙） =
甲

○（绝）智（知）弃卞（辩），民利百○（倍）。1○（绝）○（巧）弃利，○（盗）恻（贼）亡又（有）。2江○（海）所以为百浴（谷）王，以其2能为百浴（谷）下。3

乙

绐（治）人事天，莫若啬。1

= 缁衣 =
不该解析
"""


def test_guodian_parse_segments_bundles(monkeypatch):
    monkeypatch.setitem(guodian.BUNDLE_SEQUENCE, "A", [19, 66])
    monkeypatch.setitem(guodian.BUNDLE_SEQUENCE, "B", [59])
    monkeypatch.setitem(guodian.BUNDLE_SEQUENCE, "C", [17])
    reference = {19: "絕智棄辯民利百倍絕巧棄利盜賊無有", 66: "江海所以能為百谷王以其善下之", 59: "治人事天莫若嗇"}
    rows = guodian.parse(GUODIAN_PAGE, reference)
    assert [(r["bundle"], r["chapter"]) for r in rows] == [("A", 19), ("A", 66), ("B", 59)]
    assert rows[0]["clean_text"].startswith("絕知棄辯")
    assert "○（绝）智（知）弃卞（辩）" in rows[0]["diplomatic_raw"] and "1" in rows[0]["diplomatic_raw"]
    assert rows[0]["glossed_reading"].startswith("绝知弃辩")
    assert rows[1]["clean_text"].startswith("江海所以為百谷王")
    assert [r["witness_order"] for r in rows] == [1, 2, 3]


# --------------------------------------------------------------------------
# Commentary parsers
# --------------------------------------------------------------------------
REF = {
    3: "不尚賢使民不爭不貴難得之貨使民不為盜不見可欲使民心不亂",
    4: "道沖而用之或不盈淵兮似萬物之宗挫其銳解其紛和其光同其塵",
    5: "天地不仁以萬物為芻狗聖人不仁以百姓為芻狗",
    38: "上德不德是以有德下德不失德是以無德",
    46: "天下有道卻走馬以糞天下無道戎馬生於郊",
}

XIANGER = """{{Header
| title = x
}}
老子想爾注

　　（原書為殘卷，由此句起，上缺）則民不爭。“'''不見可欲，使心不亂。'''”勿令心動。

　　 “'''道沖而用之不盈。'''”道貴中和。“'''挫其銳，解其忿。'''”銳者，心方欲圖惡。{{PUA|}}

　　 “'''天地不仁，以萬物為芻茍。'''”天地像道。（下缺后之《德經》）
{{PD-old}}
"""


def test_xianger_parse():
    rows = xianger.parse(XIANGER, REF)
    assert [(r["chapter"], r["anchor_quote"]) for r in rows] == [
        (3, "不見可欲，使心不亂。"), (4, "道沖而用之不盈。"), (4, "挫其銳，解其忿。"),
        (5, "天地不仁，以萬物為芻茍。")]
    assert rows[0]["commentary_text"] == "勿令心動。"
    assert rows[2]["commentary_text"] == "銳者，心方欲圖惡。"
    assert rows[3]["commentary_text"] == "天地像道。"  # editorial note removed
    assert all(r["alignment_method"] for r in rows)


HANFEI = """{{header2
|title=x
}}
<onlyinclude>
德者，内也。「上德不德」，言其神不淫於外也。故曰：「上德不德，是以有德。」

天下有道，無急患。故曰：「却走馬以糞。」天下無道。故曰：「戎馬生於郊。」

無引文的段落。「迷」
</onlyinclude>
"""


def test_hanfeizi_parse_links_quotes_to_chapters():
    rows = hanfeizi.parse(HANFEI, REF)
    assert [r["chapter"] for r in rows] == [38, 46]
    assert "上德不德" in rows[0]["anchor_quote"]
    assert rows[1]["anchor_quote"] == "却走馬以糞｜戎馬生於郊"
    assert rows[1]["commentary_text"].startswith("天下有道")


SUZHE = """<!-- c -->{{SKQS header|title=x}}<onlyinclude><poem>　　欽定四庫全書
　　老子解卷上　　　　　　　宋　蘇轍　撰道經
　　{{SK anchor|不尚賢章第三}}
　　不尚賢使民不爭不貴難得之貨使民不為盜
　　尚賢則民恥于不若而至于爭貴難得之貨則民病于無有而至于盜{{SKchar|2974}}
　　{{SK anchor|不見可欲使民心不亂}}
　　見可欲則民患于不得而至于亂道沖章第四
　　道沖而用之或不盈淵兮似萬物之宗
　　夫道沖然至無耳然以之適衆有
　　{{SK anchor|老子解卷上}}
</poem></onlyinclude>
"""


def test_suzhe_parse_headers_lemmas_and_commentary():
    rows = suzhe.parse(SUZHE, REF)
    by = [(r["chapter"], r["anchor_quote"], r["commentary_text"]) for r in rows]
    assert by[0][0] == 3 and by[0][1].startswith("不尚賢使民不爭")
    assert by[0][2].startswith("尚賢則民恥") and by[0][2].endswith("〓")
    assert by[1][0] == 3 and by[1][1] == "不見可欲使民心不亂"
    assert by[1][2] == "見可欲則民患于不得而至于亂"  # glued '道沖章第四' removed from commentary
    assert by[2][0] == 4 and by[2][1].startswith("道沖而用之") and by[2][2].startswith("夫道沖然至無耳")
    assert "老子解卷" not in "".join(r[2] for r in by)


def test_suzhe_cuts_postscript():
    text = SUZHE.replace("夫道沖然至無耳然以之適衆有", "夫道沖然至無耳題老子道德經後\n　　予年四十有二謫居筠州")
    rows = suzhe.parse(text, REF)
    assert rows[-1]["commentary_text"] == "夫道沖然至無耳"


# --------------------------------------------------------------------------
# Alignment / diff engine
# --------------------------------------------------------------------------
def test_clause_grid_projects_other_witnesses_with_variants():
    grid = align.clause_grid("道可道，非常道。", "道可道，非恆道。", "道可道，非常道也。")
    assert [g["wangbi_text"] for g in grid] == ["道可道", "非常道"]
    assert [g["heshanggong_text"] for g in grid] == ["道可道", "非恆道"]
    assert grid[1]["fuyi_text"] in ("非常道也", "非常道")
    assert grid[0]["clause_index"] == 1 and grid[1]["clause_index"] == 2


def test_clause_grid_missing_witness_gives_none():
    grid = align.clause_grid("天地之始，萬物之母。", None, None)
    assert all(g["heshanggong_text"] is None and g["fuyi_text"] is None for g in grid)


def test_diff_detects_han_taboo_variant():
    ops = align.diff_texts("道可道，非常道。名可名，非常名。", "道可道也非恆道也名可名也非恆名也")
    taboo = [o for o in ops if o["variant_kind"] == "taboo"]
    assert len(taboo) == 2 and all((o["base"], o["other"]) == ("常", "恆") for o in taboo)


def test_diff_detects_guodian_vs_received_divergence():
    ops = align.diff_texts("絕聖棄智，民利百倍。", "絕知棄辯，民利百倍。")
    pairs = {(o["base"], o["other"]) for o in ops if o["tag"] == "replace"}
    assert ("聖", "知") in pairs and ("智", "辯") in pairs


def test_diff_lacuna_is_a_wildcard_not_a_difference():
    ops = align.diff_texts("道可道非常道名可名", "道可道□□□名可名")
    assert [o["tag"] for o in ops] == ["lacuna"]
    assert ops[0]["base"] == "非常道" and ops[0]["other"] == "□□□"


def test_diff_identical_texts_have_no_ops_and_ignore_punctuation():
    assert align.diff_texts("道可道，非常道。", "道可道非常道") == []


def test_diff_witness_texts_summary():
    res = align.diff_witness_texts({"wangbi": "道可道非常道", "mawangdui_b": "道可道非恆道", "fuyi": "道可道非常道"})
    assert set(res["witnesses"]) == {"fuyi", "mawangdui_b"}
    assert res["witnesses"]["fuyi"]["n_ops"] == 0
    assert res["witnesses"]["mawangdui_b"]["n_taboo"] == 1


def test_align_chars_is_deterministic():
    a = align.align_chars("絕聖棄智民利百倍", "絕知棄辯民利百倍")
    b = align.align_chars("絕聖棄智民利百倍", "絕知棄辯民利百倍")
    assert a == b


def test_suzhe_inline_anchor_with_note_keeps_lemma():
    text = SUZHE.replace(
        "　　{{SK anchor|不見可欲使民心不亂}}\n",
        "　　{{SK anchor|不見可欲}}{{SK notes|一作現}}使民心不亂\n",
    )
    rows = suzhe.parse(text, REF)
    by = [(r["chapter"], r["anchor_quote"], r["commentary_text"]) for r in rows]
    assert by[1][0] == 3 and by[1][1] == "不見可欲（一作現）使民心不亂"
    assert by[1][2].startswith("見可欲則民患")
    assert "不見可欲" not in by[0][2]


def test_diff_taboo_is_symmetric_for_early_base():
    assert align.classify_pair("常", "恆")[0] == "taboo"
    assert align.classify_pair("恆", "常")[0] == "taboo"


def test_mawangdui_unclosed_void_tags_do_not_unbalance_skip_stack():
    # unclosed void tags inside a skipped <div class="toc"> must not leave the skip depth
    # unbalanced: the chapter heading and body after the div still have to be parsed.
    html = ('<div class="toc"><input type="checkbox"><img src="x.png"><ul><li>1</li></ul></div>'
            '<h2>道經</h2><h3>1 - 章一</h3><p>道可道<br>非恆道</p>')
    rows = mawangdui.parse(html)
    assert len(rows) == 1
    assert rows[0]["clean_text"] == "道可道非恆道"
