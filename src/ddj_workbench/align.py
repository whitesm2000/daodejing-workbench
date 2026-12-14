"""Canonical clause grid and deterministic character-level witness diff engine."""
from __future__ import annotations

import sqlite3
from difflib import SequenceMatcher
from pathlib import Path

from .parsers.common import (
    LACUNA,
    bigrams,
    fold,
    is_cjk,
    keep_chars,
    map_positions,
    split_clauses,
)

# --------------------------------------------------------------------------
# Known variants / taboo glossary: (base reading, other reading) in both directions.
# --------------------------------------------------------------------------
_TABOO = {
    ("常", "恆"): "Han taboo: 恆 avoided for Emperor Wen (劉恆); received texts write 常",
    ("常", "恒"): "Han taboo: 恆 avoided for Emperor Wen (劉恆); received texts write 常",
    ("國", "邦"): "Han taboo: 邦 avoided for Liu Bang; received texts write 國",
    ("滿", "盈"): "Han taboo: 盈 avoided for Emperor Hui (劉盈); received texts write 滿",
    ("開", "啟"): "Han taboo: 啟 avoided for Emperor Jing (劉啟); received texts write 開",
    ("通", "徹"): "Han taboo: 徹 avoided for Emperor Wu (劉徹); received texts write 通",
}
_ORTHOGRAPHIC = {
    ("不", "弗"): "negation 弗/不",
    ("無", "亡"): "negation 亡/無",
    ("無", "无"): "orthographic 无/無",
    ("無", "毋"): "negation 毋/無",
    ("知", "智"): "graph 智 for 知",
    ("謂", "胃"): "loan 胃 for 謂",
    ("其", "亓"): "graph 亓 for 其",
    ("邪", "耶"): "graph 耶 for 邪",
    ("於", "于"): "graph 于 for 於",
    ("後", "后"): "graph 后 for 後",
    ("故", "古"): "loan 古 for 故",
    ("物", "勿"): "loan 勿 for 物",
    ("為", "爲"): "orthographic 爲/為",
    ("眾", "衆"): "orthographic 衆/眾",
    ("道", "衜"): "graph variant",
    ("德", "悳"): "graph 悳 for 德",
    ("辯", "辨"): "graph 辨 for 辯",
    ("寧", "寜"): "orthographic 寜/寧",
    ("朴", "樸"): "orthographic 朴/樸",
    ("樸", "朴"): "orthographic 朴/樸",
    ("強", "彊"): "graph 彊 for 強",
    ("強", "强"): "orthographic 强/強",
    ("也", "矣"): "final particle 也/矣",
    ("乎", "呼"): "loan 呼 for 乎",
}
KNOWN_VARIANTS: dict[tuple[str, str], tuple[str, str]] = {}
for _pair, _why in _TABOO.items():
    KNOWN_VARIANTS[_pair] = ("taboo", _why)
    # symmetric: the base may be the early (taboo-avoiding) witness, e.g. base=mawangdui_a
    KNOWN_VARIANTS[(_pair[1], _pair[0])] = ("taboo", _why)
for _pair, _why in _ORTHOGRAPHIC.items():
    # orthographic variants are symmetric (the base may be either reading)
    KNOWN_VARIANTS.setdefault(_pair, ("orthographic", _why))
    KNOWN_VARIANTS.setdefault((_pair[1], _pair[0]), ("orthographic", _why))


def classify_pair(base: str, other: str) -> tuple[str, str] | None:
    """(kind, explanation) when a single base/other character pair is a known variant."""
    return KNOWN_VARIANTS.get((base, other))


# --------------------------------------------------------------------------
# Canonical clause grid
# --------------------------------------------------------------------------
def flat_chars(text: str) -> str:
    """Ideographs only, original forms (no punctuation, no lacuna signs)."""
    return keep_chars(text)


def clause_grid(wangbi_text: str, heshanggong_text: str | None, fuyi_text: str | None) -> list[dict]:
    """Cut one chapter into clauses on the Wang Bi punctuation and align the other two
    witnesses onto the same clauses with a character-level alignment of folded text."""
    clauses = [flat_chars(c) for c in split_clauses(wangbi_text)]
    clauses = [c for c in clauses if c]
    base_flat = "".join(clauses)
    base_fold = fold(base_flat)
    bounds = [0]
    for c in clauses:
        bounds.append(bounds[-1] + len(c))

    def project(other_text: str | None) -> list[str | None]:
        if other_text is None:
            return [None] * len(clauses)
        other = flat_chars(other_text)
        pos = map_positions(base_fold, fold(other))
        return [other[pos[bounds[i]] : pos[bounds[i + 1]]] for i in range(len(clauses))]

    hsg = project(heshanggong_text)
    fy = project(fuyi_text)
    return [
        {"clause_index": i + 1, "wangbi_text": clauses[i], "heshanggong_text": hsg[i], "fuyi_text": fy[i]}
        for i in range(len(clauses))
    ]


def clause_of_offset(bounds: list[int], offset: int) -> int:
    """1-based clause index containing character ``offset`` of the flat Wang Bi text."""
    for i in range(len(bounds) - 1):
        if bounds[i] <= offset < bounds[i + 1]:
            return i + 1
    return max(1, len(bounds) - 1)


def clause_bounds(wangbi_text: str) -> list[int]:
    clauses = [flat_chars(c) for c in split_clauses(wangbi_text)]
    bounds = [0]
    for c in clauses:
        if c:
            bounds.append(bounds[-1] + len(c))
    return bounds


def locate_clause(quote: str | None, clauses: list[str], min_coverage: float = 0.5) -> int | None:
    """Best canonical clause (1-based) for a quoted line; None if nothing matches well."""
    if not quote:
        return None
    q = fold(flat_chars(quote.split("｜")[0]))
    if len(q) < 3:
        return None
    qb = bigrams(q)
    best, best_score = None, 0.0
    for i, c in enumerate(clauses, start=1):
        cb = bigrams(fold(c))
        if not cb or not qb:
            continue
        # fraction of the *clause* covered by the quote prefix window
        score = len(qb & cb) / len(cb)
        if score > best_score + 1e-9:
            best, best_score = i, score
    return best if best_score >= min_coverage else None


# --------------------------------------------------------------------------
# Diff engine
# --------------------------------------------------------------------------
def prepare_for_diff(text: str) -> str:
    """Ideographs plus lacuna/unknown signs; punctuation and editorial marks removed."""
    return "".join(c for c in text if is_cjk(c) or c in (LACUNA, "○"))


_WILD = (LACUNA, "○")
_MATCH, _FOLDED, _KNOWN, _MISMATCH, _GAP, _WILD_SCORE, _WILD_GAP = 3, 2, 2, -1, -2, 0, -0.5


def _pair_score(x: str, y: str) -> float:
    if x == y:
        return _MATCH
    if y in _WILD or x in _WILD:
        return _WILD_SCORE
    if (x, y) in KNOWN_VARIANTS or fold(x) == fold(y):
        return _KNOWN
    return _MISMATCH


def align_chars(a: str, b: str) -> list[tuple[str | None, str | None]]:
    """Global (Needleman-Wunsch) alignment of two strings; None marks a gap.

    Lacuna signs in ``b`` are wildcards (score 0 against any base character), so a
    damaged manuscript aligns onto the right stretch instead of derailing the diff.
    Ties are broken deterministically: diagonal, then gap in ``b``, then gap in ``a``.
    """
    n, m = len(a), len(b)
    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]  # 0 diag, 1 up (a char vs gap), 2 left
    for i in range(1, n + 1):
        score[i][0] = score[i - 1][0] + _GAP
        back[i][0] = 1
    for j in range(1, m + 1):
        score[0][j] = score[0][j - 1] + (_WILD_GAP if b[j - 1] in _WILD else _GAP)
        back[0][j] = 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = score[i - 1][j - 1] + _pair_score(a[i - 1], b[j - 1])
            u = score[i - 1][j] + _GAP
            l = score[i][j - 1] + (_WILD_GAP if b[j - 1] in _WILD else _GAP)
            best = max(d, u, l)
            score[i][j] = best
            back[i][j] = 0 if d == best else (1 if u == best else 2)
    out: list[tuple[str | None, str | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        k = back[i][j]
        if k == 0:
            out.append((a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif k == 1:
            out.append((a[i - 1], None))
            i -= 1
        else:
            out.append((None, b[j - 1]))
            j -= 1
    out.reverse()
    return out


def diff_texts(base: str, other: str) -> list[dict]:
    """Character-level diff ops (non-matching only) between two texts.

    Op tags: ``replace`` (one base char vs one other char), ``delete`` (base chars absent in
    other), ``insert`` (other chars absent in base) and ``lacuna`` (other is damaged/unreadable
    there). Known orthographic and taboo variants are labelled.
    """
    a, b = prepare_for_diff(base), prepare_for_diff(other)
    cols = align_chars(a, b)
    ops: list[dict] = []
    ai = bi = 0
    k = 0
    while k < len(cols):
        x, y = cols[k]
        if x is not None and y is not None and x == y:
            ai += 1
            bi += 1
            k += 1
            continue
        # wildcard run (lacuna) -> one op
        if y in _WILD:
            j = k
            bs, os_ = "", ""
            a0, b0 = ai, bi
            while j < len(cols) and cols[j][1] in _WILD:
                bs += cols[j][0] or ""
                os_ += cols[j][1]
                ai += 1 if cols[j][0] is not None else 0
                bi += 1
                j += 1
            ops.append({"tag": "lacuna", "base": bs, "other": os_, "base_pos": a0, "other_pos": b0,
                        "lacuna": True, "known_variant": False, "variant_kind": None, "explanation": None})
            k = j
            continue
        if x is not None and y is not None:
            known = classify_pair(x, y) or (None if fold(x) != fold(y) else ("orthographic", "folded variant"))
            ops.append({"tag": "replace", "base": x, "other": y, "base_pos": ai, "other_pos": bi,
                        "lacuna": False, "known_variant": known is not None,
                        "variant_kind": known[0] if known else None,
                        "explanation": known[1] if known else None})
            ai += 1
            bi += 1
            k += 1
            continue
        # gap run of one kind
        j = k
        tag = "delete" if y is None else "insert"
        bs, os_ = "", ""
        a0, b0 = ai, bi
        while j < len(cols) and ((cols[j][1] is None) if tag == "delete" else (cols[j][0] is None))                 and cols[j][1] not in _WILD:
            if tag == "delete":
                bs += cols[j][0]
                ai += 1
            else:
                os_ += cols[j][1]
                bi += 1
            j += 1
        ops.append({"tag": tag, "base": bs, "other": os_, "base_pos": a0, "other_pos": b0,
                    "lacuna": False, "known_variant": False, "variant_kind": None, "explanation": None})
        k = j
    return ops


def diff_witness_texts(texts: dict[str, str], base: str = "wangbi") -> dict:
    """``texts``: witness_id -> chapter text. Returns per-witness diff against ``base``."""
    if base not in texts:
        raise KeyError(f"base witness {base!r} missing")
    result = {"base": base, "witnesses": {}}
    prepared_base = prepare_for_diff(texts[base])
    for wid in sorted(texts):
        if wid == base:
            continue
        ops = diff_texts(texts[base], texts[wid])
        other = prepare_for_diff(texts[wid])
        matched = sum(1 for x, y in align_chars(prepared_base, other) if x is not None and x == y)
        total = len(prepared_base) + len(other)
        result["witnesses"][wid] = {
            "ratio": round(2 * matched / total, 4) if total else 1.0,
            "ops": ops,
            "n_ops": len(ops),
            "n_known_variants": sum(1 for o in ops if o["known_variant"]),
            "n_lacuna": sum(1 for o in ops if o["tag"] == "lacuna"),
            "n_taboo": sum(1 for o in ops if o["variant_kind"] == "taboo"),
        }
    return result


DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "processed" / "daodejing.sqlite"


def chapter_texts(conn: sqlite3.Connection, chapter: int) -> dict[str, str]:
    """witness_id -> concatenated clean_text of ``chapter`` (witness_order for segments)."""
    out: dict[str, list[str]] = {}
    cur = conn.execute(
        "SELECT witness_id, clean_text FROM witness_chapters WHERE received_chapter=? "
        "ORDER BY witness_id, witness_order",
        (chapter,),
    )
    for wid, text in cur:
        out.setdefault(wid, []).append(text)
    return {w: "".join(v) for w, v in out.items()}


def diff_chapter(chapter: int, db_path: str | Path | None = None, base: str = "wangbi") -> dict:
    conn = sqlite3.connect(str(db_path or DEFAULT_DB))
    try:
        texts = chapter_texts(conn, chapter)
    finally:
        conn.close()
    res = diff_witness_texts(texts, base=base)
    res["chapter"] = chapter
    return res


# --------------------------------------------------------------------------
# Clause-aware witness diff (Milestone 4)
#
# The global diff above is a single Needleman-Wunsch pass over the whole chapter, so a witness that
# *reorders* passages (Guodian chapter 19) produces noisy cross-clause substitutions. The clause-aware
# diff cuts the base into clauses, matches each clause to its best partner in the other witness
# (reordering allowed) and only then runs the character diff inside each matched pair.
# --------------------------------------------------------------------------
CLAUSE_MATCH_THRESHOLD = 0.35  # first pass: clearly the same clause
CLAUSE_PAIR_THRESHOLD = 0.15   # second pass: leftover clauses that still share some material


def _build_canon() -> dict[str, str]:
    """Union-find over the known variant pairs: every member maps to the smallest character of its class."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in sorted(KNOWN_VARIANTS):
        ra, rb = find(fold(a)), find(fold(b))
        if ra != rb:
            lo, hi = sorted((ra, rb))
            parent[hi] = lo
    return {c: find(c) for c in list(parent)}


_CANON = _build_canon()


def _canon(text: str) -> str:
    """Ideographs only, folded and with known variant/taboo readings collapsed to one form."""
    out = []
    for c in keep_chars(text):
        c = fold(c)
        out.append(_CANON.get(c, c))
    return "".join(out)


def clause_similarity(a: str, b: str) -> float:
    """0..1 similarity of two clauses: half bigram Jaccard, half character overlap (Dice), with known
    variants treated as the same character. Lacuna / unknown signs are ignored."""
    ca, cb = _canon(a), _canon(b)
    if not ca or not cb:
        return 0.0
    ba, bb = bigrams(ca), bigrams(cb)
    jac = len(ba & bb) / len(ba | bb) if (ba or bb) else (1.0 if ca == cb else 0.0)
    left: dict[str, int] = {}
    for c in ca:
        left[c] = left.get(c, 0) + 1
    common = 0
    for c in cb:
        if left.get(c, 0) > 0:
            left[c] -= 1
            common += 1
    dice = 2 * common / (len(ca) + len(cb))
    return 0.5 * jac + 0.5 * dice


def _assign(values: list[list[int]]) -> list[int]:
    """Maximum-total-value 1-to-1 assignment (Hungarian algorithm, integer values, deterministic).
    Returns, for each row, the chosen column (padding columns give -1)."""
    n_rows = len(values)
    n_cols = len(values[0]) if values else 0
    size = max(n_rows, n_cols)
    if size == 0:
        return []
    inf = float("inf")
    cost = [[0] * (size + 1) for _ in range(size + 1)]
    for i in range(n_rows):
        for j in range(n_cols):
            cost[i + 1][j + 1] = -values[i][j]
    u = [0] * (size + 1)
    v = [0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)
    for i in range(1, size + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], inf, 0
            for j in range(1, size + 1):
                if used[j]:
                    continue
                cur = cost[i0][j] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j], way[j] = cur, j0
                if minv[j] < delta:
                    delta, j1 = minv[j], j
            for j in range(size + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    out = [-1] * n_rows
    for j in range(1, size + 1):
        i = p[j]
        if 1 <= i <= n_rows and j <= n_cols:
            out[i - 1] = j - 1
    return out


def _pos_gap(i: int, n: int, j: int, m: int) -> float:
    """Relative positional distance of clause i of n and clause j of m (0..1)."""
    return abs((i + 0.5) / n - (j + 0.5) / m) if n and m else 0.0


def _match_clauses(base_clauses: list[str], other_clauses: list[str]) -> list[tuple[int, int, bool]]:
    """Deterministic clause matching: ``(base_idx, other_idx, divergent)`` 0-based triples.

    Pass 1 solves the optimal 1-to-1 assignment over pairs scoring >= CLAUSE_MATCH_THRESHOLD (positional
    closeness only breaks ties). Pass 2 pairs the leftovers that still share some material (or sit in the
    same slot) and marks them ``divergent``; anything still unpaired is absent (base) or extra (other)."""
    n, m = len(base_clauses), len(other_clauses)
    sim = [[clause_similarity(b, o) for o in other_clauses] for b in base_clauses]
    values = [[(round(sim[i][j] * 1_000_000) - round(1000 * _pos_gap(i, n, j, m)))
               if sim[i][j] >= CLAUSE_MATCH_THRESHOLD else 0 for j in range(m)] for i in range(n)]
    pairs = [(i, j, False) for i, j in enumerate(_assign(values)) if j >= 0 and values[i][j] > 0]
    used_b = {i for i, _, _ in pairs}
    used_o = {j for _, j, _ in pairs}
    left_b = [i for i in range(n) if i not in used_b]
    left_o = [j for j in range(m) if j not in used_o]
    if left_b and left_o:
        sole = len(left_b) == 1 and len(left_o) == 1
        vals2 = []
        for i in left_b:
            row = []
            for j in left_o:
                s = sim[i][j]
                eligible = s >= CLAUSE_PAIR_THRESHOLD or i == j or sole
                row.append(round(s * 1_000_000) + round(100_000 * (1 - _pos_gap(i, n, j, m))) + 1 if eligible else 0)
            vals2.append(row)
        for k, c in enumerate(_assign(vals2)):
            if c >= 0 and vals2[k][c] > 0:
                pairs.append((left_b[k], left_o[c], True))
    return sorted(pairs)


def _entry(base_index, base_text: str, other_index, other_text: str, status: str, ops: list[dict]) -> dict:
    return {
        "base_index": base_index,
        "base_text": base_text,
        "other_index": other_index,
        "other_text": other_text,
        "status": status,
        "ops": ops,
        "n_taboo": sum(1 for o in ops if o["variant_kind"] == "taboo"),
        "n_orthographic": sum(1 for o in ops if o["variant_kind"] == "orthographic"),
        "n_substantive": sum(1 for o in ops if o["tag"] != "lacuna" and not o["known_variant"]),
        "n_lacuna": sum(1 for o in ops if o["tag"] == "lacuna"),
    }


def project_clauses(base_clauses: list[str], other_text: str) -> list[str]:
    """Slice an unpunctuated witness along the base clause boundaries using the character alignment
    (lacunae stay inside the slice they damage; extra characters join the preceding clause)."""
    prepared = [prepare_for_diff(c) for c in base_clauses]
    owner: list[int] = []
    for k, c in enumerate(prepared):
        owner.extend([k] * len(c))
    cols = align_chars("".join(prepared), prepare_for_diff(other_text))
    slices = [""] * len(base_clauses)
    exact_lead = [False] * len(base_clauses)  # slice opens with a 也 aligned exactly to a base 也
    ai, cur = 0, 0
    for x, y in cols:
        if x is not None:
            cur = owner[ai]
            ai += 1
        if y is not None:
            if not slices[cur] and x == "也" and y == "也":
                exact_lead[cur] = True
            slices[cur] += y
    # the sentence-final particle 也 closes the clause before it: when a damaged character (a lacuna)
    # following it pulled it across the boundary, hand it back to the preceding clause
    for k in range(1, len(slices)):
        if slices[k].startswith("也") and not exact_lead[k] and not prepared[k].startswith("也")                 and prepared[k - 1]:
            slices[k - 1] += "也"
            slices[k] = slices[k][1:]
    return slices


def _clause_diff(base_clauses: list[str], other_text: str) -> list[dict]:
    if not base_clauses:
        return []
    other_clauses = split_clauses(other_text)
    if len(other_clauses) < 2:
        out = []
        for k, (bc, slice_) in enumerate(zip(base_clauses, project_clauses(base_clauses, other_text)), start=1):
            ops = diff_texts(bc, slice_)
            if any(o["tag"] == "lacuna" for o in ops):
                status = "lacuna"
            else:
                status = "variant" if ops else "exact"
            out.append(_entry(k, bc, None, slice_, status, ops))
        return out

    pairs = _match_clauses(base_clauses, other_clauses)
    by_base = {i: (j, div) for i, j, div in pairs}
    out: list[dict] = []
    furthest = -1  # highest other index seen so far in base order; anything below it is out of order
    for i, bc in enumerate(base_clauses):
        if i not in by_base:
            out.append(_entry(i + 1, bc, None, "", "absent", diff_texts(bc, "")))
            continue
        j, divergent = by_base[i]
        crossed = j < furthest
        furthest = max(furthest, j)
        ops = diff_texts(bc, other_clauses[j])
        if divergent:
            status = "reordered_divergent" if crossed else "divergent"
        elif crossed:
            status = "reordered"
        else:
            status = "variant" if ops else "exact"
        out.append(_entry(i + 1, bc, j + 1, other_clauses[j], status, ops))

    matched_other = {j for _, j, _ in pairs}
    for j, oc in enumerate(other_clauses):
        if j in matched_other:
            continue
        # an extra clause sits right after the entry holding the nearest earlier clause of the witness
        anchor = -1
        for pos, e in enumerate(out):
            if e["other_index"] is not None and e["other_index"] < j + 1 \
                    and (anchor < 0 or e["other_index"] >= out[anchor]["other_index"]):
                anchor = pos
        out.insert(anchor + 1, _entry(None, "", j + 1, oc, "extra", diff_texts("", oc)))
    return out


def clause_diff_witness(base_text: str, other_text: str) -> list[dict]:
    """Clause-by-clause comparison of ``other_text`` against ``base_text``.

    Each entry: ``base_index`` (1-based, None for an extra clause), ``base_text``, ``other_index`` (1-based
    clause of a punctuated witness, else None), ``other_text``, ``status`` (exact / variant / reordered /
    divergent / reordered_divergent / absent / extra / lacuna), within-clause ``ops`` and the counters
    ``n_taboo`` / ``n_orthographic`` / ``n_substantive`` / ``n_lacuna``."""
    return _clause_diff(split_clauses(base_text), other_text)


def clause_diff_chapter(chapter: int, db_path: str | Path | None = None, base: str = "wangbi") -> dict:
    """Clause-aware diff of every other extant witness of ``chapter`` against ``base``.

    Returns ``{"chapter", "base", "base_clauses": [{"base_index", "clause_id", "text"}], "witnesses":
    {witness_id: [entry, ...]}}``. When the base itself is unpunctuated (Mawangdui), the Wang Bi clause
    boundaries are projected onto it so every witness still shares one clause grid."""
    conn = sqlite3.connect(str(db_path or DEFAULT_DB))
    try:
        texts = chapter_texts(conn, chapter)
    finally:
        conn.close()
    return clause_diff_texts(texts, chapter, base=base)


def clause_diff_texts(texts: dict[str, str], chapter: int, base: str = "wangbi") -> dict:
    """``clause_diff_chapter`` on already loaded ``witness_id -> chapter text``."""
    if base not in texts:
        raise KeyError(f"base witness {base!r} missing")
    base_clauses = split_clauses(texts[base])
    canonical = base == "wangbi"  # only the Wang Bi grid carries the canonical DDJ clause ids
    if len(base_clauses) < 2 and "wangbi" in texts and base != "wangbi":
        # same boundaries as the Wang Bi clauses, projected onto this witness (ids stay witness-prefixed)
        base_clauses = project_clauses(split_clauses(texts["wangbi"]), texts[base])
    base_clauses = [c for c in base_clauses if prepare_for_diff(c)]
    prefix = "DDJ" if canonical else base
    return {
        "chapter": chapter,
        "base": base,
        "base_clauses": [{"base_index": k, "clause_id": f"{prefix}:{chapter:02d}:{k:02d}", "text": c}
                         for k, c in enumerate(base_clauses, start=1)],
        "witnesses": {wid: _clause_diff(base_clauses, texts[wid]) for wid in sorted(texts) if wid != base},
    }


def clause_alignment_rows(res: dict) -> list[dict]:
    """Table rows for a ``clause_diff_chapter`` result: one per base clause plus one per extra clause (placed
    after its predecessor), each with ``cells`` = witness_id -> entry or None."""
    rows = [{"base_index": c["base_index"], "clause_id": c["clause_id"], "base_text": c["text"],
             "cells": {wid: None for wid in res["witnesses"]}} for c in res["base_clauses"]]
    row_of = {r["base_index"]: r for r in rows}
    for wid, entries in res["witnesses"].items():
        for e in entries:
            if e["base_index"] is not None:
                row_of[e["base_index"]]["cells"][wid] = e
    for wid, entries in res["witnesses"].items():
        prev = None
        for e in entries:
            if e["base_index"] is not None:
                prev = row_of[e["base_index"]]
                continue
            new = {"base_index": None, "clause_id": "", "base_text": "",
                   "cells": {w: None for w in res["witnesses"]}}
            new["cells"][wid] = e
            pos = next(k for k, r in enumerate(rows) if r is prev) + 1 if prev is not None else 0
            while pos < len(rows) and rows[pos]["base_index"] is None:
                pos += 1
            rows.insert(pos, new)
            prev = new
    return rows

