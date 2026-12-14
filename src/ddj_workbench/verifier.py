"""Deterministic citation verifier.

Every claim an answer makes about the text must be a bracketed citation that can be checked
mechanically against ``daodejing.sqlite`` (and, optionally, the local secondary library):

    [W:<witness_id>:ch<N> "<quote>"]      witness text      (witness_chapters)
    [C:<tradition_id>:ch<N> "<quote>"]    commentary text   (commentaries)
    [DDJ:<NN>:<CC> "<quote>"]             canonical clause  (canonical_clauses)
    [S:<doc_id>:p<page> "<quote>"]        secondary note    (secondary_chunks)

A citation is ``verified`` only when the quote is an *exact graph* match for the target
(punctuation and whitespace are ignored, lacuna signs are not). A quote that matches only
after variant folding (e.g. 常 quoted from Mawangdui A, which writes 恆) is a
``graph_mismatch`` failure with the exact differing graphs: that is the philological error
this tool exists to catch. No network, no models, no randomness.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from . import align
from .parsers.common import FOLD, fold, is_cjk

DEFAULT_DB = align.DEFAULT_DB

# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
LACUNA_MARKS = "□○"
_PAREN_RE = re.compile(r"[（(][^）)]*[）)]|〈[^〉]*〉")


def squash(s: str) -> str:
    """Keep letters, digits, ideographs and lacuna signs; drop punctuation and whitespace."""
    return "".join(c for c in s if c.isalnum() or c in LACUNA_MARKS).casefold()


# Wikisource variant glyphs (often 異體字 in the Han Feizi / Su Zhe snapshots) that the M1 fold
# table does not cover. They are only used to classify a near-miss as ``graph_mismatch`` with the
# exact differing graphs instead of a bare ``quote_not_found``; they never make a quote verify.
_LOOSE_EXTRA = {"内": "內", "别": "別", "辝": "辭", "踈": "疏", "𠩤": "並", "並": "并", "亾": "亡"}


def _build_loose_map() -> dict[str, str]:
    """Canonical representative for every character class tied together by the fold table and
    the known orthographic / taboo variant glossary (union-find, smallest member wins)."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            lo, hi = sorted((ra, rb))
            parent[hi] = lo

    for a, b in FOLD.items():
        union(a, b)
    for a, b in align.KNOWN_VARIANTS:
        union(fold(a), fold(b))
    for a, b in _LOOSE_EXTRA.items():
        union(fold(a), fold(b))
    return {c: find(c) for c in list(parent)}


_LOOSE = _build_loose_map()


def loosen(s: str) -> str:
    """Variant-insensitive form (one character in, one character out)."""
    return "".join(_LOOSE.get(c, c) for c in s)


def cjk_count(s: str) -> int:
    return sum(1 for c in s if is_cjk(c))


# ---------------------------------------------------------------------------
# Citation grammar
# ---------------------------------------------------------------------------
_QUOTE = (r'\s*(?:"(?P<q1>.*?)"|\u201c(?P<q2>.*?)\u201d|\u300c(?P<q3>.*?)\u300d|'
          r'\u300e(?P<q4>.*?)\u300f)\s*\]')
CITATION_RE = re.compile(
    r"\[\s*(?:"
    r"(?P<k1>[WC])\s*:\s*(?P<id1>[A-Za-z0-9_\-]+)\s*:\s*ch\.?\s*(?P<n1>\d+)"
    r"|(?P<k2>DDJ)\s*:\s*(?P<ch2>\d+)\s*:\s*(?P<cl2>\d+)"
    r"|(?P<k3>S)\s*:\s*(?P<id3>[^\s:\]\"\u201c\u300c\u300e]+)\s*:\s*p\.?\s*(?P<n3>\d+)"
    r")" + _QUOTE,
    re.S | re.I,
)
MALFORMED_RE = re.compile(r"\[\s*(?:W|C|DDJ|S)\s*:[^\[\]]*\]", re.I)
_QUOTED_SPAN_RES = [
    re.compile(r"\u300c(.*?)\u300d", re.S),
    re.compile(r"\u300e(.*?)\u300f", re.S),
    re.compile(r"\u201c(.*?)\u201d", re.S),
    re.compile(r'"(.*?)"', re.S),
]
UNCITED_MIN_CJK = 4
UNCITED_WINDOW = 40


@dataclass
class Citation:
    kind: str  # W | C | DDJ | S
    target: str  # witness_id / tradition_id / clause_id / doc_id
    chapter: int | None
    page: int | None
    quote: str
    raw: str
    start: int
    end: int


@dataclass
class CitationResult:
    raw: str
    kind: str
    target: str
    chapter: int | None
    page: int | None
    quote: str
    status: str  # verified | failed
    reason: str | None = None
    match_kind: str | None = None
    matched_field: str | None = None
    detail: str | None = None
    diffs: list[dict] = field(default_factory=list)
    span: tuple[int, int] = (0, 0)

    def to_dict(self) -> dict:
        return {
            "raw": self.raw, "kind": self.kind, "target": self.target, "chapter": self.chapter,
            "page": self.page, "quote": self.quote, "status": self.status, "reason": self.reason,
            "match_kind": self.match_kind, "matched_field": self.matched_field,
            "detail": self.detail, "diffs": list(self.diffs), "span": list(self.span),
        }


@dataclass
class VerificationReport:
    passed: bool
    strict: bool
    citations: list[CitationResult]
    uncited_quotes: list[dict]
    n_citations: int
    n_verified: int
    n_failed: int
    extra_failures: list[str] = field(default_factory=list)  # whole-answer failures (e.g. no citations at all)

    @property
    def failed(self) -> list[CitationResult]:
        return [c for c in self.citations if c.status != "verified"]

    def failure_lines(self) -> list[str]:
        """Plain-language failure list (fed back to an LLM for its single repair attempt)."""
        out = [f"{c.raw} -> {c.reason}" + (f": {c.detail}" if c.detail else "") for c in self.failed]
        out += [f"uncited Classical Chinese quotation without a matching citation: {u['text']}"
                for u in self.uncited_quotes]
        return out + list(self.extra_failures)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed, "strict": self.strict,
            "n_citations": self.n_citations, "n_verified": self.n_verified, "n_failed": self.n_failed,
            "citations": [c.to_dict() for c in self.citations],
            "uncited_quotes": [dict(u) for u in self.uncited_quotes],
            "extra_failures": list(self.extra_failures),
        }


def parse_citations(text: str) -> tuple[list[Citation], list[tuple[int, int, str]]]:
    """(well-formed citations, malformed bracket spans) in order of appearance."""
    cites: list[Citation] = []
    for m in CITATION_RE.finditer(text):
        quote = next((m.group(g) for g in ("q1", "q2", "q3", "q4") if m.group(g) is not None), "")
        if m.group("k1"):
            kind, target = m.group("k1").upper(), m.group("id1").lower()
            chapter, page = int(m.group("n1")), None
        elif m.group("k2"):
            kind = "DDJ"
            chapter, cl = int(m.group("ch2")), int(m.group("cl2"))
            target, page = f"DDJ:{chapter:02d}:{cl:02d}", None
        else:
            kind, target = "S", m.group("id3")
            chapter, page = None, int(m.group("n3"))
        cites.append(Citation(kind, target, chapter, page, quote, m.group(0), m.start(), m.end()))
    taken = [(c.start, c.end) for c in cites]
    bad = []
    for m in MALFORMED_RE.finditer(text):
        if not any(s <= m.start() and m.end() <= e for s, e in taken):
            bad.append((m.start(), m.end(), m.group(0)))
    return cites, bad


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------
def _compress(nums: list[int]) -> str:
    out, i = [], 0
    nums = sorted(set(nums))
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if i == j else f"{nums[i]}-{nums[j]}")
        i = j + 1
    return ", ".join(out)


class Verifier:
    """Holds read-only connections and small caches; ``verify`` is pure and deterministic."""

    def __init__(self, db_path: str | Path = DEFAULT_DB, secondary_db_path: str | Path | None = None):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"corpus database not found: {self.db_path}")
        self.conn = sqlite3.connect(f"{self.db_path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)
        self.sec = None
        if secondary_db_path and Path(secondary_db_path).exists():
            self.sec = sqlite3.connect(f"{Path(secondary_db_path).resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)
        self._witness_ids = {r[0] for r in self.conn.execute("SELECT DISTINCT witness_id FROM witness_chapters")}
        self._tradition_ids = {r[0] for r in self.conn.execute("SELECT DISTINCT tradition_id FROM commentaries")}
        self._w_chapters: dict[str, list[int]] = {}
        for wid, ch in self.conn.execute("SELECT DISTINCT witness_id, received_chapter FROM witness_chapters"):
            self._w_chapters.setdefault(wid, []).append(ch)
        self._c_chapters: dict[str, list[int]] = {}
        for tid, ch in self.conn.execute("SELECT DISTINCT tradition_id, received_chapter FROM commentaries"):
            self._c_chapters.setdefault(tid, []).append(ch)

    def close(self) -> None:
        self.conn.close()
        if self.sec is not None:
            self.sec.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- candidate texts -------------------------------------------------
    def _witness_candidates(self, wid: str, ch: int) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        rows = self.conn.execute(
            "SELECT clean_text, diplomatic_raw FROM witness_chapters WHERE witness_id=? AND received_chapter=? "
            "ORDER BY witness_order", (wid, ch)).fetchall()
        for clean, dip in rows:
            out.append(("clean_text", clean))
        if wid in ("guodian", "mawangdui_a", "mawangdui_b"):
            # diplomatic transcriptions only: the other witnesses' raw field is wikitext with commentary
            for clean, dip in rows:
                out.append(("diplomatic_raw", _PAREN_RE.sub("", dip)))
        return out

    def _commentary_candidates(self, tid: str, ch: int) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        rows = self.conn.execute(
            "SELECT commentary_text, anchor_quote FROM commentaries WHERE tradition_id=? AND received_chapter=? "
            "ORDER BY commentary_id", (tid, ch)).fetchall()
        for text, anchor in rows:
            out.append(("commentary_text", text))
        for text, anchor in rows:
            if anchor:
                for part in anchor.split("｜"):
                    out.append(("anchor_quote", part))
        return out

    def _clause_candidates(self, clause_id: str) -> list[tuple[str, str]] | None:
        row = self.conn.execute(
            "SELECT wangbi_text, heshanggong_text, fuyi_text FROM canonical_clauses WHERE clause_id=?",
            (clause_id,)).fetchone()
        if row is None:
            return None
        names = ("wangbi_text", "heshanggong_text", "fuyi_text")
        return [(n, t) for n, t in zip(names, row) if t]

    def _secondary_candidates(self, doc_id: str, page: int):
        """(candidates, doc_exists)."""
        if self.sec is None:
            return None, False
        if self.sec.execute("SELECT 1 FROM secondary_docs WHERE doc_id=?", (doc_id,)).fetchone() is None:
            return None, False
        rows = self.sec.execute(
            "SELECT text FROM secondary_chunks WHERE doc_id=? AND page=? ORDER BY chunk_index",
            (doc_id, page)).fetchall()
        if not rows:
            return [], True
        # a quote may cross a chunk boundary: also test the page as one string
        texts = [r[0] for r in rows]
        cands = [("secondary_chunk", t) for t in texts]
        if len(texts) > 1:
            cands.append(("secondary_page", "".join(texts)))
        return cands, True

    # -- matching --------------------------------------------------------
    @staticmethod
    def _match(quote: str, candidates: list[tuple[str, str]]) -> tuple[str, str | None, str | None, list[dict]]:
        """-> (outcome, field, detail, diffs); outcome in exact | graph_mismatch | quote_not_found."""
        q = squash(quote)
        squashed = [(f, squash(t)) for f, t in candidates]
        for f, t in squashed:
            if q and q in t:
                return "exact", f, None, []
        ql = loosen(q)
        for f, t in squashed:
            tl = loosen(t)
            i = tl.find(ql) if ql else -1
            if i >= 0:
                seg = t[i : i + len(q)]
                diffs = []
                for k, (exp, got) in enumerate(zip(seg, q)):
                    if exp != got:
                        info = align.classify_pair(exp, got) or align.classify_pair(got, exp)
                        diffs.append({"index": k, "expected": exp, "got": got,
                                      "variant_kind": info[0] if info else None,
                                      "explanation": info[1] if info else None})
                parts = [f"expected {d['expected']}, got {d['got']}" for d in diffs]
                detail = "; ".join(parts) + f" (target reads {seg})"
                kinds = {d["variant_kind"] for d in diffs if d["variant_kind"]}
                if kinds:
                    detail += " [" + ", ".join(sorted(kinds)) + " variant]"
                return "graph_mismatch", f, detail, diffs
        return "quote_not_found", None, None, []

    # -- one citation ----------------------------------------------------
    def verify_citation(self, c: Citation) -> CitationResult:
        res = CitationResult(c.raw, c.kind, c.target, c.chapter, c.page, c.quote, "failed",
                             span=(c.start, c.end))

        def fail(reason: str, detail: str | None = None) -> CitationResult:
            res.reason, res.detail = reason, detail
            return res

        if not squash(c.quote):
            return fail("empty_quote", "the quoted text is empty")
        if c.kind == "W":
            if c.target not in self._witness_ids:
                return fail("unknown_target", f"unknown witness {c.target!r}; known: {', '.join(sorted(self._witness_ids))}")
            if c.chapter not in self._w_chapters[c.target]:
                return fail("chapter_not_extant",
                            f"witness {c.target} has no chapter {c.chapter}; extant chapters: "
                            f"{_compress(self._w_chapters[c.target])}")
            cands = self._witness_candidates(c.target, c.chapter)
        elif c.kind == "C":
            if c.target not in self._tradition_ids:
                return fail("unknown_target", f"unknown commentary tradition {c.target!r}; known: "
                            f"{', '.join(sorted(self._tradition_ids))}")
            if c.chapter not in self._c_chapters[c.target]:
                return fail("chapter_not_extant",
                            f"commentary tradition {c.target} has no comment on chapter {c.chapter}; extant "
                            f"chapters: {_compress(self._c_chapters[c.target])}")
            cands = self._commentary_candidates(c.target, c.chapter)
        elif c.kind == "DDJ":
            cands = self._clause_candidates(c.target)
            if cands is None:
                return fail("unknown_target", f"no canonical clause {c.target}")
        else:  # S
            cands, doc_ok = self._secondary_candidates(c.target, c.page or 0)
            if cands is None:
                why = ("no secondary library is configured" if self.sec is None
                       else f"unknown secondary document {c.target!r}")
                return fail("unknown_target", why)
            if not cands:
                return fail("page_not_extant", f"secondary document {c.target} has no page {c.page}")
        outcome, fld, detail, diffs = self._match(c.quote, cands)
        if outcome == "exact":
            res.status, res.match_kind, res.matched_field = "verified", "exact", fld
            return res
        if outcome == "graph_mismatch":
            res.matched_field, res.diffs = fld, diffs
            return fail("graph_mismatch", detail)
        return fail("quote_not_found", "the quotation does not occur in the cited text")

    # -- whole answer ----------------------------------------------------
    def verify(self, text: str, strict: bool = True) -> VerificationReport:
        cites, bad = parse_citations(text)
        results = [self.verify_citation(c) for c in cites]
        for s, e, raw in bad:
            results.append(CitationResult(raw, "?", "?", None, None, "", "failed", "malformed_citation",
                                          detail="bracket does not follow [W:id:chN \"..\"], [C:id:chN \"..\"], "
                                                 "[DDJ:NN:CC \"..\"] or [S:doc:pN \"..\"]", span=(s, e)))
        results.sort(key=lambda r: r.span)
        ok_spans = {r.span for r in results if r.status == "verified"}
        uncited = find_uncited_quotes(text, cites, bad, verified_spans=ok_spans)
        n_failed = sum(1 for r in results if r.status != "verified")
        passed = n_failed == 0 and (not strict or not uncited)
        return VerificationReport(passed, strict, results, uncited, len(results),
                                  len(results) - n_failed, n_failed)


def find_uncited_quotes(text: str, cites: list[Citation], bad: list[tuple[int, int, str]] | None = None,
                        verified_spans: set[tuple[int, int]] | None = None) -> list[dict]:
    """Quoted Classical Chinese spans (>= 4 ideographs) outside brackets that are not covered by a
    nearby (within 40 characters) *verified* citation whose exact quote contains the whole outer
    quote (exact graphs, no variant folding). ``verified_spans`` lists the (start, end) spans of
    verified citations; ``None`` treats every parsed citation as verified."""
    masked = list(text)
    for s, e in [(c.start, c.end) for c in cites] + [(s, e) for s, e, _ in (bad or [])]:
        for i in range(s, e):
            masked[i] = "\x00"
    outside = "".join(masked)
    spans: list[tuple[int, int, str]] = []
    for rx in _QUOTED_SPAN_RES:
        for m in rx.finditer(outside):
            inner = m.group(1)
            if "\x00" in inner:
                inner = inner.replace("\x00", "")
            if cjk_count(inner) >= UNCITED_MIN_CJK:
                spans.append((m.start(), m.end(), inner))
    # keep outermost spans only
    spans = [s for s in spans if not any(o is not s and o[0] <= s[0] and s[1] <= o[1] and (o[0], o[1]) != (s[0], s[1])
                                         for o in spans)]
    spans = sorted(set(spans))
    out = []
    for s, e, inner in spans:
        qs = squash(inner)
        covered = False
        for c in cites:
            if verified_spans is not None and (c.start, c.end) not in verified_spans:
                continue
            near = (0 <= c.start - e <= UNCITED_WINDOW) or (0 <= s - c.end <= UNCITED_WINDOW)
            if not near:
                continue
            cq = squash(c.quote)
            if cq and qs and qs in cq:
                covered = True
                break
        if not covered:
            out.append({"text": inner, "start": s, "end": e})
    return out


def verify_answer(text: str, db_path: Path | str = DEFAULT_DB, secondary_db_path: Path | str | None = None,
                  strict: bool = True) -> VerificationReport:
    """Verify every bracketed citation in ``text`` against the corpus (and secondary library)."""
    with Verifier(db_path, secondary_db_path) as v:
        return v.verify(text, strict=strict)
