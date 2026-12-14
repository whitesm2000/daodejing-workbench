"""Pluggable retrieval: a ``Retriever`` protocol and the offline ``LexicalHybridRetriever`` baseline.

The baseline is intentionally honest. It is a BM25 over exact CJK unigrams/bigrams and variant-folded
bigrams (exact graphs weigh more, so 恆道 prefers the Mawangdui rows over Wang Bi), plus a bilingual
concept lexicon that expands English scholarly vocabulary into Classical Chinese terms. It parses
chapter, witness and commentator mentions from English or Chinese queries. It contains no
question-specific rules, which is what lets Milestone 3 plug a fine-tuned embedding/reranker in behind
the same :class:`Retriever` interface and be compared on the very same eval harness.
"""
from __future__ import annotations

import math
import re
import sqlite3
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import align, lexicon, secondary
from .parsers.common import CLAUSE_PUNCT, fold, is_cjk, parse_cn_number
from .verifier import LACUNA_MARKS, loosen

DEFAULT_DB = align.DEFAULT_DB

# ---------------------------------------------------------------------------
# Result type + protocol
# ---------------------------------------------------------------------------


@dataclass
class RetrievalHit:
    doc_id: str
    kind: str  # witness | commentary | clause | secondary
    chapter: int | None
    source_name: str  # witness_id | tradition_id | "canonical" | secondary doc_id
    era: str
    text: str
    anchor_quote: str  # best verbatim snippet of ``text`` (safe to cite)
    citation_tag: str
    score: float
    matched_terms: list[str] = field(default_factory=list)
    page: int | None = None
    lemma: str | None = None  # commentaries: the root-text lemma the comment is attached to

    def to_dict(self, text_limit: int | None = None) -> dict:
        d = {
            "doc_id": self.doc_id, "kind": self.kind, "chapter": self.chapter,
            "source_name": self.source_name, "era": self.era,
            "text": self.text if text_limit is None else self.text[:text_limit],
            "anchor_quote": self.anchor_quote, "citation_tag": self.citation_tag,
            "score": round(float(self.score), 4), "matched_terms": list(self.matched_terms),
            "page": self.page, "lemma": self.lemma,
        }
        return d


class Retriever(ABC):
    """Interface every retriever (lexical baseline, M3 neural models) implements."""

    name = "retriever"

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 10, *, kind: str | None = None,
                 witnesses: list[str] | None = None, traditions: list[str] | None = None,
                 chapters: list[int] | None = None, include_secondary: bool = False) -> list[RetrievalHit]:
        ...


# ---------------------------------------------------------------------------
# Query understanding: chapters, witnesses, commentators
# ---------------------------------------------------------------------------
_B = r"(?<![a-z])"
WITNESS_ALIASES: list[tuple[str, list[str], list[str]]] = [
    (_B + r"guo\s*dian|郭店", ["guodian"], []),
    (_B + r"wang\s*bi(?![a-z])|王弼", ["wangbi"], ["wangbi"]),
    (_B + r"he\s*shang\s*gong|河上公|河上丈人|river\s*master", ["heshanggong"], ["heshanggong"]),
    (_B + r"fu\s*yi(?![a-z])|傅奕|傅奕本", ["fuyi"], []),
    (_B + r"han\s*fei(?:\s*zi)?|韓非|韩非", [], ["hanfeizi"]),
    (_B + r"xiang['’]?\s*er|想爾|想尔|celestial\s+masters?", [], ["xianger"]),
    (_B + r"su\s*zhe|su\s*che|蘇轍|苏辙", [], ["suzhe"]),
]
_MWD_GENERIC = re.compile(_B + r"ma\s*wang\s*dui|馬王堆|马王堆|silk\s+manuscripts?|帛書|帛书", re.I)
_MWD_A = re.compile(_B + r"(?:ma\s*wang\s*dui|silk)(?:\s+manuscripts?|\s+texts?)?[\s_\-]*(?:ms\.?\s*)?a(?![a-z])|"
                    r"馬王堆.{0,2}甲|帛書甲|帛书甲|甲本", re.I)
_MWD_B = re.compile(_B + r"(?:ma\s*wang\s*dui|silk)(?:\s+manuscripts?|\s+texts?)?[\s_\-]*(?:ms\.?\s*)?b(?![a-z])|"
                    r"馬王堆.{0,2}乙|帛書乙|帛书乙|乙本", re.I)
_COMMENT_WORDS = re.compile(r"commentar|annotat|gloss|explain|exegesis|interpret|comment on|注|註|解|says? about|"
                            r"scholi|exegete|sub-?commentary", re.I)
_WITNESS_WORDS = re.compile(r"manuscript|witness|variant|reading|version|edition|silk|bamboo|slips?|wording|"
                            r"graph|character|text of|textual|lacuna|taboo|recension|received|bundle|ordering|"
                            r"order of", re.I)
_CH_WORD = re.compile(r"(?<![a-z])(?:chapters?|chs?\.?|ch)\s*(\d+(?:\s*(?:,|and|&|/|to|through|-|–|—)\s*\d+)*)",
                      re.I)
_CH_CN = re.compile(r"第\s*([零〇一二三四五六七八九十廿卅百]+|\d{1,2})\s*章")
_CH_NUM_ZHANG = re.compile(r"(?<![0-9])(\d{1,2})\s*章")
_CH_DDJ = re.compile(r"(?<![a-z])ddj\s*(?:chapter\s*)?(\d{1,2})(?![0-9])", re.I)


@dataclass
class QueryParse:
    chapters: list[int] = field(default_factory=list)
    witnesses: list[str] = field(default_factory=list)
    traditions: list[str] = field(default_factory=list)
    wants_commentary: bool = False
    wants_witness: bool = False
    invalid_chapters: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"chapters": self.chapters, "witnesses": self.witnesses, "traditions": self.traditions,
                "wants_commentary": self.wants_commentary, "wants_witness": self.wants_witness,
                "invalid_chapters": self.invalid_chapters}


def _parse_chapter_list(s: str) -> list[int]:
    nums = [int(n) for n in re.findall(r"\d+", s)]
    if re.search(r"(?:to|through|-|–|—)", s) and len(nums) == 2 and nums[0] < nums[1] <= 81:
        return list(range(nums[0], nums[1] + 1))
    return nums


def parse_query(query: str) -> QueryParse:
    q = query
    p = QueryParse()
    found: list[int] = []
    for m in _CH_WORD.finditer(q):
        found += _parse_chapter_list(m.group(1))
    for m in _CH_CN.finditer(q):
        try:
            found.append(parse_cn_number(m.group(1)))
        except ValueError:
            pass
    for m in _CH_NUM_ZHANG.finditer(q):
        found.append(int(m.group(1)))
    for m in _CH_DDJ.finditer(q):
        found.append(int(m.group(1)))
    for n in found:
        if 1 <= n <= 81:
            if n not in p.chapters:
                p.chapters.append(n)
        elif n not in p.invalid_chapters:
            p.invalid_chapters.append(n)
    ql = q.lower()
    for rx, ws, ts in WITNESS_ALIASES:
        if re.search(rx, ql if rx.startswith(_B) else q, re.I):
            for w in ws:
                if w not in p.witnesses:
                    p.witnesses.append(w)
            for t in ts:
                if t not in p.traditions:
                    p.traditions.append(t)
    a, b = bool(_MWD_A.search(ql)), bool(_MWD_B.search(ql))
    if a or b:
        if a:
            p.witnesses.append("mawangdui_a")
        if b:
            p.witnesses.append("mawangdui_b")
    elif _MWD_GENERIC.search(ql):
        p.witnesses += ["mawangdui_a", "mawangdui_b"]
    p.wants_commentary = bool(_COMMENT_WORDS.search(q)) or bool(set(p.traditions) - {"wangbi", "heshanggong"})
    p.wants_witness = bool(_WITNESS_WORDS.search(q))
    return p


# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------
_STOP = frozenset("""a an the and or of in on at to for from by with about as is are was were be been being it its this that
these those what which who whom whose how why when where does do did say says said compare comparison between
versus vs and chapter chapters ch me my i you your we our their his her they them than then there here can could
would should will shall may might must not no yes any all some such into out over under more most other another
each every both either neither also just only very much many few one two three first second third""".split())


def _cjk_runs(text: str) -> list[str]:
    runs, cur = [], []
    for c in text:
        if is_cjk(c):
            cur.append(c)
        elif cur:
            runs.append("".join(cur))
            cur = []
    if cur:
        runs.append("".join(cur))
    return runs


def doc_features(text: str, english: bool = False) -> Counter:
    """Feature counts: ``u:x`` exact unigram, ``b:xy`` exact bigram, ``f:xy`` folded bigram, ``w:word``."""
    keys: list[str] = []
    for run in _cjk_runs(text):
        lr = loosen(run)
        keys.extend(["u:" + c for c in run])
        keys.extend(["b:" + run[i : i + 2] for i in range(len(run) - 1)])
        keys.extend(["f:" + lr[i : i + 2] for i in range(len(lr) - 1)])
    if english:
        keys.extend(["w:" + w for w in english_words(text)])
    return Counter(keys)


def english_words(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z][a-z'\-]{1,}", text.lower()):
        if w in _STOP:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


# ---------------------------------------------------------------------------
# Documents and the BM25 index
# ---------------------------------------------------------------------------
KIND_CODE = {"witness": 0, "commentary": 1, "clause": 2, "secondary": 3}


@dataclass
class _Doc:
    doc_id: str
    kind: str
    chapter: int | None
    source: str
    era: str
    text: str
    lemma: str | None = None
    page: int | None = None
    title: str | None = None


def load_core_docs(db_path: str | Path) -> list[_Doc]:
    """Witness, commentary and canonical-clause documents of the corpus (deterministic order)."""
    db_path = Path(db_path)
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        docs: list[_Doc] = []
        for id_, wid, era, ch, text in conn.execute(
                "SELECT id, witness_id, era, received_chapter, clean_text FROM witness_chapters "
                "ORDER BY witness_id, received_chapter, witness_order"):
            docs.append(_Doc(id_, "witness", ch, wid, era, text))
        for id_, tid, era, ch, text, lemma in conn.execute(
                "SELECT commentary_id, tradition_id, era, received_chapter, commentary_text, anchor_quote "
                "FROM commentaries ORDER BY tradition_id, received_chapter, commentary_id"):
            docs.append(_Doc(id_, "commentary", ch, tid, era, text, lemma=lemma))
        for cid, ch, text in conn.execute(
                "SELECT clause_id, chapter, wangbi_text FROM canonical_clauses ORDER BY chapter, clause_index"):
            docs.append(_Doc(cid, "clause", ch, "canonical", "Wang Bi base text", text))
        return docs
    finally:
        conn.close()


class _Index:
    K1, B = 1.4, 0.75

    def __init__(self, docs: list[_Doc]):
        self.docs = docs
        n = len(docs)
        tfs: list[Counter] = []
        lens = np.zeros(n)
        for i, d in enumerate(docs):
            f = doc_features(d.text, english=(d.kind == "secondary"))
            tfs.append(f)
            lens[i] = sum(1 for c in d.text if is_cjk(c)) + (len(english_words(d.text)) if d.kind == "secondary" else 0)
        # per-kind average length (witness rows, commentary rows, clause rows are very different)
        kinds = np.array([KIND_CODE[d.kind] for d in docs])
        avg = np.ones(n)
        for code in set(kinds.tolist()):
            m = kinds == code
            avg[m] = max(lens[m].mean(), 1.0)
        self.norm = self.K1 * (1 - self.B + self.B * lens / avg)
        post: dict[str, tuple[list[int], list[int]]] = {}
        for i, f in enumerate(tfs):
            for k, v in f.items():
                ent = post.get(k)
                if ent is None:
                    post[k] = ([i], [v])
                else:
                    ent[0].append(i)
                    ent[1].append(v)
        self.post = {k: (np.array(a, dtype=np.int32), np.array(b, dtype=np.float64)) for k, (a, b) in post.items()}
        self.idf = {k: math.log(1 + (n - len(a) + 0.5) / (len(a) + 0.5)) for k, (a, _) in self.post.items()}
        self.kind = kinds
        self.chapter = np.array([(-1 if d.chapter is None else d.chapter) for d in docs], dtype=np.int32)
        self.source = [d.source for d in docs]

    def score(self, qfeat: dict[str, float]) -> np.ndarray:
        s = np.zeros(len(self.docs))
        for k, w in qfeat.items():
            ent = self.post.get(k)
            if ent is None:
                continue
            idx, tf = ent
            s[idx] += w * self.idf[k] * tf * (self.K1 + 1) / (tf + self.norm[idx])
        return s


# ---------------------------------------------------------------------------
# Snippets
# ---------------------------------------------------------------------------
_CLAUSE_SPLIT = re.compile("[" + re.escape(CLAUSE_PUNCT) + r"\n]")


def _sanitize(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace('"', "").replace("[", "").replace("]", "")).strip()


def best_snippet(text: str, term_weights: dict[str, float], width: int = 32) -> str:
    """Verbatim span of ``text`` (<= ``width`` ideographs, snapped to clause boundaries where the text
    has punctuation) that covers the most weighted query terms; the leading span when nothing matches."""
    text = text.replace("\n", "").replace("\r", "")
    n = len(text)
    cover = np.zeros(n)
    ltext = loosen(text)
    for term, w in term_weights.items():
        lt = loosen(term)
        if not lt:
            continue
        start = 0
        while True:
            i = ltext.find(lt, start)
            if i < 0:
                break
            cover[i : i + len(lt)] = np.maximum(cover[i : i + len(lt)], w)
            start = i + 1
    is_c = np.array([is_cjk(c) or c in LACUNA_MARKS for c in text])
    # clause segments (start, end exclusive) containing at least one ideograph
    segs, st = [], 0
    for m in list(_CLAUSE_SPLIT.finditer(text)) + [None]:
        en = m.start() if m else n
        if en > st and is_c[st:en].any():
            segs.append((st, en))
        st = m.end() if m else n
    if not segs:
        return _sanitize(text[:width])
    def cjk_len(a, b):
        return int(is_c[a:b].sum())
    cands: list[tuple[int, int]] = []
    for i in range(len(segs)):
        a = segs[i][0]
        for j in range(i, len(segs)):
            b = segs[j][1]
            if cjk_len(a, b) > width and j > i:
                break
            cands.append((a, b))
    best = None
    for a, b in cands:
        length = cjk_len(a, b)
        if length > width:  # single over-long clause: slide a window inside it
            for k in range(a, b - width + 1, max(1, width // 4)):
                cands.append((k, k + width))
            continue
        sc = cover[a:b].sum() - 0.4 * sum(1 for c in text[a:b] if c in LACUNA_MARKS) + 0.01 * min(length, 12)
        if best is None or sc > best[0] + 1e-9:
            best = (sc, a, b)
    if best is None:
        a, b = segs[0]
        return _sanitize(text[a : min(b, a + width)])
    _, a, b = best
    snippet = text[a:b].strip(CLAUSE_PUNCT + LACUNA_MARKS + " ")
    return _sanitize(snippet)


def best_english_snippet(text: str, words: set[str], limit: int = 220) -> str:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    best, best_sc = (sents[0] if sents else text[:limit]), -1
    for s in sents:
        sc = len(words & set(english_words(s)))
        if sc > best_sc:
            best, best_sc = s, sc
    return _sanitize(best[:limit])


# ---------------------------------------------------------------------------
# The baseline retriever
# ---------------------------------------------------------------------------
class LexicalHybridRetriever(Retriever):
    """BM25 over CJK uni/bigrams + folded bigrams + English concept bridge (+ optional local notes)."""

    name = "lexical_hybrid_bm25"
    # hand-set, documented hyperparameters (no per-question tuning)
    W_QUERY_UNIGRAM = 0.35
    W_QUERY_BIGRAM = 1.5
    W_QUERY_FOLDED = 0.6
    W_LEX_BIGRAM = 1.0
    W_LEX_FOLDED = 0.45
    W_LEX_UNIGRAM = 0.9
    ENTITY_BOOST = 1.6
    KIND_HINT_BOOST = 1.25
    KIND_PRIOR = {"witness": 1.0, "commentary": 1.0, "clause": 0.8, "secondary": 1.0}
    CHAPTER_DECAY = 0.88
    SOURCE_DECAY = 0.93

    def __init__(self, db_path: str | Path = DEFAULT_DB, secondary_db_path: str | Path | None = None):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"corpus database not found: {self.db_path}")
        self.secondary_db_path = Path(secondary_db_path) if secondary_db_path else None
        self._core_docs = self._load_core()
        self._core_index = _Index(self._core_docs)
        self._combined: tuple[tuple | None, _Index] | None = None
        self.chapter_extents = self._load_extents()

    # -- loading -----------------------------------------------------------
    def _load_core(self) -> list[_Doc]:
        return load_core_docs(self.db_path)

    def _load_extents(self) -> dict:
        w: dict[str, set[int]] = {}
        c: dict[str, set[int]] = {}
        for d in self._core_docs:
            if d.kind == "witness":
                w.setdefault(d.source, set()).add(d.chapter)
            elif d.kind == "commentary":
                c.setdefault(d.source, set()).add(d.chapter)
        return {"witness": w, "commentary": c}

    def _index(self, include_secondary: bool) -> _Index:
        if not include_secondary or not self.secondary_db_path:
            return self._core_index
        sig = secondary.signature(self.secondary_db_path)
        if sig is None:
            return self._core_index
        if self._combined is None or self._combined[0] != sig:
            docs = list(self._core_docs)
            for ch in secondary.load_chunks(self.secondary_db_path):
                docs.append(_Doc(ch["chunk_id"], "secondary", None, ch["doc_id"], "local notes", ch["text"],
                                 page=ch["page"], title=ch["title"]))
            self._combined = (sig, _Index(docs))
        return self._combined[1]

    # -- query features -----------------------------------------------------
    def query_features(self, query: str, parse: QueryParse | None = None):
        """-> (feature weights, term weights for snippets/matching, expansion records)."""
        feats: dict[str, float] = {}
        terms: dict[str, float] = {}

        def add(k: str, w: float) -> None:
            feats[k] = feats.get(k, 0.0) + w

        for run in _cjk_runs(query):
            for c in run:
                add("u:" + c, self.W_QUERY_UNIGRAM)
            for i in range(len(run) - 1):
                bg = run[i : i + 2]
                add("b:" + bg, self.W_QUERY_BIGRAM)
                add("f:" + loosen(bg), self.W_QUERY_FOLDED)
            if len(run) >= 2:
                terms[run] = max(terms.get(run, 0), 1.5)
        expansions = lexicon.expand(query)
        for e in expansions:
            t = "".join(c for c in e.term if is_cjk(c))
            if not t:
                continue
            if len(t) == 1:
                add("u:" + t, self.W_LEX_UNIGRAM * e.weight)
            else:
                for i in range(len(t) - 1):
                    bg = t[i : i + 2]
                    add("b:" + bg, self.W_LEX_BIGRAM * e.weight)
                    add("f:" + loosen(bg), self.W_LEX_FOLDED * e.weight)
            terms[t] = max(terms.get(t, 0), e.weight)
        for w in english_words(query):
            add("w:" + w, 1.0)
        return feats, terms, expansions

    # -- retrieval ------------------------------------------------------------
    def retrieve(self, query: str, top_k: int = 10, *, kind: str | None = None,
                 witnesses: list[str] | None = None, traditions: list[str] | None = None,
                 chapters: list[int] | None = None, include_secondary: bool = False) -> list[RetrievalHit]:
        parse = parse_query(query)
        index = self._index(include_secondary)
        feats, terms, _ = self.query_features(query, parse)
        scores = index.score(feats)
        n = len(index.docs)

        # eligibility
        ok = np.ones(n, dtype=bool)
        if kind is not None:
            ok &= index.kind == KIND_CODE[kind]
        if not include_secondary:
            ok &= index.kind != KIND_CODE["secondary"]
        src = np.array(index.source, dtype=object)
        if witnesses is not None or traditions is not None:
            sel = np.zeros(n, dtype=bool)
            if witnesses is not None:
                sel |= (index.kind == KIND_CODE["witness"]) & np.isin(src, list(witnesses))
            if traditions is not None:
                sel |= (index.kind == KIND_CODE["commentary"]) & np.isin(src, list(traditions))
            if include_secondary:
                sel |= index.kind == KIND_CODE["secondary"]
            ok &= sel
        want_ch = list(chapters) if chapters else list(parse.chapters)
        if want_ch:
            ok &= np.isin(index.chapter, want_ch) | (index.kind == KIND_CODE["secondary"])

        # soft boosts (named witnesses/commentators, witness/commentary intent) and priors
        mult = np.ones(n)
        for code_name, names in (("witness", parse.witnesses), ("commentary", parse.traditions)):
            if names:
                mult[(index.kind == KIND_CODE[code_name]) & np.isin(src, names)] *= self.ENTITY_BOOST
        if parse.wants_commentary and not parse.wants_witness:
            mult[index.kind == KIND_CODE["commentary"]] *= self.KIND_HINT_BOOST
        elif parse.wants_witness and not parse.wants_commentary:
            mult[index.kind == KIND_CODE["witness"]] *= self.KIND_HINT_BOOST
        for kname, pr in self.KIND_PRIOR.items():
            mult[index.kind == KIND_CODE[kname]] *= pr
        prior = np.zeros(n)
        if want_ch or parse.witnesses or parse.traditions:
            # a bare "Compare Guodian and Wang Bi on Chapter 19" has no content words: rank by the filters
            prior += 0.05 * (np.isin(index.chapter, want_ch) if want_ch else 1.0)
            for code_name, names in (("witness", parse.witnesses), ("commentary", parse.traditions)):
                if names:
                    prior[(index.kind == KIND_CODE[code_name]) & np.isin(src, names)] += 0.05
        final = (scores + prior) * mult
        final[~ok] = 0.0
        cand = np.flatnonzero(final > 0)
        if cand.size == 0:
            return []
        order = cand[np.lexsort((cand, -final[cand]))][:400]  # score desc, doc order asc: deterministic
        chosen = self._diversify(order, final, index, top_k)
        return [self._hit(index, i, float(final[i]), terms, feats) for i in chosen]

    def _diversify(self, order: np.ndarray, final: np.ndarray, index: _Index, top_k: int) -> list[int]:
        chosen: list[int] = []
        used_ch: Counter = Counter()
        used_src: Counter = Counter()
        pool = list(order)
        while pool and len(chosen) < top_k:
            best_i, best_s = None, -1.0
            for i in pool:
                s = final[i] * (self.CHAPTER_DECAY ** used_ch[int(index.chapter[i])]) \
                    * (self.SOURCE_DECAY ** used_src[(int(index.kind[i]), index.source[i])])
                if s > best_s + 1e-12:
                    best_i, best_s = i, s
            chosen.append(int(best_i))
            pool.remove(best_i)
            used_ch[int(index.chapter[best_i])] += 1
            used_src[(int(index.kind[best_i]), index.source[best_i])] += 1
        return chosen

    def _hit(self, index: _Index, i: int, score: float, terms: dict[str, float], feats: dict[str, float]) -> RetrievalHit:
        d = index.docs[i]
        if d.kind == "secondary":
            words = {k[2:] for k in feats if k.startswith("w:")}
            if cjk_ratio(d.text) > 0.3 and terms:
                snippet = best_snippet(d.text, terms, width=40)
            else:
                snippet = best_english_snippet(d.text, words) if words else _sanitize(d.text[:200])
            tag = f'[S:{d.source}:p{d.page} "{snippet}"]'
            matched = sorted(w for w in words if w in english_words(d.text))[:8]
            return RetrievalHit(d.doc_id, "secondary", None, d.source, d.era, d.text, snippet, tag, score,
                                matched, page=d.page, lemma=d.title)
        width = 56 if d.kind == "commentary" else 32
        snippet = best_snippet(d.text, terms, width=width)
        if d.kind == "witness":
            tag = f'[W:{d.source}:ch{d.chapter} "{snippet}"]'
        elif d.kind == "commentary":
            tag = f'[C:{d.source}:ch{d.chapter} "{snippet}"]'
        else:
            ch, ci = d.doc_id.split(":")[1:3]
            tag = f'[DDJ:{ch}:{ci} "{snippet}"]'
        ltext = loosen(d.text)
        matched = [t for t in terms if loosen(t) in ltext][:10]
        return RetrievalHit(d.doc_id, d.kind, d.chapter, d.source, d.era, d.text, snippet, tag, score, matched,
                            lemma=d.lemma)


def cjk_ratio(s: str) -> float:
    return sum(1 for c in s if is_cjk(c)) / max(1, len(s))
