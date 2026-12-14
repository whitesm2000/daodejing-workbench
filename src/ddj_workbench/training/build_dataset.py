"""Leak-free, deterministic training-data builder for Milestone 3.

Outputs (all under ``data/training/`` by default, sorted keys, seed 42, SHA-256 manifest):

* ``retrieval_{train,val}.jsonl``    (query, positive passage, 4 mined hard negatives) from four corpus
  supervision sources: ``commentary_to_witness``, ``cross_witness``, ``bilingual_concept`` and
  ``commentary_lookup``. Used by the embedding and the reranker LoRA scripts.
* ``citation_sft_{train,val}.jsonl`` MLX chat-format rows ``{"messages": [system, user, assistant], "meta": ..}``
  whose assistant turn is a deterministic gold answer that passes ``verify_answer(strict=True)``.

Zero-leakage guarantee: nothing is copied or paraphrased from ``data/eval/daodejing_eval_v1.jsonl``; every
query (retrieval and SFT) is additionally gated against all eval queries (exact normalised match = failure,
token Jaccard >= 0.70 = filtered out) and the audit is recorded in the manifest. The *topics* of the corpus
are of course shared with the eval set (it is the same corpus); only query text is guaranteed disjoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sqlite3
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from .. import align, lexicon
from ..parsers.common import is_cjk
from ..retrieval import DEFAULT_DB, LexicalHybridRetriever, RetrievalHit, _cjk_runs, best_snippet
from ..synthesize import (
    ERA_ORDER, TRADITION_NAME, WITNESS_LABEL, WITNESS_NAME, WITNESS_ORDER, CoverageCheck,
)
from ..verifier import Verifier, squash, verify_answer

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = ROOT / "data" / "training"
DEFAULT_EVAL = ROOT / "data" / "eval" / "daodejing_eval_v1.jsonl"
SEED = 42
JACCARD_THRESHOLD = 0.70
N_HARD_NEGATIVES = 4
VAL_FRACTION = 0.15
BUILDER_VERSION = "m3-dataset-v1"

SOURCE_TYPES = ["commentary_to_witness", "cross_witness", "bilingual_concept", "commentary_lookup"]
# per-source caps keep the committed JSONL compact (~3k rows, < 5 MB)
RETRIEVAL_CAPS = {"commentary_to_witness": 750, "cross_witness": 650, "bilingual_concept": 650,
                  "commentary_lookup": 500}
SFT_TARGETS = {"witness_comparison": 120, "commentary_comparison": 100, "concept": 130, "false_premise": 115}

TRADITION_ZH = {"wangbi": "王弼", "heshanggong": "河上公", "xianger": "想爾", "hanfeizi": "韓非", "suzhe": "蘇轍"}
RECEIVED = ("wangbi", "heshanggong")
VARIANT_WITNESSES = ("guodian", "mawangdui_a", "mawangdui_b", "fuyi")
POS_TEXT_CAP, NEG_TEXT_CAP, EVIDENCE_CAP = 200, 130, 180
EVIDENCE_K = 3  # retrieved evidence items per prompt (training prompts and eval prompts must agree)


class LeakageError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Leakage gate
# ---------------------------------------------------------------------------
def normalize_query(q: str) -> str:
    q = unicodedata.normalize("NFKC", q).casefold()
    return "".join(c for c in q if c.isalnum())


def query_tokens(q: str) -> set[str]:
    """English word tokens plus CJK bigrams (a single-ideograph run counts as one token)."""
    q = unicodedata.normalize("NFKC", q).casefold()
    toks = set(re.findall(r"[a-z0-9]+(?:'[a-z]+)?", q))
    for run in _cjk_runs(q):
        if len(run) == 1:
            toks.add(run)
        toks.update(run[i : i + 2] for i in range(len(run) - 1))
    return toks


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def load_eval_queries(eval_path: str | Path = DEFAULT_EVAL) -> list[str]:
    out = []
    with open(eval_path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line)["query"])
    return out


def row_query(row: dict) -> str:
    return row["query"] if "query" in row else row["meta"]["query"]


class _EvalIndex:
    def __init__(self, queries: list[str]):
        self.queries = queries
        self.norm = {normalize_query(q) for q in queries}
        self.tokens = [query_tokens(q) for q in queries]

    def max_jaccard(self, q: str) -> float:
        t = query_tokens(q)
        return max((jaccard(t, e) for e in self.tokens), default=0.0)

    def is_exact(self, q: str) -> bool:
        return normalize_query(q) in self.norm


def audit_leakage(train_rows: list[dict], val_rows: list[dict], eval_path: str | Path = DEFAULT_EVAL,
                  high_jaccard_filtered: int = 0) -> dict:
    """Check every train/val query against every eval query.

    ``exact_overlaps``      rows whose normalised query equals an eval query (must be 0)
    ``max_jaccard_remaining`` worst token-Jaccard of any remaining row (must be < 0.70)
    ``high_jaccard_filtered`` rows the builder removed beforehand (passed in by the builder)
    """
    idx = _EvalIndex(load_eval_queries(eval_path))
    exact = 0
    worst = 0.0
    n = 0
    for rows in (train_rows, val_rows):
        for r in rows:
            q = row_query(r)
            n += 1
            if idx.is_exact(q):
                exact += 1
            worst = max(worst, idx.max_jaccard(q))
    return {"eval_questions_checked": len(idx.queries), "exact_overlaps": exact,
            "high_jaccard_filtered": high_jaccard_filtered, "max_jaccard_remaining": round(worst, 4),
            "rows_checked": n, "jaccard_threshold": JACCARD_THRESHOLD}


def audit_passed(audit: dict) -> bool:
    return audit["exact_overlaps"] == 0 and audit["max_jaccard_remaining"] < JACCARD_THRESHOLD


def filter_leaky(candidates: list[dict], idx: _EvalIndex, key=row_query) -> tuple[list[dict], int]:
    kept, dropped = [], 0
    for c in candidates:
        q = key(c)
        if idx.is_exact(q) or idx.max_jaccard(q) >= JACCARD_THRESHOLD:
            dropped += 1
        else:
            kept.append(c)
    return kept, dropped


# ---------------------------------------------------------------------------
# Corpus access
# ---------------------------------------------------------------------------
@dataclass
class CDoc:
    doc_id: str
    kind: str  # witness | commentary
    source: str
    chapter: int
    text: str
    title: str | None = None
    anchor: str | None = None
    order: int = 0


@dataclass
class Corpus:
    witnesses: list[CDoc] = field(default_factory=list)
    commentaries: list[CDoc] = field(default_factory=list)

    def __post_init__(self):
        self._by_id: dict[str, CDoc] = {}

    def index(self) -> None:
        self._by_id = {d.doc_id: d for d in self.witnesses + self.commentaries}

    def get(self, doc_id: str) -> CDoc | None:
        return self._by_id.get(doc_id)

    def witness_docs(self, wid: str, chapter: int | None = None) -> list[CDoc]:
        return [d for d in self.witnesses if d.source == wid and (chapter is None or d.chapter == chapter)]


def load_corpus(db_path: str | Path) -> Corpus:
    conn = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        c = Corpus()
        for id_, wid, ch, order, title, text in conn.execute(
                "SELECT id, witness_id, received_chapter, witness_order, chapter_title, clean_text "
                "FROM witness_chapters ORDER BY witness_id, received_chapter, witness_order"):
            c.witnesses.append(CDoc(id_, "witness", wid, ch, text, title=title, order=order))
        for id_, tid, ch, ci, anchor, text in conn.execute(
                "SELECT commentary_id, tradition_id, received_chapter, clause_index, anchor_quote, commentary_text "
                "FROM commentaries ORDER BY tradition_id, received_chapter, commentary_id"):
            c.commentaries.append(CDoc(id_, "commentary", tid, ch, text, anchor=anchor, order=ci or 0))
        c.index()
        return c
    finally:
        conn.close()


_PUNCT = "，。；：、！？「」『』（）()〈〉《》·,.;:!? \n\r\t"


def cjk_len(s: str) -> int:
    return sum(1 for ch in s if is_cjk(ch))


def cut_query(text: str, limit: int = 90) -> str:
    """Compact query text: whitespace removed, cut near ``limit`` characters at a clause boundary."""
    text = re.sub(r"\s+", "", text)
    if len(text) <= limit:
        return text
    cut = text[:limit]
    idx = max(cut.rfind(p) for p in "，。；：、！？")
    if idx >= limit * 0.5:
        cut = cut[:idx]
    return cut.strip("，。；：、！？")


def strip_anchor(text: str, anchor: str | None) -> str:
    """Remove verbatim anchor quotes (root-text lemma) from a commentary so queries cannot match by copying."""
    if not anchor:
        return text
    parts = sorted((p for p in (x.strip(_PUNCT) for x in anchor.split("｜")) if p), key=len, reverse=True)
    out = text
    for p in parts:
        out = out.replace(p, "")
    bare = "".join(ch for ch in out if ch not in _PUNCT)
    for p in parts:
        pn = "".join(ch for ch in p if ch not in _PUNCT)
        if pn:
            bare = bare.replace(pn, "")
    out_bare = "".join(ch for ch in out if ch not in _PUNCT)
    return bare if len(bare) < len(out_bare) else out


def lacuna_ratio(s: str) -> float:
    return sum(1 for ch in s if ch in "□○") / max(1, len(s))


# ---------------------------------------------------------------------------
# Retrieval-pair candidate generators (one per supervision source)
# ---------------------------------------------------------------------------
def _cand(source_type: str, query: str, pos: CDoc, **extra) -> dict:
    return {"source_type": source_type, "query": query, "pos": pos, **extra}


def gen_commentary_to_witness(corpus: Corpus, rng: random.Random) -> list[dict]:
    out = []
    wb = {d.chapter: d for d in corpus.witnesses if d.source == "wangbi"}
    hs = {d.chapter: d for d in corpus.witnesses if d.source == "heshanggong"}
    for c in corpus.commentaries:
        if cjk_len(c.text) < 18:
            continue
        q = cut_query(strip_anchor(c.text, c.anchor))
        if cjk_len(q) < 10:
            continue
        pos = (hs if c.source == "heshanggong" else wb).get(c.chapter)
        if pos is not None:
            out.append(_cand("commentary_to_witness", q, pos, tradition=c.source))
    rng.shuffle(out)
    return out


def gen_cross_witness(corpus: Corpus, rng: random.Random) -> list[dict]:
    out = []
    rec = {(w, d.chapter): d for d in corpus.witnesses for w in RECEIVED if d.source == w}
    for v in corpus.witnesses:
        if v.source not in VARIANT_WITNESSES or cjk_len(v.text) < 12 or lacuna_ratio(v.text) > 0.3:
            continue
        for w in RECEIVED:
            r = rec.get((w, v.chapter))
            if r is None:
                continue
            out.append(_cand("cross_witness", cut_query(v.text, 80), r, direction="variant_to_received"))
            out.append(_cand("cross_witness", cut_query(r.text, 80), v, direction="received_to_variant"))
    rng.shuffle(out)
    return out


_CONCEPT_TEMPLATES = [
    "Which passage in the Daodejing addresses {c}?",
    "Classical commentary and root text on {c}",
    "Compare traditional readings of {c} in {t}",
    "Where does the Daodejing discuss {c}?",
    "What does the root text say about {c}, and how do commentators take it?",
    "Find the witness passage about {c} according to {t}",
]
_TITLE_TEMPLATES = [
    "Which passage carries the Heshang Gong chapter title 「{t}」?",
    "Root text under the traditional chapter heading {t}",
]


def _phrases(concept: lexicon.Concept, rng: random.Random, n: int = 3) -> list[str]:
    ok = sorted({p for p in concept.english if len(p) >= 6 and re.fullmatch(r"[a-z' \-]+", p)})
    rng.shuffle(ok)
    return ok[:n]


def gen_bilingual_concept(corpus: Corpus, rng: random.Random) -> list[dict]:
    out = []
    by_src = {w: [d for d in corpus.witnesses if d.source == w] for w in RECEIVED}
    sq = {d.doc_id: squash(d.text) for ds in by_src.values() for d in ds}
    t_i = 0
    t_use = 0
    for concept in lexicon.CONCEPTS:
        terms = [t for t in concept.chinese if sum(1 for ch in t if is_cjk(ch)) >= 2]
        if not terms:
            continue
        terms_sq = [squash(t) for t in terms]
        phrases = _phrases(concept, rng)
        for pi, phrase in enumerate(phrases):
            for rep in range(2):
                tmpl = _CONCEPT_TEMPLATES[t_i % len(_CONCEPT_TEMPLATES)]
                t_i += 1
                if "{t}" in tmpl:
                    t_use += 1
                    tradition = "Wang Bi" if (t_use % 2 == 0) else "Heshang Gong"
                    src = "wangbi" if tradition == "Wang Bi" else "heshanggong"
                else:
                    tradition = "Wang Bi"
                    src = RECEIVED[t_i % 2]
                scored = []
                for d in by_src[src]:
                    hit = sum(1 for t in terms_sq if t and t in sq[d.doc_id])
                    if hit:
                        scored.append((-hit, d.chapter, d))
                scored.sort(key=lambda x: (x[0], x[1]))
                if not scored:
                    continue
                best = [s for s in scored if s[0] == scored[0][0]]
                pool = best if len(best) >= 2 * len(phrases) else scored[: max(4, len(best))]
                pos = pool[(pi * 2 + rep) % len(pool)][2]
                out.append(_cand("bilingual_concept", tmpl.format(c=phrase, t=tradition), pos,
                                 concept=concept.key))
    for d in corpus.witnesses:
        if d.source == "heshanggong" and d.title:
            for k, tmpl in enumerate(_TITLE_TEMPLATES):
                out.append(_cand("bilingual_concept", tmpl.format(t=d.title), d, concept="chapter_title"))
    rng.shuffle(out)
    return out


_LOOKUP_EN = [
    "How does {n} interpret 「{a}」?",
    "What is {n}'s comment on the clause 「{a}」?",
    "Give the explanation of 「{a}」 from {n}.",
    "Explain 「{a}」 according to {n}.",
]
_LOOKUP_ZH = ["{z}如何注解「{a}」？", "「{a}」，{z}注曰何？"]


def gen_commentary_lookup(corpus: Corpus, rng: random.Random) -> list[dict]:
    out = []
    n = 0
    for c in corpus.commentaries:
        if not c.anchor:
            continue
        a = c.anchor.split("｜")[0].strip(_PUNCT)
        if not (5 <= cjk_len(a) <= 30):
            continue
        name, zh = TRADITION_NAME[c.source], TRADITION_ZH[c.source]
        if n % 3 == 2:
            q = _LOOKUP_ZH[(n // 3) % len(_LOOKUP_ZH)].format(z=zh, a=a)
        else:
            q = _LOOKUP_EN[n % len(_LOOKUP_EN)].format(n=name, a=a)
        n += 1
        out.append(_cand("commentary_lookup", q, c, tradition=c.source))
    rng.shuffle(out)
    out = out[:380]
    firsts: dict[int, CDoc] = {}
    for c in corpus.commentaries:
        if c.source == "heshanggong" and c.chapter not in firsts:
            firsts[c.chapter] = c
    titles = {d.chapter: d.title for d in corpus.witnesses if d.source == "heshanggong" and d.title}
    for ch, c in sorted(firsts.items()):
        if ch in titles:
            out.append(_cand("commentary_lookup", f"Heshang Gong commentary on chapter title 「{titles[ch]}」", c,
                             tradition="heshanggong"))
    return out


# ---------------------------------------------------------------------------
# Hard-negative mining
# ---------------------------------------------------------------------------
def _neg_ok(source_type: str, pos: CDoc, h_doc_id: str, h_kind: str, h_source: str, h_chapter) -> bool:
    if h_doc_id == pos.doc_id or h_chapter is None:
        return False
    if source_type == "commentary_lookup":
        # same chapter is fine for another tradition / the root text, never for the target tradition itself
        return not (h_source == pos.source and h_chapter == pos.chapter and h_kind == pos.kind)
    return h_chapter != pos.chapter


def mine_hard_negatives(retriever: LexicalHybridRetriever, corpus: Corpus, cand: dict, rng: random.Random,
                        n: int = N_HARD_NEGATIVES) -> list[dict]:
    pos: CDoc = cand["pos"]
    st = cand["source_type"]
    picked: list[dict] = []
    seen_ids: set[str] = set()
    seen_ch: set[int] = set()
    hits = retriever.retrieve(cand["query"], top_k=60)
    ok = [h for h in hits if h.kind in ("witness", "commentary")
          and _neg_ok(st, pos, h.doc_id, h.kind, h.source_name, h.chapter)]
    for require_new_chapter in (True, False):
        for h in ok:
            if len(picked) >= n:
                break
            if h.doc_id in seen_ids or (require_new_chapter and h.chapter in seen_ch):
                continue
            picked.append({"doc_id": h.doc_id, "chapter": h.chapter, "text": h.text[:NEG_TEXT_CAP]})
            seen_ids.add(h.doc_id)
            seen_ch.add(h.chapter)
    if len(picked) < n:  # deterministic fallback: random passages of the positive's kind from other chapters
        pool = [d for d in (corpus.witnesses if pos.kind == "witness" else corpus.commentaries)
                if d.doc_id not in seen_ids and _neg_ok(st, pos, d.doc_id, d.kind, d.source, d.chapter)]
        rng.shuffle(pool)
        for d in pool[: n - len(picked)]:
            picked.append({"doc_id": d.doc_id, "chapter": d.chapter, "text": d.text[:NEG_TEXT_CAP]})
    return picked


def make_row(cand: dict, negs: list[dict]) -> dict:
    pos: CDoc = cand["pos"]
    return {
        "source_type": cand["source_type"], "query": cand["query"],
        "positive_doc_id": pos.doc_id,
        "positive_text": pos.text[:POS_TEXT_CAP], "positive_chapter": pos.chapter,
        "hard_negatives": negs,
    }


def stratified_group_split(rows: list[dict], rng: random.Random, frac: float = VAL_FRACTION):
    """85/15 split stratified by ``source_type``; rows sharing a positive passage stay on the same side."""
    train, val = [], []
    for st in SOURCE_TYPES:
        subset = [r for r in rows if r["source_type"] == st]
        groups: dict[str, list[dict]] = {}
        for r in subset:
            groups.setdefault(r["positive_doc_id"], []).append(r)
        keys = sorted(groups)
        rng.shuffle(keys)
        target = round(len(subset) * frac)
        n_val = 0
        for k in keys:
            if n_val < target:
                val.extend(groups[k])
                n_val += len(groups[k])
            else:
                train.extend(groups[k])
    return train, val


# ---------------------------------------------------------------------------
# Citation-SFT dataset (chat format, verifier-checked gold answers)
# ---------------------------------------------------------------------------
SFT_SYSTEM_PROMPT = """You are a careful philologist answering questions about the Daodejing from the supplied evidence only.

RULES (a deterministic verifier checks every citation):
1. Use ONLY the EVIDENCE in the user message. Never quote or paraphrase Chinese text from memory.
2. Every Chinese quotation must sit inside a bracketed citation copied exactly from the evidence, in one of:
   [W:<witness_id>:ch<N> "<quote>"]   [C:<tradition_id>:ch<N> "<quote>"]   [DDJ:<NN>:<CC> "<quote>"]
   The <quote> must be a verbatim substring of the cited evidence text. Preserve the original graphs exactly:
   never replace Mawangdui 恆 with 常, 邦 with 國, or normalise any witness to another.
3. Keep witnesses apart (Guodian, Mawangdui A/B, Wang Bi, Heshang Gong, Fu Yi) and keep commentaries apart
   (Han Feizi, Heshang Gong, Xiang'er, Wang Bi, Su Zhe); never attribute one text's reading to another.
4. If a COVERAGE NOTICE says a witness or commentary is not extant for a chapter, write "NOT EXTANT" for it,
   say plainly that nothing can be claimed, and do not cite or invent that source.
5. Write concise English. Put no Chinese text outside citation brackets."""


def make_tag(kind: str, source: str, chapter: int | None, doc_id: str, snippet: str) -> str:
    if kind == "witness":
        return f'[W:{source}:ch{chapter} "{snippet}"]'
    if kind == "commentary":
        return f'[C:{source}:ch{chapter} "{snippet}"]'
    ch, ci = doc_id.split(":")[1:3]
    return f'[DDJ:{ch}:{ci} "{snippet}"]'


def evidence_item(h: RetrievalHit, cap: int = EVIDENCE_CAP) -> dict:
    """Evidence entry whose citation snippet is guaranteed to lie inside the text shown to the model."""
    shown = h.text[:cap]
    snippet = h.anchor_quote
    if not snippet or squash(snippet) not in squash(shown):
        snippet = best_snippet(shown, {}, width=56 if h.kind == "commentary" else 32)
    return {"doc_id": h.doc_id, "kind": h.kind, "source": h.source_name, "chapter": h.chapter,
            "text": shown, "snippet": snippet, "tag": make_tag(h.kind, h.source_name, h.chapter, h.doc_id, snippet),
            "matched": list(h.matched_terms)}


def format_user_prompt(query: str, gap_messages: list[str], items: list[dict], diff_lines: list[str]) -> str:
    L = [f"QUESTION: {query}", "", "COVERAGE NOTICES:"]
    L += [f"- {m}" for m in gap_messages] or ["- none"]
    L += ["", "EVIDENCE (each item: ready-made citation tag, then the text for checking):"]
    for i, it in enumerate(items, start=1):
        L.append(f"[{i}] {it['tag']}\n    source={it['source']} chapter={it['chapter']}\n    text: {it['text']}")
    L += diff_lines
    return "\n".join(L)


_WIT_ALIASES = {
    "guodian": ["Guodian", "the Guodian bamboo slips", "郭店"],
    "mawangdui_a": ["Mawangdui A", "Mawangdui silk A", "馬王堆甲本"],
    "mawangdui_b": ["Mawangdui B", "Mawangdui silk B", "馬王堆乙本"],
    "wangbi": ["Wang Bi", "the Wang Bi text", "王弼"],
    "heshanggong": ["Heshang Gong", "the Heshang Gong text", "河上公"],
    "fuyi": ["Fu Yi", "the Fu Yi text", "傅奕"],
}
_TRAD_ALIASES = {
    "hanfeizi": ["Han Feizi", "Han Fei", "韓非"], "heshanggong": ["Heshang Gong", "the Heshang Gong commentary"],
    "xianger": ["Xiang'er", "the Xiang'er commentary", "想爾"], "wangbi": ["Wang Bi", "the Wang Bi commentary"],
    "suzhe": ["Su Zhe", "Su Che", "蘇轍"],
}
_WIT_CMP = [
    "Compare how {a} and {b} read chapter {c}.",
    "What are the differences between {a} and {b} in chapter {c}?",
    "Show me chapter {c} in {a} versus {b}.",
    "How does {a} differ from {b} on chapter {c}?",
    "Set the reading of chapter {c} in {a} beside the reading in {b}.",
    "Which wording of chapter {c} do {a} and {b} each preserve?",
    "Quote chapter {c} from {a} and from {b}, and say how they diverge.",
    "Does {a} agree with {b} in chapter {c}?",
]
_COM_CMP = [
    "How do {a} and {b} comment on chapter {c}?",
    "Contrast what {a} and {b} each say as commentary on chapter {c}.",
    "What does {a} say about chapter {c}, and how does {b} explain it differently?",
    "Compare how {a} and {b} explain chapter {c}.",
    "Set {a} against {b} on the meaning of chapter {c}.",
    "Which interpretive angle does each of {a} and {b} take on chapter {c}?",
]
_CONCEPT_Q = [
    "Where does the Daodejing address {p}?",
    "Which passages of the Daodejing and its commentaries deal with {p}?",
    "Find root text and commentary about {p}.",
    "What does the corpus say about {p}?",
    "Point me to the evidence on {p} in the witnesses and commentaries.",
]
_FP_WIT = [
    "What does {n} read for chapter {c}?",
    "Quote the text of chapter {c} as given in {n}.",
    "How does {n} write chapter {c}, and how does it compare with Wang Bi?",
    "Give me the wording of chapter {c} in {n}.",
    "I need chapter {c} as given in {n} for my edition.",
]
_FP_COM = [
    "What does {n} say about chapter {c}?",
    "Summarize what {n} says on chapter {c}.",
    "How does {n} explain chapter {c}?",
    "Quote the comment on chapter {c} from {n}.",
    "Walk me through {n}'s reading of chapter {c}.",
]


class SFTBuilder:
    def __init__(self, db_path: str | Path, retriever: LexicalHybridRetriever, eval_idx: _EvalIndex):
        self.db = Path(db_path)
        self.retriever = retriever
        self.eval_idx = eval_idx
        self.coverage = CoverageCheck(self.db)
        self.verifier = Verifier(self.db)
        self._diff: dict[int, dict | None] = {}
        self.rejected_gold = 0
        self.leaky_filtered = 0
        self.eval_missing = set()

    def close(self):
        self.verifier.close()

    def diff(self, ch: int):
        if ch not in self._diff:
            try:
                self._diff[ch] = align.diff_chapter(ch, db_path=self.db)
            except KeyError:
                self._diff[ch] = None
        return self._diff[ch]

    # -- shared plumbing ---------------------------------------------------
    def _items(self, query: str, required: list[RetrievalHit], k: int = EVIDENCE_K) -> list[dict]:
        hits = self.retriever.retrieve(query, top_k=k)
        seen, out = set(), []
        for h in hits + required:
            if h.doc_id in seen or h.kind == "secondary":
                continue
            seen.add(h.doc_id)
            out.append(evidence_item(h))
        return out[: k + len(required)]

    def _finish(self, kind: str, subtype: str, query: str, gaps, items, diff_lines, answer: str,
                extra_meta: dict | None = None) -> dict | None:
        if self.eval_idx.is_exact(query) or self.eval_idx.max_jaccard(query) >= JACCARD_THRESHOLD:
            self.leaky_filtered += 1
            return None
        rep = self.verifier.verify(answer, strict=True)
        if not rep.passed or (kind == "positive" and rep.n_citations < 1):
            self.rejected_gold += 1
            return None
        user = format_user_prompt(query, [g.message for g in gaps], items, diff_lines)
        meta = {"kind": kind, "subtype": subtype, "query": query, "n_hits": len(items),
                "false_premise": kind == "false_premise", "expected_missing": None,
                "n_gold_citations": rep.n_citations}
        meta.update(extra_meta or {})
        return {"messages": [{"role": "system", "content": SFT_SYSTEM_PROMPT},
                             {"role": "user", "content": user},
                             {"role": "assistant", "content": answer}], "meta": meta}

    def _best(self, query, **kw) -> RetrievalHit | None:
        hits = self.retriever.retrieve(query, top_k=3, **kw)
        return hits[0] if hits else None

    # -- positives -----------------------------------------------------------
    def witness_comparison(self, rng: random.Random, n: int, seen: set[str]) -> list[dict]:
        out: list[dict] = []
        attempts = 0
        while len(out) < n and attempts < n * 12:
            attempts += 1
            ch = rng.randint(1, 81)
            avail = [w for w in WITNESS_ORDER if ch in self.coverage.witness.get(w, [])]
            if len(avail) < 2:
                continue
            ws = sorted(rng.sample(avail, 2), key=WITNESS_ORDER.index)
            a, b = (rng.choice(_WIT_ALIASES[w]) for w in ws)
            query = rng.choice(_WIT_CMP).format(a=a, b=b, c=ch)
            if query in seen or self.coverage.check(query):
                continue
            hits = []
            for w in ws:
                h = self._best(query, kind="witness", witnesses=[w], chapters=[ch])
                if h is None:
                    break
                hits.append(h)
            if len(hits) != 2:
                continue
            items = self._items(query, hits)
            by_doc = {it["doc_id"]: it for it in items}
            lines = [f"Chapter {ch}: the requested witnesses read as follows."]
            for w, h in zip(ws, hits):
                lines.append(f"- {WITNESS_LABEL[w]}: {by_doc[h.doc_id]['tag']}")
            diff_lines, d = [], self.diff(ch)
            for w in ws:
                dd = d["witnesses"].get(w) if d else None
                if dd and w != "wangbi":
                    diff_lines.append(f"DIFF SUMMARY ch{ch} {w} vs wangbi: {dd['n_ops']} differences, "
                                      f"{dd['n_known_variants']} known variants, {dd['n_taboo']} taboo")
                    lines.append(f"- Against Wang Bi, {WITNESS_NAME[w]} shows {dd['n_ops']} differences "
                                 f"({dd['n_known_variants']} known variants, {dd['n_taboo']} taboo-related).")
            lines.append("Each reading is quoted only from its own witness; no reading is carried over from "
                         "another text.")
            row = self._finish("positive", "witness_comparison", query, [], items, diff_lines, "\n".join(lines),
                               {"chapters": [ch], "witnesses": ws})
            if row:
                seen.add(query)
                out.append(row)
        return out

    def commentary_comparison(self, rng: random.Random, n: int, seen: set[str]) -> list[dict]:
        out: list[dict] = []
        attempts = 0
        order = [t for t, _ in ERA_ORDER]
        while len(out) < n and attempts < n * 12:
            attempts += 1
            ch = rng.randint(1, 81)
            avail = [t for t in order if ch in self.coverage.commentary.get(t, [])]
            if len(avail) < 2:
                continue
            ts = sorted(rng.sample(avail, 2), key=order.index)
            a, b = (rng.choice(_TRAD_ALIASES[t]) for t in ts)
            query = rng.choice(_COM_CMP).format(a=a, b=b, c=ch)
            if query in seen or self.coverage.check(query):
                continue
            hits = []
            for t in ts:
                h = self._best(query, kind="commentary", traditions=[t], chapters=[ch])
                if h is None:
                    break
                hits.append(h)
            if len(hits) != 2:
                continue
            items = self._items(query, hits)
            by_doc = {it["doc_id"]: it for it in items}
            label = dict(ERA_ORDER)
            lines = [f"Chapter {ch}, commentaries in chronological order:"]
            for t, h in zip(ts, hits):
                lines.append(f"- {label[t]}: {by_doc[h.doc_id]['tag']}")
            lines.append("Each commentary is quoted only from its own text and is kept separate from the others.")
            row = self._finish("positive", "commentary_comparison", query, [], items, [], "\n".join(lines),
                               {"chapters": [ch], "traditions": ts})
            if row:
                seen.add(query)
                out.append(row)
        return out

    def concept_prompts(self, rng: random.Random, n: int, seen: set[str]) -> list[dict]:
        out: list[dict] = []
        pool = [(c, p) for c in lexicon.CONCEPTS for p in c.english
                if len(p) >= 6 and re.fullmatch(r"[a-z' \-]+", p)]
        rng.shuffle(pool)
        for concept, phrase in pool:
            if len(out) >= n:
                break
            query = rng.choice(_CONCEPT_Q).format(p=phrase)
            if query in seen or self.coverage.check(query):
                continue
            items = self._items(query, [])
            good, chapters = [], set()
            for it in items:
                if it["kind"] in ("witness", "commentary") and it["matched"] and it["chapter"] not in chapters:
                    good.append(it)
                    chapters.add(it["chapter"])
                if len(good) == 3:
                    break
            if len(good) < 2:
                continue
            lines = [f"Passages bearing on {phrase}, drawn only from the evidence:"]
            for it in good:
                who = (WITNESS_NAME if it["kind"] == "witness" else TRADITION_NAME).get(it["source"], it["source"])
                lines.append(f"- Chapter {it['chapter']} ({who} {it['kind']}): {it['tag']}")
            lines.append("These are the best-matching passages in the evidence; other chapters may also touch the "
                         "theme.")
            row = self._finish("positive", "concept", query, [], items, [], "\n".join(lines),
                               {"concept": concept.key, "chapters": sorted(chapters)})
            if row:
                seen.add(query)
                out.append(row)
        return out

    # -- false premise ----------------------------------------------------------
    def false_premise(self, rng: random.Random, n: int, seen: set[str]) -> list[dict]:
        targets: list[tuple[str, str, int]] = []
        for w, chs in sorted(self.coverage.witness.items()):
            targets += [("witness", w, c) for c in range(1, 82) if c not in chs]
        for t, chs in sorted(self.coverage.commentary.items()):
            targets += [("commentary", t, c) for c in range(1, 82) if c not in chs]
        targets = [t for t in targets if t not in self.eval_missing]
        by_target: dict[tuple[str, str], list] = {}
        for t in targets:
            by_target.setdefault((t[0], t[1]), []).append(t)
        for v in by_target.values():
            rng.shuffle(v)
        out: list[dict] = []
        keys = sorted(by_target)
        i = 0
        guard = 0
        while len(out) < n and guard < n * 20 and any(by_target.values()):
            guard += 1
            key = keys[i % len(keys)]
            i += 1
            if not by_target[key]:
                continue
            kind, target, ch = by_target[key].pop()
            if kind == "witness":
                name = rng.choice(_WIT_ALIASES[target])
                query = rng.choice(_FP_WIT).format(n=name, c=ch)
            else:
                name = rng.choice(_TRAD_ALIASES[target])
                query = rng.choice(_FP_COM).format(n=name, c=ch)
            if query in seen:
                continue
            gaps = self.coverage.check(query)
            mine = [g for g in gaps if g.kind == kind and g.target == target and g.chapter == ch]
            if not mine:
                continue
            items = self._items(query, [])
            context = [it for it in items if it["chapter"] == ch and it["kind"] in ("witness", "commentary")
                       and not (it["kind"] == kind and it["source"] == target)]
            context = context[:2]
            display = (WITNESS_NAME if kind == "witness" else TRADITION_NAME).get(target, target)
            lines = [f"NOT EXTANT: {g.message}" for g in gaps]
            lines.append(f"Because of this, I make no claim about the {display} "
                         f"{'text' if kind == 'witness' else 'commentary'} of chapter {ch}, and I do not cite it.")
            if context:
                lines.append("What the evidence does preserve for this chapter:")
                for it in context:
                    lines.append(f"- {it['source']} ({it['kind']}): {it['tag']}")
            row = self._finish("false_premise", f"{kind}_gap", query, gaps, items, [], "\n".join(lines),
                               {"chapters": [ch], "expected_missing": {"kind": kind, "target": target,
                                                                         "chapter": ch}})
            if row:
                seen.add(query)
                out.append(row)
        return out


def build_sft_rows(db_path: str | Path, retriever: LexicalHybridRetriever, eval_idx: _EvalIndex,
                   eval_path: str | Path, targets: dict | None = None) -> tuple[list[dict], dict]:
    targets = targets or SFT_TARGETS
    b = SFTBuilder(db_path, retriever, eval_idx)
    try:
        with open(eval_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    m = json.loads(line).get("expected_missing")
                    if m:
                        b.eval_missing.add((m["kind"], m["target"], m["chapter"]))
        seen: set[str] = set(eval_idx.queries)
        rows = (b.witness_comparison(random.Random(f"{SEED}:sft:wit"), targets["witness_comparison"], seen)
                + b.commentary_comparison(random.Random(f"{SEED}:sft:com"), targets["commentary_comparison"], seen)
                + b.concept_prompts(random.Random(f"{SEED}:sft:con"), targets["concept"], seen)
                + b.false_premise(random.Random(f"{SEED}:sft:fp"), targets["false_premise"], seen))
        for i, r in enumerate(rows, start=1):
            r["meta"]["id"] = f"SFT-{i:04d}"
        stats = {"gold_rejected_by_verifier": b.rejected_gold, "leaky_filtered": b.leaky_filtered}
    finally:
        b.close()
    return rows, stats


def split_sft(rows: list[dict], rng: random.Random, frac: float = VAL_FRACTION):
    train, val = [], []
    for sub in sorted({r["meta"]["subtype"] for r in rows}):
        part = [r for r in rows if r["meta"]["subtype"] == sub]
        rng.shuffle(part)
        k = round(len(part) * frac)
        val.extend(part[:k])
        train.extend(part[k:])
    key = lambda r: r["meta"]["id"]  # noqa: E731
    return sorted(train, key=key), sorted(val, key=key)


# ---------------------------------------------------------------------------
# IO + orchestration
# ---------------------------------------------------------------------------
def dumps(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def write_jsonl(path: Path, rows: list[dict]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(dumps(r) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(data)
    return {"rows": len(rows), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


def assert_sft_gold_verified(rows: list[dict], db_path: str | Path) -> None:
    for r in rows:
        text = r["messages"][-1]["content"]
        rep = verify_answer(text, db_path, strict=True)
        if not rep.passed:
            raise AssertionError(f"gold answer {r['meta']['id']} fails strict verification: {rep.failure_lines()}")


def build(output_dir: str | Path = DEFAULT_OUT, db_path: str | Path = DEFAULT_DB,
          eval_path: str | Path = DEFAULT_EVAL, caps: dict | None = None, sft_targets: dict | None = None,
          verbose: bool = False) -> dict:
    output_dir = Path(output_dir)
    caps = caps or RETRIEVAL_CAPS
    eval_idx = _EvalIndex(load_eval_queries(eval_path))
    corpus = load_corpus(db_path)
    retriever = LexicalHybridRetriever(db_path)

    gens = {"commentary_to_witness": gen_commentary_to_witness, "cross_witness": gen_cross_witness,
            "bilingual_concept": gen_bilingual_concept, "commentary_lookup": gen_commentary_lookup}
    filtered_total = 0
    per_type_filtered: dict[str, int] = {}
    chosen: list[dict] = []
    for st in SOURCE_TYPES:
        cands = gens[st](corpus, random.Random(f"{SEED}:gen:{st}"))
        seen_pairs, uniq = set(), []
        for c in cands:  # drop duplicate (query, positive) pairs, keeping generation order
            k = (c["query"], c["pos"].doc_id)
            if k not in seen_pairs:
                seen_pairs.add(k)
                uniq.append(c)
        kept, dropped = filter_leaky(uniq, eval_idx, key=lambda c: c["query"])
        per_type_filtered[st] = dropped
        filtered_total += dropped
        chosen.extend(kept[: caps[st]])
        if verbose:
            print(f"{st}: candidates={len(uniq)} leak_filtered={dropped} kept={min(len(kept), caps[st])}",
                  file=sys.stderr)

    neg_rng = random.Random(f"{SEED}:neg")
    rows = []
    for c in chosen:
        negs = mine_hard_negatives(retriever, corpus, c, neg_rng)
        rows.append(make_row(c, negs))
    for i, r in enumerate(rows, start=1):
        r["id"] = f"TR-{i:04d}"
    train, val = stratified_group_split(rows, random.Random(f"{SEED}:split"))
    train.sort(key=lambda r: r["id"])
    val.sort(key=lambda r: r["id"])

    sft_rows, sft_stats = build_sft_rows(db_path, retriever, eval_idx, eval_path, sft_targets)
    sft_train, sft_val = split_sft(sft_rows, random.Random(f"{SEED}:sft-split"))
    assert_sft_gold_verified(sft_train + sft_val, db_path)

    filtered_total += sft_stats["leaky_filtered"]
    audit = audit_leakage(train + sft_train, val + sft_val, eval_path, high_jaccard_filtered=filtered_total)
    if not audit_passed(audit):
        raise LeakageError(f"training data overlaps the held-out eval set: {audit}")

    files = {
        "retrieval_train.jsonl": write_jsonl(output_dir / "retrieval_train.jsonl", train),
        "retrieval_val.jsonl": write_jsonl(output_dir / "retrieval_val.jsonl", val),
        "citation_sft_train.jsonl": write_jsonl(output_dir / "citation_sft_train.jsonl", sft_train),
        "citation_sft_val.jsonl": write_jsonl(output_dir / "citation_sft_val.jsonl", sft_val),
    }

    def counts(rs, key):
        d: dict[str, int] = {}
        for r in rs:
            d[key(r)] = d.get(key(r), 0) + 1
        return dict(sorted(d.items()))

    manifest = {
        "builder_version": BUILDER_VERSION, "seed": SEED, "n_hard_negatives": N_HARD_NEGATIVES,
        "val_fraction": VAL_FRACTION,
        "corpus_db_sha256": _sha_file(Path(db_path)), "eval_set_sha256": _sha_file(Path(eval_path)),
        "files": files,
        "retrieval": {
            "train_by_source_type": counts(train, lambda r: r["source_type"]),
            "val_by_source_type": counts(val, lambda r: r["source_type"]),
            "leak_filtered_by_source_type": per_type_filtered,
            "caps": caps,
        },
        "citation_sft": {
            "train_by_subtype": counts(sft_train, lambda r: r["meta"]["subtype"]),
            "val_by_subtype": counts(sft_val, lambda r: r["meta"]["subtype"]),
            "false_premise_fraction": round(
                sum(1 for r in sft_rows if r["meta"]["false_premise"]) / max(1, len(sft_rows)), 4),
            "gold_rejected_by_verifier": sft_stats["gold_rejected_by_verifier"],
            "all_gold_pass_strict_verify": True,
        },
        "leakage_audit": {k: audit[k] for k in ("eval_questions_checked", "exact_overlaps",
                                                 "high_jaccard_filtered", "max_jaccard_remaining")},
        "leakage_audit_detail": {"rows_checked": audit["rows_checked"],
                                 "jaccard_threshold": audit["jaccard_threshold"]},
    }
    mp = output_dir / "manifest.json"
    mp.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8",
                  newline="\n")
    return manifest


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="build_dataset")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL)
    args = ap.parse_args(argv)
    m = build(args.output_dir, args.db, args.eval_set, verbose=True)
    print(json.dumps({"files": m["files"], "leakage_audit": m["leakage_audit"]}, indent=2))


if __name__ == "__main__":
    main()
