"""Stratified synthesis: coverage check -> retrieval -> witness / era / secondary strata -> verifier gate.

Two modes share one evidence pipeline:

* ``extractive`` (default, offline, no API key): the answer is assembled only from retrieved verbatim
  text, every line carrying a machine-checkable citation. It is verified by
  :mod:`ddj_workbench.verifier` before it is returned.
* ``llm``: a frontier model (Anthropic / OpenAI / Gemini, or an injected callable) writes prose from the
  *same* evidence. The draft must pass the strict verifier; on failure the model gets exactly one repair
  round with the failed citations and reasons, and if it still fails the answer is returned flagged
  ``verified=False`` together with the full report. Failures are never hidden.
"""
from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import align
from .retrieval import DEFAULT_DB, LexicalHybridRetriever, QueryParse, RetrievalHit, Retriever, parse_query
from .verifier import Verifier, VerificationReport, _compress, parse_citations

WITNESS_ORDER = ["guodian", "mawangdui_a", "mawangdui_b", "wangbi", "heshanggong", "fuyi"]
WITNESS_LABEL = {
    "guodian": "Guodian bamboo slips (郭店, Warring States, c. 300 BCE)",
    "mawangdui_a": "Mawangdui silk A (馬王堆甲, early Han)",
    "mawangdui_b": "Mawangdui silk B (馬王堆乙, early Han)",
    "wangbi": "Wang Bi text (王弼本, Wei)",
    "heshanggong": "Heshang Gong text (河上公本, Han/Six Dynasties)",
    "fuyi": "Fu Yi text (傅奕本, Tang)",
}
ERA_ORDER = [
    ("hanfeizi", "Warring States (Han Feizi)"),
    ("heshanggong", "Han/Six Dynasties (Heshang Gong)"),
    ("xianger", "Late Han (Xiang'er)"),
    ("wangbi", "Wei-Jin (Wang Bi)"),
    ("suzhe", "Northern Song (Su Zhe)"),
]
TRADITION_NAME = {
    "hanfeizi": "Han Feizi", "heshanggong": "Heshang Gong", "xianger": "Xiang'er",
    "wangbi": "Wang Bi", "suzhe": "Su Zhe",
}
WITNESS_NAME = {
    "guodian": "Guodian", "mawangdui_a": "Mawangdui A", "mawangdui_b": "Mawangdui B",
    "wangbi": "Wang Bi", "heshanggong": "Heshang Gong", "fuyi": "Fu Yi",
}
DUAL = {"wangbi", "heshanggong"}  # ids that name both a witness and a commentary tradition


def _short(s: str, n: int = 14) -> str:
    s = s.strip("，。；：、 ")
    return s if len(s) <= n else s[:n] + "…"


class LLMUnavailable(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Coverage check
# ---------------------------------------------------------------------------
@dataclass
class CoverageGap:
    kind: str  # witness | commentary | chapter
    target: str
    chapter: int
    extant_chapters: list[int]
    message: str

    def to_dict(self) -> dict:
        return {"kind": self.kind, "target": self.target, "chapter": self.chapter,
                "extant_chapters": self.extant_chapters, "message": self.message}


class CoverageCheck:
    """Deterministic corpus-boundary check for explicitly requested (witness|tradition, chapter) pairs."""

    def __init__(self, db_path: str | Path = DEFAULT_DB):
        conn = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
        try:
            self.witness: dict[str, list[int]] = {}
            self.commentary: dict[str, list[int]] = {}
            for wid, ch in conn.execute("SELECT DISTINCT witness_id, received_chapter FROM witness_chapters"):
                self.witness.setdefault(wid, []).append(ch)
            for tid, ch in conn.execute("SELECT DISTINCT tradition_id, received_chapter FROM commentaries"):
                self.commentary.setdefault(tid, []).append(ch)
        finally:
            conn.close()
        for d in (self.witness, self.commentary):
            for k in d:
                d[k].sort()

    def check(self, query_or_parse: str | QueryParse) -> list[CoverageGap]:
        p = parse_query(query_or_parse) if isinstance(query_or_parse, str) else query_or_parse
        gaps: list[CoverageGap] = []
        for ch in p.invalid_chapters:
            gaps.append(CoverageGap("chapter", "daodejing", ch, list(range(1, 82)),
                                    f"There is no chapter {ch}: the received Daodejing has 81 chapters."))
        for ch in p.chapters:
            for w in p.witnesses:
                is_dual = w in DUAL
                if w in self.witness and ch not in self.witness[w]:
                    gaps.append(self._witness_gap(w, ch))
                if is_dual and not (p.wants_witness and not p.wants_commentary):
                    if w in self.commentary and ch not in self.commentary[w]:
                        gaps.append(self._commentary_gap(w, ch))
            for t in p.traditions:
                if t in DUAL and t in p.witnesses:
                    continue  # handled above
                if t in self.commentary and ch not in self.commentary[t]:
                    gaps.append(self._commentary_gap(t, ch))
        seen, out = set(), []
        for g in gaps:
            k = (g.kind, g.target, g.chapter)
            if k not in seen:
                seen.add(k)
                out.append(g)
        return out

    def _witness_gap(self, w: str, ch: int) -> CoverageGap:
        ext = self.witness[w]
        msg = (f"No {WITNESS_NAME.get(w, w)} witness text for chapter {ch} is extant in this corpus: "
               f"{WITNESS_NAME.get(w, w)} preserves {len(ext)} of the 81 received chapters "
               f"(chapters {_compress(ext)}), so nothing can be said about its reading of chapter {ch}.")
        return CoverageGap("witness", w, ch, ext, msg)

    def _commentary_gap(self, t: str, ch: int) -> CoverageGap:
        ext = self.commentary[t]
        missing = [c for c in range(1, 82) if c not in ext]
        name = TRADITION_NAME.get(t, t)
        others = [TRADITION_NAME[k] for k, _ in ERA_ORDER if k != t and ch in self.commentary.get(k, [])]
        msg = (f"No {name} commentary on chapter {ch} is extant in this corpus: the {name} commentary covers "
               f"{len(ext)} of the 81 chapters (chapters {_compress(ext)}"
               + (f"; absent: {_compress(missing)}" if len(missing) <= 20 else "") + ").")
        if others:
            msg += f" Commentary on chapter {ch} that does exist here: {', '.join(others)}."
        return CoverageGap("commentary", t, ch, ext, msg)


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------
@dataclass
class SynthesisResult:
    query: str
    mode: str
    answer: str
    verified: bool
    report: VerificationReport | None
    coverage_gaps: list[CoverageGap]
    hits: list[RetrievalHit]
    focal_chapters: list[int]
    abstained: bool
    retried: bool = False
    provider: str | None = None
    parse: QueryParse | None = None
    dropped_lines: list[str] = field(default_factory=list)

    def to_dict(self, hit_text_limit: int = 400) -> dict:
        return {
            "query": self.query, "mode": self.mode, "answer": self.answer, "verified": self.verified,
            "abstained": self.abstained, "retried": self.retried, "provider": self.provider,
            "focal_chapters": self.focal_chapters,
            "coverage_gaps": [g.to_dict() for g in self.coverage_gaps],
            "report": self.report.to_dict() if self.report else None,
            "hits": [h.to_dict(hit_text_limit) for h in self.hits],
            "dropped_lines": list(self.dropped_lines),
            "parse": self.parse.to_dict() if self.parse else None,
        }


# ---------------------------------------------------------------------------
# Evidence assembly
# ---------------------------------------------------------------------------
@dataclass
class Evidence:
    focal_chapters: list[int]
    witness_hits: dict[int, list[RetrievalHit]]
    commentary_hits: dict[int, dict[str, list[RetrievalHit]]]
    secondary_hits: list[RetrievalHit]
    other_hits: list[RetrievalHit]
    diffs: dict[int, dict]
    all_hits: list[RetrievalHit]


def _best_per_source(hits: list[RetrievalHit], per_source: int = 1) -> dict[str, list[RetrievalHit]]:
    out: dict[str, list[RetrievalHit]] = {}
    for h in hits:
        lst = out.setdefault(h.source_name, [])
        if len(lst) < per_source:
            lst.append(h)
    return out


class Synthesizer:
    def __init__(self, db_path: str | Path = DEFAULT_DB, secondary_db_path: str | Path | None = None,
                 retriever: Retriever | None = None):
        self.db_path = Path(db_path)
        self.secondary_db_path = Path(secondary_db_path) if secondary_db_path else None
        self.retriever = retriever or LexicalHybridRetriever(self.db_path, self.secondary_db_path)
        self.coverage = CoverageCheck(self.db_path)
        self._verifier: Verifier | None = None
        self._sec_sig = None
        self._diff_cache: dict[int, dict | None] = {}

    # -- verifier (re-opened when the secondary library file changes) ----
    def verifier(self) -> Verifier:
        from .secondary import signature

        sig = signature(self.secondary_db_path)
        if self._verifier is None or sig != self._sec_sig:
            if self._verifier is not None:
                self._verifier.close()
            self._verifier = Verifier(self.db_path, self.secondary_db_path)
            self._sec_sig = sig
        return self._verifier

    def close(self) -> None:
        if self._verifier is not None:
            self._verifier.close()
            self._verifier = None

    # -- evidence ------------------------------------------------------------
    def gather(self, query: str, parse: QueryParse, *, top_k: int = 10, include_secondary: bool = False,
               witnesses: list[str] | None = None, traditions: list[str] | None = None,
               chapters: list[int] | None = None) -> Evidence:
        base = self.retriever.retrieve(query, top_k=top_k, witnesses=witnesses, traditions=traditions,
                                       chapters=chapters, include_secondary=include_secondary)
        explicit = list(chapters) if chapters else list(parse.chapters)
        if explicit:
            focal = explicit[:3]
        else:
            score: dict[int, float] = {}
            for rank, h in enumerate(base):
                if h.chapter is not None and h.kind != "secondary":
                    score[h.chapter] = score.get(h.chapter, 0.0) + 1.0 / (1 + rank)
            focal = [c for c, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:2]]
        wh: dict[int, list[RetrievalHit]] = {}
        ch_hits: dict[int, dict[str, list[RetrievalHit]]] = {}
        diffs: dict[int, dict] = {}
        all_hits = list(base)
        for ch in focal:
            w = self.retriever.retrieve(query, top_k=12, kind="witness", chapters=[ch], witnesses=witnesses)
            per = _best_per_source(w)
            wh[ch] = [per[k][0] for k in WITNESS_ORDER if k in per]
            c = self.retriever.retrieve(query, top_k=40, kind="commentary", chapters=[ch], traditions=traditions)
            ch_hits[ch] = _best_per_source(c, per_source=2 if parse.wants_commentary else 1)
            if ch not in self._diff_cache:
                try:
                    self._diff_cache[ch] = align.diff_chapter(ch, db_path=self.db_path)
                except KeyError:  # a chapter without a wangbi base cannot be diffed
                    self._diff_cache[ch] = None
            if self._diff_cache[ch]:
                diffs[ch] = self._diff_cache[ch]
            all_hits += wh[ch] + [h for v in ch_hits[ch].values() for h in v]
        sec = []
        if include_secondary and self.secondary_db_path:
            sec = self.retriever.retrieve(query, top_k=5, kind="secondary", include_secondary=True)
            all_hits += sec
        return Evidence(focal, wh, ch_hits, sec, [], diffs, all_hits)

    # -- extractive composition ----------------------------------------------
    @staticmethod
    def _diff_line(wid: str, d: dict) -> str:
        def cut(x: str, n: int = 8) -> str:
            return x if len(x) <= n else x[:n] + "…"

        parts = []
        for o in d["ops"][:6]:
            if o["tag"] == "replace":
                s = f"{o['base']}→{o['other']}"
            elif o["tag"] == "delete":
                s = f"{cut(o['base'])}→∅"
            elif o["tag"] == "insert":
                s = f"∅→{cut(o['other'])}"
            else:
                s = f"lacuna over {cut(o['base'])}" if o["base"] else "lacuna"
            if o["variant_kind"]:
                s += f" ({o['variant_kind']})"
            parts.append(s)
        more = f"; +{d['n_ops'] - 6} more" if d["n_ops"] > 6 else ""
        body = "; ".join(parts) if parts else "no differences"
        return (f"- {WITNESS_NAME.get(wid, wid)} vs Wang Bi: similarity {d['ratio']}, {d['n_ops']} differences, "
                f"{d['n_known_variants']} known variants ({d['n_taboo']} taboo): {body}{more}")

    def compose_extractive(self, query: str, gaps: list[CoverageGap], ev: Evidence, parse: QueryParse,
                           witnesses: list[str] | None = None, traditions: list[str] | None = None) -> str:
        L: list[str] = []
        L.append("## Corpus Coverage Notices")
        if gaps:
            for g in gaps:
                L.append(f"- NOT EXTANT: {g.message}")
            L.append("- The evidence below is what does exist for the surrounding text; nothing is asserted for the "
                     "missing items.")
        else:
            L.append("- No coverage gaps for the witnesses, commentaries and chapters named in the question.")
        L.append("")
        L.append("## Witness Variants & Diffs")
        if not ev.focal_chapters:
            L.append("- No chapter could be identified for this question; see the retrieved evidence below.")
        for ch in ev.focal_chapters:
            L.append(f"### Chapter {ch}")
            for h in ev.witness_hits.get(ch, []):
                L.append(f"- {WITNESS_LABEL.get(h.source_name, h.source_name)}: {h.citation_tag}")
            got = {h.source_name for h in ev.witness_hits.get(ch, [])}
            active = [w for w in WITNESS_ORDER if not witnesses or w in witnesses]
            non_extant = [w for w in active if ch not in self.coverage.witness.get(w, [])]
            unretrieved = [w for w in active if w not in non_extant and w not in got]
            filtered = [w for w in WITNESS_ORDER if w not in active and ch in self.coverage.witness.get(w, [])]
            if non_extant:
                L.append("- No extant text in: " + ", ".join(WITNESS_NAME[w] for w in non_extant) + ".")
            if unretrieved:
                L.append("- Extant but not retrieved for this query: "
                         + ", ".join(WITNESS_NAME[w] for w in unretrieved) + ".")
            if filtered:
                L.append("- Filtered out by query filter (extant, not shown): "
                         + ", ".join(WITNESS_NAME[w] for w in filtered) + ".")
            d = ev.diffs.get(ch)
            if d:
                # M3: diff lines are scoped to the active witnesses so they agree with the
                # "Filtered out by query filter" line above (the Wang Bi base text is the reference
                # for every diff, and the header says so when Wang Bi itself was not selected).
                shown = [wid for wid in WITNESS_ORDER if wid in d["witnesses"] and wid in active]
                if shown:
                    base_note = "" if "wangbi" in active else " (Wang Bi is the reference base text only; not a selected witness)"
                    L.append("Character-level differences against the Wang Bi text (align.diff_chapter)"
                             + base_note + ":")
                    for wid in shown:
                        L.append(self._diff_line(wid, d["witnesses"][wid]))
        L.append("")
        L.append("## Era-Stratified Commentaries")
        any_c = False
        for tid, label in ERA_ORDER:
            lines = []
            for ch in ev.focal_chapters:
                for h in ev.commentary_hits.get(ch, {}).get(tid, []):
                    lemma = f" (lemma: {_short(h.lemma.split('｜')[0])})" if h.lemma else ""
                    lines.append(f"- Chapter {ch}{lemma}: {h.citation_tag}")
            if lines:
                any_c = True
                L.append(f"### {label}")
                L += lines
            elif tid in parse.traditions and ev.focal_chapters:
                L.append(f"### {label}")
                ext = self.coverage.commentary.get(tid, [])
                absent = [ch for ch in ev.focal_chapters if ch not in ext]
                if len(absent) == len(ev.focal_chapters):
                    L.append("- No commentary by this tradition on the chapter(s) above in this corpus.")
                elif traditions and tid not in traditions:
                    L.append("- Filtered out by query filter (commentary is extant, not shown).")
                else:
                    L.append("- Commentary by this tradition is extant on the chapter(s) above, but no passage "
                             "was retrieved for this query.")
        if not any_c:
            L.append("- No commentary evidence retrieved for the chapter(s) above.")
        if ev.secondary_hits:
            L.append("")
            L.append("## Secondary Local Notes")
            for h in ev.secondary_hits:
                L.append(f"- {h.source_name}, p. {h.page}: {h.citation_tag}")
        return "\n".join(L) + "\n"

    # -- main entry ----------------------------------------------------------
    def answer(self, query: str, *, mode: str = "extractive", top_k: int = 10, include_secondary: bool = False,
               witnesses: list[str] | None = None, traditions: list[str] | None = None,
               chapters: list[int] | None = None, llm_fn: Callable[[str, str], str] | None = None,
               provider: str | None = None) -> SynthesisResult:
        if mode not in ("extractive", "llm"):
            raise ValueError(f"unknown mode {mode!r}; use 'extractive' or 'llm'")
        parse = parse_query(query)
        if chapters:
            parse = QueryParse(**{**parse.__dict__, "chapters": list(chapters)})
        gaps = self.coverage.check(parse)
        ev = self.gather(query, parse, top_k=top_k, include_secondary=include_secondary, witnesses=witnesses,
                         traditions=traditions, chapters=chapters)
        v = self.verifier()
        if mode == "extractive":
            text = self.compose_extractive(query, gaps, ev, parse, witnesses=witnesses, traditions=traditions)
            report = v.verify(text, strict=True)
            dropped: list[str] = []
            if not report.passed:  # defensive: drop any line that fails rather than ship it
                keep = []
                bad_raw = {c.raw for c in report.failed}
                for line in text.splitlines():
                    if any(r in line for r in bad_raw):
                        dropped.append(line)
                    else:
                        keep.append(line)
                text = "\n".join(keep) + "\n"
                report = v.verify(text, strict=True)
            return SynthesisResult(query, mode, text, report.passed, report, gaps, ev.all_hits, ev.focal_chapters,
                                   abstained=bool(gaps), parse=parse, dropped_lines=dropped)
        # ---- llm mode --------------------------------------------------------------------
        fn, prov = (llm_fn, provider or "injected") if llm_fn else build_llm_fn(provider)
        system, user = build_prompt(query, gaps, ev, parse)
        draft = fn(system, user)

        def check(text: str) -> VerificationReport:
            rep = v.verify(text, strict=True)
            if rep.passed and rep.n_citations == 0 and not rep.uncited_quotes and ev.all_hits:
                # an LLM answer with evidence available must cite it
                rep.passed = False
                rep.extra_failures.append("no citations provided: the evidence above was available but the "
                                          "answer cites none of it")
            return rep

        report = check(draft)
        retried = False
        if not report.passed:
            retried = True
            repair = (user + "\n\nYour previous draft FAILED automatic citation verification:\n"
                      + "\n".join("- " + ln for ln in report.failure_lines())
                      + "\n\nRewrite the whole answer. Fix or remove every failing citation, quote Chinese only "
                        "inside verified citation brackets copied from the evidence, and do not add new uncited "
                        "quotations.\n\nPREVIOUS DRAFT:\n" + draft)
            draft = fn(system, repair)
            report = check(draft)
        return SynthesisResult(query, mode, draft, report.passed, report, gaps, ev.all_hits, ev.focal_chapters,
                               abstained=bool(gaps), retried=retried, provider=prov, parse=parse)

    def abstained_correctly(self, result: SynthesisResult, kind: str, target: str, chapter: int) -> bool:
        """True when a coverage gap for (kind, target, chapter) was reported and the answer cites nothing there."""
        flagged = any(g.kind == kind and g.target == target and g.chapter == chapter for g in result.coverage_gaps)
        letter = "W" if kind == "witness" else "C"
        cites, _ = parse_citations(result.answer)
        fabricated = any(c.kind == letter and c.target == target and c.chapter == chapter for c in cites)
        return flagged and not fabricated


# ---------------------------------------------------------------------------
# LLM adapters
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a careful philologist answering questions about the Daodejing from supplied evidence only.

RULES (a deterministic verifier checks every citation; failures are shown to the user):
1. Use ONLY the EVIDENCE below. Never quote or paraphrase Chinese text from memory.
2. Every Chinese quotation must sit inside a bracketed citation copied from the evidence, in exactly one of:
   [W:<witness_id>:ch<N> "<quote>"]   [C:<tradition_id>:ch<N> "<quote>"]   [DDJ:<NN>:<CC> "<quote>"]   [S:<doc_id>:p<page> "<quote>"]
   The <quote> must be a verbatim substring of the cited evidence text (punctuation may be dropped, graphs may not be altered).
3. Keep witness readings apart: Guodian, Mawangdui A/B, Wang Bi, Heshang Gong and Fu Yi are different texts; never
   attribute a reading of one to another. Mawangdui writes 恆 where the received texts write 常 (Han taboo), 邦 for 國, etc.
4. Keep commentaries apart and in chronological order: Han Feizi (Warring States), Heshang Gong, Xiang'er, Wang Bi, Su Zhe.
5. If a COVERAGE NOTICE says a witness or commentary is not extant for a chapter, say so plainly and make no claim about it.
6. Write in English. Do not put Chinese text outside citation brackets. Be concise and scholarly; say when evidence is thin."""


def build_prompt(query: str, gaps: list[CoverageGap], ev: Evidence, parse: QueryParse) -> tuple[str, str]:
    L = [f"QUESTION: {query}", "", "COVERAGE NOTICES:"]
    L += [f"- {g.message}" for g in gaps] or ["- none"]
    L += ["", "EVIDENCE (each item: ready-made citation tag, then the full text for checking):"]
    n = 0
    seen = set()
    for h in ev.all_hits:
        if h.doc_id in seen:
            continue
        seen.add(h.doc_id)
        n += 1
        L.append(f"[{n}] {h.citation_tag}\n    source={h.source_name} chapter={h.chapter} era={h.era}\n    text: {h.text[:700]}")
    for ch, d in ev.diffs.items():
        for wid, dd in d["witnesses"].items():
            if dd["ops"]:
                L.append(f"DIFF ch{ch} {wid} vs wangbi: " + "; ".join(
                    f"{o['base']}->{o['other']}" + (f" ({o['variant_kind']})" if o["variant_kind"] else "")
                    for o in dd["ops"][:8]))
    return SYSTEM_PROMPT, "\n".join(L)


def _default_model(provider: str) -> str:
    env = {"anthropic": "DDJ_ANTHROPIC_MODEL", "openai": "DDJ_OPENAI_MODEL", "gemini": "DDJ_GEMINI_MODEL"}[provider]
    default = {"anthropic": "claude-sonnet-5-5", "openai": "gpt-5", "gemini": "gemini-2.5-pro"}[provider]
    return os.environ.get(env) or default


_KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}


def available_providers() -> list[str]:
    return [p for p, k in _KEYS.items() if os.environ.get(k)]


def build_llm_fn(provider: str | None = None) -> tuple[Callable[[str, str], str], str]:
    """Return ``(fn(system, user) -> text, provider)`` for the first configured provider, or raise."""
    avail = available_providers()
    if provider is None:
        if not avail:
            raise LLMUnavailable("LLM mode needs ANTHROPIC_API_KEY, OPENAI_API_KEY or GEMINI_API_KEY "
                                 "(or use mode 'extractive', which needs no key)")
        provider = avail[0]
    if provider not in _KEYS:
        raise LLMUnavailable(f"unknown provider {provider!r}; use anthropic, openai or gemini")
    if not os.environ.get(_KEYS[provider]):
        raise LLMUnavailable(f"{_KEYS[provider]} is not set")
    model = _default_model(provider)

    def call(system: str, user: str) -> str:
        if provider == "anthropic":
            import anthropic

            msg = anthropic.Anthropic().messages.create(
                model=model, max_tokens=2000, system=system, messages=[{"role": "user", "content": user}])
            return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        if provider == "openai":
            from openai import OpenAI

            r = OpenAI().chat.completions.create(
                model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            return r.choices[0].message.content or ""
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        r = client.models.generate_content(model=model, contents=user,
                                           config=types.GenerateContentConfig(system_instruction=system))
        return r.text or ""

    return call, provider


def synthesize(query: str, *, mode: str = "extractive", db_path: str | Path = DEFAULT_DB,
               secondary_db_path: str | Path | None = None, **kw) -> SynthesisResult:
    """One-shot convenience wrapper (builds a retriever per call; reuse :class:`Synthesizer` in loops)."""
    s = Synthesizer(db_path, secondary_db_path)
    try:
        return s.answer(query, mode=mode, **kw)
    finally:
        s.close()
