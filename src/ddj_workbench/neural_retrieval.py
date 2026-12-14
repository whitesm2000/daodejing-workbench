"""Neural retrievers behind the Milestone 2 :class:`~ddj_workbench.retrieval.Retriever` interface.

* :class:`QwenEmbeddingRetriever`   dense retrieval with ``Qwen/Qwen3-Embedding-0.6B`` (optionally a PEFT
  LoRA adapter): last-token pooling, L2 normalisation, cosine similarity, disk-cached corpus embeddings.
* :class:`QwenReranker`             ``Qwen/Qwen3-Reranker-0.6B`` (a *causal LM*, not a classification head):
  P(yes) = softmax([no_logit, yes_logit])[1] at the final position of the official prompt.
* :class:`RRFFusionRetriever`       reciprocal-rank fusion of several retrievers.
* :class:`HybridNeuralRerankRetriever`  stage 1 (lexical, or RRF of lexical + embedding) -> neural rerank,
  blended with the normalised stage-1 score, then the M2 chapter/source diversity logic.

Every neural dependency (``torch``, ``transformers``, ``peft``) is imported lazily inside the real
HuggingFace loaders, so importing this module costs nothing and the whole file is testable offline by
injecting ``encode_fn`` / ``score_fn`` callables.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from . import lexicon
from .parsers.common import is_cjk
from .retrieval import (
    DEFAULT_DB, KIND_CODE, LexicalHybridRetriever, RetrievalHit, Retriever, _cjk_runs, _Doc, _sanitize,
    best_snippet, load_core_docs,
)

# ---------------------------------------------------------------------------
# Official Qwen3 prompt formats
# ---------------------------------------------------------------------------
EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
RERANK_MODEL = "Qwen/Qwen3-Reranker-0.6B"
EMBED_INSTRUCTION = ("Given a scholarly query about the Daodejing, retrieve relevant canonical witness passages "
                     "and classical commentaries.")
RERANK_INSTRUCTION = ("Given a scholarly query about the Daodejing, judge whether the document is a witness "
                      "passage or classical commentary that answers it.")
RERANK_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
                 "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
                 "<|im_start|>user\n")
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
PROMPT_FORMAT_VERSION = "m3-v1"


def format_query(query: str, instruction: str = EMBED_INSTRUCTION) -> str:
    return f"Instruct: {instruction}\nQuery: {query}"


def format_document(kind: str, source_name: str, chapter: int | None, text: str) -> str:
    ch = "?" if chapter is None else str(chapter)
    return f"[{kind} | {source_name} | ch.{ch}] {text}"


def format_rerank_prompt(query: str, document: str, instruction: str = RERANK_INSTRUCTION) -> str:
    return (RERANK_PREFIX + f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"
            + RERANK_SUFFIX)


# ---------------------------------------------------------------------------
# Pure numeric helpers (numpy only, used by the real encoders and by the tests)
# ---------------------------------------------------------------------------
def last_token_indices(attention_mask: np.ndarray) -> np.ndarray:
    """Index of the last real token of every row, for left- or right-padded batches.

    Left padding (every row ends in a real token) -> -1 for all rows; otherwise the row's real length - 1.
    A fully padded row maps to 0.
    """
    mask = np.asarray(attention_mask)
    if mask.ndim != 2:
        raise ValueError("attention_mask must be 2-D (batch, seq)")
    if mask.shape[1] and bool((mask[:, -1] == 1).all()):
        return np.full(mask.shape[0], mask.shape[1] - 1, dtype=np.int64)
    return np.maximum(mask.sum(axis=1).astype(np.int64) - 1, 0)


def last_token_pool(hidden: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """(batch, seq, dim) hidden states -> (batch, dim) last-real-token vectors (handles both paddings)."""
    hidden = np.asarray(hidden)
    idx = last_token_indices(attention_mask)
    return hidden[np.arange(hidden.shape[0]), idx]


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def yes_probability(no_logit: float, yes_logit: float) -> float:
    """softmax([no, yes])[1], computed stably."""
    m = max(no_logit, yes_logit)
    e_no, e_yes = np.exp(no_logit - m), np.exp(yes_logit - m)
    return float(e_yes / (e_no + e_yes))


def _minmax(values: Sequence[float]) -> list[float]:
    if not len(values):
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return [1.0 if hi > 0 else 0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def pick_device(device: str = "auto") -> str:
    """auto -> mps on Apple Silicon, cuda on NVIDIA, else cpu. Requires torch (lazy)."""
    if device != "auto":
        return device
    import torch  # lazy

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(device: str):
    """bf16 on cuda/mps (stable for LoRA; fp16 can NaN on MPS), fp32 on cpu."""
    import torch  # lazy

    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        return torch.bfloat16
    return torch.float32


# ---------------------------------------------------------------------------
# Real HuggingFace encoders (lazy imports)
# ---------------------------------------------------------------------------
def adapter_sha256(adapter_path: str | Path | None) -> str:
    """Content hash of a PEFT adapter directory (``none`` without an adapter)."""
    if not adapter_path:
        return "none"
    p = Path(adapter_path)
    if not p.exists():
        raise FileNotFoundError(f"adapter not found: {p}")
    h = hashlib.sha256()
    files = [p] if p.is_file() else sorted(f for f in p.iterdir()
                                             if f.suffix in (".safetensors", ".bin", ".json") and f.is_file())
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _load_hf_model(auto_cls_name: str, model_id: str, adapter_path, device: str, dtype):
    import transformers  # lazy

    model = getattr(transformers, auto_cls_name).from_pretrained(model_id, torch_dtype=dtype)
    if adapter_path:
        from peft import PeftModel  # lazy

        model = PeftModel.from_pretrained(model, str(adapter_path))
        model = model.merge_and_unload()
    model.to(device)
    model.eval()
    return model


def hf_encode_fn(model_id: str = EMBED_MODEL, adapter_path: str | Path | None = None, device: str = "auto",
                 batch_size: int = 16, max_length: int = 512) -> Callable[[list[str], bool], np.ndarray]:
    """Build ``encode_fn(texts, is_query) -> (n, d) L2-normalised float32`` around a real Qwen3 embedder."""
    import torch  # lazy
    from transformers import AutoTokenizer  # lazy

    device = pick_device(device)
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = _load_hf_model("AutoModel", model_id, adapter_path, device, pick_dtype(device))

    def encode(texts: list[str], is_query: bool = False) -> np.ndarray:
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out: list[np.ndarray | None] = [None] * len(texts)
        for s in range(0, len(order), batch_size):
            idxs = order[s : s + batch_size]
            batch = tok([texts[i] for i in idxs], padding=True, truncation=True, max_length=max_length,
                        return_tensors="pt").to(device)
            with torch.inference_mode():
                hidden = model(**batch).last_hidden_state
            pooled = last_token_pool(hidden.float().cpu().numpy(), batch["attention_mask"].cpu().numpy())
            vecs = l2_normalize(pooled)
            for j, i in enumerate(idxs):
                out[i] = vecs[j]
        return np.stack(out) if out else np.zeros((0, 0), dtype=np.float32)

    return encode


def yes_no_logits(model, input_ids, attention_mask, no_id: int, yes_id: int):
    """(batch, 2) logits ``[no, yes]`` at the final position of a causal LM, without materialising the
    full (seq x vocab) logits: run the transformer body, then project only the last hidden state onto the
    two output-embedding rows. Works for a plain ``Qwen3ForCausalLM`` and for a PEFT-wrapped one."""
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = inner.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, -1, :]
    rows = inner.lm_head.weight[[no_id, yes_id]]
    return hidden @ rows.T.to(hidden.dtype)


def encode_rerank_ids(tok, prompts: list[str], max_length: int) -> list[list[int]]:
    """Token ids for rerank prompts where truncation only ever shortens the body, never ``RERANK_SUFFIX``.

    ``yes_no_logits`` reads the final position, which must be the one after ``</think>\\n\\n``. Plain
    right-truncation would chop the suffix off long passages, so the body is cut to
    ``max_length - len(suffix_ids)`` tokens and the suffix ids are always appended."""
    suffix_ids = list(tok(RERANK_SUFFIX, add_special_tokens=False)["input_ids"])
    bodies = [p[: -len(RERANK_SUFFIX)] if p.endswith(RERANK_SUFFIX) else p for p in prompts]
    has_suffix = [p.endswith(RERANK_SUFFIX) for p in prompts]
    body_ids = tok(bodies, add_special_tokens=False)["input_ids"]
    out = []
    for ids, suf in zip(body_ids, has_suffix):
        ids = list(ids)
        if suf:
            ids = ids[: max(0, max_length - len(suffix_ids))] + suffix_ids
        else:
            ids = ids[:max_length]
        out.append(ids)
    return out


def tokenize_rerank(tok, prompts: list[str], max_length: int):
    """Suffix-preserving batch encoding (padded with the tokenizer's own side); returns a BatchEncoding."""
    return tok.pad({"input_ids": encode_rerank_ids(tok, prompts, max_length)}, padding=True,
                   return_tensors="pt")


def hf_score_fn(model_id: str = RERANK_MODEL, adapter_path: str | Path | None = None, device: str = "auto",
                batch_size: int = 8, max_length: int = 1024) -> Callable[[list[str]], list[float]]:
    """Build ``score_fn(prompts) -> P(yes)`` around a real Qwen3 reranker (``AutoModelForCausalLM``)."""
    import torch  # lazy
    from transformers import AutoTokenizer  # lazy

    device = pick_device(device)
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = _load_hf_model("AutoModelForCausalLM", model_id, adapter_path, device, pick_dtype(device))
    no_id, yes_id = tok.convert_tokens_to_ids("no"), tok.convert_tokens_to_ids("yes")

    def score(prompts: list[str]) -> list[float]:
        out = [0.0] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for s in range(0, len(order), batch_size):
            idxs = order[s : s + batch_size]
            batch = tokenize_rerank(tok, [prompts[i] for i in idxs], max_length).to(device)
            with torch.inference_mode():
                logits = yes_no_logits(model, batch["input_ids"], batch["attention_mask"], no_id, yes_id)
                probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
            for j, i in enumerate(idxs):
                out[i] = float(probs[j])
        return out

    return score


# ---------------------------------------------------------------------------
# Shared filtering / hit building
# ---------------------------------------------------------------------------
CHAPTER_DECAY = LexicalHybridRetriever.CHAPTER_DECAY
SOURCE_DECAY = LexicalHybridRetriever.SOURCE_DECAY


def doc_text(d: _Doc) -> str:
    return format_document(d.kind, d.source, d.chapter, d.text)


def _eligible(docs: list[_Doc], kind, witnesses, traditions, chapters, include_secondary) -> np.ndarray:
    """Same eligibility semantics as ``LexicalHybridRetriever.retrieve`` (explicit arguments only)."""
    n = len(docs)
    ok = np.ones(n, dtype=bool)
    kinds = np.array([KIND_CODE[d.kind] for d in docs]) if n else np.zeros(0, dtype=int)
    src = np.array([d.source for d in docs], dtype=object)
    if kind is not None:
        ok &= kinds == KIND_CODE[kind]
    if not include_secondary:
        ok &= kinds != KIND_CODE["secondary"]
    if witnesses is not None or traditions is not None:
        sel = np.zeros(n, dtype=bool)
        if witnesses is not None:
            sel |= (kinds == KIND_CODE["witness"]) & np.isin(src, list(witnesses))
        if traditions is not None:
            sel |= (kinds == KIND_CODE["commentary"]) & np.isin(src, list(traditions))
        if include_secondary:
            sel |= kinds == KIND_CODE["secondary"]
        ok &= sel
    if chapters:
        chs = np.array([(-1 if d.chapter is None else d.chapter) for d in docs])
        ok &= np.isin(chs, list(chapters)) | (kinds == KIND_CODE["secondary"])
    return ok


def diversify(order: Sequence[int], score: dict[int, float], chapter_of: Callable[[int], int],
              source_of: Callable[[int], tuple], top_k: int) -> list[int]:
    """The M2 diversity re-ranking: decay by 0.88 per hit already taken from a chapter and by 0.93 per hit
    already taken from the same (kind, source), so the top 10 is not ten fragments of one chapter."""
    chosen: list[int] = []
    used_ch: Counter = Counter()
    used_src: Counter = Counter()
    pool = list(order)
    while pool and len(chosen) < top_k:
        best_i, best_s = None, -1e18
        for i in pool:
            s = score[i]
            # scores may be <= 0 for cosine similarity, so decay toward a floor instead of multiplying
            f = (CHAPTER_DECAY ** used_ch[chapter_of(i)]) * (SOURCE_DECAY ** used_src[source_of(i)])
            s = s * f if s > 0 else s / max(f, 1e-9)
            if s > best_s + 1e-12:
                best_i, best_s = i, s
        chosen.append(best_i)
        pool.remove(best_i)
        used_ch[chapter_of(best_i)] += 1
        used_src[source_of(best_i)] += 1
    return chosen


def _query_terms(query: str) -> dict[str, float]:
    terms: dict[str, float] = {}
    for run in _cjk_runs(query):
        if len(run) >= 2:
            terms[run] = max(terms.get(run, 0), 1.5)
    for e in lexicon.expand(query):
        t = "".join(c for c in e.term if is_cjk(c))
        if t:
            terms[t] = max(terms.get(t, 0), e.weight)
    return terms


def make_hit(d: _Doc, score: float, terms: dict[str, float]) -> RetrievalHit:
    """RetrievalHit for a corpus document with the same snippet / citation-tag conventions as M2."""
    from .verifier import loosen

    if d.kind == "secondary":
        snippet = _sanitize(d.text[:200])
        return RetrievalHit(d.doc_id, "secondary", None, d.source, d.era, d.text, snippet,
                            f'[S:{d.source}:p{d.page} "{snippet}"]', score, [], page=d.page)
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


# ---------------------------------------------------------------------------
# Dense retriever
# ---------------------------------------------------------------------------
class QwenEmbeddingRetriever(Retriever):
    """Dense retrieval over the same documents the lexical baseline indexes.

    ``encode_fn(texts, is_query) -> (n, d)`` is injectable; the default builds a real Qwen3 embedder
    (``torch``/``transformers``/``peft`` imported lazily). Corpus embeddings are cached on disk under
    ``cache_dir`` keyed by (model id, adapter sha256, corpus sha256, prompt-format version).
    """

    name = "qwen_embedding"

    def __init__(self, db_path: str | Path = DEFAULT_DB, *, model_id: str = EMBED_MODEL,
                 adapter_path: str | Path | None = None, encode_fn: Callable | None = None,
                 cache_dir: str | Path | None = None, device: str = "auto", batch_size: int = 16,
                 max_length: int = 512, secondary_db_path: str | Path | None = None, diversify_hits: bool = True,
                 encoder_id: str | None = None):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"corpus database not found: {self.db_path}")
        self.secondary_db_path = Path(secondary_db_path) if secondary_db_path else None
        self.model_id = model_id
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.device, self.batch_size, self.max_length = device, batch_size, max_length
        self.diversify_hits = diversify_hits
        self._encode_fn = encode_fn
        self._encoder_id = encoder_id or model_id
        self._adapter_hash = adapter_sha256(self.adapter_path)
        self._core_docs = load_core_docs(self.db_path)
        self._emb: dict[bool, tuple[list[_Doc], np.ndarray]] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.name = "qwen_embedding" + ("+lora" if self.adapter_path else "")

    # -- encoder -------------------------------------------------------------
    @property
    def encode(self) -> Callable:
        if self._encode_fn is None:
            self._encode_fn = hf_encode_fn(self.model_id, self.adapter_path, self.device, self.batch_size,
                                           self.max_length)
        return self._encode_fn

    def _docs(self, include_secondary: bool) -> list[_Doc]:
        docs = list(self._core_docs)
        if include_secondary and self.secondary_db_path and self.secondary_db_path.exists():
            from . import secondary

            for ch in secondary.load_chunks(self.secondary_db_path):
                docs.append(_Doc(ch["chunk_id"], "secondary", None, ch["doc_id"], "local notes", ch["text"],
                                 page=ch["page"], title=ch["title"]))
        return docs

    @staticmethod
    def corpus_sha256(docs: list[_Doc]) -> str:
        h = hashlib.sha256()
        for d in docs:
            h.update(d.doc_id.encode())
            h.update(b"\0")
            h.update(d.text.encode())
            h.update(b"\1")
        return h.hexdigest()

    def cache_key(self, docs: list[_Doc]) -> str:
        raw = json.dumps([self._encoder_id, self._adapter_hash, self.corpus_sha256(docs), PROMPT_FORMAT_VERSION])
        return hashlib.sha256(raw.encode()).hexdigest()[:32]

    def _doc_embeddings(self, include_secondary: bool) -> tuple[list[_Doc], np.ndarray]:
        key = bool(include_secondary and self.secondary_db_path and self.secondary_db_path.exists())
        if key in self._emb:
            return self._emb[key]
        docs = self._docs(key)
        path = None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path = self.cache_dir / f"emb_{self.cache_key(docs)}.npy"
            if path.exists():
                arr = np.load(path)
                if arr.shape[0] == len(docs):
                    self.cache_hits += 1
                    self._emb[key] = (docs, arr)
                    return self._emb[key]
        self.cache_misses += 1
        arr = l2_normalize(np.asarray(self.encode([doc_text(d) for d in docs], False)))
        if path is not None:
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, arr)
            tmp.replace(path)
        self._emb[key] = (docs, arr)
        return self._emb[key]

    # -- retrieval -------------------------------------------------------------
    def score_all(self, query: str, include_secondary: bool = False) -> tuple[list[_Doc], np.ndarray]:
        docs, emb = self._doc_embeddings(include_secondary)
        q = l2_normalize(np.asarray(self.encode([format_query(query)], True)))[0]
        return docs, emb @ q

    def retrieve(self, query: str, top_k: int = 10, *, kind: str | None = None,
                 witnesses: list[str] | None = None, traditions: list[str] | None = None,
                 chapters: list[int] | None = None, include_secondary: bool = False) -> list[RetrievalHit]:
        docs, sims = self.score_all(query, include_secondary)
        ok = _eligible(docs, kind, witnesses, traditions, chapters, include_secondary)
        cand = np.flatnonzero(ok)
        if cand.size == 0:
            return []
        order = cand[np.lexsort((cand, -sims[cand]))][:400]  # similarity desc, doc order asc: deterministic
        if self.diversify_hits:
            score = {int(i): float(sims[i]) for i in order}
            chosen = diversify(
                [int(i) for i in order], score,
                lambda i: -1 if docs[i].chapter is None else docs[i].chapter,
                lambda i: (KIND_CODE[docs[i].kind], docs[i].source), top_k)
        else:
            chosen = [int(i) for i in order[:top_k]]
        terms = _query_terms(query)
        return [make_hit(docs[i], float(sims[i]), terms) for i in chosen]


# ---------------------------------------------------------------------------
# Reranker
# ---------------------------------------------------------------------------
class QwenReranker:
    """Qwen3-Reranker as a yes/no causal LM. ``score_fn(prompts) -> P(yes)`` is injectable for tests."""

    def __init__(self, model_id: str = RERANK_MODEL, adapter_path: str | Path | None = None, *,
                 score_fn: Callable[[list[str]], list[float]] | None = None, device: str = "auto",
                 batch_size: int = 8, max_length: int = 1024, instruction: str = RERANK_INSTRUCTION,
                 max_doc_chars: int = 1200):
        self.model_id = model_id
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.device, self.batch_size, self.max_length = device, batch_size, max_length
        self.instruction = instruction
        self.max_doc_chars = max_doc_chars
        self._score_fn = score_fn
        self.name = "qwen_reranker" + ("+lora" if self.adapter_path else "")

    @property
    def score_fn(self) -> Callable[[list[str]], list[float]]:
        if self._score_fn is None:
            self._score_fn = hf_score_fn(self.model_id, self.adapter_path, self.device, self.batch_size,
                                         self.max_length)
        return self._score_fn

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """P(yes) for each (query, document)."""
        prompts = [format_rerank_prompt(query, d[: self.max_doc_chars], self.instruction) for d in documents]
        if not prompts:
            return []
        out = self.score_fn(prompts)
        if len(out) != len(prompts):
            raise ValueError("score_fn returned the wrong number of scores")
        return [float(x) for x in out]


# ---------------------------------------------------------------------------
# Fusion + hybrid
# ---------------------------------------------------------------------------
def rrf_fuse(rankings: Sequence[Sequence[RetrievalHit]], k: int = 60) -> list[RetrievalHit]:
    """Reciprocal-rank fusion by doc_id. The first retriever's hit object is kept (its snippet / tag)."""
    score: dict[str, float] = {}
    keep: dict[str, RetrievalHit] = {}
    first_seen: dict[str, int] = {}
    for hits in rankings:
        for rank, h in enumerate(hits, start=1):
            score[h.doc_id] = score.get(h.doc_id, 0.0) + 1.0 / (k + rank)
            keep.setdefault(h.doc_id, h)
            first_seen.setdefault(h.doc_id, len(first_seen))
    order = sorted(score, key=lambda d: (-score[d], first_seen[d]))
    out = []
    for d in order:
        h = keep[d]
        out.append(RetrievalHit(h.doc_id, h.kind, h.chapter, h.source_name, h.era, h.text, h.anchor_quote,
                                h.citation_tag, score[d], list(h.matched_terms), h.page, h.lemma))
    return out


class RRFFusionRetriever(Retriever):
    name = "rrf_fusion"

    def __init__(self, retrievers: Sequence[Retriever], rrf_k: int = 60, depth: int = 60):
        if not retrievers:
            raise ValueError("RRFFusionRetriever needs at least one retriever")
        self.retrievers, self.rrf_k, self.depth = list(retrievers), rrf_k, depth
        self.name = "rrf(" + "+".join(getattr(r, "name", type(r).__name__) for r in self.retrievers) + ")"

    def retrieve(self, query: str, top_k: int = 10, *, kind: str | None = None,
                 witnesses: list[str] | None = None, traditions: list[str] | None = None,
                 chapters: list[int] | None = None, include_secondary: bool = False) -> list[RetrievalHit]:
        depth = max(self.depth, top_k)
        lists = [r.retrieve(query, depth, kind=kind, witnesses=witnesses, traditions=traditions,
                            chapters=chapters, include_secondary=include_secondary) for r in self.retrievers]
        return rrf_fuse(lists, self.rrf_k)[:top_k]


class HybridNeuralRerankRetriever(Retriever):
    """Stage 1 -> neural rerank. ``score = alpha * P(yes) + (1 - alpha) * minmax(stage-1 score)``."""

    name = "hybrid_neural_rerank"

    def __init__(self, stage1: Retriever, reranker: QwenReranker, *, stage1_k: int = 30, alpha: float = 0.75,
                 diversify_hits: bool = True):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be within [0, 1]")
        self.stage1, self.reranker = stage1, reranker
        self.stage1_k, self.alpha, self.diversify_hits = stage1_k, alpha, diversify_hits
        self.name = f"hybrid[{getattr(stage1, 'name', type(stage1).__name__)}->{reranker.name}]"

    def retrieve(self, query: str, top_k: int = 10, *, kind: str | None = None,
                 witnesses: list[str] | None = None, traditions: list[str] | None = None,
                 chapters: list[int] | None = None, include_secondary: bool = False) -> list[RetrievalHit]:
        cands = self.stage1.retrieve(query, max(self.stage1_k, top_k), kind=kind, witnesses=witnesses,
                                     traditions=traditions, chapters=chapters,
                                     include_secondary=include_secondary)
        if not cands:
            return []
        head, tail = cands[: self.stage1_k], cands[self.stage1_k :]
        probs = self.reranker.score(query, [doc_text_of_hit(h) for h in head])
        norm = _minmax([h.score for h in head])
        final = [self.alpha * p + (1 - self.alpha) * n for p, n in zip(probs, norm)]
        floor = min(final)
        scored = [_with_score(h, s) for h, s in zip(head, final)]
        # stage-1 hits beyond the reranked head keep their stage-1 order, strictly below the reranked ones
        scored += [_with_score(h, floor - 1e-6 * (i + 1)) for i, h in enumerate(tail)]
        idx_order = sorted(range(len(scored)), key=lambda i: (-scored[i].score, i))
        if self.diversify_hits:
            score = {i: scored[i].score for i in idx_order}
            chosen = diversify(idx_order, score,
                               lambda i: -1 if scored[i].chapter is None else scored[i].chapter,
                               lambda i: (KIND_CODE[scored[i].kind], scored[i].source_name), top_k)
        else:
            chosen = idx_order[:top_k]
        return [scored[i] for i in chosen]


def doc_text_of_hit(h: RetrievalHit) -> str:
    return format_document(h.kind, h.source_name, h.chapter, h.text)


def _with_score(h: RetrievalHit, score: float) -> RetrievalHit:
    return RetrievalHit(h.doc_id, h.kind, h.chapter, h.source_name, h.era, h.text, h.anchor_quote,
                        h.citation_tag, float(score), list(h.matched_terms), h.page, h.lemma)


# ---------------------------------------------------------------------------
# Convenience factory used by the ablation CLI
# ---------------------------------------------------------------------------
def build_retriever(kind: str, db_path: str | Path = DEFAULT_DB, *, embedding_adapter: str | Path | None = None,
                    reranker_adapter: str | Path | None = None, cache_dir: str | Path | None = None,
                    device: str = "auto", stage1_k: int = 30, alpha: float = 0.75) -> Retriever:
    """kind: lexical | embedding | hybrid-lexical | hybrid-rrf."""
    lex = LexicalHybridRetriever(db_path)
    if kind == "lexical":
        return lex
    emb = QwenEmbeddingRetriever(db_path, adapter_path=embedding_adapter, cache_dir=cache_dir, device=device)
    if kind == "embedding":
        return emb
    rer = QwenReranker(adapter_path=reranker_adapter, device=device)
    if kind == "hybrid-lexical":
        return HybridNeuralRerankRetriever(lex, rer, stage1_k=stage1_k, alpha=alpha)
    if kind == "hybrid-rrf":
        return HybridNeuralRerankRetriever(RRFFusionRetriever([lex, emb]), rer, stage1_k=stage1_k, alpha=alpha)
    raise ValueError(f"unknown retriever kind {kind!r}")
