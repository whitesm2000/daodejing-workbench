# daodejing-workbench

An open-source **stratified philology corpus, deterministic citation verifier, local research workbench, 100-question benchmark, and LoRA / verifiable-reward fine-tuning lab** for the *Daodejing* (道德經).

Built from scratch on public-domain / CC BY-SA 4.0 Chinese Wikisource snapshots (no proprietary or restricted digital libraries) to solve three real pain points in AI-assisted Classical Chinese scholarship:
1. **Conflated textual witnesses:** aligns **6 witnesses** (Guodian Chu bamboo slips, Mawangdui Silk A & B in authentic *De–Dao* order, Wang Bi, Heshang Gong, Fu Yi) character-by-character, preserving lacunae (`□`) and Han naming taboos (`恆`/`常`, `邦`/`國`).
2. **Flattened commentary traditions:** keeps **5 era-stratified commentaries** (Han Feizi, Heshang Gong, *Xiang'er*, Wang Bi, Su Zhe) chronologically separated rather than mashed into one generic reading.
3. **Hallucinated quotes & false premises:** enforces a hard deterministic citation verifier (`verifier.py`) that catches fabricated quotes, non-extant witness/commentary claims (e.g., Guodian Ch. 1, Wang Bi commentary Ch. 31/66, *Xiang'er* Ch. 38–81), and silent graph/taboo mismatches (`expected 恆, got 常`).

* The M1 pipeline is standard library only (`urllib`, `sqlite3`, `html.parser`, `difflib`, `json`,
  `hashlib`, `re`, `argparse`). M2 adds `numpy` (retrieval) and, for the web UI / PDFs / LLM mode,
  `fastapi`, `uvicorn`, `jinja2`, `python-multipart`, `pypdf`, `pymupdf` and the provider SDKs
  (optional extras in `pyproject.toml`). Nothing needs a paid API except `--mode llm`; no Docker,
  no daemons, no vector DB, no GPU.
* **Sources:** only the official MediaWiki API of `zh.wikisource.org`, with a descriptive
  `User-Agent`, gzip, and at least 0.8 s between calls. No non-open source is touched.
* **Licence:** code is MIT (`LICENSE`). Corpus text is public-domain source text as hosted on
  Wikisource under CC BY-SA 4.0; `data/raw/manifest.json` records page title, revision id,
  timestamp, URL, licence and SHA-256 of every snapshot, so attribution is reproducible.

## Live Demo & Hugging Face Releases

* **Live Interactive Workbench (HF Static Space):** https://huggingface.co/spaces/whitesm2000/daodejing-workbench
  (read-only, zero cold start: chapter views, clause-aligned witness diff, in-browser citation verifier, bilingual search)
* **Dataset & Benchmark:** https://huggingface.co/datasets/whitesm2000/daodejing-stratified-philology
* **Retrieval Reranker LoRA:** https://huggingface.co/whitesm2000/daodejing-qwen3-reranker-0.6b-lora
* **Citation RFT MLX LoRA:** https://huggingface.co/whitesm2000/daodejing-qwen3-4b-citation-rft-mlx

The Space is generated deterministically from this repository: `python.exe -m ddj_workbench.cli export-static --out <dir>`
writes `index.html`, `corpus.json` and `README.md` (stdlib only, no CDN, byte-identical across runs).

## Quick start

```
python.exe -m ddj_workbench.cli fetch      # data/raw/*  + data/raw/manifest.json  (network)
python.exe -m ddj_workbench.cli build      # data/processed/*  (offline, from data/raw)
python.exe -m ddj_workbench.cli stats
python.exe -m ddj_workbench.cli inspect 19
python.exe -m ddj_workbench.cli diff 19
python.exe -m pytest -v
```

Run from the repository root. A tiny shim package (`ddj_workbench/__init__.py`) redirects to
`src/ddj_workbench`, so nothing has to be installed; with an installed/editable package or
`PYTHONPATH=src` the same commands work from anywhere. `fetch` is only needed to refresh the
snapshots: the committed `data/raw/` is enough to rebuild everything offline.

## Layout

```
src/ddj_workbench/
  sources.py      registry of every Wikisource page (fetch_mode wikitext | parse_html)
  fetch.py        polite API fetcher -> data/raw + manifest
  parsers/        common.py + one parser per witness / commentary
  align.py        canonical clause grid + character-level diff engine + variant glossary
  build_db.py     idempotent builder (atomic writes, deterministic order)
  cli.py          fetch | build | stats | inspect <ch> | diff <ch>
data/raw/         immutable snapshots (.wiki.txt / .parsed.html) + manifest.json   (committed)
data/processed/   witnesses.jsonl, commentaries.jsonl, manifest.json               (committed)
                  daodejing.sqlite                                                 (built locally, git-ignored)
tests/            test_parsers_unit.py (offline fixtures) + test_corpus_integrity.py (live corpus)
```

`daodejing.sqlite` is git-ignored so diffs stay UTF-8 text; the integrity tests rebuild it from
`data/raw` when it is missing. Two consecutive builds are byte-identical (JSONL, manifest and
even the SQLite file): there are no build timestamps anywhere.

## Corpus (current snapshot)

| Witness | rows | received chapters | note |
|---|---|---|---|
| `wangbi` 王弼本 | 81 | 81 | root text |
| `heshanggong` 河上公本 | 81 | 81 | with the traditional 2-character chapter titles (體道 ... 顯質) |
| `fuyi` 傅奕本 | 81 | 81 | `第N章…言` word-count prefix stripped from `clean_text`, kept in `diplomatic_raw` |
| `mawangdui_a` / `_b` 帛書甲/乙 | 81 / 81 | 81 / 81 | De first (`witness_order 1` = ch. 38), then Dao; lacunae counted |
| `guodian` 郭店 | 33 | 31 | bundles A/B/C cut into received-chapter segments |

| Commentary | rows | chapters |
|---|---|---|
| `hanfeizi` 解老/喻老 | 46 | 17 (incl. 38, 46) |
| `heshanggong` | 931 | 81 (clause-aligned) |
| `xianger` | 257 | 35 (ch. 3-37) |
| `wangbi` | 405 | 79 (clause-aligned) |
| `suzhe` | 325 | 81 |

Wikisource carries no Wang Bi commentary for chapters 31 and 66, hence 79 rather than 81.

## Schema (`data/processed/daodejing.sqlite`)

`sources`, `witness_chapters`, `canonical_clauses`, `commentaries` (see `src/ddj_workbench/build_db.py`). Clause ids are `DDJ:<chapter>:<clause>` (e.g. `DDJ:01:01`), cut on
the Wang Bi punctuation; the Heshang Gong and Fu Yi columns are projected onto the same clauses by a
character alignment of variant-folded text (punctuation-free ideographs in all three columns).
`witnesses.jsonl` has the same columns as `witness_chapters`, plus `glossed_reading` for Guodian.

## Parsing decisions worth knowing

* **Mawangdui** pages are built from `{{transclude pages|...}}`, so they are fetched with
  `action=parse` (`prop=text|revid`) and read from the expanded HTML. Page/line markers
  (`span.pagenum`) and zero-width spaces are dropped; lacuna signs `□` are kept and counted in
  `lacuna_count`. Manuscript punctuation (`∠ ∟ ‧`), ditto marks (`﹦`) and the `《德》/《道》`
  character-count colophons are removed from `clean_text` but remain in `diplomatic_raw`.
* **Guodian** is transcribed in Simplified Chinese with inline readings
  (`○（绝）智（知）弃卞（辩）`) and slip numbers. The page has no chapter marks, so each bundle is
  cut into sentence units and assigned, by a monotone dynamic program scored on bigram overlap with
  the other witnesses, to the standard Guodian sequence of received chapters (A: 19, 66, 46, 30, 15,
  64, 37, 63, 2, 32, 25, 5, 16, 64, 56, 57, 55, 44, 40, 9; B: 59, 48, 20, 13, 41, 52, 45, 54;
  C: 17, 18, 35, 31, 64). The concordance is curated; the boundaries are computed from the text.
  Per segment: `diplomatic_raw` (slip numbers + glosses, as on the page), `glossed_reading`
  (JSONL only; Simplified, glosses and `〈emendations〉` applied, e.g. `绝知弃辩`), and `clean_text`
  (the same reading converted to Traditional with a small built-in table, e.g. `絕知棄辯`, so it can
  be diffed against the other witnesses). `……` (loss at a slip break) becomes `□`; undeciphered
  `○` is kept as is and not counted as a lacuna. Row ids carry the bundle and segment
  (`guodian:064:A06`), because chapter 64 occurs three times.
* **Fu Yi**: the page's own chapter labels are swapped at 44/45 and 78/79 relative to the
  received order, while the text order is the received order; `received_chapter` is therefore the
  position in the page and the page's label is kept in `chapter_title`.
* **Xiang'er**: quotes (`“'''...'''”`) are assigned to chapters 3-37 by the same monotone
  procedure. The single fragment before the first surviving quote (a comment on a quote lost with
  the opening of the scroll) has no anchor and is not emitted.
* **Han Feizi**: every paragraph whose quoted `「...」` lines match a received chapter (bigram
  coverage >= 0.75, >= 4 characters) yields one row per matched chapter.
* **Su Zhe**: chapters are cut at `章第N` markers (also when glued to the end of the previous
  line); lines that quote the root text become `anchor_quote`, the rest is commentary. The
  postscripts after chapter 81 are cut off.
* `clause_index` for Wang Bi / Heshang Gong comes from the root line each comment follows; for
  Xiang'er, Han Feizi and Su Zhe it is a best-effort match of the quote to a canonical clause
  (NULL when nothing matches).

## Diff engine

`align.diff_chapter(n)` (CLI: `diff n`) aligns every witness to Wang Bi with a deterministic
Needleman-Wunsch alignment on ideographs (punctuation ignored; `□`/`○` are wildcards, reported as
`lacuna` ops). Substitutions are labelled from a small glossary: Han naming taboos (恆/常, 邦/國,
盈/滿, 啟/開, 徹/通) and common orthographic variants (弗/不, 亡/無, 胃/謂, 亓/其, ...).
Chapter 1 shows 恆 for 常 in both Mawangdui manuscripts; chapter 19 shows Guodian 絕知棄辯 against
絕聖棄智 elsewhere. Limitation: the alignment is a single global alignment, so witnesses with a
different clause order (Guodian ch. 19) give noisy diffs after the first divergence.

## Tests

`pytest -v` runs the offline unit tests (small fixtures for every parser and the diff engine) and the
integrity tests against the real snapshots and built corpus (coverage thresholds, Mawangdui order,
Guodian ch. 19/66, Han Feizi ch. 38/46, foreign keys, byte-identical rebuilds, licence hygiene).

# Milestone 2: verifier, workbench and eval

```
python.exe -m ddj_workbench.cli search "straw dogs and the bellows"
python.exe -m ddj_workbench.cli ask "Compare Guodian and Wang Bi on Chapter 19" --mode extractive
python.exe -m ddj_workbench.cli ask "What does Wang Bi's commentary say about Chapter 31?"   # abstains: not extant
python.exe -m ddj_workbench.cli verify '[W:mawangdui_a:ch1 "非常道"]'      # graph_mismatch: expected 恆, got 常
python.exe -m ddj_workbench.cli eval --output data/eval/baseline_m2_report.json
python.exe -m ddj_workbench.cli add-doc paper.pdf --title "..." --author "..."    # local library
python.exe -m ddj_workbench.cli serve                                            # http://127.0.0.1:8000
```

## Citation verifier (`verifier.py`)

Every claim about the text is a bracketed citation that is checked mechanically against the corpus:
`[W:<witness>:ch<N> "<quote>"]`, `[C:<tradition>:ch<N> "<quote>"]`, `[DDJ:<NN>:<CC> "<quote>"]`,
`[S:<doc_id>:p<page> "<quote>"]` (straight, curly or 「」 quotes; whitespace tolerant).

| status | reason | meaning |
|---|---|---|
| verified | | the quote (punctuation and whitespace dropped, lacuna signs kept) is an **exact graph** substring |
| failed | `unknown_target` | no such witness / tradition / clause / document |
| failed | `chapter_not_extant` | e.g. Guodian ch. 1, Wang Bi commentary ch. 31/66, Xiang'er ch. 38-81 (the message lists what is extant) |
| failed | `page_not_extant` | secondary document has no such page |
| failed | `graph_mismatch` | matches only after variant folding, e.g. `非常道` cited from Mawangdui A: `expected 恆, got 常 [taboo variant]` |
| failed | `quote_not_found` | the quote occurs nowhere in the cited text (fabrication, wrong witness, swapped commentator) |
| failed | `empty_quote`, `malformed_citation` | |

In strict mode (default) any quoted Classical Chinese span (>= 4 ideographs) outside a citation without
a matching citation within 40 characters also fails the answer. Witness text is matched in `clean_text`
(and, for Guodian / Mawangdui only, in the diplomatic transcription); commentary in `commentary_text`
and the root-text lemma `anchor_quote`; clauses in the Wang Bi / Heshang Gong / Fu Yi columns.
One caveat of the corpus: the Wikisource snapshot of Han Feizi writes 内 (not 內), so
`[C:hanfeizi:ch38 "德者，內也"]` is reported as a `graph_mismatch`, not verified.

## Retrieval (`retrieval.py`, `lexicon.py`)

`Retriever.retrieve(query, top_k, kind=, witnesses=, traditions=, chapters=, include_secondary=)` returns
`RetrievalHit`s (every `citation_tag` verifies). `LexicalHybridRetriever` is a pure-Python/numpy BM25 over
exact CJK unigrams + bigrams and variant-folded bigrams (exact graphs weigh more, so 恆道 prefers Mawangdui),
with query parsing for chapters (`ch. 19`, `第十九章`, `19章`), witnesses (Guodian, Mawangdui A/B, Wang Bi,
Heshang Gong, Fu Yi) and commentators (Han Fei, Xiang'er, Su Zhe), and a bilingual concept lexicon of about 120
entries (English scholarly vocabulary -> Classical Chinese). The lexicon is conceptual, never a
question-to-chapter table, so Milestone 3 can swap in fine-tuned Qwen3-Embedding / Qwen3-Reranker behind the
same interface and be compared on the same harness (`eval_harness.run_eval(retriever=...)`).
Hyper-parameters are hand-set constants documented in the class; they were not tuned per question.

## Synthesis (`synthesize.py`)

`CoverageCheck` states the exact extant scope when a question asks for a non-extant (witness|commentary,
chapter). `extractive` mode (default, offline) builds: coverage notices -> witness variants and
character-level diffs against Wang Bi -> era-ordered commentaries (Han Feizi, Heshang Gong, Xiang'er, Wang Bi,
Su Zhe) -> local notes; it verifies its own output. `llm` mode (`ANTHROPIC_API_KEY` / `OPENAI_API_KEY` /
`GEMINI_API_KEY`, model overridable with `DDJ_ANTHROPIC_MODEL` / `DDJ_OPENAI_MODEL` / `DDJ_GEMINI_MODEL`, or an
injected `llm_fn(system, user)`) prompts with the retrieved evidence only, runs the strict verifier, gives the model
one repair round with the exact failures, and returns `verified=False` plus the full report if it still fails.
The provider SDK calls and default model ids are not exercised by the offline tests (a mock callable is).

## Local secondary library (`secondary.py`)

PDFs (page by page via `pypdf`, falling back to PyMuPDF) and Markdown / text notes go to
`data/local/secondary.sqlite`, which is git-ignored. Re-ingest is idempotent by `doc_id` / SHA-256.

## Web workbench (`web.py`)

`serve` starts a local FastAPI app (self-contained HTML/CSS, no CDN). `/` research query with the citation
verifier badge and evidence cards; `/chapter/N` witness matrix with a base-witness selector, colour-coded diff
(taboo amber, orthographic slate, substantive crimson, lacuna gray) and an era-stratified commentary timeline;
`/library` upload / delete; JSON: `/api/stats`, `/api/chapter/N?base=`, `/api/search`, `POST /api/ask`,
`POST /api/verify`.

## Eval set and baseline (`data/eval/`)

`daodejing_eval_v1.jsonl`: 100 questions, 20 each of `variant`, `commentary`, `cross_lingual` (pure English, no
chapter numbers), `ambiguity` and `false_premise`. Gold chapters / witnesses / traditions are validated against the
database by the tests; every `false_premise` target is checked to be absent. `ddj eval` writes
`baseline_m2_report.json` (deterministic: no timestamps; the test suite regenerates it and compares bytes).
Metrics: chapter recall@5/@10 and MRR over the distinct-chapter ranking, target-hit@10, citation exact-match rate,
false-premise abstention rate, and a 20-case synthetic hallucination suite. Milestone 2 baseline:

| category | R@5 | R@10 | MRR |
|---|---|---|---|
| variant | 1.000 | 1.000 | 0.967 |
| commentary | 0.900 | 0.900 | 0.753 |
| cross_lingual | 0.825 | 0.942 | 0.762 |
| ambiguity | 1.000 | 1.000 | 0.892 |
| overall (80) | 0.931 | 0.960 | 0.844 |

citation exact-match 1.0 (1800 citations), false-premise abstention 1.0 (20/20), hallucination catch rate 1.0 (20/20).
Variant and ambiguity questions quote graphs, so lexical matching is strong there; `cross_lingual` and
`commentary` are where M3 has headroom. Known baseline misses are left in (not patched into the lexicon).

## Milestone 3: open-source fine-tuning lab (`neural_retrieval.py`, `training/`)

Everything heavy is optional and lazily imported (`pip install .[ml]` for torch/transformers/peft, `.[mlx]` for
mlx-lm on Apple Silicon); the unit tests, `--dry-run`s and every M1/M2 command run without them.

* `ddj build-train-data` writes `data/training/` (seed 42, SHA-256 `manifest.json`): `retrieval_{train,val}.jsonl`
  (query, positive passage, 4 mined hard negatives; sources `commentary_to_witness` with the verbatim anchor quote
  stripped, `cross_witness`, `bilingual_concept`, `commentary_lookup`) and `citation_sft_{train,val}.jsonl` (MLX chat
  format, ~25% false-premise `NOT EXTANT` abstentions; every gold answer passes `verify_answer(strict=True)`).
  Every query is gated against the 100 held-out eval questions (exact match = failure, token Jaccard >= 0.70 =
  filtered); the audit is in the manifest. Document ids are the real corpus ids (`wangbi:019`, `heshanggong:01:001`).
  Hard negatives store only `doc_id`, `chapter`, `text`, and positives omit kind/source (both are derived from the id
  by `training.common.doc_kind_source`) so the committed JSONL stays under 5 MB.
* `neural_retrieval.py`: `QwenEmbeddingRetriever` (Qwen3-Embedding-0.6B, last-token pooling, cached corpus
  embeddings), `QwenReranker` (Qwen3-Reranker-0.6B yes/no logits through `AutoModelForCausalLM`),
  `RRFFusionRetriever`, `HybridNeuralRerankRetriever`; all implement the M2 `Retriever` interface and run through
  `eval_harness.run_eval(retriever=...)`.
* `python -m ddj_workbench.training.train_embedding_lora` / `train_reranker_lora` (`--dry-run`, `--device auto`):
  PEFT LoRA r=16 / alpha=32 on q/k/v/o, InfoNCE (T=0.05) with hard negatives / BCE on the (no, yes) logits; best
  adapter in `<output-dir>/adapter`, metrics in `training_metrics.json`.
* `python -m ddj_workbench.training.verifiable_rft sft|rft-sample|eval-mlx`: the deterministic reward oracle
  (`score_citation_rollout`), MLX QLoRA SFT, verifiable-reward rejection sampling and a held-out generation eval.
* `python -m ddj_workbench.training.ablation run|compare` and `ddj eval-compare --baseline ... --candidates ...`
  print the delta tables against `baseline_m2_report.json`.

### Experimental Results (Apple M4 Max, Zero Leakage Against `daodejing_eval_v1.jsonl`)

Full JSON reports are committed in `data/eval/m3_retrieval_ablation.json` and `data/eval/m3_citation_rft_ablation.json`.

#### Experiment 1 — Retrieval LoRA Ablation (80 Positive + 20 False-Premise Questions)

| System | Overall R@5 | Overall R@10 | **Overall MRR** | Commentary MRR | **Cross-Lingual R@5** | **Cross-Lingual MRR** | Ambiguity MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| M2 Baseline (`LexicalHybrid BM25`) | 0.931 | 0.960 | 0.844 | 0.753 | 0.825 | 0.762 | 0.892 |
| Zero-Shot `Qwen3-Embedding-0.6B` | 0.912 | 0.935 | 0.835 | 0.698 | 0.925 (+0.100) | 0.872 (+0.110) | 0.900 |
| LoRA `Qwen3-Embedding-0.6B` *(bs=2)* | 0.881 | 0.919 | 0.773 | 0.660 | 0.875 (+0.050) | 0.817 (+0.055) | 0.805 |
| Hybrid `BM25 + Zero-Shot Qwen3-Reranker-0.6B` | **0.960** | 0.973 | 0.875 (+0.032) | 0.756 | 0.942 (+0.117) | 0.838 (+0.075) | 0.942 |
| **Hybrid `BM25 + LoRA Qwen3-Reranker-0.6B`** | 0.948 | 0.960 | **0.911 (+0.067)** | **0.803 (+0.050)** | 0.892 (+0.067) | **0.899 (+0.137)** | **1.000 (+0.108)** |
| Hybrid RRF (`BM25 + LoRA Embed + LoRA Rerank`) | 0.956 | 0.963 | 0.901 (+0.058) | 0.754 *(Tgt@10 0.983)* | **0.950 (+0.125)** | **0.953 (+0.190)** | 0.950 |
| Hybrid RRF (`BM25 + Zero-Shot Embed + LoRA Rerank`) | 0.944 | **0.988 (+0.027)** | 0.862 (+0.018) | 0.753 *(R@10 1.000)* | 0.875 (+0.050) | 0.914 (+0.152) | 0.870 |

#### Experiment 2 — Verifiable-Reward Citation Post-Tuning (`mlx-community/Qwen3-4B-4bit`, 3.67M LoRA Params)

Using `verifier.py` directly as the deterministic reward oracle (233/240 = `97.08%` RFT rollouts accepted):

| Stage (Apples-to-Apples Lexical Context, 100-Q Eval) | **Citation Exact-Match** | **Answers Fully Verified (`strict=True`)** | Graph/Taboo Mismatches | Uncited Quotes | **False-Premise Abstention** | **Mean Reward** |
|---|---:|---:|---:|---:|---:|---:|
| Base `Qwen3-4B-4bit` (Zero-Shot) | 0.7451 | 0.5100 | 2 | 124 | 0.65 (13/20) | -0.490 |
| + SFT QLoRA (250 iters, 0.091% params) | 0.8816 (+0.137) | 0.7300 (+0.220) | **0** | **2** | **1.00 (20/20)** | +0.490 |
| **+ Verifiable-Reward RFT (+120 iters)** | **0.9252 (+0.180)** | **0.8100 (+0.300)** | **0** | 5 | **1.00 (20/20)** | **+0.595 (+1.085)** |
| *End-to-End Stack (`BM25 + LoRA Reranker + RFT Qwen3-4B`)* | 0.8966 | 0.7800 | **0** | 30 | **1.00 (20/20)** | +0.550 |

## Known Limitations & Invitation for Scholarly Critique

This project was engineered as an open research tool and training benchmark, not as a replacement for critical print philology. Known limitations we specifically welcome scholar feedback on:
* **Base transcriptions:** Texts reflect community-proofread Chinese Wikisource editions rather than copyrighted critical collations (e.g., Gao Ming, Chen Guying, Scott Cook).
* **Global character diff on reordered chapters:** Single global Needleman-Wunsch alignment becomes noisy where Guodian reorders clauses relative to Wang Bi (e.g., Ch. 19).
* **Eval set review:** Gold chapters and variants in `daodejing_eval_v1.jsonl` are programmatically verified against the database, but have not yet been audited by a Daodejing philologist.

## Release Cards & Citation

* HuggingFace release cards: `docs/huggingface/dataset_card.md`, `docs/huggingface/model_card_reranker.md`, `docs/huggingface/model_card_citation_rft.md`.
* Citation metadata: see `CITATION.cff` (MIT license for code; CC BY-SA 4.0 / Public Domain for Wikisource corpus text).
