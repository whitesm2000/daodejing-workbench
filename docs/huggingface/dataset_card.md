---
license: cc-by-sa-4.0
language:
  - lzh
  - zh
  - en
task_categories:
  - text-retrieval
  - question-answering
  - text-generation
tags:
  - daodejing
  - laozi
  - classical-chinese
  - digital-humanities
  - sinology
  - guodian
  - mawangdui
  - wang-bi
  - heshang-gong
  - xianger
  - han-feizi
  - su-zhe
pretty_name: "Daodejing Stratified Philology Corpus & 100-Question Scholarly Benchmark"
size_categories:
  - 1K<n<10K
---

# Daodejing Stratified Philology Corpus & Benchmark (`daodejing-workbench`)

An open, deterministic, reproducible multi-witness and era-stratified commentary corpus for the *Daodejing* (道德經), paired with a 100-question held-out scholarly benchmark and strictly leak-free retrieval / citation-verification training splits.

## Why This Dataset Exists

Many classical digital libraries prohibit automated bulk redistribution and strip commentary from literal translations, while general LLMs routinely conflate excavated manuscripts with received editions (e.g., attributing received `常` to Mawangdui instead of pre-taboo `恆`, or inventing Wang Bi commentary on Chapter 31 where none survives). This dataset provides:

1. **6 aligned textual witnesses** (`data/processed/witnesses.jsonl`, 438 chapter rows, 1,143 canonical clauses) preserving authentic manuscript order, lacunae (`□`), and Guodian diplomatic + glossed readings.
2. **5 era-stratified commentary traditions** (`data/processed/commentaries.jsonl`, 1,964 rows) spanning Warring States Legalism through Northern Song syncretism.
3. **100-question held-out benchmark** (`data/eval/daodejing_eval_v1.jsonl`) spanning textual variants, commentary comparisons, pure-English cross-lingual queries, grammatical/philological cruxes, and 20 adversarial false-premise traps.
4. **Leak-free training splits** (`data/training/`) audited programmatically against the held-out benchmark (`0` exact overlaps, max token Jaccard `0.6316 < 0.70`, `100%` of gold SFT answers verified by our deterministic citation verifier).

## Corpus Summary

### Textual Witnesses (`witnesses.jsonl`, 438 rows)

| Witness ID | Tradition | Era | Rows | Received Ch. | Lacunae | Notes |
|---|---|---|---:|---:|---:|---|
| `guodian` | 郭店楚簡 (A/B/C) | Warring States (~300 BCE) | 33 | 31 | 65 | Preserves `diplomatic_raw`, `glossed_reading`, and Traditional `clean_text`; Ch. 64 appears 3× across bundles |
| `mawangdui_a` | 馬王堆帛書甲本 | Early Han (~200 BCE) | 81 | 81 | 1,281 | Authentic *De–Dao* order (`witness_order=1` = Ch. 38); pre-taboo `恆` preserved |
| `mawangdui_b` | 馬王堆帛書乙本 | Early Han (~168 BCE) | 81 | 81 | 642 | Authentic *De–Dao* order preserved |
| `wangbi` | 王弼本 | Wei (3rd c. CE) | 81 | 81 | 0 | Canonical clause grid anchor (`DDJ:01:01`..`DDJ:81:NN`) |
| `heshanggong` | 河上公本 | Han / Six Dynasties | 81 | 81 | 0 | Preserves traditional 2-character chapter titles (`體道`..`顯質`) |
| `fuyi` | 傅奕道德經古本篇 | Tang | 81 | 81 | 0 | Word-count prefixes kept in `diplomatic_raw`, stripped from `clean_text` |

### Era-Stratified Commentaries (`commentaries.jsonl`, 1,964 rows)

| Tradition ID | Author / Work | Era / School | Rows | Chapters | Alignment |
|---|---|---|---:|---:|---|
| `hanfeizi` | Han Feizi (*Jielao* 解老 / *Yulao* 喻老) | Warring States (~250 BCE) / Legalist | 46 | 17 | Quote-matched (`>= 0.75` bigram coverage) |
| `heshanggong` | Heshang Gong (*Zhangju* 河上公章句) | Han / Six Dynasties / Cosmological & Self-Cultivation | 931 | 81 | Clause-level |
| `xianger` | *Xiang'er* Commentary (老子想爾注) | Late Han / Celestial Masters Daoism | 257 | 35 (Ch. 3–37) | Monotone quote alignment |
| `wangbi` | Wang Bi (*Laozi zhu* 老子注) | Wei-Jin (226–249 CE) / *Xuanxue* | 405 | 79 (absent: Ch. 31, 66) | Clause-level |
| `suzhe` | Su Zhe (*Laozi jie* 老子解) | Northern Song / Syncretic | 325 | 81 | Chapter + lemma split |

### Evaluation & Training Splits

| Split | File | Rows | Purpose |
|---|---|---:|---|
| Held-out Benchmark | `data/eval/daodejing_eval_v1.jsonl` | 100 | 20 each: `variant`, `commentary`, `cross_lingual` (pure English), `ambiguity`, `false_premise` |
| Retrieval Train / Val | `data/training/retrieval_{train,val}.jsonl` | 2,122 / 389 | Query + positive doc + 4 BM25-mined hard negatives (`commentary_to_witness`, `cross_witness`, `bilingual_concept`, `commentary_lookup`) |
| Citation SFT Train / Val | `data/training/citation_sft_{train,val}.jsonl` | 394 / 71 | MLX chat format (~25% false-premise abstentions); `100%` pass strict citation verifier |

## Provenance & Licensing

* **License:** Corpus texts are public-domain historical works sourced exclusively from **Chinese Wikisource (`zh.wikisource.org`)** under **CC BY-SA 4.0**. Zero data was taken from proprietary/restricted libraries or copyrighted modern editions/translations.
* **Exact Revision Provenance:** Every one of the 12 source pages is pinned by exact MediaWiki `revid`, timestamp, URL, and SHA-256 hash in `data/raw/manifest.json` (and processed SHA-256s in `data/processed/manifest.json`). Re-running `ddj build` reproduces byte-identical JSONL files.

## Known Limitations & Request for Scholarly Critique

1. **Wikisource base transcriptions vs. critical print editions:** Base texts reflect community-proofread Chinese Wikisource transcriptions (e.g., Huating Zhang Wang Bi, Siku Quanshu Su Zhe, *Changsha Mawangdui Hanmu Jianbo Jicheng* transclusions, Simplified Guodian transcription converted to Traditional for diffing). They have not yet been audited character-by-character against critical print collations such as Gao Ming (*Boshu Laozi Jiaozhu*), Liu Xiaogan, or Scott Cook (*The Bamboo Texts of Guodian*).
2. **Global character diff on reordered passages:** Where a witness reorders clauses relative to Wang Bi (notably Guodian Ch. 19), single global Needleman-Wunsch alignment is noisier than clause-reordered alignment.
3. **Benchmark review:** The 100 eval questions were validated programmatically against the SQLite corpus for extant/non-extant targets and key phrases, but have not yet been independently audited by a Sinologist. Corrections via GitHub issues or pull requests are warmly welcomed.

## Links

* GitHub (code, benchmark, builders): https://github.com/whitesm2000/daodejing-workbench
* Live interactive workbench (Hugging Face Static Space): https://huggingface.co/spaces/whitesm2000/daodejing-workbench
* Retrieval reranker LoRA: https://huggingface.co/whitesm2000/daodejing-qwen3-reranker-0.6b-lora
* Citation RFT MLX LoRA: https://huggingface.co/whitesm2000/daodejing-qwen3-4b-citation-rft-mlx
