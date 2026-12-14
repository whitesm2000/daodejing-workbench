---
base_model: Qwen/Qwen3-Reranker-0.6B
license: apache-2.0
language:
  - lzh
  - zh
  - en
library_name: peft
tags:
  - lora
  - reranker
  - cross-encoder
  - classical-chinese
  - daodejing
  - digital-humanities
  - retrieval
---

# `daodejing-qwen3-reranker-0.6b-lora`

A 18 MB PEFT LoRA cross-encoder reranker adapter trained on top of **`Qwen/Qwen3-Reranker-0.6B`** for cross-lingual (English ↔ Classical Chinese) and cross-era philological retrieval over the *Daodejing* (6 witnesses + 5 classical commentary traditions).

## Headline Results (Held-Out 100-Question `daodejing_eval_v1.jsonl`, Zero Leakage)

Evaluated strictly zero-shot on the untouched 80 positive scholarly questions (+ 20 false-premise traps) against our frozen Milestone 2 lexical baseline and zero-shot `Qwen3-Reranker-0.6B`:

| System | Overall R@5 | Overall R@10 | **Overall MRR** | Commentary MRR | **Cross-Lingual R@5** | **Cross-Lingual MRR** | Ambiguity MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| M2 Baseline (`LexicalHybrid BM25`) | 0.931 | 0.960 | 0.844 | 0.753 | 0.825 | 0.762 | 0.892 |
| Hybrid `BM25 + Zero-Shot Qwen3-Reranker-0.6B` | **0.960** | 0.973 | 0.875 (+0.032) | 0.756 (+0.003) | 0.942 (+0.117) | 0.838 (+0.075) | 0.942 (+0.050) |
| **Hybrid `BM25 + LoRA Qwen3-Reranker-0.6B` (this adapter)** | 0.948 | 0.960 | **0.911 (+0.067)** | **0.803 (+0.050)** | 0.892 (+0.067) | **0.899 (+0.137)** | **1.000 (+0.108)** |
| Hybrid RRF (`BM25 + Zero-Shot Embed + this LoRA Reranker`) | 0.944 | **0.988 (+0.027)** | 0.862 (+0.018) | 0.753 *(R@10 1.000)* | 0.875 (+0.050) | 0.914 (+0.152) | 0.870 |
| Hybrid RRF (`BM25 + LoRA Embed + this LoRA Reranker`) | 0.956 | 0.963 | 0.901 (+0.058) | 0.754 *(Tgt@10 0.983)* | **0.950 (+0.125)** | **0.953 (+0.190)** | 0.950 (+0.058) |

*Key finding:* Cross-encoder LoRA decisively beat both BM25 and the zero-shot reranker across Overall MRR (`+0.067` vs BM25, `+0.036` vs zero-shot), Commentary MRR (`+0.050`), Cross-Lingual MRR (`+0.137`), and Ambiguity MRR (`1.000`, 20/20 rank-1).

## Training Details

* **Base Model:** `Qwen/Qwen3-Reranker-0.6B` (`AutoModelForCausalLM`, native `yes`/`no` token logit objective at the final `</think>\n\n` position, preserving suffix tokens during truncation).
* **LoRA Config:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]`, `bias="none"`.
* **Dataset:** `data/training/retrieval_train.jsonl` (2,122 rows) & `retrieval_val.jsonl` (389 rows) derived strictly from corpus structure (`commentary_to_witness`, `cross_witness`, `bilingual_concept`, `commentary_lookup`) with BM25-mined hard negatives; audited for **0 exact overlaps** and `max_jaccard = 0.6316 < 0.70` against `daodejing_eval_v1.jsonl`.
* **Optimization:** 2 epochs, effective batch size 16 (`bs=2, grad_accum=8`), 2 hard negatives/row, `max_length=384`, `lr=1e-4` (linear warmup + cosine decay), `bfloat16` + gradient checkpointing on Apple M4 Max (MPS, ~39 min total).
* **Validation Metrics (Epoch 2 best):** `val_pairwise_acc = 0.9692`, `val_mrr = 0.9717`, `val_loss = 0.1787`.
* **Artifact Size:** `adapter_model.safetensors` (~18 MB).

## Usage

```python
from ddj_workbench.neural_retrieval import build_retriever

retriever = build_retriever(
    "hybrid-lexical",
    reranker_adapter="path/to/reranker_lora/adapter",
    device="auto",
)
hits = retriever.retrieve("Compare Wang Bi and Heshang Gong on Chapter 19", top_k=10)
```

## Limitations

* Trained specifically on the *Daodejing* corpus (6 witnesses, 5 commentaries) and English/Classical Chinese queries; generalization to other Pre-Qin texts (*Zhuangzi*, *Analects*) is untested.
* Best used as Stage 2 over a high-recall lexical or RRF Stage 1 candidate pool (`stage1_k=30`), not as a standalone full-corpus scanner.
