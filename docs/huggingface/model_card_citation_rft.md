---
base_model: mlx-community/Qwen3-4B-4bit
license: apache-2.0
language:
  - lzh
  - zh
  - en
library_name: mlx
tags:
  - mlx
  - qlora
  - rft
  - verifiable-rewards
  - citation-verification
  - classical-chinese
  - daodejing
  - digital-humanities
---

# `daodejing-qwen3-4b-citation-rft-mlx`

A 14 MB Apple Silicon MLX QLoRA adapter (3.67M trainable parameters, `0.091%` of `mlx-community/Qwen3-4B-4bit`) post-trained via **SFT + Verifiable-Reward Rejection Sampling (RFT)** using a deterministic SQLite citation verifier (`ddj_workbench.verifier`) as the reward oracle.

## Headline Results (Held-Out 100-Question `daodejing_eval_v1.jsonl`, Zero Leakage)

All models were evaluated greedily on the exact same untouched 100-question benchmark (80 positive scholarly queries + 20 non-extant false-premise traps) given retrieved corpus context:

| Model Stage (Apples-to-Apples Lexical Context) | **Citation Exact-Match** | **Answers Fully Verified (`strict=True`)** | Graph/Taboo Mismatches | Uncited CJK Quotes | **False-Premise Abstention (20 traps)** | **Mean Verifiable Reward** |
|---|---:|---:|---:|---:|---:|---:|
| Base `mlx-community/Qwen3-4B-4bit` (Zero-Shot) | 0.7451 | 0.5100 | 2 | 124 | 0.6500 (13/20) | -0.490 |
| + SFT QLoRA (250 iters) | 0.8816 (+0.137) | 0.7300 (+0.220) | **0** | **2** | **1.0000 (20/20)** | +0.490 |
| **+ Verifiable-Reward RFT (+120 iters, this adapter)** | **0.9252 (+0.180)** | **0.8100 (+0.300)** | **0** | 5 | **1.0000 (20/20)** | **+0.595 (+1.085)** |
| *End-to-End Stack (`BM25 + LoRA Reranker + this RFT adapter`)* | 0.8966 | 0.7800 | **0** | 30 | **1.0000 (20/20)** | +0.550 |

## Training Recipe (Verifiable-Reward Post-Training)

1. **Deterministic Reward Oracle (`verifiable_rft.score_citation_rollout`):**
   * Positive prompt: `+1.0` iff `verify_answer(strict=True)` passes (every `[W:<witness>:ch<N> "..."]` and `[C:<tradition>:ch<N> "..."]` matches exact graphs in `daodejing.sqlite` with zero uncited Classical Chinese quotes `>= 4` chars) AND cites `>= 2` verified passages. Severe penalties (`-1.0`) for Han-taboo/orthographic graph mismatches (e.g. quoting `常` from Mawangdui A Ch. 1 instead of `恆`) or non-extant chapter citations.
   * False-premise prompt: `+1.0` iff strict verifier passes, the response explicitly states `NOT EXTANT` / non-extant scope, and does not cite the missing target (e.g., Guodian Ch. 1, Wang Bi commentary Ch. 31/66, Xiang'er Ch. 38–81).
2. **Stage 1 — SFT QLoRA:** `mlx_lm lora` on `data/training/citation_sft_{train,val}.jsonl` (394 train / 71 val, ~25% false-premise traps, `100%` verifier-checked), 8 LoRA layers, rank `8`, `batch_size=2`, `lr=1e-4`, `250` iters (`val_loss: 2.530 → 0.005`), `--mask-prompt`, `--grad-checkpoint` on Apple M4 Max.
3. **Stage 2 — Verifiable-Reward Rejection Sampling (RFT):** Sampled `K=2` rollouts at `T=0.7` across 120 training prompts from the SFT checkpoint; scored all 240 rollouts with `verifier.py`; accepted **233/240 (`97.08%`)** with `reward == 1.0`; resumed QLoRA training for `120` iters at `lr=5e-5`.
4. **Artifact Size:** `adapters.safetensors` (~14 MB).

## Usage (Apple Silicon / MLX)

```bash
python -m ddj_workbench.training.verifiable_rft eval-mlx \
  --model mlx-community/Qwen3-4B-4bit \
  --adapter path/to/citation_rft/adapter \
  --output eval_report.json
```

## Limitations & Important Observation

* **Train/inference retriever distribution shift:** When paired with the Stage-2 LoRA reranker (which surfaces denser commentary passages than the lexical retriever used during SFT/RFT data construction), uncited CJK quotes rose from `5` to `30` (verified answers `0.81 → 0.78`), though taboo mismatches stayed `0` and abstention stayed `100%`. Production deployments should sample RFT rollouts using the exact production retriever and keep `verify_answer(strict=True)` active as a runtime gate.
* This adapter is a *citation-disciplined evidence synthesizer* trained on retrieved passages, not a standalone source of historical knowledge without retrieval.
