"""LoRA fine-tuning of ``Qwen/Qwen3-Reranker-0.6B`` on its native yes/no objective.

    python -m ddj_workbench.training.train_reranker_lora --dry-run
    python -m ddj_workbench.training.train_reranker_lora --device auto --epochs 2

``Qwen3-Reranker`` is a *causal LM* (``AutoModelForCausalLM``): the relevance score is
``softmax([no_logit, yes_logit])[1]`` at the final position of the official prompt. We train exactly that
quantity with binary cross-entropy on the (no, yes) logit pair (``(query, positive) -> 1`` and
``(query, hard negative) -> 0``), so training and :class:`ddj_workbench.neural_retrieval.QwenReranker`
inference are the same computation. Validation reports pairwise accuracy (positive scored above each
hard negative) and MRR of the positive among {positive + hard negatives}.
"""
from __future__ import annotations

import argparse
import random
import time

import numpy as np

from ..neural_retrieval import RERANK_MODEL, format_document, format_rerank_prompt
from . import common

MAX_DOC_CHARS = 400


def row_examples(row: dict, n_neg: int) -> list[tuple[str, int]]:
    """[(prompt, label)]: the positive first, then its hard negatives."""
    q = row["query"]
    pk, ps = common.doc_kind_source(row["positive_doc_id"])
    pos = format_document(pk, ps, row["positive_chapter"], row["positive_text"][:MAX_DOC_CHARS])
    out = [(format_rerank_prompt(q, pos), 1)]
    for h in row["hard_negatives"][:n_neg]:
        kind, source = common.doc_kind_source(h["doc_id"])
        d = format_document(kind, source, h["chapter"], h["text"][:MAX_DOC_CHARS])
        out.append((format_rerank_prompt(q, d), 0))
    return out


def ranking_metrics(score_groups: list[list[float]]) -> dict:
    """``score_groups[i][0]`` is the positive's score, the rest are its hard negatives'."""
    acc_n = acc_ok = 0
    rr = []
    for g in score_groups:
        pos, negs = g[0], g[1:]
        acc_n += len(negs)
        acc_ok += sum(1 for n in negs if pos > n)
        rr.append(common.reciprocal_rank(np.asarray(g), 0))
    return {"val_pairwise_acc": acc_ok / acc_n if acc_n else 0.0, "val_mrr": float(np.mean(rr)) if rr else 0.0}


def train(args: argparse.Namespace) -> dict:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ..neural_retrieval import pick_device, pick_dtype, tokenize_rerank, yes_no_logits

    t0 = time.time()
    common.seed_everything(args.seed)
    rng = random.Random(args.seed)
    device = pick_device(args.device)
    dtype = pick_dtype(device)
    train_rows = common.read_jsonl(args.train)
    val_rows = common.read_jsonl(args.val)
    if args.max_train_rows:
        train_rows = train_rows[: args.max_train_rows]
    if args.max_val_rows:
        val_rows = val_rows[: args.max_val_rows]

    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    no_id, yes_id = tok.convert_tokens_to_ids("no"), tok.convert_tokens_to_ids("yes")
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    base.config.use_cache = False
    cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                     target_modules=common.LORA_TARGETS, bias="none", task_type=TaskType.CAUSAL_LM)
    model = get_peft_model(base, cfg)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    n_ex = len(train_rows) * (1 + args.hard_negatives)
    steps_per_epoch = max(1, -(-n_ex // (args.batch_size * args.grad_accum)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, common.lr_lambda(steps_per_epoch * args.epochs,
                                                                    args.warmup_ratio))
    # 1 positive : k negatives per row, so weight the positive class by k to keep the two classes balanced
    class_w = torch.tensor([1.0, float(args.hard_negatives)], device=device)

    def logits_for(prompts: list[str]):
        batch = tokenize_rerank(tok, prompts, args.max_length).to(device)
        return yes_no_logits(model, batch["input_ids"], batch["attention_mask"], no_id, yes_id).float()

    @torch.no_grad()
    def evaluate() -> dict:
        model.eval()
        groups, losses = [], []
        for r in val_rows:
            ex = row_examples(r, args.hard_negatives)
            lg = logits_for([p for p, _ in ex])  # (k+1, 2) = [no, yes]
            labels = torch.tensor([y for _, y in ex], device=device)
            losses.append(float(F.cross_entropy(lg, labels, weight=class_w)))
            groups.append((lg[:, 1] - lg[:, 0]).cpu().tolist())  # log-odds of "yes"; monotone in P(yes)
        model.train()
        return {"val_loss": float(np.mean(losses)) if losses else float("nan"), **ranking_metrics(groups)}

    history, best = [], {"val_mrr": -1.0, "val_loss": float("inf"), "epoch": 0}
    adapter_dir = args.output_dir / "adapter"
    model.train()
    step = 0
    for epoch in range(1, args.epochs + 1):
        examples = [e for r in train_rows for e in row_examples(r, args.hard_negatives)]
        rng.shuffle(examples)
        run_loss, n_batches, accum = 0.0, 0, 0
        for bi, s in enumerate(range(0, len(examples), args.batch_size)):
            chunk = examples[s : s + args.batch_size]
            lg = logits_for([p for p, _ in chunk])
            labels = torch.tensor([y for _, y in chunk], device=device)
            loss = F.cross_entropy(lg, labels, weight=class_w)  # == BCE on the (no, yes) logit pair
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} batch {bi}")
            (loss / args.grad_accum).backward()
            run_loss += float(loss)
            n_batches += 1
            accum += 1
            if accum == args.grad_accum:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                accum = 0
        if accum:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
        ev = evaluate()
        rec = {"epoch": epoch, "train_loss": run_loss / max(1, n_batches), **ev, "optimizer_steps": step}
        history.append(rec)
        better = ev["val_mrr"] > best["val_mrr"] or (ev["val_mrr"] == best["val_mrr"]
                                                      and ev["val_loss"] < best["val_loss"])
        if better:
            best = {"val_mrr": ev["val_mrr"], "val_loss": ev["val_loss"], "epoch": epoch,
                    "val_pairwise_acc": ev["val_pairwise_acc"]}
            adapter_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(adapter_dir))
        print(f"epoch {epoch}: train_loss={rec['train_loss']:.4f} val_loss={ev['val_loss']:.4f} "
              f"val_acc={ev['val_pairwise_acc']:.4f} val_mrr={ev['val_mrr']:.4f}{' *' if better else ''}",
              flush=True)
    return {"task": "reranker_lora", "dry_run": False, "weights_loaded": True, "model": args.model,
            "device": device, "dtype": str(dtype), "seed": args.seed, "yes_token_id": yes_id, "no_token_id": no_id,
            "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout,
                     "target_modules": common.LORA_TARGETS},
            "n_train": len(train_rows), "n_val": len(val_rows), "epochs": history, "best": best,
            "adapter_dir": str(adapter_dir), "elapsed_s": round(time.time() - t0, 1)}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(prog="train_reranker_lora", description=__doc__.splitlines()[0])
    common.add_common_args(ap, RERANK_MODEL, "reranker_lora")
    ap.set_defaults(max_length=768, batch_size=4, grad_accum=4, hard_negatives=3)
    args = ap.parse_args(argv)
    train_rows = common.read_jsonl(args.train)
    val_rows = common.read_jsonl(args.val)
    if args.dry_run:
        metrics = common.dry_run_report("reranker_lora", args, train_rows, val_rows)
        ex = row_examples(train_rows[0], args.hard_negatives)
        metrics["example_layout"] = {"examples_per_row": len(ex), "labels": [y for _, y in ex],
                                     "prompt_chars": [len(p) for p, _ in ex],
                                     "prompt_ends_with_think_block": ex[0][0].endswith("<think>\n\n</think>\n\n")}
    else:
        common.validate_retrieval_rows(train_rows, "train")
        common.validate_retrieval_rows(val_rows, "val")
        metrics = train(args)
    path = common.write_metrics(args.output_dir, metrics)
    print(f"{'dry run ok' if args.dry_run else 'training done'}; metrics -> {path}")
    return metrics


if __name__ == "__main__":
    main()
