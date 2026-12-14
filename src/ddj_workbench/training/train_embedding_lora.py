"""LoRA fine-tuning of ``Qwen/Qwen3-Embedding-0.6B`` with InfoNCE and mined hard negatives.

    python -m ddj_workbench.training.train_embedding_lora --dry-run
    python -m ddj_workbench.training.train_embedding_lora --device auto --epochs 2

Loss: contrastive InfoNCE (temperature 0.05) over in-batch positives + each row's mined hard negatives,
false negatives (same passage, or same chapter for chapter-supervised source types) masked out.
Pooling: last real token (left padding), L2 normalised, exactly as the inference-time
:class:`ddj_workbench.neural_retrieval.QwenEmbeddingRetriever`.
``torch`` / ``transformers`` / ``peft`` are imported lazily; ``--dry-run`` needs none of them.
The best adapter (by validation MRR, ties by lower validation loss) is saved to ``<output-dir>/adapter``.
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np

from ..neural_retrieval import EMBED_MODEL, format_document, format_query
from . import common

TEMPERATURE = 0.05
LOOKUP = common.LOOKUP_TYPE


def _doc_text(kind: str, source: str, chapter, text: str) -> str:
    return format_document(kind, source, chapter, text)


def row_docs(row: dict, n_neg: int) -> list[dict]:
    """[positive, neg1, ...] as dicts with the formatted text, doc id and chapter."""
    pk, ps = common.doc_kind_source(row["positive_doc_id"])
    docs = [{"id": row["positive_doc_id"], "chapter": row["positive_chapter"],
             "text": _doc_text(pk, ps, row["positive_chapter"], row["positive_text"])}]
    for h in row["hard_negatives"][:n_neg]:
        kind, source = common.doc_kind_source(h["doc_id"])
        docs.append({"id": h["doc_id"], "chapter": h["chapter"], "text": _doc_text(kind, source, h["chapter"], h["text"])})
    return docs


def batch_layout(rows: list[dict], n_neg: int):
    """Queries, documents (all positives first, then every row's negatives) and the false-negative mask."""
    queries = [format_query(r["query"]) for r in rows]
    per_row = [row_docs(r, n_neg) for r in rows]
    docs = [d[0] for d in per_row] + [x for d in per_row for x in d[1:]]
    mask = common.contrastive_mask(
        [d["id"] for d in docs[: len(rows)]], [r["positive_chapter"] for r in rows],
        [r["source_type"] != LOOKUP for r in rows], [d["id"] for d in docs], [d["chapter"] for d in docs])
    return queries, [d["text"] for d in docs], mask


def _pool_last_token(hidden, attention_mask):
    import torch

    b = hidden.shape[0]
    if bool((attention_mask[:, -1] == 1).all()):  # left padding (what we use)
        pooled = hidden[:, -1]
    else:
        idx = (attention_mask.sum(dim=1) - 1).clamp(min=0)
        pooled = hidden[torch.arange(b, device=hidden.device), idx]
    return torch.nn.functional.normalize(pooled.float(), dim=-1)


def train(args: argparse.Namespace) -> dict:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModel, AutoTokenizer

    from ..neural_retrieval import pick_device, pick_dtype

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
    base = AutoModel.from_pretrained(args.model, torch_dtype=dtype)
    base.config.use_cache = False
    cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                     target_modules=common.LORA_TARGETS, bias="none", task_type=TaskType.FEATURE_EXTRACTION)
    model = get_peft_model(base, cfg)  # adapter weights are kept in fp32 (peft autocast) even for bf16 bases
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(1, -(-len(train_rows) // (args.batch_size * args.grad_accum)))
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, common.lr_lambda(total, args.warmup_ratio))

    def embed(texts: list[str], grad: bool):
        batch = tok(texts, padding=True, truncation=True, max_length=args.max_length,
                    return_tensors="pt").to(device)
        with torch.set_grad_enabled(grad):
            hidden = model(**batch).last_hidden_state
        return _pool_last_token(hidden, batch["attention_mask"])

    def batch_loss(rows: list[dict], grad: bool):
        queries, docs, mask = batch_layout(rows, args.hard_negatives)
        q, d = embed(queries, grad), embed(docs, grad)
        logits = (q @ d.T) / TEMPERATURE
        logits = logits.masked_fill(torch.from_numpy(mask).to(device), float("-inf"))
        labels = torch.arange(len(rows), device=device)
        return F.cross_entropy(logits, labels)

    @torch.no_grad()
    def evaluate() -> dict:
        model.eval()
        losses, bs = [], args.batch_size
        for s in range(0, len(val_rows), bs):
            losses.append(float(batch_loss(val_rows[s : s + bs], grad=False)))
        # retrieval MRR over the pooled unique validation documents
        pool: dict[str, dict] = {}
        for r in val_rows:
            for d in row_docs(r, args.hard_negatives):
                pool.setdefault(d["id"], d)
        ids = sorted(pool)
        vecs = []
        for s in range(0, len(ids), 32):
            vecs.append(embed([pool[i]["text"] for i in ids[s : s + 32]], grad=False).float().cpu())
        dmat = torch.cat(vecs).numpy()
        qvecs = []
        for s in range(0, len(val_rows), 32):
            qvecs.append(embed([format_query(r["query"]) for r in val_rows[s : s + 32]], grad=False).float().cpu())
        qmat = torch.cat(qvecs).numpy()
        pos = {i: k for k, i in enumerate(ids)}
        rr = []
        for qi, r in enumerate(val_rows):
            scores = dmat @ qmat[qi]
            if r["source_type"] != LOOKUP:  # other chapter-relevant passages are not errors
                keep = np.array([(pool[i]["chapter"] != r["positive_chapter"]) or i == r["positive_doc_id"]
                                 for i in ids])
                scores = np.where(keep, scores, -np.inf)
            rr.append(common.reciprocal_rank(scores, pos[r["positive_doc_id"]]))
        model.train()
        return {"val_loss": float(np.mean(losses)) if losses else float("nan"),
                "val_mrr": float(np.mean(rr)) if rr else 0.0, "val_pool_size": len(ids)}

    history, best = [], {"val_mrr": -1.0, "val_loss": float("inf"), "epoch": 0}
    adapter_dir = args.output_dir / "adapter"
    model.train()
    step = 0
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        run_loss, n_batches, accum = 0.0, 0, 0
        for bi, s in enumerate(range(0, len(order), args.batch_size)):
            rows = [train_rows[i] for i in order[s : s + args.batch_size]]
            if len(rows) < 2:  # InfoNCE needs in-batch negatives
                continue
            loss = batch_loss(rows, grad=True)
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
        if accum:  # flush the final partial accumulation window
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
            best = {"val_mrr": ev["val_mrr"], "val_loss": ev["val_loss"], "epoch": epoch}
            adapter_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(adapter_dir))
        print(f"epoch {epoch}: train_loss={rec['train_loss']:.4f} val_loss={ev['val_loss']:.4f} "
              f"val_mrr={ev['val_mrr']:.4f}{' *' if better else ''}", flush=True)
    return {"task": "embedding_lora", "dry_run": False, "weights_loaded": True, "model": args.model,
            "device": device, "dtype": str(dtype), "seed": args.seed, "temperature": TEMPERATURE,
            "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout,
                     "target_modules": common.LORA_TARGETS},
            "n_train": len(train_rows), "n_val": len(val_rows), "epochs": history, "best": best,
            "adapter_dir": str(adapter_dir), "elapsed_s": round(time.time() - t0, 1)}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(prog="train_embedding_lora", description=__doc__.splitlines()[0])
    common.add_common_args(ap, EMBED_MODEL, "embedding_lora")
    args = ap.parse_args(argv)
    train_rows = common.read_jsonl(args.train)
    val_rows = common.read_jsonl(args.val)
    if args.dry_run:
        metrics = common.dry_run_report("embedding_lora", args, train_rows, val_rows)
        # a dry run also exercises the batch layout / false-negative mask on the first rows
        q, d, m = batch_layout(train_rows[: args.batch_size], args.hard_negatives)
        metrics["batch_layout"] = {"queries": len(q), "docs": len(d), "masked_false_negatives": int(m.sum())}
    else:
        common.validate_retrieval_rows(train_rows, "train")
        common.validate_retrieval_rows(val_rows, "val")
        metrics = train(args)
    path = common.write_metrics(args.output_dir, metrics)
    print(f"{'dry run ok' if args.dry_run else 'training done'}; metrics -> {path}")
    return metrics


if __name__ == "__main__":
    main()
