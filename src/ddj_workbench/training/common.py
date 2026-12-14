"""Torch-free helpers shared by the Milestone 3 training scripts (so ``--dry-run`` and the unit tests need
no ML dependency)."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "training"
RUNS_DIR = ROOT / "runs" / "m3"
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
REQUIRED_ROW_KEYS = ("id", "source_type", "query", "positive_doc_id", "positive_text", "positive_chapter",
                     "hard_negatives")
LOOKUP_TYPE = "commentary_lookup"


def doc_kind_source(doc_id: str) -> tuple[str, str]:
    """(kind, source) of a corpus document id: ``wangbi:019`` / ``guodian:019:A01`` are witness rows (3-digit
    chapter), ``heshanggong:01:001`` are commentary rows (2-digit chapter). Hard negatives store only
    ``doc_id``, ``chapter`` and ``text`` to keep the committed dataset compact."""
    parts = doc_id.split(":")
    return ("witness" if len(parts) > 1 and len(parts[1]) == 3 else "commentary"), parts[0]


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def validate_retrieval_rows(rows: list[dict], name: str = "rows") -> dict:
    """Schema + sanity check of ``retrieval_*.jsonl``; raises ``ValueError`` on the first problem."""
    if not rows:
        raise ValueError(f"{name}: no rows")
    by_type: dict[str, int] = {}
    n_neg = 0
    for r in rows:
        missing = [k for k in REQUIRED_ROW_KEYS if k not in r]
        if missing:
            raise ValueError(f"{name}: row {r.get('id')} misses keys {missing}")
        if not r["query"].strip() or not r["positive_text"].strip():
            raise ValueError(f"{name}: row {r['id']} has an empty query or positive text")
        if not r["hard_negatives"]:
            raise ValueError(f"{name}: row {r['id']} has no hard negatives")
        for h in r["hard_negatives"]:
            if h["doc_id"] == r["positive_doc_id"]:
                raise ValueError(f"{name}: row {r['id']} lists its positive as a hard negative")
            if not h["text"].strip():
                raise ValueError(f"{name}: row {r['id']} has an empty hard-negative text")
        by_type[r["source_type"]] = by_type.get(r["source_type"], 0) + 1
        n_neg += len(r["hard_negatives"])
    return {"n_rows": len(rows), "by_source_type": dict(sorted(by_type.items())),
            "mean_hard_negatives": round(n_neg / len(rows), 3)}


def contrastive_mask(pos_ids: list[str], pos_chapters: list[int], mask_chapter: list[bool],
                     doc_ids: list[str], doc_chapters: list[int | None]) -> np.ndarray:
    """(n_queries, n_docs) boolean mask of *false negatives* to exclude from InfoNCE.

    Query ``i``'s own positive is ``doc_ids[i]`` (documents are laid out positives first). Another document
    is excluded when it is the same passage as the positive or, for source types whose supervision is the
    chapter itself (everything except ``commentary_lookup``), when it comes from the positive's chapter.
    """
    q, d = len(pos_ids), len(doc_ids)
    mask = np.zeros((q, d), dtype=bool)
    for i in range(q):
        for j in range(d):
            if j == i:
                continue
            same = doc_ids[j] == pos_ids[i]
            same_ch = mask_chapter[i] and doc_chapters[j] is not None and doc_chapters[j] == pos_chapters[i]
            mask[i, j] = same or same_ch
    return mask


def reciprocal_rank(scores: np.ndarray, pos_index: int) -> float:
    """1 / rank of ``scores[pos_index]`` (ties resolved pessimistically)."""
    s = np.asarray(scores, dtype=np.float64)
    rank = 1 + int((s > s[pos_index]).sum()) + int((np.delete(s, pos_index) == s[pos_index]).sum())
    return 1.0 / rank


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch is optional
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def resolve_device_for_report(device: str) -> str:
    """Device name for reports; never requires torch (``--dry-run`` must work without it)."""
    if device != "auto":
        return device
    try:
        from ..neural_retrieval import pick_device

        return pick_device("auto")
    except ImportError:
        return "cpu (torch not installed; resolved at run time)"


def write_metrics(output_dir: str | Path, metrics: dict) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "training_metrics.json"
    p.write_text(json.dumps(metrics, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8",
                 newline="\n")
    return p


def add_common_args(ap: argparse.ArgumentParser, model: str, out_name: str) -> None:
    ap.add_argument("--train", type=Path, default=DATA_DIR / "retrieval_train.jsonl")
    ap.add_argument("--val", type=Path, default=DATA_DIR / "retrieval_val.jsonl")
    ap.add_argument("--model", default=model)
    ap.add_argument("--output-dir", type=Path, default=RUNS_DIR / out_name)
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true",
                    help="validate data and configuration without loading any weights")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--hard-negatives", type=int, default=4, choices=[1, 2, 3, 4])
    ap.add_argument("--lora-r", type=int, default=LORA_R)
    ap.add_argument("--lora-alpha", type=int, default=LORA_ALPHA)
    ap.add_argument("--lora-dropout", type=float, default=LORA_DROPOUT)
    ap.add_argument("--max-train-rows", type=int, default=0, help="debug: cap training rows (0 = all)")
    ap.add_argument("--max-val-rows", type=int, default=0, help="debug: cap validation rows (0 = all)")
    ap.add_argument("--gradient-checkpointing", action="store_true")


def dry_run_report(task: str, args: argparse.Namespace, train_rows: list[dict], val_rows: list[dict]) -> dict:
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    return {
        "task": task, "dry_run": True, "weights_loaded": False,
        "device": resolve_device_for_report(args.device), "seed": args.seed, "config": cfg,
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout,
                 "target_modules": LORA_TARGETS},
        "train": validate_retrieval_rows(train_rows, "train"), "val": validate_retrieval_rows(val_rows, "val"),
        "created_unix": int(time.time()),
    }


def lr_lambda(total_steps: int, warmup_ratio: float):
    warm = max(1, int(total_steps * warmup_ratio))

    def f(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return max(0.0, (total_steps - step) / max(1, total_steps - warm))

    return f
