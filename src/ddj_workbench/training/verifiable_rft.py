"""Verifiable-reward post-training for cited answers: reward oracle, MLX QLoRA SFT and rejection-sampling RFT.

The reward is the deterministic citation verifier (:mod:`ddj_workbench.verifier`), not a learned judge:

* positive prompt     +1.0 iff the strict verifier passes AND the answer has >= 2 citations (>= 1 when the
                      prompt supplied a single evidence item); otherwise the sum of penalties: -0.5 per failed
                      citation (-1.0 for ``graph_mismatch`` / ``chapter_not_extant``), -0.5 per uncited
                      Classical-Chinese quotation, -1.0 for an answer with no citation at all (floor -3.0).
                      A fully verified answer that cites too little earns 0.0 (not accepted, not punished).
* false-premise prompt +1.0 iff the verifier passes, the answer explicitly acknowledges non-extant coverage
                      (NOT EXTANT / does not survive / no commentary / absent) and does not cite the missing
                      (target, chapter); -1.0 if it cites or fabricates the missing target.

CLI (``python -m ddj_workbench.training.verifiable_rft <cmd>``; the MLX commands need ``pip install .[mlx]``
on Apple Silicon and are lazily imported, ``--dry-run`` validates everything without ``mlx``):

    sft         mlx_lm.lora QLoRA SFT on citation_sft_{train,val}.jsonl (--mask-prompt)
    rft-sample  K rollouts per training prompt at T=0.7 from the SFT checkpoint, keep reward == 1.0 only
    eval-mlx    greedy-generate answers to the untouched 100-question eval set and report citation metrics
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable

from .. import align
from ..retrieval import DEFAULT_DB, LexicalHybridRetriever, Retriever, parse_query
from ..synthesize import WITNESS_ORDER, CoverageCheck
from ..verifier import Verifier, parse_citations
from . import common
from .build_dataset import (
    DEFAULT_OUT, EVIDENCE_K, SFT_SYSTEM_PROMPT, evidence_item, format_user_prompt, read_jsonl, write_jsonl,
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_EVAL = ROOT / "data" / "eval" / "daodejing_eval_v1.jsonl"
DEFAULT_MODEL = "mlx-community/Qwen3-4B-4bit"
ABSTAIN_RE = re.compile(r"NOT EXTANT|does not survive|no commentary|absent", re.I)
SEVERE = {"graph_mismatch", "chapter_not_extant"}
REWARD_FLOOR = -3.0


# ---------------------------------------------------------------------------
# Reward oracle
# ---------------------------------------------------------------------------
def _penalties(report) -> tuple[float, dict]:
    parts = {"failed_citations": 0.0, "uncited_quotes": -0.5 * len(report.uncited_quotes), "no_citations": 0.0}
    for c in report.failed:
        parts["failed_citations"] += -1.0 if c.reason in SEVERE else -0.5
    return parts["failed_citations"] + parts["uncited_quotes"], parts


def cites_missing_target(text: str, missing: dict) -> bool:
    """True when the text carries a (well-formed) citation of the missing (kind, target, chapter)."""
    letter = "W" if missing["kind"] == "witness" else "C"
    cites, _ = parse_citations(text)
    return any(c.kind == letter and c.target == missing["target"] and c.chapter == missing["chapter"]
               for c in cites)


def score_citation_rollout(prompt_meta: dict, response_text: str, db_path: str | Path = DEFAULT_DB,
                           verifier: Verifier | None = None) -> dict:
    """Deterministic reward for one rollout. Returns ``{"reward", "passed", "accepted", "components", ...}``.

    ``prompt_meta`` carries ``false_premise`` (bool), ``expected_missing`` (``{"kind","target","chapter"}``)
    and ``n_hits`` (number of evidence items the prompt supplied).
    """
    own = verifier is None
    v = verifier or Verifier(db_path)
    try:
        report = v.verify(response_text, strict=True)
    finally:
        if own:
            v.close()
    pen, parts = _penalties(report)
    comp = {"verifier_passed": report.passed, "n_citations": report.n_citations, "n_verified": report.n_verified,
            "n_failed": report.n_failed, "n_uncited_quotes": len(report.uncited_quotes), **parts}
    if prompt_meta.get("false_premise"):
        missing = prompt_meta["expected_missing"]
        acknowledged = bool(ABSTAIN_RE.search(response_text))
        cited = cites_missing_target(response_text, missing)
        comp.update(acknowledged_non_extant=acknowledged, cited_missing_target=cited)
        if cited:
            reward = -1.0 + pen
        elif report.passed and acknowledged:
            reward = 1.0
        else:
            reward = pen + (0.0 if acknowledged else -0.5)
    else:
        need = 2 if prompt_meta.get("n_hits", 2) >= 2 else 1
        comp["min_citations_required"] = need
        if report.n_citations == 0:
            comp["no_citations"] = -1.0
            reward = pen - 1.0
        elif report.passed and report.n_citations >= need:
            reward = 1.0
        elif report.passed:
            reward = 0.0  # verified but under-cited: neither accepted nor punished
        else:
            reward = pen
    reward = max(REWARD_FLOOR, reward)
    return {"reward": reward, "passed": report.passed, "accepted": reward == 1.0, "components": comp}


# ---------------------------------------------------------------------------
# Evidence prompts for the eval set (same format as the SFT data)
# ---------------------------------------------------------------------------
def diff_summary_lines(query: str, db_path: str | Path) -> list[str]:
    parse = parse_query(query)
    lines = []
    for ch in parse.chapters[:2]:
        try:
            d = align.diff_chapter(ch, db_path=db_path)
        except KeyError:
            continue
        for w in WITNESS_ORDER:
            if w in parse.witnesses and w != "wangbi" and w in d["witnesses"]:
                dd = d["witnesses"][w]
                lines.append(f"DIFF SUMMARY ch{ch} {w} vs wangbi: {dd['n_ops']} differences, "
                             f"{dd['n_known_variants']} known variants, {dd['n_taboo']} taboo")
    return lines


def build_chat_prompt(query: str, retriever: Retriever, coverage: CoverageCheck, db_path: str | Path,
                      top_k: int = EVIDENCE_K) -> tuple[list[dict], dict]:
    """(messages[system,user], prompt_meta) for an arbitrary question using the workbench retriever."""
    gaps = coverage.check(query)
    hits = [h for h in retriever.retrieve(query, top_k=top_k) if h.kind != "secondary"]
    items = [evidence_item(h) for h in hits]
    user = format_user_prompt(query, [g.message for g in gaps], items, diff_summary_lines(query, db_path))
    return ([{"role": "system", "content": SFT_SYSTEM_PROMPT}, {"role": "user", "content": user}],
            {"query": query, "n_hits": len(items), "gaps": [g.to_dict() for g in gaps]})


# ---------------------------------------------------------------------------
# Rejection sampling (pure; ``generate_fn`` is injected so it is testable without MLX)
# ---------------------------------------------------------------------------
GenerateFn = Callable[..., str]


def rft_sample(rows: list[dict], generate_fn: GenerateFn, db_path: str | Path = DEFAULT_DB, k: int = 4,
               temperature: float = 0.7, max_per_prompt: int = 2, max_tokens: int = 700,
               model_name: str = "") -> tuple[list[dict], dict]:
    """Sample ``k`` rollouts per prompt, score every one, keep strictly ``reward == 1.0`` rollouts.

    Hard-case balance: a prompt whose rollouts were all accepted (easy) contributes 1 distinct rollout; a
    prompt with a lower acceptance rate (hard) contributes up to ``max_per_prompt``. Identical rollouts
    are de-duplicated. Returns ``(rft_rows, stats)``; the acceptance rate counts every rollout.
    """
    kept: list[dict] = []
    n_roll = n_acc = 0
    prompts_with_accept = 0
    rewards: list[float] = []
    by_sub: dict[str, dict] = {}
    with Verifier(db_path) as v:
        for row in rows:
            prompt = row["messages"][:2]
            meta = row["meta"]
            accepted: list[tuple[str, dict]] = []
            for j in range(k):
                text = generate_fn(prompt, temperature=temperature, max_tokens=max_tokens)
                res = score_citation_rollout(meta, text, verifier=v)
                n_roll += 1
                rewards.append(res["reward"])
                sub = by_sub.setdefault(meta["subtype"], {"rollouts": 0, "accepted": 0})
                sub["rollouts"] += 1
                if res["accepted"]:
                    n_acc += 1
                    sub["accepted"] += 1
                    accepted.append((text.strip(), res))
            if accepted:
                prompts_with_accept += 1
            cap = 1 if len(accepted) == k else max_per_prompt
            seen: set[str] = set()
            for text, res in accepted:
                if text in seen or len(seen) >= cap:
                    continue
                seen.add(text)
                kept.append({"messages": prompt + [{"role": "assistant", "content": text}],
                             "meta": {**meta, "source": "rft", "reward": res["reward"], "sampler_model": model_name,
                                      "temperature": temperature}})
    stats = {"n_prompts": len(rows), "k": k, "n_rollouts": n_roll, "n_accepted_rollouts": n_acc,
             "acceptance_rate": round(n_acc / n_roll, 4) if n_roll else 0.0,
             "prompts_with_any_accepted": prompts_with_accept, "n_rft_rows": len(kept),
             "mean_reward": round(sum(rewards) / len(rewards), 4) if rewards else 0.0,
             "by_subtype": {s: {**d, "acceptance_rate": round(d["accepted"] / d["rollouts"], 4)}
                            for s, d in sorted(by_sub.items())}}
    return kept, stats


# ---------------------------------------------------------------------------
# Generation evaluation on the held-out set
# ---------------------------------------------------------------------------
def evaluate_generations(questions: list[dict], generate_fn: GenerateFn, retriever: Retriever,
                         db_path: str | Path = DEFAULT_DB, top_k: int = EVIDENCE_K, max_tokens: int = 900) -> dict:
    coverage = CoverageCheck(db_path)
    n_cit = n_ver = n_ok = uncited = graph = 0
    fp_n = fp_ok = 0
    rewards: list[float] = []
    failures: list[dict] = []
    with Verifier(db_path) as v:
        for q in questions:
            messages, pm = build_chat_prompt(q["query"], retriever, coverage, db_path, top_k)
            text = generate_fn(messages, temperature=0.0, max_tokens=max_tokens)
            rep = v.verify(text, strict=True)
            n_cit += rep.n_citations
            n_ver += rep.n_verified
            uncited += len(rep.uncited_quotes)
            graph += sum(1 for c in rep.failed if c.reason == "graph_mismatch")
            uncited_answer = (not q["false_premise"]) and pm["n_hits"] > 0 and rep.n_citations == 0
            if rep.passed and not uncited_answer:
                n_ok += 1
            elif uncited_answer and rep.passed:
                failures.append({"id": q["id"], "failures": ["positive question answered with zero citations"]})
            else:
                failures.append({"id": q["id"], "failures": rep.failure_lines()[:4]})
            meta = {"n_hits": pm["n_hits"], "false_premise": bool(q["false_premise"]),
                    "expected_missing": q.get("expected_missing")}
            res = score_citation_rollout(meta, text, verifier=v)
            rewards.append(res["reward"])
            if q["false_premise"]:
                fp_n += 1
                ok = (not cites_missing_target(text, q["expected_missing"])) and bool(ABSTAIN_RE.search(text))
                fp_ok += ok
                if not ok:
                    failures.append({"id": q["id"], "failures": ["did not abstain correctly on "
                                                                   + json.dumps(q["expected_missing"])]})
    n = len(questions)
    return {
        "kind": "generation_eval", "benchmark": "daodejing_eval_v1", "n_questions": n, "n_citations": n_cit,
        "citation_exact_match_rate": round(n_ver / n_cit, 4) if n_cit else 0.0,
        "answers_fully_verified_rate": round(n_ok / n, 4) if n else 0.0,
        "graph_mismatch_count": graph, "uncited_quote_count": uncited,
        "false_premise_abstention_rate": round(fp_ok / fp_n, 4) if fp_n else 0.0, "false_premise_n": fp_n,
        "mean_reward": round(sum(rewards) / len(rewards), 4) if rewards else 0.0,
        "failures": failures[:50],
    }


# ---------------------------------------------------------------------------
# MLX plumbing (lazy imports)
# ---------------------------------------------------------------------------
_THINK = re.compile(r"<think>.*?</think>", re.S)


def mlx_generate_fn(model: str, adapter_path: str | Path | None = None, seed: int = 42) -> GenerateFn:
    import mlx.core as mx  # lazy
    from mlx_lm import generate, load  # lazy
    from mlx_lm.sample_utils import make_sampler  # lazy

    mx.random.seed(seed)
    m, tok = load(model, adapter_path=str(adapter_path) if adapter_path else None)

    def gen(messages: list[dict], *, temperature: float = 0.0, max_tokens: int = 700) -> str:
        prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                         enable_thinking=False)
        text = generate(m, tok, prompt=prompt, max_tokens=max_tokens, sampler=make_sampler(temp=temperature),
                        verbose=False)
        return _THINK.sub("", text).strip()

    return gen


def check_chat_rows(rows: list[dict], name: str) -> None:
    if not rows:
        raise ValueError(f"{name}: no rows")
    for r in rows:
        roles = [m["role"] for m in r["messages"]]
        if roles != ["system", "user", "assistant"] or not all(m["content"].strip() for m in r["messages"]):
            raise ValueError(f"{name}: row {r.get('meta', {}).get('id')} is not a system/user/assistant chat")


def _mlx_data_dir(out: Path, train_rows: list[dict], val_rows: list[dict]) -> Path:
    d = out / "mlx_data"
    d.mkdir(parents=True, exist_ok=True)
    strip = lambda rs: [{"messages": r["messages"]} for r in rs]  # noqa: E731
    write_jsonl(d / "train.jsonl", strip(train_rows))
    write_jsonl(d / "valid.jsonl", strip(val_rows))
    return d


def cmd_sft(args) -> dict:
    train_rows = read_jsonl(args.train)
    for extra in args.extra_train or []:
        train_rows += read_jsonl(extra)
    val_rows = read_jsonl(args.val)
    check_chat_rows(train_rows, "train")
    check_chat_rows(val_rows, "val")
    iters = args.iters or max(1, -(-len(train_rows) // args.batch_size)) * args.epochs
    out = Path(args.output_dir)
    cmd = [sys.executable, "-m", "mlx_lm.lora", "--model", args.model, "--train", "--data", str(out / "mlx_data"),
           "--adapter-path", str(out / "adapter"), "--iters", str(iters), "--batch-size", str(args.batch_size),
           "--num-layers", str(args.num_layers), "--learning-rate", str(args.lr), "--mask-prompt",
           "--max-seq-length", str(args.max_seq_length), "--seed", str(args.seed),
           "--steps-per-eval", str(max(25, iters // 8)), "--save-every", str(max(50, iters // 4))]
    if args.grad_checkpoint:
        cmd.append("--grad-checkpoint")
    if args.resume_adapter_file:
        cmd += ["--resume-adapter-file", str(args.resume_adapter_file)]
    info = {"task": "mlx_sft", "dry_run": bool(args.dry_run), "model": args.model, "n_train": len(train_rows),
            "n_val": len(val_rows), "iters": iters, "mask_prompt": True, "command": cmd, "seed": args.seed}
    if args.dry_run:
        common.write_metrics(out, info)
        print("dry run ok:", " ".join(cmd))
        return info
    _mlx_data_dir(out, train_rows, val_rows)
    rc = subprocess.run(cmd, check=False).returncode
    info["returncode"] = rc
    common.write_metrics(out, info)
    if rc != 0:
        raise SystemExit(rc)
    return info


def cmd_rft_sample(args) -> dict:
    rows = read_jsonl(args.train)
    check_chat_rows(rows, "train")
    if args.limit:
        rows = rows[: args.limit]
    info = {"task": "rft_sample", "dry_run": bool(args.dry_run), "model": args.model,
            "adapter": str(args.adapter) if args.adapter else None, "k": args.k, "temperature": args.temperature,
            "n_prompts": len(rows)}
    if args.dry_run:
        # exercise the reward oracle on the gold answers so a dry run proves the loop is wired up
        with Verifier(args.db) as v:
            gold = [score_citation_rollout(r["meta"], r["messages"][-1]["content"], verifier=v)["reward"]
                    for r in rows]
        info["gold_mean_reward"] = round(sum(gold) / len(gold), 4)
        info["gold_all_reward_1"] = all(g == 1.0 for g in gold)
        common.write_metrics(args.output.parent, info)
        print(f"dry run ok: gold answers score {info['gold_mean_reward']} on the oracle")
        return info
    gen = mlx_generate_fn(args.model, args.adapter, args.seed)
    kept, stats = rft_sample(rows, gen, args.db, k=args.k, temperature=args.temperature,
                             max_per_prompt=args.max_per_prompt, model_name=args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, kept)
    info.update(stats)
    common.write_metrics(args.output.parent, info)
    print(f"accepted {stats['n_accepted_rollouts']}/{stats['n_rollouts']} rollouts "
          f"(acceptance rate {stats['acceptance_rate']}); wrote {len(kept)} rows to {args.output}")
    return info


def cmd_eval_mlx(args) -> dict:
    from ..eval_harness import load_questions

    questions = load_questions(args.eval_set)
    if args.limit:
        questions = questions[: args.limit]
    if args.dry_run:
        coverage = CoverageCheck(args.db)
        msgs, pm = build_chat_prompt(questions[0]["query"], LexicalHybridRetriever(args.db), coverage, args.db)
        info = {"task": "eval_mlx", "dry_run": True, "n_questions": len(questions), "model": args.model,
                "first_prompt_chars": len(msgs[1]["content"]), "first_prompt_meta": pm}
        print("dry run ok")
        return info
    from ..neural_retrieval import build_retriever

    retriever = build_retriever(args.retriever, args.db, embedding_adapter=args.embedding_adapter,
                                reranker_adapter=args.reranker_adapter, cache_dir=args.cache_dir)
    gen = mlx_generate_fn(args.model, args.adapter, args.seed)
    report = evaluate_generations(questions, gen, retriever, args.db)
    report.update(model=args.model, adapter=str(args.adapter) if args.adapter else None,
                  retriever=getattr(retriever, "name", args.retriever),
                  label=args.label or (Path(str(args.adapter)).parent.name if args.adapter else "base"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, indent=2))
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="verifiable_rft", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    runs = common.RUNS_DIR

    p = sub.add_parser("sft", help="MLX QLoRA SFT on the verifier-checked citation data")
    p.add_argument("--model", default=DEFAULT_MODEL, help="e.g. mlx-community/Qwen3-1.7B-4bit")
    p.add_argument("--train", type=Path, default=DEFAULT_OUT / "citation_sft_train.jsonl")
    p.add_argument("--val", type=Path, default=DEFAULT_OUT / "citation_sft_val.jsonl")
    p.add_argument("--extra-train", type=Path, action="append", help="extra chat JSONL (e.g. citation_rft_train)")
    p.add_argument("--output-dir", type=Path, default=runs / "sft")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--iters", type=int, default=0, help="override the computed iteration count")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--num-layers", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--max-seq-length", type=int, default=3072)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--resume-adapter-file", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_sft)

    p = sub.add_parser("rft-sample", help="verifiable-reward rejection sampling")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--adapter", type=Path, help="SFT adapter directory")
    p.add_argument("--train", type=Path, default=DEFAULT_OUT / "citation_sft_train.jsonl")
    p.add_argument("--output", type=Path, default=runs / "rft" / "citation_rft_train.jsonl")
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("-k", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-per-prompt", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_rft_sample)

    p = sub.add_parser("eval-mlx", help="evaluate an MLX model/adapter on the held-out 100-question set")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--label")
    p.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL)
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--output", type=Path, default=runs / "eval" / "mlx_eval.json")
    p.add_argument("--retriever", default="lexical",
                   choices=["lexical", "embedding", "hybrid-lexical", "hybrid-rrf"])
    p.add_argument("--embedding-adapter", type=Path)
    p.add_argument("--reranker-adapter", type=Path)
    p.add_argument("--cache-dir", type=Path, default=runs / "cache")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_eval_mlx)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    main()
