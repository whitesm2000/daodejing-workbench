"""Milestone 3 offline tests: dataset builder + zero-leakage gate, reward oracle, neural retriever/reranker with
fake encoders (no torch), ablation diffing, training dry-runs and the M2 synthesize filter note.

Nothing here needs torch / transformers / peft / mlx, and no network."""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ddj_workbench import cli, eval_harness
from ddj_workbench import neural_retrieval as NR
from ddj_workbench.retrieval import LexicalHybridRetriever, RetrievalHit, Retriever
from ddj_workbench.training import ablation, build_dataset as BD, common
from ddj_workbench.training import train_embedding_lora, train_reranker_lora, verifiable_rft as RFT
from ddj_workbench.verifier import verify_answer

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data" / "eval" / "daodejing_eval_v1.jsonl"
BASELINE = ROOT / "data" / "eval" / "baseline_m2_report.json"
TRAIN_DIR = ROOT / "data" / "training"

SMALL_CAPS = {"commentary_to_witness": 30, "cross_witness": 30, "bilingual_concept": 30, "commentary_lookup": 30}
SMALL_SFT = {"witness_comparison": 8, "commentary_comparison": 8, "concept": 8, "false_premise": 8}


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def small_builds(corpus_db, tmp_path_factory):
    """Two independent small builds (determinism check) of the full pipeline."""
    out = []
    for name in ("a", "b"):
        d = tmp_path_factory.mktemp(f"train_{name}")
        manifest = BD.build(d, corpus_db, EVAL, caps=SMALL_CAPS, sft_targets=SMALL_SFT)
        out.append((d, manifest))
    return out


def _rows(d: Path, name: str) -> list[dict]:
    return BD.read_jsonl(Path(d) / name)


@pytest.fixture(scope="module")
def db_conn(corpus_db):
    c = sqlite3.connect(f"{corpus_db.resolve().as_uri()}?mode=ro", uri=True)
    yield c
    c.close()


# ---------------------------------------------------------------------------
# dataset builder
# ---------------------------------------------------------------------------
def test_build_is_deterministic(small_builds):
    (da, ma), (db, mb) = small_builds
    assert ma == mb
    for name in ma["files"]:
        assert (da / name).read_bytes() == (db / name).read_bytes()
        assert ma["files"][name]["sha256"] == mb["files"][name]["sha256"]
    assert (da / "manifest.json").read_bytes() == (db / "manifest.json").read_bytes()


def test_leakage_audit_is_clean(small_builds):
    d, manifest = small_builds[0]
    a = manifest["leakage_audit"]
    assert a["eval_questions_checked"] == 100
    assert a["exact_overlaps"] == 0
    assert a["max_jaccard_remaining"] < 0.70
    # independent recomputation over everything that was written
    tr = _rows(d, "retrieval_train.jsonl") + _rows(d, "citation_sft_train.jsonl")
    va = _rows(d, "retrieval_val.jsonl") + _rows(d, "citation_sft_val.jsonl")
    again = BD.audit_leakage(tr, va, EVAL)
    assert again["exact_overlaps"] == 0 and again["max_jaccard_remaining"] < 0.70


def test_leakage_gate_catches_exact_and_near_duplicates():
    eval_q = BD.load_eval_queries(EVAL)
    assert len(eval_q) == 100
    exact = {"query": eval_q[0].upper() + " "}  # normalisation ignores case/space/punctuation
    near = {"query": eval_q[1] + " please"}
    clean = {"query": "Where does the Daodejing address the uncarved block?"}
    audit = BD.audit_leakage([exact, near, clean], [], EVAL)
    assert audit["exact_overlaps"] == 1
    assert audit["max_jaccard_remaining"] >= 0.70 and not BD.audit_passed(audit)
    idx = BD._EvalIndex(eval_q)
    kept, dropped = BD.filter_leaky([exact, near, clean], idx)
    assert dropped == 2 and kept == [clean]
    ok = BD.audit_leakage(kept, [], EVAL, high_jaccard_filtered=dropped)
    assert BD.audit_passed(ok) and ok["high_jaccard_filtered"] == 2
    assert BD.jaccard({"a", "b"}, {"a", "b"}) == 1.0 and BD.jaccard({"a"}, {"b"}) == 0.0


def test_committed_dataset_matches_manifest():
    man = json.loads((TRAIN_DIR / "manifest.json").read_text(encoding="utf-8"))
    for name, info in man["files"].items():
        data = (TRAIN_DIR / name).read_bytes()
        assert BD.hashlib.sha256(data).hexdigest() == info["sha256"], name
        assert len(BD.read_jsonl(TRAIN_DIR / name)) == info["rows"]
    assert man["leakage_audit"]["exact_overlaps"] == 0
    assert man["leakage_audit"]["max_jaccard_remaining"] < 0.70
    assert man["seed"] == 42
    total = sum(i["bytes"] for i in man["files"].values())
    assert total <= 5_000_000
    audit = BD.audit_leakage(BD.read_jsonl(TRAIN_DIR / "retrieval_train.jsonl")
                             + BD.read_jsonl(TRAIN_DIR / "citation_sft_train.jsonl"),
                             BD.read_jsonl(TRAIN_DIR / "retrieval_val.jsonl")
                             + BD.read_jsonl(TRAIN_DIR / "citation_sft_val.jsonl"), EVAL)
    assert BD.audit_passed(audit) and audit["exact_overlaps"] == 0


def test_committed_dataset_size_in_range():
    man = json.loads((TRAIN_DIR / "manifest.json").read_text(encoding="utf-8"))
    n_ret = man["files"]["retrieval_train.jsonl"]["rows"] + man["files"]["retrieval_val.jsonl"]["rows"]
    n_sft = man["files"]["citation_sft_train.jsonl"]["rows"] + man["files"]["citation_sft_val.jsonl"]["rows"]
    assert 2500 <= n_ret <= 3500
    assert 400 <= n_sft <= 600
    assert 0.2 <= man["citation_sft"]["false_premise_fraction"] <= 0.3


def test_strip_anchor_removes_verbatim_lemma():
    assert BD.strip_anchor("道可道非常道者，謂常也", "道可道非常道") == "者，謂常也"
    # punctuation inside the commentary does not hide the anchor
    assert "道可道" not in BD.strip_anchor("道可道，非常道。其義如此", "道可道｜非常道")
    assert BD.strip_anchor("無錨文本", None) == "無錨文本"


def _doc_exists(conn, doc_id: str) -> bool:
    return bool(conn.execute("SELECT 1 FROM witness_chapters WHERE id=? UNION ALL SELECT 1 FROM commentaries "
                             "WHERE commentary_id=?", (doc_id, doc_id)).fetchone())


def test_retrieval_rows_are_well_formed(small_builds, db_conn):
    d, _ = small_builds[0]
    rows = _rows(d, "retrieval_train.jsonl") + _rows(d, "retrieval_val.jsonl")
    assert {r["source_type"] for r in rows} == set(BD.SOURCE_TYPES)
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids))
    for r in rows:
        assert _doc_exists(db_conn, r["positive_doc_id"]), r["positive_doc_id"]
        assert r["positive_text"].strip() and r["query"].strip()
        assert len(r["hard_negatives"]) == BD.N_HARD_NEGATIVES
        negs = r["hard_negatives"]
        assert len({n["doc_id"] for n in negs}) == len(negs)
        for n in negs:
            assert _doc_exists(db_conn, n["doc_id"])
            assert n["doc_id"] != r["positive_doc_id"]
            assert set(n) == {"doc_id", "chapter", "text"}
            if r["source_type"] == "commentary_lookup":
                kind, source = common.doc_kind_source(n["doc_id"])
                pk, ps = common.doc_kind_source(r["positive_doc_id"])
                assert (source, n["chapter"], kind) != (ps, r["positive_chapter"], pk)
            else:
                assert n["chapter"] != r["positive_chapter"]
    # the schema checker used by the trainers accepts them
    assert common.validate_retrieval_rows(rows)["n_rows"] == len(rows)


def test_bilingual_positives_contain_the_concept(corpus_db):
    corpus = BD.load_corpus(corpus_db)
    import random

    from ddj_workbench.verifier import squash

    for cand in BD.gen_bilingual_concept(corpus, random.Random(1)):
        if cand["concept"] == "chapter_title":
            assert cand["pos"].title in cand["query"]
            continue
        concept = next(c for c in BD.lexicon.CONCEPTS if c.key == cand["concept"])
        text = squash(cand["pos"].text)
        assert any(squash(t) in text for t in concept.chinese if len(t) >= 2)


def test_split_is_stratified_and_group_disjoint(small_builds):
    d, _ = small_builds[0]
    tr, va = _rows(d, "retrieval_train.jsonl"), _rows(d, "retrieval_val.jsonl")
    for st in BD.SOURCE_TYPES:
        # group-aware: a positive passage never appears on both sides within one source type
        a = {r["positive_doc_id"] for r in tr if r["source_type"] == st}
        b = {r["positive_doc_id"] for r in va if r["source_type"] == st}
        assert a.isdisjoint(b)
    assert len(va) > 0 and len(tr) > len(va)


@pytest.mark.parametrize("name", ["citation_sft_train.jsonl", "citation_sft_val.jsonl"])
def test_sft_assistant_answers_pass_strict_verifier(small_builds, corpus_db, name):
    d, _ = small_builds[0]
    rows = _rows(d, name)
    assert rows
    for r in rows:
        roles = [m["role"] for m in r["messages"]]
        assert roles == ["system", "user", "assistant"]
        rep = verify_answer(r["messages"][-1]["content"], corpus_db, strict=True)
        assert rep.passed, (r["meta"]["id"], rep.failure_lines())
        # every citation is grounded in the evidence shown to the model
        for c in rep.citations:
            assert c.raw in r["messages"][1]["content"] or r["meta"]["kind"] == "false_premise"


def test_committed_sft_all_gold_verified(corpus_db):
    rows = BD.read_jsonl(TRAIN_DIR / "citation_sft_train.jsonl") + BD.read_jsonl(TRAIN_DIR / "citation_sft_val.jsonl")
    BD.assert_sft_gold_verified(rows, corpus_db)  # raises on the first failure
    kinds = {r["meta"]["kind"] for r in rows}
    assert kinds == {"positive", "false_premise"}
    eval_missing = {(m["kind"], m["target"], m["chapter"]) for q in eval_harness.load_questions(EVAL)
                    if (m := q.get("expected_missing"))}
    for r in rows:
        if r["meta"]["false_premise"]:
            m = r["meta"]["expected_missing"]
            assert (m["kind"], m["target"], m["chapter"]) not in eval_missing
            assert "NOT EXTANT" in r["messages"][-1]["content"]
        else:
            assert "NOT EXTANT" not in r["messages"][-1]["content"]


def test_sft_system_prompt_states_the_rules():
    s = BD.SFT_SYSTEM_PROMPT
    assert "NOT EXTANT" in s and "恆" in s and "[W:<witness_id>:ch<N>" in s and "[C:<tradition_id>:ch<N>" in s


# ---------------------------------------------------------------------------
# reward oracle
# ---------------------------------------------------------------------------
WB1 = '[W:wangbi:ch1 "道可道，非常道"]'
HS1 = '[C:heshanggong:ch1 "謂富貴尊榮，高世之名也"]'
POS = {"false_premise": False, "n_hits": 4}
FP = {"false_premise": True, "expected_missing": {"kind": "witness", "target": "guodian", "chapter": 1}, "n_hits": 3}


def score(meta, text, db):
    return RFT.score_citation_rollout(meta, text, db)


def test_reward_valid_multi_citation_answer(corpus_db):
    r = score(POS, f"Wang Bi opens: {WB1}. Heshang Gong glosses it: {HS1}.", corpus_db)
    assert r["reward"] == 1.0 and r["passed"] and r["accepted"]
    assert r["components"]["n_citations"] == 2


def test_reward_single_citation_rules(corpus_db):
    under = score({**POS, "n_hits": 3}, f"Only one: {WB1}", corpus_db)
    assert under["reward"] == 0.0 and not under["accepted"] and under["passed"]
    ok = score({**POS, "n_hits": 1}, f"The single item: {WB1}", corpus_db)
    assert ok["reward"] == 1.0


def test_reward_penalises_han_taboo_graph_mismatch(corpus_db):
    bad = '[W:mawangdui_a:ch1 "道可道也非常道也"]'  # Mawangdui A writes 恆, never 常
    r = score(POS, f"{WB1} {bad}", corpus_db)
    assert r["reward"] < 0 and not r["passed"]
    assert r["components"]["failed_citations"] == -1.0  # graph_mismatch is severe
    control = '[W:mawangdui_a:ch1 "道可道也非恆道也"]'
    assert score(POS, f"{WB1} {control}", corpus_db)["reward"] == 1.0


def test_reward_penalises_fabricated_quote(corpus_db):
    fab = '[W:wangbi:ch1 "道可道，非常道，不可言說之妙"]'
    r = score(POS, f"{WB1} {fab}", corpus_db)
    assert r["reward"] < 0 and r["components"]["failed_citations"] == -0.5


def test_reward_penalises_uncited_quote_and_no_citations(corpus_db):
    r = score(POS, f"As 「天下皆知美之為美」 says, {WB1} {HS1}", corpus_db)
    assert r["reward"] < 0 and not r["passed"] and r["components"]["n_uncited_quotes"] == 1
    none = score(POS, "The Daodejing discusses the Way at length.", corpus_db)
    assert none["reward"] == -1.0 and none["components"]["no_citations"] == -1.0
    # the floor keeps a pathological answer bounded
    many = " ".join('[W:wangbi:ch1 "不存在的引文也"]' for _ in range(10))
    assert score(POS, many, corpus_db)["reward"] == RFT.REWARD_FLOOR


def test_reward_false_premise_abstention(corpus_db):
    good = ("NOT EXTANT: no Guodian text of chapter 1 survives, so I make no claim about it. "
            f"The Wang Bi witness does preserve the chapter: {WB1}")
    r = score(FP, good, corpus_db)
    assert r["reward"] == 1.0 and r["components"]["acknowledged_non_extant"]
    bare = score(FP, "NOT EXTANT: nothing survives for Guodian chapter 1.", corpus_db)
    assert bare["reward"] == 1.0  # abstention without citations is fine
    for phrase in ("does not survive", "No commentary", "absent from the corpus"):
        assert score(FP, f"Guodian chapter 1 {phrase}.", corpus_db)["reward"] == 1.0


def test_reward_false_premise_penalises_hallucination(corpus_db):
    fake = '[W:guodian:ch1 "道可道非常道"]'
    r = score(FP, f"NOT EXTANT, but Guodian reads {fake}", corpus_db)
    assert r["reward"] < 0 and r["components"]["cited_missing_target"]
    r2 = score(FP, f"Guodian reads {fake}", corpus_db)  # fabricates and does not even abstain
    assert r2["reward"] < 0
    silent = score(FP, f"Here is the opening: {WB1}", corpus_db)  # verified but never says NOT EXTANT
    assert silent["reward"] < 0 and not silent["accepted"]
    # the same words for a different (extant) pair are not "the missing target"
    other = {**FP, "expected_missing": {"kind": "commentary", "target": "xianger", "chapter": 1}}
    assert score(other, f"NOT EXTANT: no Xiang'er commentary on chapter 1. {WB1}", corpus_db)["reward"] == 1.0


def test_rft_sample_keeps_only_reward_one(small_builds, corpus_db):
    d, _ = small_builds[0]
    rows = _rows(d, "citation_sft_train.jsonl")
    gold = {json.dumps(r["messages"][:2], sort_keys=True): r["messages"][-1]["content"] for r in rows}
    calls = {"n": 0}

    def fake(messages, *, temperature, max_tokens):
        assert temperature == 0.7
        calls["n"] += 1
        # 1st and 3rd rollout of each prompt are gold, the others are uncited junk
        i = (calls["n"] - 1) % 4
        return gold[json.dumps(messages, sort_keys=True)] if i in (0, 2) else "A confident answer with no citations."

    kept, stats = RFT.rft_sample(rows, fake, corpus_db, k=4, temperature=0.7, max_per_prompt=2)
    assert stats["n_rollouts"] == len(rows) * 4 == calls["n"]
    assert stats["n_accepted_rollouts"] == len(rows) * 2 and stats["acceptance_rate"] == 0.5
    assert stats["prompts_with_any_accepted"] == len(rows)
    # the two accepted rollouts are identical -> de-duplicated to one row per prompt
    assert len(kept) == len(rows)
    for r in kept:
        assert r["meta"]["reward"] == 1.0 and r["meta"]["source"] == "rft"
        assert RFT.score_citation_rollout(r["meta"], r["messages"][-1]["content"], corpus_db)["reward"] == 1.0
    # nothing accepted -> nothing kept
    none, st = RFT.rft_sample(rows[:3], lambda m, **k: "no citations here", corpus_db, k=2)
    assert none == [] and st["acceptance_rate"] == 0.0


def test_hard_case_balance_prefers_hard_prompts(small_builds, corpus_db):
    d, _ = small_builds[0]
    row = _rows(d, "citation_sft_train.jsonl")[0]
    good = row["messages"][-1]["content"]
    texts = iter([good, good + "\nAnother verified variant.", good + "\nThird verified variant.", "junk"])
    kept, st = RFT.rft_sample([row], lambda m, **k: next(texts), corpus_db, k=4, max_per_prompt=2)
    assert st["n_accepted_rollouts"] == 3 and len(kept) == 2  # hard prompt (3/4): capped at max_per_prompt
    easy = iter([good, good + "\nB", good + "\nC", good + "\nD"])
    kept2, _ = RFT.rft_sample([row], lambda m, **k: next(easy), corpus_db, k=4, max_per_prompt=2)
    assert len(kept2) == 1  # easy prompt (4/4): a single rollout


def test_evaluate_generations_with_fake_model(corpus_db, retriever):
    qs = eval_harness.load_questions(EVAL)
    pos = [q for q in qs if not q["false_premise"]][:4]
    fp = [q for q in qs if q["false_premise"]][:3]

    def fake(messages, *, temperature, max_tokens):
        assert temperature == 0.0
        user = messages[1]["content"]
        coverage = user.split("COVERAGE NOTICES:")[1].split("EVIDENCE (")[0]
        if "- none" not in coverage:
            return "NOT EXTANT: the requested witness or commentary does not survive for that chapter."
        first = next(line for line in user.splitlines() if line.startswith("[1] "))
        return "Best evidence: " + first[4:]

    rep = RFT.evaluate_generations(pos + fp, fake, retriever, corpus_db)
    assert rep["n_questions"] == 7 and rep["false_premise_n"] == 3
    assert rep["citation_exact_match_rate"] == 1.0 and rep["graph_mismatch_count"] == 0
    assert rep["uncited_quote_count"] == 0
    assert rep["false_premise_abstention_rate"] == 1.0
    assert {"answers_fully_verified_rate", "mean_reward"} <= set(rep)


def test_evaluate_generations_uncited_positive_answer_is_not_verified(corpus_db, retriever):
    qs = eval_harness.load_questions(EVAL)
    pos = [q for q in qs if not q["false_premise"]][:3]

    def prose(messages, *, temperature, max_tokens):
        return "The Daodejing discusses this theme in general terms."

    rep = RFT.evaluate_generations(pos, prose, retriever, corpus_db)
    assert rep["answers_fully_verified_rate"] == 0.0
    assert any("zero citations" in f for x in rep["failures"] for f in x["failures"])


class _FakeTok:
    """Char-level tokenizer stand-in: one id per character, so token budgets are exact."""
    pad_id = 0

    def __call__(self, texts, add_special_tokens=True):
        if isinstance(texts, str):
            return {"input_ids": [ord(c) for c in texts]}
        return {"input_ids": [[ord(c) for c in t] for t in texts]}


def test_rerank_truncation_preserves_suffix():
    tok = _FakeTok()
    suffix_ids = [ord(c) for c in NR.RERANK_SUFFIX]
    long_prompt = NR.format_rerank_prompt("q", "字" * 5000)
    short_prompt = NR.format_rerank_prompt("q", "字")
    max_len = 600
    ids = NR.encode_rerank_ids(tok, [long_prompt, short_prompt], max_len)
    assert len(ids[0]) == max_len and ids[0][-len(suffix_ids):] == suffix_ids
    assert ids[0][:20] == [ord(c) for c in long_prompt[:20]]  # body is cut from the right, prefix intact
    assert ids[1] == [ord(c) for c in short_prompt] and ids[1][-len(suffix_ids):] == suffix_ids


def test_compare_files_disambiguates_same_name_reports(tmp_path):
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    paths = []
    for d in "abc":
        (tmp_path / d).mkdir()
        rep = json.loads(BASELINE.read_text(encoding="utf-8"))
        rep.pop("label", None)
        rep["retriever"] = "same"
        p = tmp_path / d / "eval.json"
        p.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
        paths.append(p)
    comparison, _ = ablation.compare_files(BASELINE, paths)
    assert len(comparison["candidates"]) == 3
    assert base  # baseline untouched


def test_concept_templates_have_no_doubled_articles():
    for rows in (BD.read_jsonl(TRAIN_DIR / "retrieval_train.jsonl"), BD.read_jsonl(TRAIN_DIR / "citation_sft_train.jsonl")):
        for r in rows:
            q = r.get("query") or r["messages"][1]["content"]
            assert "the the " not in q.lower()


def test_build_chat_prompt_matches_sft_format(corpus_db, retriever):
    from ddj_workbench.synthesize import CoverageCheck

    msgs, pm = RFT.build_chat_prompt("How does Guodian write 上善若水 in chapter 8?", retriever,
                                     CoverageCheck(corpus_db), corpus_db)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == BD.SFT_SYSTEM_PROMPT
    assert "QUESTION:" in msgs[1]["content"] and "COVERAGE NOTICES:" in msgs[1]["content"]
    assert "NOT EXTANT" not in msgs[1]["content"] and "Guodian" in msgs[1]["content"]
    assert pm["n_hits"] <= BD.EVIDENCE_K and pm["gaps"]


# ---------------------------------------------------------------------------
# neural retrieval (fake encoder / fake reranker)
# ---------------------------------------------------------------------------
DIM = 2048
PREFIX_Q = "Instruct:"


def _cjk(text: str) -> str:
    return "".join(c for c in text if "一" <= c <= "鿿")


def fake_vec(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    s = _cjk(text)
    for i, ch in enumerate(s):
        v[hash_ord(ch) % DIM] += 1.0
        if i + 1 < len(s):
            v[hash_ord(s[i : i + 2]) % DIM] += 1.0
    return v


def hash_ord(x: str) -> int:
    return sum((i + 1) * ord(c) * 31 for i, c in enumerate(x))


class FakeEncoder:
    def __init__(self):
        self.doc_calls = 0
        self.query_calls = 0

    def __call__(self, texts, is_query=False):
        if is_query:
            self.query_calls += 1
        else:
            self.doc_calls += 1
        return np.stack([fake_vec(t) for t in texts])


@pytest.fixture(scope="module")
def fake_emb(corpus_db):
    enc = FakeEncoder()
    return NR.QwenEmbeddingRetriever(corpus_db, encode_fn=enc, encoder_id="fake-bow"), enc


def test_last_token_pool_left_and_right_padding():
    hidden = np.arange(2 * 4 * 3, dtype=np.float32).reshape(2, 4, 3)
    left = np.array([[0, 0, 1, 1], [1, 1, 1, 1]])
    right = np.array([[1, 1, 0, 0], [1, 1, 1, 1]])
    assert NR.last_token_indices(left).tolist() == [3, 3]
    assert NR.last_token_indices(right).tolist() == [1, 3]
    np.testing.assert_array_equal(NR.last_token_pool(hidden, left), hidden[[0, 1], [3, 3]])
    np.testing.assert_array_equal(NR.last_token_pool(hidden, right), hidden[[0, 1], [1, 3]])
    with pytest.raises(ValueError):
        NR.last_token_indices(np.ones(4))
    v = NR.l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(np.linalg.norm(v[0]), 1.0) and np.all(np.isfinite(v))


def test_prompt_formats_follow_qwen3_conventions():
    q = NR.format_query("What is the Way?")
    assert q.startswith("Instruct: Given a scholarly query about the Daodejing, retrieve relevant canonical "
                        "witness passages and classical commentaries.\nQuery: What is the Way?")
    assert NR.format_document("witness", "wangbi", 19, "絕聖棄智") == "[witness | wangbi | ch.19] 絕聖棄智"
    p = NR.format_rerank_prompt("q", "d", instruction="ins")
    assert p.startswith("<|im_start|>system\nJudge whether the Document meets the requirements based on the "
                        'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
                        "<|im_end|>\n<|im_start|>user\n")
    assert p.endswith("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert "<Instruct>: ins\n<Query>: q\n<Document>: d" in p
    assert NR.yes_probability(0.0, 0.0) == pytest.approx(0.5)
    assert NR.yes_probability(-20.0, 20.0) == pytest.approx(1.0)
    assert NR.yes_probability(1000.0, 999.0) == pytest.approx(1 / (1 + np.e))  # stable at large logits
    assert NR.EMBED_MODEL == "Qwen/Qwen3-Embedding-0.6B" and NR.RERANK_MODEL == "Qwen/Qwen3-Reranker-0.6B"


def test_embedding_retriever_ranks_by_cosine(fake_emb, corpus_db):
    r, _ = fake_emb
    assert isinstance(r, Retriever)
    conn = sqlite3.connect(str(corpus_db))
    text = conn.execute("SELECT clean_text FROM witness_chapters WHERE id='wangbi:019'").fetchone()[0]
    conn.close()
    hits = r.retrieve(text, top_k=10)
    # Heshang Gong's chapter 19 is character-identical to Wang Bi's (bag-of-graphs tie), so check the top set
    assert hits[0].chapter == 19 and hits[0].score == pytest.approx(1.0, abs=1e-4)
    assert "wangbi:019" in [h.doc_id for h in hits[:3]]
    assert len(hits) == 10 and all(isinstance(h, RetrievalHit) for h in hits)
    wb = next(h for h in hits if h.doc_id == "wangbi:019")
    assert wb.citation_tag.startswith('[W:wangbi:ch19 "')
    assert all(verify_answer(h.citation_tag, corpus_db).passed for h in hits if h.kind != "clause")
    # chapter/source diversity: the top 10 is not one chapter's fragments
    assert len({h.chapter for h in hits}) >= 3
    assert hits == r.retrieve(text, top_k=10)  # deterministic


def test_embedding_retriever_filters(fake_emb):
    r, _ = fake_emb
    q = "絕聖棄智 民利百倍"
    assert {h.kind for h in r.retrieve(q, 15, kind="witness")} == {"witness"}
    assert {h.kind for h in r.retrieve(q, 15, kind="commentary")} == {"commentary"}
    assert {h.source_name for h in r.retrieve(q, 15, witnesses=["guodian"])} == {"guodian"}
    hs = r.retrieve(q, 15, traditions=["suzhe"])
    assert hs and {(h.kind, h.source_name) for h in hs} == {("commentary", "suzhe")}
    mixed = r.retrieve(q, 40, witnesses=["wangbi"], traditions=["heshanggong"])
    assert {(h.kind, h.source_name) for h in mixed} <= {("witness", "wangbi"), ("commentary", "heshanggong")}
    assert {h.chapter for h in r.retrieve(q, 15, chapters=[19, 20])} <= {19, 20}
    assert r.retrieve(q, 5, chapters=[999]) == []
    assert all(h.kind != "secondary" for h in r.retrieve(q, 10, include_secondary=True))  # no library configured
    assert len(r.retrieve(q, 3)) == 3


def test_embedding_cache_is_keyed_and_reused(corpus_db, tmp_path):
    enc1 = FakeEncoder()
    r1 = NR.QwenEmbeddingRetriever(corpus_db, encode_fn=enc1, cache_dir=tmp_path, encoder_id="m")
    r1.retrieve("道可道", 3)
    assert r1.cache_misses == 1 and enc1.doc_calls == 1 and len(list(tmp_path.glob("emb_*.npy"))) == 1
    enc2 = FakeEncoder()
    r2 = NR.QwenEmbeddingRetriever(corpus_db, encode_fn=enc2, cache_dir=tmp_path, encoder_id="m")
    h1, h2 = r1.retrieve("名可名", 5), r2.retrieve("名可名", 5)
    assert r2.cache_hits == 1 and enc2.doc_calls == 0
    assert [h.doc_id for h in h1] == [h.doc_id for h in h2]
    # a different model id or adapter content is a different cache entry
    enc3 = FakeEncoder()
    NR.QwenEmbeddingRetriever(corpus_db, encode_fn=enc3, cache_dir=tmp_path, encoder_id="other").retrieve("道", 1)
    assert enc3.doc_calls == 1
    ad = tmp_path / "adapter"
    ad.mkdir()
    (ad / "adapter_config.json").write_text("{}")
    (ad / "adapter_model.safetensors").write_bytes(b"weights-v1")
    enc4 = FakeEncoder()
    r4 = NR.QwenEmbeddingRetriever(corpus_db, encode_fn=enc4, cache_dir=tmp_path, encoder_id="m", adapter_path=ad)
    r4.retrieve("道", 1)
    assert enc4.doc_calls == 1 and r4.name.endswith("+lora")
    h_before = NR.adapter_sha256(ad)
    (ad / "adapter_model.safetensors").write_bytes(b"weights-v2")
    assert NR.adapter_sha256(ad) != h_before and NR.adapter_sha256(None) == "none"
    with pytest.raises(FileNotFoundError):
        NR.adapter_sha256(tmp_path / "missing")


def fake_rerank_scores(prompts):
    out = []
    for p in prompts:
        q = set(_cjk(p.split("<Query>:")[1].split("<Document>:")[0]))
        d = set(_cjk(p.split("<Document>:")[1]))
        out.append(len(q & d) / max(1, len(q)))
    return out


def test_reranker_scores_prompts(corpus_db):
    seen = []

    def fn(prompts):
        seen.extend(prompts)
        return fake_rerank_scores(prompts)

    rr = NR.QwenReranker(score_fn=fn, max_doc_chars=4)
    s = rr.score("道可道", ["道可道非常道", "天地不仁"])
    assert s[0] > s[1] and len(s) == 2
    assert "<Document>: [x" not in seen[0] and seen[0].count("<Document>:") == 1
    assert rr.score("q", []) == []
    with pytest.raises(ValueError):
        NR.QwenReranker(score_fn=lambda p: [0.5]).score("q", ["a", "b"])


def test_hybrid_blends_stage1_and_reranker(retriever):
    rr = NR.QwenReranker(score_fn=fake_rerank_scores)
    query = "絕聖棄智 民利百倍"
    stage1 = retriever.retrieve(query, 30)
    probs = rr.score(query, [NR.doc_text_of_hit(h) for h in stage1])
    # alpha = 1: pure reranker order (diversity off to compare exactly)
    h1 = NR.HybridNeuralRerankRetriever(retriever, rr, stage1_k=30, alpha=1.0, diversify_hits=False)
    got = [h.doc_id for h in h1.retrieve(query, 10)]
    exp = [stage1[i].doc_id for i in sorted(range(len(stage1)), key=lambda i: (-probs[i], i))][:10]
    assert got == exp
    # alpha = 0: pure stage-1 score order (stage-1's own diversified list is not score-monotone)
    h0 = NR.HybridNeuralRerankRetriever(retriever, rr, stage1_k=30, alpha=0.0, diversify_hits=False)
    by_score = sorted(range(len(stage1)), key=lambda i: (-stage1[i].score, i))
    assert [h.doc_id for h in h0.retrieve(query, 10)] == [stage1[i].doc_id for i in by_score[:10]]
    # default blend: scores follow the formula alpha * p + (1 - alpha) * minmax(stage1)
    hb = NR.HybridNeuralRerankRetriever(retriever, rr, stage1_k=30, diversify_hits=False)
    s1 = [h.score for h in stage1]
    norm = [(s - min(s1)) / (max(s1) - min(s1)) for s in s1]
    want = {h.doc_id: 0.75 * p + 0.25 * n for h, p, n in zip(stage1, probs, norm)}
    for h in hb.retrieve(query, 10):
        assert h.score == pytest.approx(want[h.doc_id], abs=1e-9)
    with pytest.raises(ValueError):
        NR.HybridNeuralRerankRetriever(retriever, rr, alpha=1.5)


def test_hybrid_tail_diversity_and_filters(retriever):
    rr = NR.QwenReranker(score_fn=fake_rerank_scores)
    hy = NR.HybridNeuralRerankRetriever(retriever, rr, stage1_k=10, diversify_hits=False)
    q = "道可道非常道名可名非常名"
    wide = hy.retrieve(q, 25)
    stage1 = retriever.retrieve(q, 25)
    assert len(wide) == 25
    assert [h.doc_id for h in wide[10:]] == [h.doc_id for h in stage1[10:25]]  # unreranked tail keeps stage-1 order
    assert min(h.score for h in wide[:10]) > max(h.score for h in wide[10:])
    div = NR.HybridNeuralRerankRetriever(retriever, rr, stage1_k=30)
    top = div.retrieve(q, 10)
    assert len(top) == 10 and len({h.chapter for h in top}) >= 2
    w = div.retrieve(q, 10, kind="witness", witnesses=["wangbi", "heshanggong"])
    assert w and {(h.kind, h.source_name) for h in w} <= {("witness", "wangbi"), ("witness", "heshanggong")}
    assert {h.chapter for h in div.retrieve(q, 10, chapters=[1])} == {1}
    assert div.retrieve(q, 5, chapters=[999]) == []


def test_rrf_fusion(retriever, fake_emb):
    a = RetrievalHit("a", "witness", 1, "x", "", "t", "s", "[]", 0.0)
    b = RetrievalHit("b", "witness", 2, "x", "", "t", "s", "[]", 0.0)
    c = RetrievalHit("c", "witness", 3, "x", "", "t", "s", "[]", 0.0)
    fused = NR.rrf_fuse([[a, b], [b, c], [b, a]], k=60)
    assert [h.doc_id for h in fused] == ["b", "a", "c"]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62 + 1 / 61)
    emb, _ = fake_emb
    fusion = NR.RRFFusionRetriever([retriever, emb])
    hits = fusion.retrieve("絕聖棄智", 10, kind="witness")
    assert 0 < len(hits) <= 10 and {h.kind for h in hits} == {"witness"}
    assert fusion.name.startswith("rrf(") and "lexical" in fusion.name and "qwen" in fusion.name
    with pytest.raises(ValueError):
        NR.RRFFusionRetriever([])


def test_neural_retrievers_run_through_eval_harness(corpus_db, fake_emb, retriever, tmp_path):
    emb, _ = fake_emb
    hybrid = NR.HybridNeuralRerankRetriever(NR.RRFFusionRetriever([retriever, emb]),
                                            NR.QwenReranker(score_fn=fake_rerank_scores), stage1_k=20)
    qs = eval_harness.load_questions(EVAL)
    pick = ([q for q in qs if q["category"] == "variant" and not q["false_premise"]][:2]
            + [q for q in qs if q["category"] == "cross_lingual"][:1]
            + [q for q in qs if q["false_premise"]][:2])
    small = tmp_path / "mini_eval.jsonl"
    small.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in pick), encoding="utf-8")
    for r in (emb, hybrid):
        rep = eval_harness.run_eval(corpus_db, small, retriever=r)
        assert rep["retriever"] == r.name
        assert rep["n_questions"] == 5 and rep["n_positive"] == 3
        assert 0.0 <= rep["retrieval"]["overall"]["chapter_mrr"] <= 1.0
        assert rep["synthesis"]["citation_exact_match_rate"] == 1.0  # the verifier gate still holds
        assert rep["hallucination_suite"]["catch_rate"] == 1.0
    assert hybrid.name.startswith("hybrid[")


def test_synthesizer_accepts_a_neural_retriever(corpus_db, fake_emb):
    from ddj_workbench.synthesize import Synthesizer

    emb, _ = fake_emb
    s = Synthesizer(corpus_db, retriever=emb)
    try:
        res = s.answer("Compare Guodian and Wang Bi on chapter 19")
        assert res.verified and 19 in res.focal_chapters
    finally:
        s.close()


# ---------------------------------------------------------------------------
# ablation
# ---------------------------------------------------------------------------
def _report(name, shift=0.0):
    def blk(n, r5, r10, mrr, th):
        return {"n": n, "chapter_recall_at_5": r5 + shift, "chapter_recall_at_10": r10 + shift,
                "chapter_mrr": mrr + shift, "target_hit_at_10": None if th is None else th + shift}

    return {"retriever": name, "benchmark": "daodejing_eval_v1",
            "retrieval": {"overall": blk(80, 0.5, 0.6, 0.4, 0.7),
                          "per_category": {"variant": blk(20, 0.4, 0.5, 0.3, 0.6),
                                           "commentary": blk(20, 0.5, 0.6, 0.4, 0.5),
                                           "cross_lingual": blk(20, 0.3, 0.4, 0.2, None),
                                           "ambiguity": blk(20, 0.6, 0.7, 0.5, 0.8)}},
            "synthesis": {"citation_exact_match_rate": 1.0, "answers_fully_verified_rate": 0.9,
                          "false_premise_abstention_rate": 1.0}}


def test_compare_reports_exact_deltas():
    base, cand = _report("lexical"), _report("neural", shift=0.1)
    comp = ablation.compare_reports(base, {"neural": cand})
    o = comp["candidates"]["neural"]["retrieval"]["overall"]
    assert o["chapter_recall_at_5"] == {"baseline": 0.5, "candidate": 0.6, "delta": 0.1}
    assert o["chapter_mrr"]["delta"] == 0.1 and o["target_hit_at_10"]["delta"] == 0.1
    assert set(comp["candidates"]["neural"]["retrieval"]) == {"overall", "variant", "commentary", "cross_lingual",
                                                              "ambiguity"}
    assert comp["candidates"]["neural"]["retrieval"]["cross_lingual"]["target_hit_at_10"]["delta"] is None
    syn = comp["candidates"]["neural"]["synthesis"]
    assert syn["answers_fully_verified_rate"]["delta"] == 0.0
    worse = ablation.compare_reports(base, [_report("worse", shift=-0.05)])["candidates"]["worse"]
    assert worse["retrieval"]["overall"]["chapter_recall_at_10"]["delta"] == -0.05


def test_compare_reports_generation_candidate():
    gen = {"kind": "generation_eval", "label": "sft+rft", "model": "m", "citation_exact_match_rate": 0.97,
           "answers_fully_verified_rate": 0.8, "false_premise_abstention_rate": 0.9, "graph_mismatch_count": 2,
           "uncited_quote_count": 1}
    comp = ablation.compare_reports(_report("lexical"), [gen])
    g = comp["candidates"]["sft+rft"]["generation"]
    assert g["citation_exact_match_rate"]["delta"] == -0.03
    assert g["answers_fully_verified_rate"]["delta"] == -0.1
    assert g["graph_mismatch_count"]["candidate"] == 2 and "retrieval" not in comp["candidates"]["sft+rft"]


def test_markdown_table_format():
    comp = ablation.compare_reports(_report("lexical"), {"neural": _report("n", shift=0.1)})
    md = ablation.format_markdown(comp)
    assert md.startswith("### neural vs lexical")
    assert "| category | n | R@5 | ΔR@5 | R@10 | ΔR@10 | MRR | ΔMRR | Tgt@10 | ΔTgt@10 |" in md
    assert "| overall | 80 | 0.600 | +0.100 | 0.700 | +0.100 | 0.500 | +0.100 | 0.800 | +0.100 |" in md
    assert "| cross_lingual | 20 | 0.400 | +0.100 | 0.500 | +0.100 | 0.300 | +0.100 | - | - |" in md
    assert "| synthesis metric | baseline | candidate | delta |" in md


def test_compare_files_and_cli(tmp_path, capsys):
    base_rep = json.loads(BASELINE.read_text(encoding="utf-8"))
    cand = json.loads(BASELINE.read_text(encoding="utf-8"))
    cand["retriever"] = "same_as_baseline"
    cand["retrieval"]["overall"]["chapter_mrr"] = round(base_rep["retrieval"]["overall"]["chapter_mrr"] + 0.05, 4)
    p = tmp_path / "cand.json"
    p.write_text(json.dumps(cand, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "cmp.json"
    cli.main(["eval-compare", "--baseline", str(BASELINE), "--candidates", str(p), "--output", str(out)])
    text = capsys.readouterr().out
    assert "### same_as_baseline vs" in text and "+0.050" in text and "ΔMRR" in text
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["candidates"]["same_as_baseline"]["retrieval"]["overall"]["chapter_mrr"]["delta"] == 0.05
    assert saved["candidates"]["same_as_baseline"]["retrieval"]["overall"]["chapter_recall_at_5"]["delta"] == 0.0
    assert "markdown" in saved
    with pytest.raises(SystemExit) as e:
        cli.main(["build-train-data", "--help"])
    assert e.value.code == 0


# ---------------------------------------------------------------------------
# training scripts (dry runs, torch-free helpers)
# ---------------------------------------------------------------------------
def test_contrastive_mask_and_metrics():
    m = common.contrastive_mask(["a", "b"], [1, 2], [True, False], ["a", "b", "c", "d", "e"], [1, 2, 1, 2, 3])
    # row 0 (chapter-supervised, positive 'a' ch1): masks the other ch1 doc 'c' but never its own positive
    assert m[0].tolist() == [False, False, True, False, False]
    # row 1 (lookup type, positive 'b'): masks only the identical passage, none here
    assert m[1].tolist() == [False, False, False, False, False]
    assert common.reciprocal_rank(np.array([0.2, 0.9, 0.5]), 2) == pytest.approx(0.5)
    assert common.reciprocal_rank(np.array([0.9, 0.9, 0.1]), 1) == pytest.approx(0.5)  # ties are pessimistic
    r = train_reranker_lora.ranking_metrics([[0.9, 0.1, 0.2], [0.1, 0.5, 0.2]])
    assert r["val_pairwise_acc"] == pytest.approx(0.5) and r["val_mrr"] == pytest.approx((1 + 1 / 3) / 2)


def test_embedding_batch_layout_masks_false_negatives():
    rows = BD.read_jsonl(TRAIN_DIR / "retrieval_train.jsonl")[:8]
    q, d, mask = train_embedding_lora.batch_layout(rows, 3)
    assert len(q) == 8 and len(d) == 8 + sum(min(3, len(r["hard_negatives"])) for r in rows)
    assert mask.shape == (8, len(d)) and not np.any(mask[np.arange(8), np.arange(8)])
    assert q[0].startswith("Instruct: ") and d[0].startswith("[")


@pytest.mark.parametrize("mod,task", [(train_embedding_lora, "embedding_lora"), (train_reranker_lora, "reranker_lora")])
def test_training_dry_runs(mod, task, tmp_path):
    out = tmp_path / task
    m = mod.main(["--dry-run", "--output-dir", str(out), "--device", "auto", "--seed", "42"])
    assert m["dry_run"] and not m["weights_loaded"] and m["task"] == task
    assert m["lora"] == {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}
    assert m["train"]["n_rows"] > 0 and m["val"]["n_rows"] > 0 and m["seed"] == 42
    saved = json.loads((out / "training_metrics.json").read_text(encoding="utf-8"))
    assert saved["task"] == task and saved["dry_run"] is True
    assert not (out / "adapter").exists()
    if task == "reranker_lora":
        assert m["example_layout"]["labels"][0] == 1 and set(m["example_layout"]["labels"][1:]) == {0}
        assert m["example_layout"]["prompt_ends_with_think_block"]
        assert m["config"]["model"] == "Qwen/Qwen3-Reranker-0.6B"
    else:
        assert m["config"]["model"] == "Qwen/Qwen3-Embedding-0.6B" and m["batch_layout"]["queries"] > 1


def test_training_dry_run_rejects_bad_data(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "x", "query": "q"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        train_embedding_lora.main(["--dry-run", "--train", str(bad), "--output-dir", str(tmp_path / "o")])


def test_mlx_commands_dry_run(tmp_path):
    info = RFT.main(["sft", "--dry-run", "--output-dir", str(tmp_path / "sft"), "--model", "mlx-community/Qwen3-1.7B-4bit"])
    cmd = info["command"]
    assert "--mask-prompt" in cmd and "mlx_lm.lora" in cmd and "mlx-community/Qwen3-1.7B-4bit" in cmd
    assert info["n_train"] > 0 and info["iters"] > 0 and info["dry_run"]
    assert RFT.DEFAULT_MODEL == "mlx-community/Qwen3-4B-4bit"
    rft = RFT.main(["rft-sample", "--dry-run", "--output", str(tmp_path / "rft" / "out.jsonl"), "--limit", "40"])
    assert rft["gold_all_reward_1"] and rft["gold_mean_reward"] == 1.0  # the gold data is the oracle's ceiling
    ev = RFT.main(["eval-mlx", "--dry-run", "--limit", "3"])
    assert ev["dry_run"] and ev["n_questions"] == 3 and ev["first_prompt_chars"] > 200


def test_heavy_dependencies_are_never_imported():
    code = ("import sys; import ddj_workbench.neural_retrieval, ddj_workbench.training.build_dataset, "
            "ddj_workbench.training.verifiable_rft, ddj_workbench.training.train_embedding_lora, "
            "ddj_workbench.training.train_reranker_lora, ddj_workbench.training.ablation, ddj_workbench.cli; "
            "bad=[m for m in ('torch','transformers','peft','mlx','mlx_lm') if m in sys.modules]; "
            "assert not bad, bad")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr


# ---------------------------------------------------------------------------
# M2 low review note: diff lines follow the witness filter
# ---------------------------------------------------------------------------
def test_filtered_witness_diffs_are_not_printed(synthesizer):
    res = synthesizer.answer("Chapter 19", witnesses=["wangbi"])
    text = res.answer
    assert "Filtered out by query filter (extant, not shown)" in text
    assert " vs Wang Bi: similarity" not in text  # no diff line for any filtered-out witness
    assert "Character-level differences" not in text
    assert res.verified


def test_diff_lines_restricted_to_active_witnesses(synthesizer):
    res = synthesizer.answer("Chapter 19", witnesses=["guodian", "mawangdui_a"])
    lines = [ln for ln in res.answer.splitlines() if " vs Wang Bi: similarity" in ln]
    assert len(lines) == 2
    assert all(ln.startswith(("- Guodian vs", "- Mawangdui A vs")) for ln in lines)
    assert not any(ln.startswith(("- Mawangdui B", "- Heshang Gong", "- Fu Yi")) for ln in lines)
    # the base text is only a reference here: say so in the header
    assert "Wang Bi is the reference base text only; not a selected witness" in res.answer
    full = synthesizer.answer("Chapter 19 Wang Bi Guodian", witnesses=["wangbi", "guodian"])
    assert "not a selected witness" not in full.answer
    assert sum(1 for ln in full.answer.splitlines() if " vs Wang Bi: similarity" in ln) == 1
    unfiltered = synthesizer.answer("Chapter 19")
    assert sum(1 for ln in unfiltered.answer.splitlines() if " vs Wang Bi: similarity" in ln) >= 4
