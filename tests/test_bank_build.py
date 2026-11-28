"""CPU tests for opse.bank.build_bank: dedup order, the --n cut, the row format.

    PYTHONPATH=. <generator-env python> -m pytest -q tests/test_bank_build.py

The embedding pass needs a GPU, so it is replaced by a fake that returns kept indices; the real
opse.common.embedding.dedup is exercised on CPU with fake vectors.
Optional references (skipped when unset):
  OO_ROOT          original research code checkout: the original bank_qh.py --emb_first gives the same bank on fake inputs
  HN_HARVEST_DIR   the original hN harvest shards, with OPSE_REF_DATA (tests/_ref_data.py): with the embedding
                   survivors recovered from the reference banks/hN30_i4.raw.jsonl, build_bank reproduces that file
                   byte for byte (~2 min, pure Python)
"""
import filecmp
import glob
import importlib.util
import json
import os
import random
import sys
import tempfile
import types
import unittest

from _ref_data import need_ref, ref

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = ref("banks", "hN30_i4.raw.jsonl")


def _env(name):
    v = os.environ.get(name)
    if not v or not os.path.exists(v):
        raise unittest.SkipTest(f"set {name}")
    return v


def _fake_rows(seed=0, n=300):
    """Problems from a small vocabulary: exact repeats, lexical near-duplicates and 'semantic' duplicates (same
    first word = same fake embedding cluster)."""
    rng = random.Random(seed)
    words = [f"w{i}" for i in range(40)]
    base = [" ".join(rng.sample(words, 12)) for _ in range(60)]
    rows = []
    for i in range(n):
        q = rng.choice(base)
        k = rng.random()
        if k < 0.3:      # lexical variant: one word replaced
            t = q.split()
            t[rng.randrange(len(t))] = rng.choice(words)
            q = " ".join(t)
        elif k < 0.5:    # unrelated new problem
            q = " ".join(rng.sample(words, 12))
        rows.append({"problem": q, "hint": f"hint {i} ü", "htok": i})
    return rows


def _fake_emb_dedup(texts):
    """Keep the first text of every 'cluster' (texts sharing the first word)."""
    seen, keep = set(), []
    for i, t in enumerate(texts):
        if t.split()[0] not in seen:
            seen.add(t.split()[0])
            keep.append(i)
    return keep


def _write_shards(td, rows, k=3):
    fs = []
    for s in range(k):
        fn = os.path.join(td, f"step30_n6000_s{s}.jsonl")
        with open(fn, "w") as f:
            for r in rows[s::k]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        fs.append(fn)
    return fs


def test_lexical_dedup_order_and_cut():
    from opse.bank.build_bank import lexical_dedup
    rows = [{"problem": p} for p in ["a b c d", "a b c d e", "x y z", "a b c d", "p q r s t"]]
    # "a b c d e" vs "a b c d": Jaccard 0.8 > 0.7 -> duplicate; the first occurrence wins
    assert [r["problem"] for r in lexical_dedup(rows)] == ["a b c d", "x y z", "p q r s t"]
    assert [r["problem"] for r in lexical_dedup(rows, n=2)] == ["a b c d", "x y z"]


def test_dedup_rows_embedding_first():
    from opse.bank.build_bank import dedup_rows
    rows = [{"problem": p} for p in ["k1 a b c", "k1 x y z", "k2 a b c", "k3 m n o"]]
    # the embedding pass drops "k1 x y z"; the lexical pass then sees only the survivors ("k2 a b c" vs "k1 a b c":
    # Jaccard 3/5 = 0.6, kept)
    bank, n_emb = dedup_rows(rows, 0, _fake_emb_dedup)
    assert n_emb == 3 and [r["problem"] for r in bank] == ["k1 a b c", "k2 a b c", "k3 m n o"]


def test_bank_record_format():
    from opse.bank.build_bank import bank_record
    r = bank_record({"problem": "Q", "hint": "H", "htok": 7, "extra": 3})
    assert json.dumps(r) == ('{"problem": "Q", "solution": "H", "messages": [{"role": "user", "content": "Q"}, '
                             '{"role": "assistant", "content": "H"}], "htok": 7}')


def test_embedding_dedup_cpu_semantics():
    """opse.common.embedding.dedup as build_bank calls it (threshold=0.95, return_idx=True), with fake unit
    vectors on CPU: greedy in input order, a vector at cosine >= 0.95 to a kept one is dropped."""
    import numpy as np
    from opse.common import embedding
    vecs = np.array([[1, 0, 0], [0.96, 0.28, 0], [0, 1, 0], [0.94, 0.3412, 0], [0, 1, 0]], dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    saved = embedding.embed, embedding.DEVICE
    embedding.embed, embedding.DEVICE = (lambda texts, **kw: vecs[:len(texts)]), "cpu"
    try:
        assert embedding.dedup(list("abcde"), threshold=0.95, return_idx=True, block=2) == [0, 2, 3]
        assert embedding.dedup(list("abcde"), threshold=0.95) == ["a", "c", "d"]
    finally:
        embedding.embed, embedding.DEVICE = saved


def _load_original_bank_qh(oo):
    inv = os.path.join(oo, "generator/inv_probe")
    sys.path.insert(0, inv)
    spec = importlib.util.spec_from_file_location("_oo_bank_qh", os.path.join(inv, "bank_qh.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m, inv


def test_matches_original_on_fake_inputs():
    oo = _env("OO_ROOT")
    from opse.bank import build_bank
    old, inv = _load_original_bank_qh(oo)
    fake = types.ModuleType("emb_dedup")
    fake.dedup = lambda texts, threshold=0.93, return_idx=False: _fake_emb_dedup(texts)
    saved = sys.modules.get("emb_dedup")
    sys.modules["emb_dedup"] = fake
    try:
        for seed, n in ((0, 0), (1, 12000), (2, 7), (3, 1)):
            with tempfile.TemporaryDirectory() as td:
                fs = _write_shards(td, _fake_rows(seed))
                a = types.SimpleNamespace(out=os.path.join(td, "old.jsonl"), n=n, empty_hint=False, emb_first=True,
                                          shards=fs)
                old.main(a)
                build_bank.main(["--out", os.path.join(td, "new.jsonl"), "--n", str(n)] + fs,
                                emb_dedup=_fake_emb_dedup)
                assert filecmp.cmp(os.path.join(td, "old.jsonl"), os.path.join(td, "new.jsonl"), shallow=False)
                assert os.path.getsize(os.path.join(td, "new.jsonl")) > 0
    finally:
        sys.path.remove(inv)
        if saved is None:
            sys.modules.pop("emb_dedup")
        else:
            sys.modules["emb_dedup"] = saved


def test_reproduces_reference_raw_bank():
    d = _env("HN_HARVEST_DIR")
    need_ref(RAW)
    from opse.bank import build_bank
    fs = sorted(glob.glob(os.path.join(d, "step30_n6000_s*.jsonl")), key=lambda f: int(f.rsplit("_s", 1)[1][:-6]))
    rows = [json.loads(l) for f in fs for l in open(f)]
    bank = [json.loads(l) for l in open(RAW)]
    # recover the embedding survivors: each bank row is the first harvest row (in shard order) with its problem/hint
    surv, j = [], 0
    for b in bank:
        while (rows[j]["problem"], rows[j]["hint"]) != (b["problem"], b["solution"]):
            j += 1
        surv.append(j)
        j += 1
    assert len(surv) == len(bank) < len(rows)
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "hN30_i4.raw.jsonl")
        build_bank.main(["--out", out, "--n", "12000"] + fs, emb_dedup=lambda texts: surv)
        assert filecmp.cmp(out, RAW, shallow=False)


if __name__ == "__main__":
    sys.path.insert(0, ROOT)
    for k, fn in list(globals().items()):
        if k.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", k)
            except unittest.SkipTest as e:
                print("SKIP", k, e)
