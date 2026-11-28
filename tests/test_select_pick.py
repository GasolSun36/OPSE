"""CPU tests of the selection's CPU stages and of scripts/stage3_select.sh:

  * pick on the reference run's KL scores (filt/score_kl_hN under OPSE_REF_DATA, tests/_ref_data.py) reproduces
    its selection verl/syn_hN/{rows.txt,train.parquet} byte for byte;
  * select() keeps the rows with a finite kl, breaks ties by bank order and returns the rows in bank order;
  * pick keeps the smallest kl (not any other field of the line), refuses a score dir that mixes kl_tokens values or
    holds lines without kl_tokens, with --kl_tokens K one scored with another value, and reports the value it used;
  * with OO_ROOT set: the original pick_a2d.py --reverse, with every row enabled in its row_stats.json input and the
    kl values in the field it sorts on, writes the same rows.txt / train.parquet bytes as pick (synthetic bank, and
    the reference scores when present);
  * scripts/stage3_select.sh: STAGES=pick on the reference scores, with the reference selection already in place,
    prints REPRODUCED (logs and data in a temp dir); STAGES=pick with a KL_TOKENS other than the one the scores were
    made with exits 1 and writes nothing; DRY_RUN=1 passes KL_TOKENS to every shard and to pick (default 512, "all"
    mapped to 0, a bad value refused with exit 2) and counts a shard as complete only for the kl_tokens its lines were
    scored with.

    PYTHONPATH=$OPSE_ROOT:$VERL_DISTILL <distill-env python> -m pytest -q tests/test_select_pick.py
    (optional OO_ROOT=<original research code, not included>; also runnable as python tests/test_select_pick.py)

The parquet byte check needs the distillation env (its pandas / pyarrow wrote the reference file).
"""
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

from _ref_data import need_ref, ref

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OO_ROOT = os.environ.get("OO_ROOT", "")
BANK = ref("verl", "syn_hN_i4", "train.parquet")
KL = ref("filt", "score_kl_hN")
SELECTION = ref("verl", "syn_hN")


class Skip(Exception):
    pass


def _skip(msg):
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(msg)
    raise Skip(msg)


def _need(*paths):
    need_ref(*paths, skip=_skip)


def _md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def _py(args, env_extra=None, cwd=None):
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""), **(env_extra or {}))
    return subprocess.run([sys.executable] + args, env=env, check=True, capture_output=True, text=True, cwd=cwd).stdout


def _pick(td, kl=KL, bank=BANK):
    out = _py(["-m", "opse.select.pick", "--data", bank, "--kl", kl, "--name", "syn_hN", "--data_dir", td,
               "--write"])
    assert "kept 1600: kl <= " in out
    return os.path.join(td, "verl", "syn_hN"), out


def test_pick_reproduces_syn_hN():
    _need(BANK, KL, os.path.join(SELECTION, "rows.txt"), os.path.join(SELECTION, "train.parquet"))
    with tempfile.TemporaryDirectory() as td:
        d, out = _pick(td)
        assert "| kl_tokens 10 |" in out
        for f in ("rows.txt", "train.parquet"):
            assert _md5(os.path.join(d, f)) == _md5(os.path.join(SELECTION, f)), f


def test_select_order_and_ties():
    from opse.select.pick import select
    kl = np.array([0.3, 0.1, np.nan, 0.1, 0.2, 0.05, 0.1])
    rows, pool = select(kl, n_keep=3)
    assert pool == [0, 1, 3, 4, 5, 6]
    assert rows == [1, 3, 5]                 # 0.05 and the first two of the three tied 0.1 rows
    rows, _ = select(kl, n_keep=4)
    assert rows == [1, 3, 5, 6]
    rows, _ = select(kl, n_keep=2)
    assert rows == [1, 5]


def _tiny(td, lines_by_shard, n=10, name="kl"):
    import pandas as pd
    bank = os.path.join(td, "bank.parquet")
    if not os.path.exists(bank):
        pd.DataFrame({"data_source": ["syn_x"] * n, "x": list(range(n))}).to_parquet(bank)
    d = os.path.join(td, name)
    os.makedirs(d, exist_ok=True)
    for i, recs in lines_by_shard.items():
        with open(os.path.join(d, f"shard{i}.jsonl"), "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in recs))
    return bank, d


def _main(argv):
    from opse.select import pick
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        pick.main(argv)
    return buf.getvalue()


def test_pick_keeps_smallest_kl():
    with tempfile.TemporaryDirectory() as td:
        # an unrelated field ("other") ranks the rows the opposite way: only kl may decide
        recs = [dict(row=r, kl_tokens=10, n_fin=1, kl=v, kl_each=[v], other=-v)
                for r, v in ((0, 0.5), (1, 0.2), (3, 0.9), (4, 0.1), (5, 0.3))]
        bank, d = _tiny(td, {0: recs[:3], 1: recs[3:] + [dict(row=2, kl_tokens=10, n_fin=0, n_trunc=0, lens=[0])]})
        out = _main(["--data", bank, "--kl", d, "--n_keep", "3", "--data_dir", td, "--write"])
        assert "scored rows: 6 / 10 | kl_tokens 10 | pool (with kl): 5" in out
        assert "kept 3: kl <= 0.3000" in out
        with open(os.path.join(td, "verl", "syn_hN", "rows.txt")) as f:
            assert f.read() == "1\n4\n5\n"


def test_pick_kl_tokens_mix_refused():
    with tempfile.TemporaryDirectory() as td:
        bank, d = _tiny(td, {0: [dict(row=0, kl_tokens=0, n_fin=1, kl=0.2),
                                 dict(row=2, kl_tokens=0, n_fin=1, kl=0.1)],
                             1: [dict(row=1, kl_tokens=0, n_fin=0)]})
        out = _main(["--data", bank, "--kl", d, "--n_keep", "1", "--data_dir", td, "--write"])
        assert "scored rows: 3 / 10 | kl_tokens 0 | pool (with kl): 2" in out
        with open(os.path.join(td, "verl", "syn_hN", "rows.txt")) as f:
            assert f.read() == "2\n"
        for line, msg in ((dict(row=3, kl_tokens=10, n_fin=1, kl=0.3), "mixes scores of kl_tokens [0, 10]"),
                          (dict(row=3, n_fin=1, kl=0.3), "lines without kl_tokens")):
            with open(os.path.join(d, "shard2.jsonl"), "w") as f:
                f.write(json.dumps(line) + "\n")
            try:
                _main(["--data", bank, "--kl", d, "--n_keep", "1"])
            except SystemExit as e:
                assert msg in str(e), str(e)
            else:
                raise AssertionError(f"picked from a dir with {line}")


def test_pick_kl_tokens_must_match():
    with tempfile.TemporaryDirectory() as td:
        bank, d = _tiny(td, {0: [dict(row=0, kl_tokens=10, n_fin=1, kl=0.2),
                                 dict(row=1, kl_tokens=10, n_fin=1, kl=0.1)]})
        out = _main(["--data", bank, "--kl", d, "--n_keep", "1", "--kl_tokens", "10"])
        assert "scored rows: 2 / 10 | kl_tokens 10 | pool (with kl): 2" in out
        for k in ("0", "16"):
            try:
                _main(["--data", bank, "--kl", d, "--n_keep", "1", "--kl_tokens", k, "--data_dir", td, "--write"])
            except SystemExit as e:
                assert f"holds scores of kl_tokens 10, not {k}" in str(e), str(e)
            else:
                raise AssertionError(f"picked kl_tokens 10 scores with --kl_tokens {k}")
        assert not os.path.exists(os.path.join(td, "verl"))


def _original_pick(td, bank, kl_dir):
    """Run the original pick_a2d.py --reverse --write on kl_dir's kl values (put into the field it sorts on), every row
    enabled; return its output dir."""
    filt = os.path.join(OO_ROOT, "e2opsd", "jobs", "filt") if OO_ROOT else ""
    if not (filt and os.path.isdir(filt)):
        _skip("OO_ROOT (the original research code, not included) not set")
    import pyarrow.parquet as pq
    n = pq.ParquetFile(bank).metadata.num_rows
    sc, src = os.path.join(td, "score"), os.path.join(td, "orig_in")
    os.makedirs(sc)
    os.makedirs(src)
    with open(os.path.join(sc, "row_stats.json"), "w") as f:     # the original's per-row input: all rows enabled
        json.dump({str(i): {"gz": 1.0, "A2": None} for i in range(n)}, f)
    for name in sorted(os.listdir(kl_dir)):
        if not name.startswith("shard"):
            continue
        with open(os.path.join(kl_dir, name)) as fi, open(os.path.join(src, name), "w") as fo:
            for line in fi:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                o = dict(row=r["row"], n_fin=r["n_fin"])
                if "kl" in r:
                    o["a2d"] = r["kl"]                             # the field the original sorts on
                fo.write(json.dumps(o) + "\n")
    _py([os.path.join(filt, "pick_a2d.py"), "--data", bank, "--a2d", src, "--score", sc, "--name", "syn_hN",
         "--reverse", "--write"], env_extra={"DATA_DIR": os.path.join(td, "old"), "PYTHONWARNINGS": "ignore"}, cwd=td)
    return os.path.join(td, "old", "verl", "syn_hN")


def test_original_pick_writes_identical_files_synthetic():
    import pandas as pd
    rng = np.random.default_rng(0)
    n = 2500
    with tempfile.TemporaryDirectory() as td:
        bank = os.path.join(td, "bank.parquet")
        pd.DataFrame({"data_source": ["syn_x"] * n,
                      "extra_info": [{"problem": f"p{i}", "solution": f"h{i}"} for i in range(n)]}).to_parquet(bank)
        vals = np.round(rng.random(n), 3)                             # ties included
        recs = {}
        for i in range(n):
            r = dict(row=i, kl_tokens=10, n_fin=0 if i % 37 == 0 else 2, n_trunc=0, lens=[10, 10])
            if r["n_fin"]:
                r.update(kl=float(vals[i]), kl_each=[float(vals[i])] * 2)
            recs.setdefault(i % 48, []).append(r)
        _, d = _tiny(td, recs)
        old = _original_pick(td, bank, d)
        new, _ = _pick(os.path.join(td, "new"), kl=d, bank=bank)
        for f in ("rows.txt", "train.parquet"):
            assert _md5(os.path.join(old, f)) == _md5(os.path.join(new, f)), f


def test_original_pick_writes_identical_files_reference():
    _need(BANK, KL)
    with tempfile.TemporaryDirectory() as td:
        old = _original_pick(td, BANK, KL)
        new, _ = _pick(os.path.join(td, "new"))
        for f in ("rows.txt", "train.parquet"):
            assert _md5(os.path.join(old, f)) == _md5(os.path.join(new, f)), f


def _stage3(env_extra):
    env = {k: v for k, v in os.environ.items() if k not in ("KL_TOKENS", "KL_DIR", "STAGES", "SHARDS", "TAG", "NAME")}
    p = subprocess.run(["bash", os.path.join(ROOT, "scripts", "stage3_select.sh")], capture_output=True, text=True,
                       env=dict(env, **env_extra))
    if p.returncode == 2 and "KL_TOKENS must be" not in p.stderr:
        _skip(f"distillation env not available: {p.stderr.strip()[-200:]}")
    return p


def test_stage3_pick_reproduces():
    _need(BANK, KL, os.path.join(SELECTION, "rows.txt"), os.path.join(SELECTION, "train.parquet"))
    with tempfile.TemporaryDirectory() as td:
        data = os.path.join(td, "data")
        os.makedirs(os.path.join(data, "verl"))
        os.symlink(SELECTION, os.path.join(data, "verl", "syn_hN"))    # only read: the pick goes to a temp dir
        p = _stage3(dict(STAGES="pick", DATA=BANK, KL_DIR=KL, DATA_DIR=data, LOG_DIR=td,
                          KL_TOKENS="10"))   # the reference scores were made with kl_tokens 10
        assert p.returncode == 0, p.stdout + p.stderr
        assert "REPRODUCED: same 1600 rows" in p.stdout and "train.parquet byte-identical" in p.stdout
        assert "| kl_tokens 10 |" in p.stdout


def test_stage3_pick_refuses_other_kl_tokens():
    with tempfile.TemporaryDirectory() as td:
        # 100-row bank, every row scored with kl_tokens 10: complete, but not for KL_TOKENS=all (0)
        bank, d = _tiny(td, {i: [dict(row=r, kl_tokens=10, n_fin=1, kl=r / 100) for r in range(i, 100, 48)]
                             for i in range(48)}, n=100)
        data = os.path.join(td, "data")
        p = _stage3(dict(STAGES="pick", DATA=bank, KL_DIR=d, KL_TOKENS="all", DATA_DIR=data, LOG_DIR=td))
        assert p.returncode == 1, p.stdout + p.stderr
        assert "pick failed: " in p.stdout and "holds scores of kl_tokens 10, not 0" in p.stdout, p.stdout
        assert not os.path.exists(data)


def test_stage3_dry_run_kl_tokens():
    with tempfile.TemporaryDirectory() as td:
        # 100-row bank, 48 shards: shard 0 holds rows 0, 48, 96; complete with kl_tokens 0 lines
        bank, d = _tiny(td, {0: [dict(row=r, kl_tokens=0, n_fin=0) for r in (0, 48, 96)]}, n=100)
        env = dict(DRY_RUN="1", DATA=bank, KL_DIR=d, GPUS="0 1", LOG_DIR=td)
        cmds = lambda p: [x for x in p.stdout.splitlines() if "opse.select.score_kl" in x]
        p = _stage3(env)
        assert p.returncode == 0, p.stdout + p.stderr
        c = cmds(p)
        assert len(c) == 48 and all(x.endswith(f"--kl_tokens 512 --out {d}") for x in c)
        assert "--shard 0 " in c[0]
        assert "| kl_tokens 512 (each student sample generated for only 512 tokens)" in p.stdout
        assert "vLLM max_tokens 512)" in p.stdout
        assert f"opse.select.pick --data {bank} --kl {d} --name syn_hN --kl_tokens 512 --write" in p.stdout
        for k in ("0", "all"):
            p = _stage3(dict(env, KL_TOKENS=k))
            assert p.returncode == 0, p.stdout + p.stderr
            c = cmds(p)
            assert len(c) == 47 and "--shard 1 " in c[0] and all("--kl_tokens 0 " in x for x in c)
            assert "| kl_tokens 0 (full responses up to 16384 tokens" in p.stdout
            assert "vLLM max_tokens 16384)" in p.stdout
            assert "opse.select.pick" in p.stdout and f"--kl {d} " in p.stdout and "--score" not in p.stdout
            assert "--kl_tokens 0 --write" in p.stdout
        for bad in ("1", "x", "01", "-2"):
            p = _stage3(dict(env, KL_TOKENS=bad))
            assert p.returncode == 2 and f"KL_TOKENS must be 0, all or an integer >= 2 (got '{bad}')" in p.stderr, \
                p.stdout + p.stderr
            assert not cmds(p)


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Skip as e:
                print(f"SKIP {name}: {e}")
            except Exception as e:
                fails += 1
                print(f"FAIL {name}: {e!r}")
    sys.exit(1 if fails else 0)
