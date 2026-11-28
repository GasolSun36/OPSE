"""CPU tests of scripts/setup/download_eval_data.py, offline (no network: local source files or --verify only):

  * the conversion on small fixtures: AMC / AIME rows split by data_source with the source order kept, HMMT rows
    converted to the veRL format, the combined file = the four concatenated; files that do not verify are never moved
    into the target (exit 1);
  * the content hash depends on the rows only (not on parquet compression / row groups / the writer);
  * with the downloaded eval sets (scripts/setup/download_eval_data.py, or OPSE_REF_DATA/verl; tests/_ref_data.py):
      - they verify (--verify: row counts, content hashes, the packaged seed manifest's seed_manifest_hash per
        benchmark, which benchmark_seed_manifest_hash recomputes from the rows);
      - source files rebuilt from them (the 143-row RLCSD file, the 30-row MathArena file) give back the same five files
        row for row; a rerun has nothing to do; a tampered file fails --verify and is rebuilt by a normal run;
  * DATA_DIR is resolved as in env.sh (a relative DATA_DIR is relative to the repository).

    <any python with pandas + pyarrow> -m pytest -q tests/test_eval_data_download.py   (optional OPSE_REF_DATA)
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

from _ref_data import EVAL_SETS, need_eval_sets

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "setup", "download_eval_data.py")


def _mod():
    spec = importlib.util.spec_from_file_location("download_eval_data", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _script(*args, env_extra=None):
    env = {k: v for k, v in os.environ.items() if k not in ("DATA_DIR", "HF_HUB_OFFLINE")}
    env.update(env_extra or {})
    return subprocess.run([sys.executable, SCRIPT, *args], env=env, capture_output=True, text=True)


def _row(ds, i, problem, answer):
    return {"prompt": [{"content": f"wrapped {problem}", "role": "user"}],
            "reward_model": {"ground_truth": answer, "style": "rule-lighteval/MATH_v2"},
            "data_source": ds, "ability": "MATH", "extra_info": {"index": i, "problem": problem}}


def _write_rows(rows, path, **kw):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, **kw)


def test_conversion_small_fixture():
    m = _mod()
    with tempfile.TemporaryDirectory() as td:
        # interleaved sources: the split must keep each benchmark's own order
        src = [_row(ds, i, f"{ds} p{i}", str(i)) for i in range(3) for ds in ("aime25", "amc23", "aime24")]
        _write_rows(src, os.path.join(td, "src", "rlcsd.parquet"))
        hmmt = [{"problem_idx": i + 1, "problem": f"hmmt p{i}", "answer": f"\\frac{{{i}}}{{2}}",
                 "problem_type": ["Algebra"]} for i in range(2)]
        _write_rows(hmmt, os.path.join(td, "src", "hmmt.parquet"))
        out = os.path.join(td, "built")
        m.build(os.path.join(td, "src", "rlcsd.parquet"), os.path.join(td, "src", "hmmt.parquet"), out)
        got = {n: m.read_rows(m.path_of(out, n)) for n in EVAL_SETS}
        for ds in ("amc23", "aime24", "aime25"):
            assert got[ds] == [r for r in src if r["data_source"] == ds], ds
        assert got["hmmt25"] == [{"prompt": [{"content": f"hmmt p{i}", "role": "user"}],
                                  "reward_model": {"ground_truth": f"\\frac{{{i}}}{{2}}", "style": "rule-lighteval/MATH_v2"},
                                  "data_source": "hmmt25", "ability": "MATH",
                                  "extra_info": {"index": i, "problem": f"hmmt p{i}"}} for i in range(2)]
        assert got["amc23+aime24+aime25+hmmt25"] == got["amc23"] + got["aime24"] + got["aime25"] + got["hmmt25"]
        problems = m.check(out, quiet=True)
        assert any("3 rows, expected 83" in p for p in problems) and any("content sha256" in p for p in problems)
        # the script: the fixture does not verify, so nothing reaches the target
        target = os.path.join(td, "target")
        p = _script("--rlcsd-file", os.path.join(td, "src", "rlcsd.parquet"),
                    "--hmmt-file", os.path.join(td, "src", "hmmt.parquet"), "--out", target)
        assert p.returncode == 1 and "NOT VERIFIED (nothing written to the target)" in p.stdout, p.stdout + p.stderr
        assert "CC BY-NC-SA 4.0" in p.stdout and m.RLCSD["revision"] in p.stdout and m.HMMT["revision"] in p.stdout
        assert os.listdir(target) == []                              # the temp dir is gone, no verl/
        assert _script("--rlcsd-file", "x").returncode == 2           # the two source files go together


def test_content_hash_ignores_parquet_layout():
    m = _mod()
    rows = [_row("amc23", i, f"p{i}", str(i)) for i in range(50)]
    with tempfile.TemporaryDirectory() as td:
        a, b, c = (os.path.join(td, f"{x}.parquet") for x in "abc")
        _write_rows(rows, a)
        _write_rows(rows, b, compression="none", row_group_size=7)
        import pandas as pd
        pd.DataFrame(rows).to_parquet(c)                             # pandas writer, with its index metadata
        assert len({open(f, "rb").read() for f in (a, b, c)}) == 3
        assert m.content_hash(m.read_rows(a)) == m.content_hash(m.read_rows(b)) == m.content_hash(m.read_rows(c))
        assert m.content_hash(m.read_rows(a)) != m.content_hash(m.read_rows(a)[:-1])


def test_downloaded_eval_sets_verify():
    verl = need_eval_sets()
    m = _mod()
    sys.path.insert(0, ROOT)
    from opse.eval.manifest import benchmark_seed_manifest_hash
    smh = json.load(open(os.path.join(ROOT, "opse", "eval", "seed_manifest.json")))["seed_manifest_hash"]
    for ds in ("amc23", "aime24", "aime25", "hmmt25"):
        assert benchmark_seed_manifest_hash(m.read_rows(m.path_of(verl, ds))) == smh[ds], ds
    assert m.check(verl, quiet=True) == []
    p = _script("--verify", "--out", os.path.dirname(verl))
    assert p.returncode == 0 and "all five eval files present and verified" in p.stdout, p.stdout + p.stderr


def test_rebuild_from_source_files():
    """Source files reconstructed from the eval sets (the RLCSD file = AMC23 + AIME24 + AIME25 rows; the MathArena file
    = problem / answer of the HMMT25 rows) give back the five files row for row, offline."""
    verl = need_eval_sets()
    m = _mod()
    ref = {n: m.read_rows(m.path_of(verl, n)) for n in EVAL_SETS}
    with tempfile.TemporaryDirectory() as td:
        rl, hm = os.path.join(td, "src", "rlcsd.parquet"), os.path.join(td, "src", "hmmt.parquet")
        _write_rows(ref["amc23"] + ref["aime24"] + ref["aime25"], rl)
        _write_rows([{"problem_idx": i + 1, "problem": r["extra_info"]["problem"],
                      "answer": r["reward_model"]["ground_truth"], "problem_type": ["Combinatorics"]}
                     for i, r in enumerate(ref["hmmt25"])], hm)
        out = os.path.join(td, "data")
        p = _script("--rlcsd-file", rl, "--hmmt-file", hm, "--out", out)
        assert p.returncode == 0 and "wrote and verified the five eval files" in p.stdout, p.stdout + p.stderr
        for n in EVAL_SETS:
            assert m.read_rows(m.path_of(os.path.join(out, "verl"), n)) == ref[n], n
        assert sorted(os.listdir(out)) == ["verl"] and sorted(os.listdir(os.path.join(out, "verl"))) == sorted(EVAL_SETS)
        p = _script("--rlcsd-file", rl, "--hmmt-file", hm, "--out", out)          # idempotent
        assert p.returncode == 0 and "nothing to do" in p.stdout, p.stdout
        # a tampered answer: --verify fails (content and seed manifest hash), a normal run rebuilds the file
        f = m.path_of(os.path.join(out, "verl"), "aime24")
        rows = m.read_rows(f)
        rows[3]["reward_model"]["ground_truth"] += "0"
        _write_rows(rows, f)
        p = _script("--verify", "--out", out)
        assert p.returncode == 1 and "aime24/val.parquet: content sha256" in p.stdout, p.stdout
        assert "aime24/val.parquet: seed_manifest_hash differs" in p.stdout
        p = _script("--rlcsd-file", rl, "--hmmt-file", hm, "--out", out)
        assert p.returncode == 0 and m.read_rows(f) == ref["aime24"], p.stdout


def test_data_dir_resolution():
    """No --out: DATA_DIR as env.sh resolves it (relative to the repository)."""
    with tempfile.TemporaryDirectory() as td:
        p = _script("--verify", env_extra={"DATA_DIR": td})
        assert p.returncode == 1 and f"target: {td}/verl" in p.stdout and "NOT VERIFIED" in p.stdout, p.stdout
        assert f"{td}/verl/amc23/val.parquet: missing" in p.stdout
    p = _script("--verify", env_extra={"DATA_DIR": "some/rel_dir"})
    assert f"target: {ROOT}/some/rel_dir/verl" in p.stdout, p.stdout
    assert not os.path.exists(os.path.join(ROOT, "some"))


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:
                if type(e).__name__ in ("Skipped", "SkipTest"):
                    print(f"SKIP {name}: {e}")
                    continue
                fails += 1
                print(f"FAIL {name}: {e!r}")
    sys.exit(1 if fails else 0)
