"""CPU tests: opse.bank.build_parquet reproduces the reference run's syn_hN_i4 parquet from its bank.

    PYTHONPATH=. <distill-env python> -m pytest -q tests/test_bank_parquet.py

The reference bank and parquet come from OPSE_REF_DATA (tests/_ref_data.py); without it only the self-contained
tests run. The byte-level check needs the distillation env (pandas 3.0.3 / pyarrow 25.0.0 wrote the reference file);
with other versions only the content check runs. Optional: OO_ROOT=<original research code, not included> also
compares with the original script.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest

from _ref_data import need_ref, ref

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BANK = ref("banks", "hN30_i4.jsonl")
REFERENCE = ref("verl", "syn_hN_i4", "train.parquet")
MD5 = "5656ea19a9c33feddf615d13ca532844"


_need = need_ref          # skips (unittest.SkipTest outside pytest) without OPSE_REF_DATA or the file


def _build(td, name="syn_hN_i4"):
    env = dict(os.environ, PYTHONPATH=ROOT)
    subprocess.run([sys.executable, "-m", "opse.bank.build_parquet", "--bank", BANK, "--name", name,
                    "--data_dir", td], env=env, check=True, stdout=subprocess.DEVNULL)
    return os.path.join(td, "verl", name, "train.parquet")


def test_content_equals_reference():
    import pandas as pd
    _need(BANK), _need(REFERENCE)
    with tempfile.TemporaryDirectory() as td:
        new = pd.read_parquet(_build(td))
        old = pd.read_parquet(REFERENCE)
        assert len(new) == sum(1 for _ in open(BANK))
        assert new.to_json(orient="records") == old.to_json(orient="records")


def test_bytes_equal_reference():
    import pandas as pd
    import pyarrow
    if (pd.__version__, pyarrow.__version__) != ("3.0.3", "25.0.0"):
        raise unittest.SkipTest(f"pandas {pd.__version__} / pyarrow {pyarrow.__version__}: run in the distill env")
    _need(BANK), _need(REFERENCE)
    with tempfile.TemporaryDirectory() as td:
        with open(_build(td), "rb") as f:
            assert hashlib.md5(f.read()).hexdigest() == MD5
        with open(REFERENCE, "rb") as f:
            assert hashlib.md5(f.read()).hexdigest() == MD5


def test_name_must_start_with_syn():
    env = dict(os.environ, PYTHONPATH=ROOT)
    r = subprocess.run([sys.executable, "-m", "opse.bank.build_parquet", "--bank", BANK, "--name", "hN"],
                       env=env, capture_output=True)
    assert r.returncode != 0 and b"syn_" in r.stderr


def test_records_match_original():
    oo = os.environ.get("OO_ROOT")
    if not oo:
        raise unittest.SkipTest("set OO_ROOT to compare with the original script")
    import pandas as pd
    _need(BANK)
    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ, DATA_DIR=os.path.join(td, "old"))
        subprocess.run([sys.executable, os.path.join(oo, "e2opsd/scripts/build_syn_parquet.py"), "--bank", BANK,
                        "--name", "syn_hN_i4"], env=env, check=True, stdout=subprocess.DEVNULL)
        old = os.path.join(td, "old/verl/syn_hN_i4/train.parquet")
        new = _build(os.path.join(td, "new"))
        with open(old, "rb") as f1, open(new, "rb") as f2:
            assert f1.read() == f2.read()


def test_bank_to_records_hint_fallback():
    from opse.bank.build_parquet import bank_to_records
    rec = bank_to_records([{"problem": " Q? ", "hint": " H "}, {"problem": "R?", "solution": "S"}, {"problem": "T?"}],
                          "syn_x")
    assert [r["extra_info"] for r in rec] == [{"index": "0", "problem": "Q?", "solution": "H"},
                                             {"index": "1", "problem": "R?", "solution": "S"},
                                             {"index": "2", "problem": "T?", "solution": ""}]
    assert rec[0]["prompt"] == [{"role": "user", "content": "Q?"}] and rec[0]["data_source"] == "syn_x"
    assert json.dumps(rec[0]["reward_model"]) == '{"ground_truth": "", "style": "rule-lighteval/MATH_v2"}'


if __name__ == "__main__":
    sys.path.insert(0, ROOT)
    for k, fn in list(globals().items()):
        if k.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", k)
            except unittest.SkipTest as e:
                print("SKIP", k, e)
