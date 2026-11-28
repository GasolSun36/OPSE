"""CPU tests: opse.bank.simple_filter reproduces the reference run's filtered hN bank byte for byte.

    PYTHONPATH=. python -m pytest -q tests/test_bank_simple_filter.py      (or: PYTHONPATH=. python tests/...py)

The reference banks come from OPSE_REF_DATA (tests/_ref_data.py); without it only the self-contained tests run.

Optional: OO_ROOT=<original research code, not included> also compares the vendored Ask-to-Distill filters with the original copy.
"""
import filecmp
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

from _ref_data import need_ref, ref

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = ref("banks", "hN30_i4.raw.jsonl")
FILTERED = ref("banks", "hN30_i4.jsonl")
_need = need_ref          # skips (unittest.SkipTest outside pytest) without OPSE_REF_DATA or the file


def test_reproduces_reference_bank():
    """CLI run with the relative --bank path the reference stats file records (data/banks/hN30_i4.raw.jsonl; the
    `bank` field is the argument as given)."""
    _need(RAW, FILTERED, FILTERED + ".simple_filter.json")
    with tempfile.TemporaryDirectory() as td:
        os.makedirs(os.path.join(td, "data"))
        os.symlink(os.path.dirname(RAW), os.path.join(td, "data", "banks"))
        out = os.path.join(td, "hN30_i4.jsonl")
        env = dict(os.environ, PYTHONPATH=ROOT)
        subprocess.run([sys.executable, "-m", "opse.bank.simple_filter", "--bank", "data/banks/hN30_i4.raw.jsonl",
                        "--out", out], cwd=td, env=env, check=True, stdout=subprocess.DEVNULL)
        assert filecmp.cmp(out, FILTERED, shallow=False), "filtered bank differs"
        assert filecmp.cmp(out + ".simple_filter.json", FILTERED + ".simple_filter.json",
                           shallow=False), "simple_filter.json differs"
        st = json.load(open(out + ".simple_filter.json"))
        assert st["n"] == sum(1 for _ in open(RAW))
        assert st["kept"] == sum(1 for _ in open(out)) == st["n"] - sum(
            v for k, v in st["reasons"].items() if k != "(kept, salvaged)")


def test_hint_reason_edge_cases():
    from opse.bank.simple_filter import hint_reason
    assert hint_reason("fine hint, \\boxed{3} is allowed in a hint") is None
    assert hint_reason("a <think> tag") == "hint_think_tag"
    assert hint_reason("x " + "go " * 6 + "end") == "hint_token_loop"
    assert hint_reason("x " + "go " * 5 + "end") is None


def _load_original(oo):
    """The original vendored filters (absolute 'ask2distill' package) under a private module name."""
    base = os.path.join(oo, "e2opsd", "jobs", "filt", "a2d_filters")
    sys.path.insert(0, base)
    try:
        spec = importlib.util.spec_from_file_location("_oo_simple_filter",
                                                      os.path.join(oo, "e2opsd", "jobs", "filt", "simple_filter.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    finally:
        sys.path.remove(base)


def test_vendored_filters_match_original():
    oo = os.environ.get("OO_ROOT")
    if not oo:
        raise unittest.SkipTest("set OO_ROOT to compare with the original filters")
    old = _load_original(oo)
    from opse.bank.ask2distill.filter import math_filter as new
    from opse.bank.simple_filter import hint_reason
    with open(_need(RAW)) as f:
        rows = [json.loads(l) for l in f]
    edge = ["", "<think>x</think>", "Problem 1: a\nProblem 2: b", "What is 2+2? answer: 4" + " pad" * 30,
            "Find x." + "\n\n\nWait, let me think" + " pad" * 30, "x " * 50, "Let $a$ be ... ... ... ... real. Find a?"]
    texts = [r["problem"] for r in rows] + [r["solution"] for r in rows] + edge
    for t in texts:
        assert old.strong_filter(t) == new.strong_filter(t)
        assert old.hint_reason(t) == hint_reason(t)
    # the Jaccard pool is O(n^2): the full bank is already covered byte for byte above
    n_old, n_new = [], []
    for t in [r["problem"] for r in rows[:1500]] + edge + [rows[0]["problem"]]:
        assert old.comp_filter(t, n_old) == new.comp_filter(t, n_new)
    assert n_old == n_new


if __name__ == "__main__":
    sys.path.insert(0, ROOT)
    for k, fn in list(globals().items()):
        if k.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", k)
            except unittest.SkipTest as e:
                print("SKIP", k, e)
