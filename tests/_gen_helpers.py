"""Shared helpers of the generator tests (tests/test_generator_*.py).

Equivalence tests compare opse against the original research code, which is not included in this repository.
Its location comes from OO_ROOT; tests that need it are skipped when it is unset or missing. Likewise
HN_REWARD_DUMP_DIR (the hN generator-RL reward dump genrl_dump.jsonl.r* from the original run, not included; the older
name HN_REWARD_DUMP is also accepted), the reference run's raw bank (OPSE_REF_DATA, tests/_ref_data.py) and the
base model's tokenizer (BASE_MODEL, else $MODEL_DIR/Qwen3-4B-Instruct-2507, MODEL_DIR defaulting to <repo>/models).

Run with the generator env and PYTHONPATH=$OPSE_ROOT:$VERL_GENERATOR, e.g.
  OO_ROOT=... HN_REWARD_DUMP_DIR=... python -m pytest tests/test_generator_*.py      (or python tests/<file>.py)
"""
import importlib
import json
import os
import sys

from _ref_data import need_ref, ref

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OO_ROOT = os.environ.get("OO_ROOT", "")
OO_INV = os.path.join(OO_ROOT, "generator", "inv_probe") if OO_ROOT else ""
# HN_REWARD_DUMP_DIR is preferred; HN_REWARD_DUMP (the name tests/test_bank_harvest.py used) is accepted as well
DUMP_DIR = os.environ.get("HN_REWARD_DUMP_DIR") or os.environ.get("HN_REWARD_DUMP", "")
BANK_RAW = ref("banks", "hN30_i4.raw.jsonl")


class Skip(Exception):
    pass


def skip(msg):
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(msg)
    raise Skip(msg)


def need_oo():
    if not (OO_ROOT and os.path.isdir(OO_INV)):
        skip("OO_ROOT unset or missing: the original research code, a reference from the original run (not included)")


def base_model():
    p = os.environ.get("BASE_MODEL") or os.path.join(os.environ.get("MODEL_DIR", os.path.join(ROOT, "models")),
                                                      "Qwen3-4B-Instruct-2507")
    if not os.path.isfile(os.path.join(p, "tokenizer_config.json")):
        skip(f"no tokenizer at {p} (set BASE_MODEL or MODEL_DIR)")
    return p


_TOK = None


def tokenizer():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(base_model(), trust_remote_code=True)
    return _TOK


def old_module(name, env=None):
    """Import an original module from OO generator/inv_probe (fresh), with `env` set during the import (the original
    modules read GENRL_* at import time)."""
    need_oo()
    if OO_INV not in sys.path:
        sys.path.insert(0, OO_INV)
    saved = {}
    for k, v in (env or {}).items():
        saved[k] = os.environ.get(k)
        os.environ[k] = v
    try:
        sys.modules.pop(name, None)
        return importlib.import_module(name)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def bank_rows(n=None):
    need_ref(BANK_RAW, skip=skip)
    rows = [json.loads(line) for line in open(BANK_RAW)]
    return rows[:n] if n else rows


def dump_rows():
    import glob
    files = sorted(glob.glob(os.path.join(DUMP_DIR, "genrl_dump.jsonl.r[0-9]"))) if DUMP_DIR else []
    if not files:
        skip("HN_REWARD_DUMP_DIR not set: the hN reward dump genrl_dump.jsonl.r*, from the original run (not included)")
    return [json.loads(line) for f in files for line in open(f)]


def run_tests(module_globals):
    """Run every test_* function of a test module (script mode); skips are reported, failures raise."""
    names = [k for k in module_globals if k.startswith("test_") and callable(module_globals[k])]
    for k in names:
        try:
            module_globals[k]()
            print(f"PASS {k}", flush=True)
        except Skip as e:
            print(f"SKIP {k}: {e}", flush=True)
