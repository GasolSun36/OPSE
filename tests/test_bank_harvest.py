"""CPU tests for opse.bank.harvest: hN defaults, the prompt and seed schedule, the gate path, the stats record.

    PYTHONPATH=. <generator-env python> -m pytest -q tests/test_bank_harvest.py

Optional references (the tests that need one are skipped when it is unset; OO_ROOT, HN_HARVEST_DIR and the reward
dump are from the original run and not included in this repository):
  OO_ROOT             the original research code: the gates are compared with the original hint_format + harvest_qh
                      logic
  HN_HARVEST_DIR      the original hN harvest shards (step30_n6000_s{0..7}.jsonl + .stats.json): every kept row must
                      pass the gates again and the stats record must match (rows compared on problem, hint, htok)
  HN_REWARD_DUMP_DIR  directory of the hN generator-RL reward dump (genrl_dump.jsonl.r*): real rejected (problem, hint)
                      pairs for the old-vs-new gate comparison (HN_REWARD_DUMP is accepted as an alias)
  TOKENIZER           Qwen3-4B-Instruct-2507 directory: hint token counts and the rendered generator prompt.
                      Defaults to $BASE_MODEL, else $MODEL_DIR/Qwen3-4B-Instruct-2507 (MODEL_DIR defaults to
                      <repo>/models)
"""
import glob
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _stage1_train_file():
    """The stage-1 train file, built as stage 1 builds it (opse.generator.build_prompts)."""
    from opse.generator import build_prompts
    return build_prompts.main(["--out_dir", tempfile.mkdtemp()])


_WHAT = {
    "OO_ROOT": "the original research code, a reference from the original run (not included)",
    "HN_HARVEST_DIR": "the hN harvest shards, from the original run (not included)",
    "HN_REWARD_DUMP_DIR": "the hN reward dump genrl_dump.jsonl.r*, from the original run (not included)",
}


def _env(name, *aliases):
    """The path in $name (else in the first set alias); skip the test when it is unset or does not exist."""
    v = next((os.environ[n] for n in (name,) + aliases if os.environ.get(n)), "")
    if not v or not os.path.exists(v):
        what = _WHAT.get(name)
        raise unittest.SkipTest(f"set {name}" + (f": {what}" if what else ""))
    return v


def _tokenizer_dir():
    """$TOKENIZER, else $BASE_MODEL, else $MODEL_DIR/Qwen3-4B-Instruct-2507; skip when none holds a tokenizer."""
    if os.environ.get("TOKENIZER"):
        return _env("TOKENIZER")
    p = os.environ.get("BASE_MODEL") or os.path.join(os.environ.get("MODEL_DIR", os.path.join(ROOT, "models")),
                                                      "Qwen3-4B-Instruct-2507")
    if not os.path.isfile(os.path.join(p, "tokenizer_config.json")):
        raise unittest.SkipTest(f"no tokenizer at {p} (set TOKENIZER, BASE_MODEL or MODEL_DIR)")
    return p


def _old_hint_format():
    """The original hint_format, loaded with the hN settings of the original pipeline (it reads them at import)."""
    oo = _env("OO_ROOT")
    saved = {k: os.environ.get(k) for k in ("GENRL_QGATE", "GENRL_HINT_MODE")}
    os.environ.update(GENRL_QGATE="1", GENRL_HINT_MODE="noans")
    try:
        spec = importlib.util.spec_from_file_location("_oo_hint_format",
                                                      os.path.join(oo, "generator/inv_probe/hint_format.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        for k, v in saved.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    assert m.QGATE and m.HINT_MODE == "noans"
    return m


def _old_gate(HF, text, finish_reason, count_tokens):
    """The gate block of the original harvest_qh.main, verbatim."""
    q = h = htok = None
    if finish_reason == "length":
        w = "gen_trunc"
    else:
        q, h = HF.parse_qh(text)
        if q is None:
            w = "parse"
        else:
            htok = count_tokens(h)
            w = HF.problem_gate(q) or HF.hint_gate(htok) or HF.hint_answer_gate(h)
    return w, q, h, htok


def _qh(q, h):
    return f"<problem>\n{q}\n</problem>\n<hint>\n{h}\n</hint>"


Q = "Let $n$ be the number of positive integers below 1000 that are divisible by 7. Find $n$."
EDGE = [
    (_qh(Q, "word " * 20), "stop"),
    (_qh(Q, "word " * 20), "length"),
    (_qh(Q, "word " * 5), "stop"),                              # hint too short
    (_qh(Q, "word " * 2000), "stop"),                           # hint too long
    (_qh(Q, "So the answer is 142." + " w" * 30), "stop"),      # hint_leak
    (_qh(Q, "Compute \\boxed{142}." + " w" * 30), "stop"),      # hint_leak
    (_qh(Q, "The final answer follows." + " w" * 30), "stop"),  # hint_leak
    (_qh("Prove that " + Q, "w " * 30), "stop"),                # q_proof
    (_qh(Q + " What is n? What is 2n?", "w " * 30), "stop"),    # q_multi
    (_qh("(a) Find x. (b) Find y. (c) z", "w " * 30), "stop"),  # q_multi
    (_qh("short?", "w " * 30), "stop"),                         # q_len
    (_qh("x" * 3001, "w " * 30), "stop"),                       # q_len
    (_qh(Q + " <think>", "w " * 30), "stop"),                   # q_think
    ("preamble " + _qh(Q, "w " * 30), "stop"),                  # parse
    (_qh(Q, "w " * 30) + _qh(Q, "w"), "stop"),                  # parse
    ("<problem></problem><hint>x</hint>", "stop"),              # parse (empty problem)
    (None, "stop"),
]


def _ntok_words(h):
    return len(h.split())


# ------------------------------------------------------------------ defaults (the hN recipe, also standalone)
def test_cli_defaults_are_hN():
    env = {k: v for k, v in os.environ.items() if not k.startswith("GENRL_") and k != "DATA_DIR"}
    env["PYTHONPATH"] = ROOT
    code = ("import json; from opse.bank.harvest import parse_args; "
            "a = parse_args(['--model', 'M', '--out', 'o.jsonl']); print(json.dumps(vars(a)))")
    a = json.loads(subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True,
                                  text=True).stdout)
    assert set(a) == {"model", "out", "n", "shard", "seed", "temp", "maxnew", "qgate"}
    assert (a["qgate"], a["n"], a["shard"], a["seed"], a["temp"], a["maxnew"]) == (1, 6000, 0, 0, 1.0, 3072)
    # the environment of stage 1 steers it
    env.update(GENRL_QGATE="0")
    a = json.loads(subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True,
                                  text=True).stdout)
    assert a["qgate"] == 0


def test_seed_schedule():
    from opse.bank.harvest import request_seeds
    assert request_seeds(0, 0, 3) == [0, 1, 2]
    assert request_seeds(0, 5, 2) == [5_000_015, 5_000_016]
    assert request_seeds(7, 1, 2) == [1_000_010, 1_000_011]
    s = [x for k in range(8) for x in request_seeds(0, k, 6000)]
    assert len(set(s)) == len(s)                                            # no two requests share a seed


def test_prompt_is_the_stage1_train_prompt():
    """The harvest prompt is the generator's RL prompt: every row of the stage-1 train file."""
    import pandas as pd
    from opse.common.qh_format import SYS_HINT_NOANS, USER_HINT, generator_messages
    f = _stage1_train_file()
    assert os.path.basename(f) == "GENRL_HINT_NOANS.parquet"
    df = pd.read_parquet(f)
    assert len(df) == 4096
    assert all(list(m) == generator_messages() for m in df["prompt"])
    assert generator_messages() == [{"role": "system", "content": SYS_HINT_NOANS},
                                    {"role": "user", "content": USER_HINT}]


# ------------------------------------------------------------------ the gate path
def test_gate_edge_cases():
    from opse.bank.harvest import gate_sample
    got = [gate_sample(t, fr, _ntok_words)[0] for t, fr in EDGE]
    assert got == [None, "gen_trunc", "hint_len", "hint_len", "hint_leak", "hint_leak", "hint_leak", "q_proof",
                   "q_multi", "q_multi", "q_len", "q_len", "q_think", "parse", "parse", "parse", "parse"], got
    # GENRL_QGATE=0: only the length / <think> question checks
    assert gate_sample(*EDGE[7], _ntok_words, 0)[0] is None
    assert gate_sample(*EDGE[10], _ntok_words, 0)[0] == "q_len"


def test_gate_matches_original_edge_cases():
    HF = _old_hint_format()
    from opse.bank.harvest import gate_sample
    for t, fr in EDGE:
        assert gate_sample(t, fr, _ntok_words) == _old_gate(HF, t, fr, _ntok_words), t


def test_gate_matches_original_on_reward_dump():
    """Real generator samples, accepted and rejected (problem, hint) of the hN generator RL."""
    HF = _old_hint_format()
    d = _env("HN_REWARD_DUMP_DIR", "HN_REWARD_DUMP")
    from opse.bank.harvest import gate_sample
    n = 0
    for fn in sorted(glob.glob(os.path.join(d, "genrl_dump.jsonl.r*"))):
        if ".metrics." in fn:
            continue
        for l in open(fn):
            r = json.loads(l)
            if not r.get("problem") or not r.get("hint"):
                continue
            htok = int(r["htok"])
            for t in (_qh(r["problem"], r["hint"]), r["problem"], _qh(r["problem"], r["problem"])):
                assert gate_sample(t, "stop", lambda h: htok) == \
                    _old_gate(HF, t, "stop", lambda h: htok)
            n += 1
    assert n > 1000, n


# ------------------------------------------------------------------ real hN shards
def _shards():
    d = _env("HN_HARVEST_DIR")
    fs = sorted(glob.glob(os.path.join(d, "step30_n6000_s*.jsonl")), key=lambda f: int(f.rsplit("_s", 1)[1][:-6]))
    assert len(fs) == 8
    return fs


def test_harvest_rows_pass_gates_and_stats_match():
    from opse.bank.harvest import gate_sample, summarize
    total = 0
    for fn in _shards():
        # the original rows carry one more field (the index of their request's prompt row); the release writes
        # problem, hint, htok
        rows = [{k: r[k] for k in ("problem", "hint", "htok")} for r in map(json.loads, open(fn))]
        st = json.load(open(fn + ".stats.json"))
        for r in rows:
            w, q, h, htok = gate_sample(_qh(r["problem"], r["hint"]), "stop", lambda _: r["htok"])
            assert (w, q, h) == (None, r["problem"], r["hint"])
        why = {(None if k == "None" else k): v for k, v in st["gates"].items()}
        assert summarize(st["model"], st["n"], rows, why) == st
        total += len(rows)
    assert total > 0


def test_hint_token_counts_with_real_tokenizer():
    tok_dir = _tokenizer_dir()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_dir)
    rows = [json.loads(l) for l in open(_shards()[0])][:300]
    for r in rows:
        assert len(tok(r["hint"], add_special_tokens=False)["input_ids"]) == r["htok"]


def test_render_prompt_matches_original_expression():
    """render_prompt is the original harvest's chat-template call on the stage-1 train file's messages."""
    tok_dir = _tokenizer_dir()
    import pandas as pd
    from transformers import AutoTokenizer
    from opse.bank.harvest import render_prompt
    tok = AutoTokenizer.from_pretrained(tok_dir)
    src = pd.read_parquet(_stage1_train_file())["prompt"].tolist()
    for i in (0, 1, 4095):
        old = tok.apply_chat_template(list(src[i]), tokenize=False, add_generation_prompt=True, enable_thinking=False)
        assert render_prompt(tok) == old
    new = render_prompt(tok)
    assert new.startswith("<|im_start|>system\nYour job has two parts.\n") and "<think>" not in new
    assert new.endswith("<|im_start|>assistant\n")


if __name__ == "__main__":
    sys.path.insert(0, ROOT)
    for k, fn in list(globals().items()):
        if k.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", k)
            except unittest.SkipTest as e:
                print("SKIP", k, e)
