"""CPU tests of the selection's GPU scoring pass (opse.select.score_kl); vLLM and the HF model are replaced by
deterministic fakes (a tiny random LM stands in for the model).

Against the original research scorer on real bank rows (the reference run's verl/syn_hN_i4/train.parquet under
OPSE_REF_DATA, tests/_ref_data.py) with the real tokenizer. The original records, per row, the mean over its
eligible samples of mean_t delta_t as "delta"; score_kl's "kl" must equal it exactly:
  * full responses (--kl_tokens 0): the vllm.LLM engine arguments (engine seed 1234 + shard, max_model_len, memory
    share, batching limits) and every llm.generate call (prompt token ids and SamplingParams of every request, in
    order: seeds row * 1000 + j, T 1.0 / top_p 0.95 / top_k 20, budget) are identical; every row has the same lens /
    n_fin / n_trunc and kl == delta; also when resuming a shard whose last line was cut by a killed run;
  * short samples (--kl_tokens K > 0): the original run with --max_s K and a fake engine that reports every sample as
    finished (so that, like score_kl with K > 0, it scores samples cut at K) sends the same requests (max_tokens K,
    max_model_len 2560 + K) and gives kl == delta on every row;
  * the --dry_run listing of the first 3 rows equals the requests the original sends for them.
On a tiny synthetic bank (no tokenizer or original code), default --kl_tokens 512:
  * every request has max_tokens = 512, max_model_len = 2560 + 512, the rows go in one generate call;
  * every sample with >= 2 tokens is scored, whether it ended by EOS or at K; kl / kl_each are the mean and the values
    of make_scorer's per-sample KL; every line records kl_tokens and holds exactly the documented fields;
  * resume: a cut line is redone (same bytes as a fresh run); a shard holding lines of another kl_tokens (or lines
    without the field) is refused untouched;
  * argument checks and the rows_per_call defaults.

    OO_ROOT=<original research code, not included> BASE_MODEL=<Qwen3-4B-Instruct-2507 dir> PYTHONPATH=$OPSE_ROOT:$VERL_DISTILL \
      <distill-env python> -m pytest -q tests/test_select_scoring.py        (or: python tests/test_select_scoring.py)

The comparisons with the original are skipped when OO_ROOT, OPSE_REF_DATA or the tokenizer is missing.
"""
import contextlib
import importlib
import importlib.util
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import types

from _ref_data import need_ref, ref

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OO_ROOT = os.environ.get("OO_ROOT", "")
OO_FILT = os.path.join(OO_ROOT, "e2opsd", "jobs", "filt") if OO_ROOT else ""
BANK = ref("verl", "syn_hN_i4", "train.parquet")
MODEL = os.environ.get("BASE_MODEL") or os.path.join(os.environ.get("MODEL_DIR", os.path.join(ROOT, "models")),
                                                      "Qwen3-4B-Instruct-2507")
MAX_S = 24
# small budgets keep the fake teacher forcing cheap; old and new get identical arguments (new: + --kl_tokens)
SCORE_ARGS = ["--data", BANK, "--shard", "3", "--nshards", "48", "--limit", "5", "--rows_per_call", "2",
              "--model", MODEL, "--chunk", "7"]
FULL = ["--kl_tokens", "0"]
FIELDS = ["row", "kl_tokens", "n_fin", "n_trunc", "lens"]


class Skip(Exception):
    pass


def _skip(msg):
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(msg)
    raise Skip(msg)


def _need():
    if not (OO_ROOT and os.path.isdir(OO_FILT)):
        _skip("OO_ROOT (the original research code, not included) not set")
    if not os.path.exists(os.path.join(MODEL, "tokenizer_config.json")):
        _skip(f"tokenizer not found: {MODEL}")
    need_ref(BANK, skip=_skip)


# ----------------------------------------------------------------------------------------------- fakes
class Recorder:
    def __init__(self):
        self.engine = None
        self.calls = []        # per generate call: [(prompt ids, sampling kwargs)]


def _fake_output(ids, kw, stop_only=False):
    """Deterministic fake completion of one request: a function of (prompt ids, seed, budget) only. Generated ids
    stay below the fake LM's vocabulary (300), which the original scorer gathers its log-probs at. stop_only: report
    every sample as finished, also one that reached the budget."""
    rng = random.Random(f"{kw['seed']}|{kw['max_tokens']}|{len(ids)}|{sum(ids) % 9973}")
    budget = kw["max_tokens"]
    u = rng.random()
    n = budget if u < 0.2 else rng.choice([0, 1, 2, 3, rng.randint(4, budget - 1)])
    out = types.SimpleNamespace(token_ids=[rng.randrange(300) for _ in range(n)], text="",
                                finish_reason="length" if n == budget and not stop_only else "stop")
    return types.SimpleNamespace(outputs=[out])


def _fake_vllm(rec, tokenizer=True, stop_only=False):
    m = types.ModuleType("vllm")

    class SamplingParams:
        def __init__(self, **kw):
            self.kw = kw

    def TokensPrompt(prompt_token_ids):
        return {"prompt_token_ids": list(prompt_token_ids)}

    class LLM:
        def __init__(self, **kw):
            rec.engine = kw
            self._tok = None
            if tokenizer:
                from transformers import AutoTokenizer
                self._tok = AutoTokenizer.from_pretrained(kw["model"])

        def get_tokenizer(self):
            return self._tok

        def generate(self, prompts, params, use_tqdm=False):
            reqs = [(p["prompt_token_ids"], sp.kw) for p, sp in zip(prompts, params)]
            rec.calls.append(reqs)
            return [_fake_output(ids, kw, stop_only) for ids, kw in reqs]

    m.LLM, m.SamplingParams, m.TokensPrompt = LLM, SamplingParams, TokensPrompt
    return m


def _fake_hf_model():
    import torch

    class Fake(torch.nn.Module):
        V, D = 300, 16

        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.emb = torch.nn.Embedding(self.V, self.D)
            self.mix = torch.nn.Linear(self.D, self.D)
            self.lm_head = torch.nn.Linear(self.D, self.V, bias=False)
            outer = self

            class Body:
                def __call__(self, input_ids):
                    h = outer.emb(input_ids % outer.V)
                    h = torch.tanh(outer.mix(torch.cumsum(h, 1) / torch.arange(1, h.shape[1] + 1)[None, :, None]))
                    return types.SimpleNamespace(last_hidden_state=h)
            self.model = Body()

        def cuda(self):
            return self

    class Auto:
        @staticmethod
        def from_pretrained(path, torch_dtype=None):
            return Fake()

    return Auto


@contextlib.contextmanager
def _patched(rec, tokenizer=True, stop_only=False):
    """Install the fake vllm and HF model, and make torch.tensor(..., device="cuda") build CPU tensors."""
    import torch
    import transformers
    old_vllm = sys.modules.get("vllm")
    old_auto = transformers.AutoModelForCausalLM
    old_tensor = torch.tensor
    sys.modules["vllm"] = _fake_vllm(rec, tokenizer, stop_only)
    transformers.AutoModelForCausalLM = _fake_hf_model()
    torch.tensor = lambda *a, device=None, **k: old_tensor(*a, **k)
    try:
        yield
    finally:
        torch.tensor = old_tensor
        transformers.AutoModelForCausalLM = old_auto
        if old_vllm is None:
            sys.modules.pop("vllm", None)
        else:
            sys.modules["vllm"] = old_vllm


def _load_old(name):
    spec = importlib.util.spec_from_file_location(f"_oo_{name}", os.path.join(OO_FILT, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    os.environ.setdefault("OURS_ROOT", OO_ROOT)
    spec.loader.exec_module(mod)
    return mod


def _run_old(name, argv):
    mod = _load_old(name)
    old_argv = sys.argv
    sys.argv = [name] + argv
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            mod.main()
    finally:
        sys.argv = old_argv


def _run_new(modname, argv):
    mod = importlib.import_module(modname)
    with contextlib.redirect_stdout(io.StringIO()):
        mod.main(argv)


def _compare(k=0, seed_old=None, seed_new=None):
    """Run the original scorer and score_kl --kl_tokens k with the same fakes and arguments (the original: --max_s
    MAX_S for k = 0, --max_s k and a fake engine that reports every sample as finished for k > 0); return
    (old Recorder, new Recorder, old bytes, new bytes)."""
    old_args = SCORE_ARGS + ["--max_s", str(k or MAX_S)]
    new_args = SCORE_ARGS + ["--max_s", str(MAX_S), "--kl_tokens", str(k)]
    with tempfile.TemporaryDirectory() as td:
        res = []
        for tag, runner, name, args, seed in (("old", _run_old, "score_a2d", old_args, seed_old),
                                              ("new", _run_new, "opse.select.score_kl", new_args, seed_new)):
            out = os.path.join(td, tag)
            os.makedirs(out)
            if seed is not None:
                with open(os.path.join(out, "shard3.jsonl"), "w") as f:
                    f.write(seed)
            rec = Recorder()
            with _patched(rec, stop_only=(tag == "old" and k > 0)):
                runner(name, args + ["--out", out])
            with open(os.path.join(out, "shard3.jsonl"), "rb") as f:
                res.append((rec, f.read()))
    (ro, bo), (rn, bn) = res
    return ro, rn, bo, bn


def _lines(b):
    """The parseable lines of a shard jsonl (a line cut by a killed run is skipped, as the readers do)."""
    out = []
    for x in b.decode().splitlines():
        try:
            out.append(json.loads(x))
        except json.JSONDecodeError:
            pass
    return out


def _assert_equivalent(ro, rn, bo, bn, k):
    """Same engine and requests; per row the same samples and kl == the original's delta."""
    assert ro.engine == rn.engine, (ro.engine, rn.engine)
    assert len(ro.calls) == len(rn.calls) and ro.calls == rn.calls
    old, new = _lines(bo), _lines(bn)
    assert [r["row"] for r in old] == [r["row"] for r in new]
    for o, n in zip(old, new):
        assert list(n)[:5] == FIELDS and n["kl_tokens"] == k, n
        assert n["lens"] == o["lens"] and n["n_fin"] == o["n_fin"], (o, n)
        assert n["n_trunc"] == (o["n_trunc"] if k == 0 else sum(x == k for x in n["lens"])), (o, n)
        if "delta" in o:
            assert list(n) == FIELDS + ["kl", "kl_each"], n
            assert n["kl"] == o["delta"], (o, n)                       # exact: same samples, same means, same order
            assert len(n["kl_each"]) == n["n_fin"] and sum(n["kl_each"]) / n["n_fin"] == n["kl"]
        else:
            assert list(n) == FIELDS and n["n_fin"] == 0, (o, n)
    return new


# ----------------------------------------------------------------------------------------------- vs. the original
def test_score_kl_full_matches_original():
    _need()
    ro, rn, bo, bn = _compare(0)
    lines = _assert_equivalent(ro, rn, bo, bn, 0)
    assert [r["row"] for r in lines] == [3, 51, 99, 147, 195]
    assert any("kl" in r for r in lines) and any(r["n_trunc"] for r in lines)
    assert any(n < 2 for r in lines for n in r["lens"])    # the >= 2 token eligibility branch ran
    assert ro.engine["seed"] == 1234 + 3 and ro.engine["max_model_len"] == 2560 + MAX_S
    assert [kw["seed"] for _, kw in ro.calls[0]] == [3000, 3001, 3002, 3003, 51000, 51001, 51002, 51003]
    assert ro.calls[0][0][1] == dict(temperature=1.0, top_p=0.95, top_k=20, max_tokens=MAX_S, seed=3000)


def test_score_kl_full_resume_matches_original():
    _need()
    _, _, bo, bn = _compare(0)
    lo, ln = bo.decode().splitlines(keepends=True), bn.decode().splitlines(keepends=True)
    seed_old, seed_new = lo[0] + lo[1][:25], ln[0] + ln[1][:25]       # one complete row + a cut line
    ro2, rn2, bo2, bn2 = _compare(0, seed_old, seed_new)
    assert len(rn2.calls[0]) == 4 * 2 and rn2.calls[0][0][1]["seed"] == 51000      # row 3 done, row 51 redone
    assert bn2.decode() == seed_new + "\n" + "".join(ln[1:])     # the cut line is ended, its row redone
    _assert_equivalent(ro2, rn2, bo2, bn2, 0)


def test_score_kl_prefix_matches_original():
    _need()
    for k in (6, 10):
        ro, rn, bo, bn = _compare(k)
        lines = _assert_equivalent(ro, rn, bo, bn, k)
        assert rn.engine["max_model_len"] == 2560 + k
        assert {kw["max_tokens"] for call in rn.calls for _, kw in call} == {k}
        assert any(r["n_trunc"] for r in lines)                       # samples cut at K were scored ...
        assert any(2 <= n < k for r in lines for n in r["lens"])      # ... and samples ended by EOS before K


def test_dry_run_lists_original_requests():
    _need()
    ro, _, _, _ = _compare(0)
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.run([sys.executable, "-m", "opse.select.score_kl"] + SCORE_ARGS
                           + ["--max_s", str(MAX_S)] + FULL + ["--out", td, "--dry_run", "3"],
                           env=env, check=True, capture_output=True, text=True)
        assert not os.listdir(td), "dry run wrote files"
    lines = [json.loads(x) for x in p.stdout.splitlines() if x.startswith("{")]
    eng, reqs = lines[0]["engine"], lines[1:]
    assert eng == ro.engine and lines[0]["kl_tokens"] == 0
    old_reqs = [(len(ids), kw) for call in ro.calls for ids, kw in call][:3 * 4]
    assert [(r["prompt_len"], r["sampling"]) for r in reqs] == old_reqs
    assert [r["row"] for r in reqs] == [3] * 4 + [51] * 4 + [99] * 4


# ----------------------------------------------------------------------------------------------- tiny synthetic bank
def _tiny_bank(td, n=200):
    import pandas as pd
    path = os.path.join(td, "bank.parquet")
    pd.DataFrame({"data_source": ["syn_x"] * n,
                  "extra_info": [{"problem": f"p{i}", "solution": f"h{i}"} for i in range(n)]}).to_parquet(path)
    return path


def _fake_prompts(tok, df, i):
    """(student, teacher) prompt ids of row i: distinct, deterministic, below the fake LM's vocabulary."""
    rng = random.Random(i)
    sp = [rng.randrange(300) for _ in range(rng.randint(5, 12))]
    return sp, sp[:2] + [rng.randrange(300) for _ in range(rng.randint(3, 9))] + sp[2:]


def _run_tiny(td, extra=(), seed_lines=None, out="out"):
    """Run score_kl on the tiny bank (shard 3 of 48, 5 rows) with fakes; return (Recorder, shard bytes)."""
    from opse.select import common as C
    bank = os.path.join(td, "bank.parquet")
    if not os.path.exists(bank):
        _tiny_bank(td)
    out = os.path.join(td, out)
    os.makedirs(out, exist_ok=True)
    shard = os.path.join(out, "shard3.jsonl")
    if seed_lines is not None:
        with open(shard, "w") as f:
            f.write(seed_lines)
    rec = Recorder()
    old_rp = C.row_prompts
    C.row_prompts = _fake_prompts
    try:
        with _patched(rec, tokenizer=False):
            _run_new("opse.select.score_kl", ["--data", bank, "--shard", "3", "--nshards", "48", "--model", "m",
                                                   "--out", out, "--chunk", "3"] + list(extra))
    finally:
        C.row_prompts = old_rp
    with open(shard, "rb") as f:
        return rec, f.read()


def test_default_requests_generate_only_k_tokens():
    with tempfile.TemporaryDirectory() as td:
        rec, b = _run_tiny(td)
    assert rec.engine["max_model_len"] == 2560 + 512 and rec.engine["seed"] == 1234 + 3
    assert len(rec.calls) == 1                             # all 5 rows in one generate call (rows_per_call 128)
    rows = [3, 51, 99, 147, 195]
    assert [kw for _, kw in rec.calls[0]] == [dict(temperature=1.0, top_p=0.95, top_k=20, max_tokens=512,
                                                   seed=i * 1000 + j) for i in rows for j in range(4)]
    assert [ids for ids, _ in rec.calls[0]] == [_fake_prompts(None, None, i)[0] for i in rows for _ in range(4)]
    assert all(r["kl_tokens"] == 512 and max(r["lens"]) <= 512 for r in _lines(b))


def test_kl_record_and_eligibility():
    import torch
    from opse.common.divergence import per_token
    from opse.select.score_kl import make_scorer
    with tempfile.TemporaryDirectory() as td:
        rec, b = _run_tiny(td, ["--kl_tokens", "6"])
    lines = _lines(b)
    assert [r["row"] for r in lines] == [3, 51, 99, 147, 195]
    model = _fake_hf_model().from_pretrained("m")
    old_tensor = torch.tensor
    torch.tensor = lambda *a, device=None, **k: old_tensor(*a, **k)
    try:
        kl_one = make_scorer(model, 16, 3)
        outs = {kw["seed"]: _fake_output(ids, kw).outputs[0] for ids, kw in rec.calls[0]}
        n_cut = n_eos_scored = 0
        for r in lines:
            assert r["kl_tokens"] == 6
            sp, tp = _fake_prompts(None, None, r["row"])
            ys = [outs[r["row"] * 1000 + j] for j in range(4)]
            assert r["lens"] == [len(o.token_ids) for o in ys] and max(r["lens"]) <= 6
            assert r["n_trunc"] == sum(o.finish_reason == "length" for o in ys)
            vals = [kl_one(sp, tp, list(o.token_ids)) for o in ys if len(o.token_ids) >= 2]
            assert r["n_fin"] == len(vals)
            n_cut += sum(o.finish_reason == "length" for o in ys)
            n_eos_scored += sum(o.finish_reason == "stop" and len(o.token_ids) >= 2 for o in ys)
            if vals:
                assert list(r) == FIELDS + ["kl", "kl_each"]
                assert r["kl_each"] == vals and r["kl"] == sum(vals) / len(vals)
                # sample KL = mean_t delta_t over the sample's tokens, without omega
                y = list(ys[[len(o.token_ids) >= 2 for o in ys].index(True)].token_ids)
                with torch.inference_mode():
                    hs = model.model(input_ids=torch.tensor([sp + y])).last_hidden_state[0, len(sp) - 1:-1]
                    ht = model.model(input_ids=torch.tensor([tp + y])).last_hidden_state[0, len(tp) - 1:-1]
                    D, _ = per_token(model.lm_head(hs), model.lm_head(ht), 16)
                assert abs(float(D.mean()) - vals[0]) < 1e-6
            else:
                assert list(r) == FIELDS
        assert n_cut and n_eos_scored                      # samples cut at K and ended by EOS were both scored
        assert any(n < 2 for r in lines for n in r["lens"])
    finally:
        torch.tensor = old_tensor


def test_full_responses_need_finished_samples():
    with tempfile.TemporaryDirectory() as td:
        rec, b = _run_tiny(td, FULL + ["--max_s", str(MAX_S)])
    assert rec.engine["max_model_len"] == 2560 + MAX_S
    assert len(rec.calls) == 1 and {kw["max_tokens"] for _, kw in rec.calls[0]} == {MAX_S}
    outs = {kw["seed"]: _fake_output(ids, kw).outputs[0] for ids, kw in rec.calls[0]}
    for r in _lines(b):
        assert r["kl_tokens"] == 0
        ys = [outs[r["row"] * 1000 + j] for j in range(4)]
        assert r["n_fin"] == sum(o.finish_reason == "stop" and len(o.token_ids) >= 2 for o in ys)
        assert r["n_trunc"] == sum(o.finish_reason == "length" for o in ys)


def test_resume_cut_line():
    with tempfile.TemporaryDirectory() as td:
        _, fresh = _run_tiny(td, out="a")
        lines = fresh.decode().splitlines(keepends=True)
        seed = lines[0] + lines[1][:20]
        rec, b = _run_tiny(td, seed_lines=seed, out="b")
    assert b.decode() == seed + "\n" + "".join(lines[1:])     # the cut line is ended, its row redone
    assert [kw["seed"] // 1000 for _, kw in rec.calls[0]] == [r for r in (51, 99, 147, 195) for _ in range(4)]


def _refused(td, extra, seed, out, expect):
    try:
        _run_tiny(td, extra, seed_lines=seed, out=out)
    except SystemExit as e:
        assert expect in str(e), str(e)
    else:
        raise AssertionError("a shard of another kl_tokens was resumed")
    with open(os.path.join(td, out, "shard3.jsonl")) as f:
        assert f.read() == seed                            # untouched


def test_resume_refuses_other_kl_tokens():
    with tempfile.TemporaryDirectory() as td:
        _, full = _run_tiny(td, FULL + ["--max_s", str(MAX_S), "--rows_per_call", "2"], out="a")
        seed = full.decode().splitlines(keepends=True)[0]
        _refused(td, [], seed, "b", "kl_tokens [0], this run uses 512")
        _refused(td, ["--kl_tokens", "8"], seed, "c", "kl_tokens [0], this run uses 8")
        _, short = _run_tiny(td, out="d")
        seed = short.decode().splitlines(keepends=True)[0]
        _refused(td, FULL, seed, "e", "kl_tokens [512], this run uses 0")
        _refused(td, [], json.dumps(dict(row=3, n_fin=0, n_trunc=0, lens=[])) + "\n", "f", "kl_tokens [None]")


def test_args_and_defaults():
    from opse.select.score_kl import parse_args
    base = ["--data", "x", "--out", "y", "--shard", "0", "--nshards", "48"]
    a = parse_args(base)
    assert (a.kl_tokens, a.rows_per_call, a.max_s, a.k_s, a.topk) == (512, 128, 16384, 4, 16)
    assert parse_args(base + FULL).rows_per_call == 24
    assert parse_args(base + ["--kl_tokens", "2", "--rows_per_call", "7"]).rows_per_call == 7
    for bad in ("1", "-3"):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                parse_args(base + ["--kl_tokens", bad])
            except SystemExit:
                continue
        raise AssertionError(f"--kl_tokens {bad} accepted")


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
