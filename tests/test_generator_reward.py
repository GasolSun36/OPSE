"""The generator reward: opse.generator.{opsdcons,reward_worker} vs the original genrm_worker.py (opsdcons path).

  test_dump_replay       the hN reward dump (2000 rows of the original run, not included; HN_REWARD_DUMP_DIR): every row's R_raw / cons / same / R is
                         reproduced from its stored fields by opsdcons.decide + final_reward (gates -> R)
  test_worker_equivalence  end to end on the CPU: the ORIGINAL GenRewardWorker._opsdcons_score and the new
                         GenRewardWorker._score run on the same veRL batches (real tokenizer; generator outputs built
                         from the hN bank with gate-failing variants) with the same fakes for the parts that need a GPU
                         (vLLM sampler, the HF model's logits, the embedding model) and real answer graders. rm_scores,
                         per-step metrics (except timings, and the new genrm/gate_hint_leak, which the original did not
                         log and which is checked against the dump) and the per-row dumps must be identical, step after
                         step (the novelty memory carries over), for the hN reward (the only one implemented), also
                         with split student / teacher budgets.
  test_fixed_env         the worker refuses the pruned reward variants
"""
import hashlib
import json
import os
import random
import tempfile
from types import SimpleNamespace

import torch

from _gen_helpers import bank_rows, dump_rows, old_module, run_tests, tokenizer

from opse.generator import opsdcons as OC

def test_dump_replay():
    rows = dump_rows()
    assert OC.maxtrunc_from_env({}) == 0.2                 # the default is the hN value
    n_pass = n_a2d_missing = 0
    for r in rows:
        if r["why"] is not None:
            assert r["R"] == 0.0 and r["R_raw"] == 0.0
            continue
        d = OC.decide(r["cT"], r["cS"], r["cS_max"], r["nS_fin"], r["nT_fin"], 10, 0.2)
        assert d.cons == r["cons_raw"] and d.same == r["same"], r
        if "a2d" in r:
            assert d.score_a2d and r["R_raw"] == r["a2d"], r
        else:
            assert r["R_raw"] == 0.0
            n_a2d_missing += d.score_a2d
        assert OC.final_reward(None, r["R_raw"], r["share"], r["nov"], 1.0) == r["R"], r
        n_pass += r["R"] > 0
    assert len(rows) == 2000 and n_pass == 57 and n_a2d_missing == 0, (len(rows), n_pass, n_a2d_missing)


# ----------------------------------------------------------------------------------------------- fakes for the GPU
EOS_GEN = [151645, 151643]
ANSWERS = ["3", "3.0", "1/2", "0.5", "4", "\\frac{1}{2}", "no solution", "No real x", "7", "12", "x+1", "1+x"]


def _h(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:12], 16)


class FakeSolver:
    """Stands in for the vLLM engine: per prompt, deterministic samples (from a hash of the prompt) of a short
    solution ending in \\boxed{answer}, some truncated (no eos, no answer), some shorter than 10 tokens."""

    def __init__(self, tok):
        self.tok = tok
        self.calls = []

    def generate(self, prompts, rolls, max_new):
        self.calls.append((len(prompts), rolls, max_new))
        out = []
        for p in prompts:
            user = p.split("<|im_start|>user\n", 1)[-1]
            key = (user[len("Problem: "):] if user.startswith("Problem: ") else user)[:200]   # the problem text
            rq = random.Random(_h(key))
            maj = rq.choice(ANSWERS)
            teacher = "Reference Solution" in p
            r = random.Random(_h(p))
            p_maj = rq.uniform(0.6, 1.0) if teacher else rq.uniform(0.2, 0.7)
            if teacher and rq.random() < 0.25:
                maj = rq.choice(ANSWERS)
            p_tr = rq.choice([0.0, 0.0, 0.1, 0.3])
            split = teacher and rq.random() < 0.3     # teacher alternates two answers: ties for its top cluster
            alt = rq.choice(ANSWERS)
            per = []
            for j in range(rolls):
                if split:
                    a = maj if j % 2 else alt
                    per.append((self.tok("Thus \\boxed{%s}." % a, add_special_tokens=False)["input_ids"], False))
                    continue
                if r.random() < p_tr:
                    per.append((self.tok("long reasoning that never ends " * 3, add_special_tokens=False)
                                ["input_ids"], True))
                    continue
                a = maj if r.random() < p_maj else r.choice(ANSWERS)
                txt = "ok \\boxed{%s}" % a if r.random() < 0.05 else \
                    "We compute step %d carefully, so \\boxed{%s}." % (r.randrange(100), a)
                per.append((self.tok(txt, add_special_tokens=False)["input_ids"], False))
            out.append(per)
        return out


class FakeLM:
    """Stands in for the HF model: logits [1, keep, V] from a running mean of token embeddings (context dependent)."""

    def __init__(self, V=64, d=16):
        g = torch.Generator().manual_seed(0)
        self.table = torch.randn(1000, d, generator=g)
        self.W = torch.randn(d, V, generator=g) * 3
        self.generation_config = SimpleNamespace(eos_token_id=list(EOS_GEN))
        self.n_calls = 0

    def __call__(self, ids, logits_to_keep=0):
        self.n_calls += 1
        h = self.table[ids[0] % 1000]
        h = torch.cumsum(h, 0) / torch.arange(1, h.shape[0] + 1).view(-1, 1)
        lg = (h @ self.W)[-logits_to_keep:]
        return SimpleNamespace(logits=lg.unsqueeze(0).to(torch.bfloat16))


class _Batch(dict):
    def to(self, device):
        return self


class FakeEmbTok:
    """Words (hashed) -> ids, right padding, truncation; the fake embedding is then a bag of word vectors, so near
    duplicates have cosine ~1 and different problems clearly less."""

    def __call__(self, texts, padding=True, truncation=True, max_length=512, return_tensors="pt"):
        ids = [[_h(w.lower()) % 997 + 1 for w in t.split()][:max_length] or [1] for t in texts]
        L = max(len(x) for x in ids)
        mask = [[1] * len(x) + [0] * (L - len(x)) for x in ids]
        ids = [x + [0] * (L - len(x)) for x in ids]
        return _Batch(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask))


class FakeEmbModel:
    def __init__(self, d=64):
        self.table = torch.randn(1000, d, generator=torch.Generator().manual_seed(1))

    def __call__(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.table[input_ids].to(torch.bfloat16))


# ----------------------------------------------------------------------------------------------- batches
def _gen_texts(rnd, rows):
    """16 generator outputs: valid rows, repeats (diversity / novelty), and gate-1 failures of every kind."""
    out = []
    for _ in range(16):
        r = rnd.choice(rows)
        q, h = r["problem"], r["solution"]
        k = rnd.randrange(20)
        if k == 0:
            out.append(f"<problem>\n{q}\n</problem>\nfoo<hint>\n{h}\n</hint>")                 # parse
        elif k == 1:
            out.append(f"<problem>\nProve that {q}\n</problem>\n<hint>\n{h}\n</hint>")          # q_proof
        elif k == 2:
            out.append(f"<problem>\n{q}\n</problem>\n<hint>\n{h} The answer is 4.\n</hint>")    # hint_leak (noans)
        elif k == 3:
            out.append(f"<problem>\n{q}\n</problem>\n<hint>\nshort\n</hint>")                    # hint_len
        elif k == 4:
            out.append("<think>\nhmm\n</think>\n" + f"<problem>\n{q}\n</problem>\n<hint>\n{h}\n</hint>")
        elif k == 5:
            out.append(f"<problem>\n{q}\n</problem>\n<hint>\n{h}\n" + "padding words " * 1500 + "</hint>")  # gen_trunc
        elif k == 6:
            out.append(f"<problem>\n{q}\n</problem>\n<hint>\n{h} So \\boxed{{7}}\n</hint>")   # leak / ans-mode pass
        else:
            out.append(f"<problem>\n{q}\n</problem>\n<hint>\n{h}\n</hint>")
    return out


def _batch(tok, texts, rlen=2600):
    from verl import DataProto
    resp = torch.full((len(texts), rlen), tok.pad_token_id or 151643, dtype=torch.long)
    mask = torch.zeros((len(texts), 8 + rlen), dtype=torch.long)
    for i, t in enumerate(texts):
        ids = (tok(t, add_special_tokens=False)["input_ids"] + [151645])[:rlen]
        resp[i, :len(ids)] = torch.tensor(ids)
        mask[i, 8 + 0:8 + len(ids)] = 1
        mask[i, :8] = 1
    return DataProto.from_dict(tensors={"responses": resp, "attention_mask": mask})


# ----------------------------------------------------------------------------------------------- workers
def _hn_env(base, dump, tmaxnew="8192"):
    """The original hN block's environment (the new worker accepts these values of the pruned switches)."""
    return {"GENRL_REWARD": "opsdcons", "GENRL_SOLVE_ENGINE": "vllm", "GENRL_ROLLS": "10", "GENRL_TEMP": "1.0",
            "GENRL_TOPP": "0.95", "GENRL_SAMPLE_TOPK": "20", "GENRL_MAXNEW": "8192", "GENRL_CONS_TMAXNEW": tmaxnew,
            "GENRL_BASELINE_OVERRIDE": "1", "GENRL_DOMAIN": "math", "GENRL_QWEN3": "1", "GENRL_HINT_MIN": "16",
            "GENRL_HINT_MAX": "1536", "GENRL_CONS_TMPL": "e2opsd", "GENRL_CONS_FORM": "user", "GENRL_CONS_MIN_S": "2",
            "GENRL_CONS_MIN_T": "5", "GENRL_CONS_TTHINK": "0", "GENRL_DIVMODE": "emb", "GENRL_DIVTHRESH": "0.1",
            "GENRL_DIVPEN": "1.0", "GENRL_DIV_DIAG": "1", "GENRL_VLLM_UTIL": "0.5", "GENRL_NOV_MEM": "256",
            "GENRL_NOV_TAU": "0.9", "GENRL_SOLVER": base, "GENRL_GBASE": base, "GENRL_TEACHER": base,
            "GENRL_DREF": "1", "GENRL_RESP": "3072", "GENRL_DIV_GROUP": "8", "GENRL_CONS_FIN": "1",
            "GENRL_CONS_MAXTRUNC": "0.2", "GENRL_QGATE": "1", "GENRL_HINT_MODE": "noans",
            "GENRL_CONS_A2D": "1", "GENRL_CONS_SAME": "1", "GENRL_CONS_NOGATE": "0", "GENRL_SAME_ONLY": "0",
            "GENRL_E2_STUDENT_FMT": "eval", "GENRL_DUMP": dump}


class _Env:
    def __init__(self, env):
        self.env = env

    def __enter__(self):
        self.saved = {k: v for k, v in os.environ.items() if k.startswith("GENRL_")}
        for k in self.saved:
            del os.environ[k]
        os.environ.update(self.env)

    def __exit__(self, *a):
        for k in [k for k in os.environ if k.startswith("GENRL_")]:
            del os.environ[k]
        os.environ.update(self.saved)


def _setup(worker, tok, emb_mod, grader, rank):
    from verl.single_controller.base.worker import Worker  # noqa: F401
    worker._rank = rank
    worker.tok = tok
    worker._vsolver = FakeSolver(tok)
    worker.solver = worker.teacher = FakeLM()
    worker._grader = grader
    worker._emb = emb_mod


def _new_metrics(m, rows_of_step):
    """The new worker's metrics without genrm/gate_hint_leak (absent from the original), after checking it."""
    m = dict(m)
    leak = m.pop("genrm/gate_hint_leak")
    assert leak == sum(r["why"] == "hint_leak" for r in rows_of_step) / len(rows_of_step), leak
    return m


def _run_pair(tmaxnew="8192", steps=4, seed=0):
    import importlib

    from verl.single_controller.base import worker as W

    from opse.common import answers as ANS
    from opse.common import embedding as EMB
    from opse.common import qh_format as QH
    tok = tokenizer()
    base = tok.name_or_path
    tmp = tempfile.mkdtemp()
    d_old, d_new = os.path.join(tmp, "old.jsonl"), os.path.join(tmp, "new.jsonl")
    orig_init = W.Worker.__init__
    W.Worker.__init__ = lambda self, *a, **k: None          # no Ray / torch.distributed here
    try:
        with _Env(_hn_env(base, d_old, tmaxnew)):
            old_module("hint_format")                        # import-time GENRL_HINT_MODE / GENRL_QGATE
            old_emb = old_module("emb_diversity")
            old_rv = old_module("rzero_vote")
            old_gw = old_module("genrm_worker")
            importlib.reload(QH)
            ow = old_gw.GenRewardWorker(config=None)
        with _Env(_hn_env(base, d_new, tmaxnew)):
            from opse.generator import reward_worker as RW
            importlib.reload(QH)
            nw = RW.GenRewardWorker(config=None)
            fake_tok, fake_mdl = FakeEmbTok(), FakeEmbModel()
            old_emb._TOK, old_emb._MDL = fake_tok, fake_mdl
            EMB._TOK, EMB._MDL, EMB.DEVICE = fake_tok, fake_mdl, "cpu"
            g_old, g_new = old_rv.Grader(timeout=10), ANS.Grader(timeout=10)
            _setup(ow, tok, old_emb, g_old, rank=1)
            _setup(nw, tok, EMB, g_new, rank=1)
            rows = bank_rows(400)
            rnd = random.Random(seed)
            pool = rows[:40]                                  # small pool: repeats across steps feed the novelty term
            n_pos = 0
            for step in range(steps):
                data = _batch(tok, _gen_texts(rnd, pool))
                a = ow._opsdcons_score(data)
                b = nw.compute_rm_score(data)
                sa, sb = a.batch["rm_scores"], b.batch["rm_scores"]
                assert torch.equal(sa, sb), (step, sa.sum(-1), sb.sum(-1))
                rows_step = [json.loads(x) for x in open(d_new + ".r1")][-sb.shape[0]:]
                mb_all = _new_metrics(b.meta_info["metrics"], rows_step)
                ma = {k: v for k, v in a.meta_info["metrics"].items() if k not in ("genrm/t_gen", "genrm/t_grade")}
                mb = {k: v for k, v in mb_all.items() if k not in ("genrm/t_gen", "genrm/t_grade")}
                assert list(a.meta_info["metrics"]) == list(mb_all)
                assert ma == mb, (step, {k: (ma[k], mb[k]) for k in ma if ma[k] != mb[k]})
                n_pos += int((sb.sum(-1) > 0).sum())
            assert ow._vsolver.calls == nw._vsolver.calls
            assert ow.solver.n_calls == nw.solver.n_calls
            g_old.close()
            g_new.close()
        da = [json.loads(x) for x in open(d_old + ".r1")]
        db = [json.loads(x) for x in open(d_new + ".r1")]
        assert da == db and len(da) == 16 * steps
        assert open(d_old + ".r1").read() == open(d_new + ".r1").read()
        ma = [json.loads(x) for x in open(d_old + ".metrics.r1")]
        mb = [json.loads(x) for x in open(d_new + ".metrics.r1")]
        for x in mb:
            x.pop("genrm/gate_hint_leak")
        for x, y in zip(ma, mb):
            for k in ("genrm/t_gen", "genrm/t_grade"):
                x.pop(k), y.pop(k)
        assert ma == mb
        whys = {r["why"] for r in db}
        return n_pos, whys, db
    finally:
        W.Worker.__init__ = orig_init
        EMB._TOK = EMB._MDL = None
        EMB.DEVICE = "cuda"
        with _Env({"GENRL_HINT_MODE": "noans", "GENRL_QGATE": "1"}):
            importlib.reload(QH)


def test_worker_equivalence():
    n_pos, whys, rows = _run_pair(steps=5)
    assert n_pos > 0, "no row got a positive reward: the test exercises too little"
    assert {None, "parse", "q_proof", "hint_leak", "hint_len", "gen_trunc"} <= whys, whys
    assert any(r["nov"] > 0 for r in rows) and any(r["share"] > 0.125 for r in rows)
    assert any("a2d" in r for r in rows) and any(r.get("t_tie") for r in rows)
    _run_pair(tmaxnew="4096", steps=2, seed=3)


def test_fixed_env():
    from opse.generator.reward_worker import check_fixed_env
    check_fixed_env({"GENRL_REWARD": "opsdcons", "GENRL_CONS_FIN": "1", "GENRL_DIVMODE": "emb"})
    check_fixed_env({"GENRL_CONS_A2D": "1", "GENRL_CONS_SAME": "1", "GENRL_CONS_NOGATE": "0", "GENRL_SAME_ONLY": "0",
                     "GENRL_HINT_MODE": "noans", "GENRL_E2_STUDENT_FMT": "eval"})
    for k, v in (("GENRL_REWARD", "genrl"), ("GENRL_SOLVE_ENGINE", "hf"), ("GENRL_CONS_FIN", "0"),
                 ("GENRL_CONS_FORM", "agree"), ("GENRL_CONS_TMPL", "opsd"), ("GENRL_DIVMODE", "bleu"),
                 ("GENRL_CONS_A2D", "0"), ("GENRL_CONS_SAME", "0"), ("GENRL_CONS_NOGATE", "1"),
                 ("GENRL_SAME_ONLY", "1"), ("GENRL_HINT_MODE", "free"), ("GENRL_E2_STUDENT_FMT", "train")):
        try:
            check_fixed_env({k: v})
        except ValueError:
            continue
        raise AssertionError(f"{k}={v} accepted")


if __name__ == "__main__":
    run_tests(globals())
