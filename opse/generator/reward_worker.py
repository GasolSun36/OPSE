"""veRL reward worker of the generator RL: the "opsdcons" reward computed with ONE frozen copy of the base model.

veRL's actor here is the generator G (Qwen3-4B-Instruct-2507), which writes <problem>q</problem><hint>h</hint>.
Scoring one output is a multi-stage pipeline (sample answers, cluster them, teacher-force rollouts), which does not fit
a plain reward model but fits a worker: reward_model.enable_resource_pool gives this worker its own GPUs, and
opse.generator.main swaps it in for veRL's RewardModelWorker inside the TaskRunner actor.

Per row (pure logic and the full formula in opse.generator.opsdcons):
  1. gate 1 on the decoded text (format, problem hygiene, hint length, hint must not state the answer)
  2. the frozen model samples GENRL_ROLLS answers as the STUDENT (benchmark prompt, problem only) and GENRL_ROLLS as
     the TEACHER (E2-OPSD reference-solution prompt with the hint), all through one vLLM engine per rank
  3. finish / consistency / same-answer gates on the majority answers
  4. R_raw = A2D on the student's own rollouts: student logits under the student prompt vs teacher logits (same model)
     under the hinted prompt, teacher-forced with the HF copy of the model
  5. R = R_raw * (1 - share) * (1 - nov) (within-batch diversity, cross-step novelty; Qwen3-Embedding-4B)
R is returned as veRL token-level `rm_scores` with the scalar on the last valid response token (GRPO sums the token
rewards over the sequence, so one position carries the whole outcome reward).

Settings reach the Ray actors through the environment (the job exports them before `ray start`), see
configs/generator_rl.env. Only the hN recipe's reward is implemented; the worker refuses the pruned modes of the
original code (GENRL_REWARD other than opsdcons, the HF solver engine, CONS_FIN=0, CONS_FORM=agree, prompt templates
other than e2opsd, non-embedding diversity, and the reward ablation, hint-rule and student-prompt switches).

Per-rank diagnostics: GENRL_DUMP=<path> appends one JSON line per row to <path>.r<rank> and one metrics line per step
to <path>.metrics.r<rank>.
"""
import json
import os
import time
from collections import Counter

# Set BEFORE the first CUDA allocation in this process. The reward worker runs in its own processes and its vLLM engine
# tolerates expandable segments, while the generator's rollout engine must not see this setting (vLLM's CuMemAllocator
# asserts against it), so it is set here and not job-wide. Needed because scoring alternates variable-length generation
# KV with variable-length [L, vocab] logit tensors, which fragments the allocator.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
from verl import DataProto  # noqa: E402
from verl.single_controller.base import Worker  # noqa: E402
from verl.single_controller.base.decorator import Dispatch, register  # noqa: E402
from verl.utils.device import get_device_id  # noqa: E402

from opse.common import answers as ANS   # noqa: E402
from opse.common import qh_format as QH   # noqa: E402
from opse.common.divergence import per_token   # noqa: E402
from opse.common.text import strip_thinking   # noqa: E402
from opse.generator import opsdcons as OC   # noqa: E402

# Settings of the original worker that this package fixes to the hN value: (env, the only accepted value).
_FIXED = (("GENRL_REWARD", "opsdcons"), ("GENRL_SOLVE_ENGINE", "vllm"), ("GENRL_CONS_FIN", "1"),
          ("GENRL_CONS_FORM", "user"), ("GENRL_CONS_TMPL", "e2opsd"), ("GENRL_DIVMODE", "emb"),
          ("GENRL_CONS_A2D", "1"), ("GENRL_CONS_SAME", "1"), ("GENRL_CONS_NOGATE", "0"), ("GENRL_SAME_ONLY", "0"),
          ("GENRL_HINT_MODE", "noans"), ("GENRL_E2_STUDENT_FMT", "eval"))

# gate-1 reasons reported as metrics (every rank must return the SAME metric keys: veRL's DataProto.concat asserts on
# the meta_info key sets)
_GATE_KEYS = ("gen_trunc", "parse", "q_len", "q_think", "hint_len", "q_proof", "q_multi", "hint_leak")
# per-row fields written to the dump, in this order
_DUMP_KEYS = ("R", "R_raw", "why", "share", "nov", "cT", "cS", "cS_max", "aT", "t_tie", "aT_is_hint", "s_trunc",
              "t_trunc", "htok", "hint_boxed", "cons_raw", "same", "a2d", "delta", "omega", "nS_fin", "nT_fin")


def _env(key, default):
    return os.environ.get(key, str(default))


def check_fixed_env(env=None):
    """Raise if the environment asks for a reward variant that was pruned from this package."""
    env = os.environ if env is None else env
    bad = [f"{k}={env[k]!r} (only {v!r})" for k, v in _FIXED if k in env and env[k] != v]
    if bad:
        raise ValueError("unsupported reward settings: " + ", ".join(bad))


class GenRewardWorker(Worker):
    """Reward worker of the generator RL (see the module docstring). Defaults are the hN recipe's values."""

    def __init__(self, config):
        Worker.__init__(self)
        self.config = config
        check_fixed_env()
        self.solver_path = os.environ["GENRL_SOLVER"]            # the frozen model: student and teacher
        self.rolls = int(_env("GENRL_ROLLS", 10))                # answer samples per side
        self.temp = float(_env("GENRL_TEMP", 1.0))
        self.top_p = float(_env("GENRL_TOPP", 0.95))
        self.sample_topk = int(_env("GENRL_SAMPLE_TOPK", 20) or 0)
        self.max_new = int(_env("GENRL_MAXNEW", 8192))           # student sample budget
        self.cons_tmaxnew = int(_env("GENRL_CONS_TMAXNEW", self.max_new))   # teacher sample budget
        self.hint_min = int(_env("GENRL_HINT_MIN", 16))
        self.hint_max = int(_env("GENRL_HINT_MAX", 1536))
        self.topk = int(_env("GENRL_TOPK", 16))                  # A2D top-k
        self.chunk = int(_env("GENRL_CHUNK", 128))               # positions per divergence chunk (memory only)
        self.a2d_rolls = int(_env("GENRL_A2D_ROLLS", 4))
        self.maxtrunc = OC.maxtrunc_from_env()
        self.div_pen = float(_env("GENRL_DIVPEN", 1.0))
        self.div_thresh = float(_env("GENRL_DIVTHRESH", 0.1))
        self.div_group = int(_env("GENRL_DIV_GROUP", 8))         # 0 = the whole rank batch
        # DIVPEN=0 with DIV_DIAG=1 still computes share / mean_cos for the logs (the multiplier is then exactly 1)
        self.div_diag = _env("GENRL_DIV_DIAG", 1) == "1"
        self.novelty = OC.NoveltyMemory(int(_env("GENRL_NOV_MEM", 256)), float(_env("GENRL_NOV_TAU", 0.9)))
        self.grade_timeout = float(_env("GENRL_GRADE_TIMEOUT", 10))
        self.dump_path = os.environ.get("GENRL_DUMP", "")
        self.step = 0

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from opse.common import embedding
        from opse.generator.solver_engine import VLLMSolver
        dev = get_device_id()
        self.tok = AutoTokenizer.from_pretrained(self.solver_path, trust_remote_code=True)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        # vLLM first, so it profiles an otherwise empty card. Its context: the longest sample budget plus the prompt
        # (problem <= GENRL_RESP generator tokens, hint, template); GENRL_VLLM_MAXLEN overrides.
        self._vsolver = VLLMSolver(
            self.solver_path, self.tok,
            max_model_len=int(_env("GENRL_VLLM_MAXLEN", 0)) or (self.max_new + int(_env("GENRL_RESP", 3072)) + 1024),
            temp=self.temp, top_p=self.top_p, sample_topk=self.sample_topk, rank=getattr(self, "rank", 0))
        # HF copy for teacher forcing (A2D); student and teacher are this one frozen model with different prompts
        self.solver = AutoModelForCausalLM.from_pretrained(
            self.solver_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
        for p in self.solver.parameters():
            p.requires_grad_(False)
        self._grader = ANS.Grader(timeout=self.grade_timeout)
        self._grader._pool()        # start the spawn pool and its self-test now: fail here, not mid-run
        embedding._load()
        self._emb = embedding
        print(f"[genrm] solver={self.solver_path} rolls={self.rolls} temp={self.temp} top_p={self.top_p} "
              f"top_k={self.sample_topk} max_new={self.max_new}/{self.cons_tmaxnew} maxtrunc={self.maxtrunc} "
              f"div_pen={self.div_pen} thr={self.div_thresh} group={self.div_group} nov_mem={self.novelty.size} "
              f"alloc_conf={os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}", flush=True)

    # ------------------------------------------------------------------ model calls
    def _eos_ids(self):
        e = getattr(getattr(self.solver, "generation_config", None), "eos_token_id", None)
        e = e if isinstance(e, (list, tuple)) else ([e] if e is not None else [])
        return set(e) | {self.tok.eos_token_id}

    @torch.no_grad()
    def _tf_logits(self, prompt, y):
        """Logits predicting y[0..L-1] after the rendered `prompt` (tokenised without special tokens), one forward
        that keeps only the L + 1 last positions."""
        dev = get_device_id()
        p = self.tok(prompt, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([p + list(y)], device=dev)
        lg = self.solver(ids, logits_to_keep=len(y) + 1).logits[0]
        return lg[:len(y)]

    @torch.no_grad()
    def _a2d_one(self, sprompt, tprompt, ids):
        """(mean_t delta_t * omega_t, mean delta, mean omega) of one student rollout."""
        ls, lt = self._tf_logits(sprompt, ids), self._tf_logits(tprompt, ids)
        Ds, Cs = [], []
        for a in range(0, ls.shape[0], self.chunk):
            D, C = per_token(ls[a:a + self.chunk], lt[a:a + self.chunk], topk=self.topk)
            Ds.append(D)
            Cs.append(C)
        del ls, lt
        D, C = torch.cat(Ds), torch.cat(Cs)
        return float((D * C).mean()), float(D.mean()), float(C.mean())

    def _answers(self, samples):
        """Extracted answer per (ids, truncated) sample; None for a truncated one."""
        return [None if tr else ANS.extract(self.tok.decode(ids, skip_special_tokens=True)) for ids, tr in samples]

    # ------------------------------------------------------------------ reward
    def _score(self, data):
        t0 = time.time()
        resp = data.batch["responses"]
        attn = data.batch["attention_mask"]
        rlen = resp.shape[1]
        resp_mask = attn[:, -rlen:]
        B = resp.shape[0]
        n = self.rolls
        lens = [int(resp_mask[i].sum()) for i in range(B)]
        eos_ids = self._eos_ids()

        def count_tokens(h):
            return len(self.tok(h, add_special_tokens=False)["input_ids"])

        # 1. gate 1
        rows = []
        for i in range(B):
            raw = strip_thinking(self.tok.decode(resp[i][:lens[i]], skip_special_tokens=True)).strip()
            gtr = OC.gen_truncated(lens[i], rlen, int(resp[i][lens[i] - 1]) if lens[i] else -1, eos_ids)
            q, h, htok, why = OC.first_gate(raw, gtr, count_tokens, self.hint_min, self.hint_max)
            row = {"raw": raw, "q": q, "h": h, "why": why, "R_raw": 0.0}
            if htok is not None:
                row["htok"] = htok
            rows.append(row)
        valid = [i for i, r in enumerate(rows) if r["why"] is None]

        # 2. answer samples: student and teacher prompts in one vLLM call when their budgets agree
        if valid:
            sp = [QH.e2_student_prompt(self.tok, rows[i]["q"]) for i in valid]
            tp = [QH.e2_teacher_prompt(self.tok, rows[i]["q"], rows[i]["h"]) for i in valid]
            if self.cons_tmaxnew == self.max_new:
                g = self._vsolver.generate(sp + tp, n, self.max_new)
                gs, gt = g[:len(valid)], g[len(valid):]
            else:
                gs = self._vsolver.generate(sp, n, self.max_new)
                gt = self._vsolver.generate(tp, n, self.cons_tmaxnew)
        t_gen = time.time() - t0

        # 3-4. gates on the majority answers, then A2D
        for k, i in enumerate(valid):
            r = rows[i]
            st = OC.answer_stats(self._answers(gs[k]), self._answers(gt[k]), self._grader.equiv)
            nS = n - sum(tr for _, tr in gs[k])
            nT = n - sum(tr for _, tr in gt[k])
            d = OC.decide(st["cT"], st["cS"], st["cS_max"], nS, nT, n, self.maxtrunc)
            r_raw = d.r_raw
            if d.score_a2d:
                per = [self._a2d_one(sp[k], tp[k], ids) for ids in OC.a2d_rollouts(gs[k], self.a2d_rolls)]
                if per:
                    r_raw = sum(p[0] for p in per) / len(per)
                    r.update(a2d=r_raw, delta=sum(p[1] for p in per) / len(per),
                             omega=sum(p[2] for p in per) / len(per))
            r.update(R_raw=r_raw, cons_raw=d.cons, same=d.same, nS_fin=nS, nT_fin=nT, cT=st["cT"], cS=st["cS"],
                     cS_max=st["cS_max"], aT=st["aT"], t_tie=st["t_tie"],
                     s_trunc=sum(tr for _, tr in gs[k]) / n, t_trunc=sum(tr for _, tr in gt[k]) / n,
                     hint_boxed=int("\\boxed" in r["h"]))
            if st["aT"] is not None:
                hb = ANS.extract(r["h"])
                r["aT_is_hint"] = int(hb is not None and self._grader.equiv(st["aT"], hb))
        torch.cuda.empty_cache()
        t_grade = time.time() - t0 - t_gen

        # 5. diversity share (on the problem text; raw text for gate-1 failures) and cross-step novelty
        texts = [r["q"] if r["q"] else r["raw"] for r in rows]
        share, cos = [0.0] * B, []
        if self.div_pen > 0 or self.div_diag:
            share, cos = OC.group_shares(texts, self.div_group or B, self.div_thresh, self._emb)
        nov = [0.0] * B
        if self.novelty.size > 0:
            vi = [i for i, r in enumerate(rows) if r["why"] is None]
            if vi:
                for i, x in zip(vi, self.novelty.update(self._emb.embed([rows[i]["q"] for i in vi]))):
                    nov[i] = x
        scores = torch.zeros_like(resp, dtype=torch.float32)
        for i, r in enumerate(rows):
            R = OC.final_reward(r["why"], r["R_raw"], share[i], nov[i], self.div_pen)
            r["R"], r["share"], r["nov"] = R, share[i], nov[i]
            if lens[i] > 0:
                scores[i, lens[i] - 1] = R

        met = self._metrics(rows, share, cos, t_gen, t_grade)
        self.step += 1
        if self.dump_path:
            self._dump(rows, met)
        return DataProto.from_dict(tensors={"rm_scores": scores}, meta_info={"metrics": met})

    def _metrics(self, rows, share, cos, t_gen, t_grade):
        B = len(rows)
        ok = [r for r in rows if r["why"] is None]

        def mean(k, rs=ok):
            return sum(r[k] for r in rs if k in r) / max(sum(1 for r in rs if k in r), 1)
        why = Counter(r["why"] for r in rows if r["why"])
        return {"genrm/R_raw": mean("R_raw"), "genrm/reward_mean": sum(r["R"] for r in rows) / max(B, 1),
                "genrm/novelty_pen": mean("nov"),
                "genrm/valid_frac": len(ok) / max(B, 1),
                "genrm/pass_frac": sum(1 for r in ok if r["R_raw"] > 0) / max(B, 1),
                "genrm/cT": mean("cT"), "genrm/cS": mean("cS"), "genrm/cS_max": mean("cS_max"),
                "genrm/t_tie": mean("t_tie"), "genrm/aT_is_hint": mean("aT_is_hint"),
                "genrm/s_trunc": mean("s_trunc"), "genrm/t_trunc": mean("t_trunc"),
                "genrm/hint_tok": mean("htok", [r for r in rows if "htok" in r]),
                "genrm/hint_boxed_frac": mean("hint_boxed"), "genrm/cluster_share": sum(share) / max(B, 1),
                "genrm/mean_cos": sum(cos) / len(cos) if cos else -1.0, "genrm/t_gen": t_gen,
                "genrm/t_grade": t_grade, "genrm/grade_timeouts": float(self._grader.n_timeouts),
                "genrm/cons_raw": mean("cons_raw"),
                "genrm/cons_pass": sum(1 for r in ok if r.get("cons_raw", 0) > 0) / max(B, 1),
                "genrm/a2d": mean("a2d"), "genrm/delta": mean("delta"), "genrm/omega": mean("omega"),
                "genrm/same": mean("same"), "genrm/s_fin": mean("nS_fin"), "genrm/t_fin": mean("nT_fin"),
                **{f"genrm/gate_{k}": why.get(k, 0) / max(B, 1) for k in _GATE_KEYS}}

    def _dump(self, rows, met):
        try:
            with open(f"{self.dump_path}.r{self.rank}", "a") as fh:
                for r in rows:
                    fh.write(json.dumps({"step": self.step, "rank": self.rank, "problem": r["q"] or r["raw"],
                                         "hint": r["h"], **{k: r[k] for k in _DUMP_KEYS if k in r}},
                                        ensure_ascii=False) + "\n")
            with open(f"{self.dump_path}.metrics.r{self.rank}", "a") as fh:
                fh.write(json.dumps({"step": self.step, **met}) + "\n")
        except Exception as e:
            print(f"[genrm] dump failed: {e}", flush=True)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_rm_score(self, data: DataProto, **kwargs):
        return self._score(data)
