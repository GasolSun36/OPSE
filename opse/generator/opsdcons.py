"""Pure logic of the generator reward "opsdcons" (no model, no GPU): gates, answer statistics, the consistency / same-
answer decision, the anti-collapse terms and the final combination. opse.generator.reward_worker calls these in
this order for every generated <problem>/<hint>:

  1. first_gate      generator output cut by the length budget ('gen_trunc'), malformed ('parse'), problem gates
                     ('q_len' 'q_think' 'q_proof' 'q_multi'), hint length in tokens ('hint_len'), hint answer rule
                     ('hint_leak'). A row that fails gets R = 0 and is not sampled.
  2. answer_stats    from n student answers (problem only) and n teacher answers (problem + hint), each None when the
                     sample was truncated: cT = size of the teacher's largest answer cluster, aT = its answer (ties:
                     the one the student reproduces most), cS = student samples equivalent to aT, cS_max = size of the
                     student's largest cluster.
  3. decide          finish gate: both sides have >= (1 - maxtrunc) * n finished samples (n_S, n_T).
                     consistency gate: cS_max >= 2 and cT / n_T > cS_max / n_S (the hinted teacher is more consistent
                     than the student; shares of finished samples). cons = cT / n_T - cS_max / n_S.
                     same-answer gate: cS >= 1 and cS == cS_max (the teacher's majority answer is the student's
                     majority answer: the hint sharpens what the student already believes).
                     Then R_raw = A2D (computed by the worker, see below) when all three gates passed, else 0.
  4. final_reward    R = R_raw * max(0, 1 - div_pen * share) * (1 - nov)

A2D (scored by the worker on the first GENRL_A2D_ROLLS finished student rollouts with >= 10 tokens) = mean over
rollouts of mean_t delta_t * omega_t (opse.common.divergence.per_token, top-16), student logits under the student
prompt, teacher logits (same frozen model) under the hinted teacher prompt.

Only the full reward of the paper (the hN recipe) is implemented. GENRL_CONS_MAXTRUNC sets the finish gate's maximum
truncated share per side (default 0.2).

Anti-collapse terms (see the worker for the embedding calls):
  share  within-batch diversity: average-linkage clusters of the PROBLEM texts (cosine distance 0.1), formed within
         consecutive groups of GENRL_DIV_GROUP rows of the rank's batch; share = the row's cluster size / group size.
         NOTE: veRL's balance_batch reorders the 64-row batch by sequence length before the reward is computed, so a
         group of 8 rows is a length-interleaved mix of samples of different train rows (GRPO groups), not the 8
         samples of one row. Rows that failed gate 1 are clustered too (on their raw text).
  nov    cross-step novelty: each reward rank remembers the embeddings of its last GENRL_NOV_MEM gate-1-valid
         problems; nov = fraction of that memory with cosine >= GENRL_NOV_TAU to this problem. The memory (and the
         worker's step counter in the dump) lives in process memory and is reset when a run is resumed.
"""
import os
from dataclasses import dataclass

import numpy as np

from opse.common import qh_format as QH
from opse.common.answers import clusters


def maxtrunc_from_env(env=None):
    """GENRL_CONS_MAXTRUNC: the finish gate's maximum truncated share per side (default 0.2)."""
    env = os.environ if env is None else env
    return float(env.get("GENRL_CONS_MAXTRUNC", "0.2"))


def gen_truncated(n_i, rlen, last_id, eos_ids):
    """Was the GENERATOR's output cut by the response budget?

    veRL's response mask ends at the actor's first stop id (inclusive), so n_i < rlen already proves the output
    stopped on its own; a full-length response is cut unless its very last token is a stop id."""
    return n_i >= rlen and last_id not in eos_ids


def first_gate(raw, gen_trunc, count_tokens, hint_min=16, hint_max=1536):
    """Gate 1 of one generated text. Returns (problem, hint, hint_tokens, why); why is None when the row passes.
    problem / hint are None and hint_tokens is absent (None) for 'gen_trunc' / 'parse'."""
    if gen_trunc:
        return None, None, None, "gen_trunc"
    q, h = QH.parse_qh(raw)
    if q is None:
        return None, None, None, "parse"
    htok = count_tokens(h)
    why = QH.problem_gate(q) or QH.hint_gate(htok, hint_min, hint_max) or QH.hint_answer_gate(h)
    return q, h, htok, why


def answer_stats(sa, ta, equiv):
    """Majority-answer statistics of one question (see the module docstring, step 2).

    sa / ta: student / teacher answers (None for a truncated or unboxed sample). equiv(a, b) -> bool."""
    s_cl, t_cl = clusters(sa, equiv), clusters(ta, equiv)
    cT = max((c for _, c in t_cl), default=0)

    def cnt(a):
        return sum(1 for x in sa if x is not None and equiv(x, a))
    # ties for the teacher's top cluster: the answer the student reproduces most (most favourable to the gate)
    tops = [a for a, c in t_cl if c == cT]
    aT = max(tops, key=cnt) if tops else None
    cS = cnt(aT) if aT is not None else 0
    cS_max = max((c for _, c in s_cl), default=0)
    return {"cT": cT, "cS": cS, "cS_max": cS_max, "aT": aT, "t_tie": int(len(tops) > 1)}


@dataclass(frozen=True)
class Decision:
    ok: bool          # the finish, consistency and same-answer gates all passed
    cons: float       # consistency margin cT/n_T - cS_max/n_S (0 when the gates failed)
    same: int         # 1[cS >= 1 and cS == cS_max]
    r_raw: float      # 0.0; the worker sets R_raw = mean A2D when score_a2d (0 without usable rollouts)
    score_a2d: bool   # compute A2D for this row


def decide(cT, cS, cS_max, nS, nT, n, maxtrunc=0.2):
    """Gates 3 of one question: nS / nT = finished student / teacher samples out of n each."""
    need = max(1, (1 - maxtrunc) * n - 1e-9)
    fin_ok = nS >= need and nT >= need
    aS = cS_max / max(nS, 1)
    ok = fin_ok and cS_max >= 2 and cT / max(nT, 1) > aS
    cons = max(cT / max(nT, 1) - aS, 0.0) if ok else 0.0
    same = int(cS >= 1 and cS == cS_max)
    if not same:
        ok, cons = False, 0.0
    return Decision(ok=bool(ok), cons=cons, same=same, r_raw=0.0, score_a2d=bool(ok and cons > 0))


def a2d_rollouts(student_samples, k):
    """Token ids of the first k finished student rollouts with >= 10 tokens (the A2D scoring set)."""
    return [ids for ids, tr in student_samples if not tr and len(ids) >= 10][:k]


def final_reward(why, r_raw, share, nov, div_pen):
    """R of one row: 0 if gate 1 failed, else R_raw * max(0, 1 - div_pen * share) * (1 - nov)."""
    return 0.0 if why else r_raw * max(0.0, 1.0 - div_pen * share) * (1.0 - nov)


def group_shares(texts, group, threshold, emb):
    """(share per text, mean off-diagonal cosine per group) over consecutive groups of `group` texts.
    emb: a module with cluster_share_emb(texts, threshold) and embed(texts) (opse.common.embedding)."""
    share, cos = [], []
    for a in range(0, len(texts), group):
        sub = texts[a:a + group]
        share += emb.cluster_share_emb(sub, threshold)
        if len(sub) > 1:
            E = emb.embed(sub)
            C = E @ E.T
            cos.append(float(C[~np.eye(len(sub), dtype=bool)].mean()))
    return share, cos


class NoveltyMemory:
    """Embeddings of the last `size` gate-1-valid problems of this reward rank (process memory: reset on resume)."""

    def __init__(self, size, tau):
        self.size, self.tau = int(size), float(tau)
        self.bank = None

    def update(self, E):
        """nov for each row of E (unit vectors [m, d]) against the memory BEFORE this batch, then append E."""
        nov = [0.0] * len(E)
        if self.bank is not None and len(self.bank):
            sim = (E @ self.bank.T) >= self.tau
            nov = [float(sim[k].mean()) for k in range(len(E))]
        self.bank = E if self.bank is None else np.concatenate([self.bank, E])[-self.size:]
        return nov
