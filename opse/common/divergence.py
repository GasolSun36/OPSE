"""Per-token divergence between a student and a teacher next-token distribution.

Used by the generator reward (opse.generator.reward_worker: Ask-to-Distill's A2D) and by the selection
(opse.select.score_kl: KL). For one response scored under the student prompt (logits ls) and under the teacher
prompt (logits lt), at every position t:

    U_t     = top_k(p_S) ∪ top_k(p_T)                     (k = 16 by default)
    delta_t = KL(p~_T || p~_S)                            p~ = p restricted to U_t and renormalised
    omega_t = sum_{v in top_k(p_S)} p_T(v)                raw teacher mass on the student's top-k
    A2D     = mean_t delta_t * omega_t                    generator reward (then averaged over responses)
    KL      = mean_t delta_t                              selection (then averaged over responses)
"""
import torch


def per_token(ls, lt, topk=16):
    """(delta_t, omega_t) for raw logits ls, lt of shape [n, V] (float tensors on any device).

    Both sides are cut to the common vocabulary length before the softmax (models of one family may pad their output
    head differently; the extra rows are ids the tokenizer never emits)."""
    V = min(ls.shape[-1], lt.shape[-1])
    ls, lt = ls[..., :V], lt[..., :V]
    ps = torch.log_softmax(ls.float(), -1).exp()
    pt = torch.log_softmax(lt.float(), -1).exp()
    A = ps.topk(topk, -1).indices
    B = pt.topk(topk, -1).indices
    C = pt.gather(1, A).sum(-1)                      # omega: raw teacher mass on the student's top-k
    mask = torch.zeros_like(ps, dtype=torch.bool)
    mask.scatter_(1, A, True)
    mask.scatter_(1, B, True)
    psU = torch.where(mask, ps, torch.zeros_like(ps))
    ptU = torch.where(mask, pt, torch.zeros_like(pt))
    psU = psU / psU.sum(-1, keepdim=True).clamp_min(1e-12)
    ptU = ptU / ptU.sum(-1, keepdim=True).clamp_min(1e-12)
    term = ptU * (ptU.clamp_min(1e-12).log() - psU.clamp_min(1e-12).log())
    D = torch.where(mask, term, torch.zeros_like(term)).sum(-1)
    return D, C
