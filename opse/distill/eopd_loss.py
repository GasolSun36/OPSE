# Adapted from E2-OPSD (https://github.com/orionfei/E2-OPSD), MIT License, see licenses/E2-OPSD-MIT.txt.
"""OPSD + EOPD: E2-OPSD's port of EOPD (entropy-gated forward KL) to the frozen self-teacher (stage 4,
DISTILL_METHOD=eopd).

Per response token t, with the student's sampled token y_t, its log-probs log pi(y_t) (current policy) and
log pi_old(y_t) (the rollout policy of this round, computed before the update), the frozen teacher's log-prob
log p_T(y_t) and the teacher's full-vocabulary entropy H_T(t) (all teacher terms detached):

  1. Sampled reverse KL as a clipped policy-gradient term (PPO surrogate):
         A_t   = log p_T(y_t) - log pi_old(y_t)                    (advantage, detached)
         r_t   = exp(log pi(y_t) - log pi_old(y_t))
         L_R,t = max(-A_t r_t, -A_t clip(r_t, 1 - eps_low, 1 + eps_high))      eps = 0.2 / 0.2 (actor clip_ratio_*)
  2. Forward KL on the teacher's top-k (k = top_k_distill = 16), renormalised over the k entries, against the student's
     log-probs at the same ids (not renormalised), only where the teacher is uncertain:
         q_t(v) = p_T(v) / sum_{u in topk} p_T(u)
         L_F,t  = 1[H_T(t) >= tau] sum_{v in topk} q_t(v) (log q_t(v) - log pi(v))          tau = 0.8
  3. loss = mean_t(L_R,t w_t) + alpha mean_t(L_F,t w_t)                                    alpha = 1.0
     (token means over the response mask; w_t = the rollout importance weights, 1 when absent).

There is no tail bucket and no per-entry clip. Everything is computed in float32. The veRL fork registers it as
policy loss ``eopd`` (third_party/verl_distill/verl/trainer/ppo/core_algos.py: compute_policy_loss_eopd), which
reads the config (tau, alpha, the actor's clip ratios, top_k_distill) and calls :func:`eopd_loss`. The teacher top-k
gather itself (teacher forward first, then the student's log-probs at the teacher's top-k ids) stays in the fork's
actor (dp_actor.py).

Every operation below is the same, in the same order, as in the original fork code, so the loss, its gradients and
the metrics are bit-identical (tests/test_distill_eopd_loss.py).
"""

from typing import Optional

import torch


def eopd_loss(old_log_prob: torch.Tensor, log_prob: torch.Tensor, teacher_log_probs: torch.Tensor,
              teacher_entropy: torch.Tensor, teacher_topk_log_probs: torch.Tensor,
              student_topk_log_probs: torch.Tensor, response_mask: torch.Tensor,
              entropy_threshold: float = 0.8, fkl_coef: float = 1.0, clip_ratio_low: float = 0.2,
              clip_ratio_high: float = 0.2,
              rollout_is_weights: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, dict]:
    """(scalar loss, metrics) of OPSD + EOPD.

    old_log_prob, log_prob, teacher_log_probs, teacher_entropy, response_mask: [batch, len];
    teacher_topk_log_probs, student_topk_log_probs: [batch, len, k], aligned on the teacher's top-k ids.
    """
    tau = float(entropy_threshold)
    alpha = float(fkl_coef)
    clip_low = float(clip_ratio_low)
    clip_high = float(clip_ratio_high)

    teacher = teacher_log_probs.detach().float()
    teacher_entropy = teacher_entropy.detach().float()
    teacher_topk = teacher_topk_log_probs.detach().float()
    student_topk = student_topk_log_probs.float()
    mask = response_mask.float()
    assert teacher.shape == teacher_entropy.shape == mask.shape == old_log_prob.shape == log_prob.shape
    assert teacher_topk.shape == student_topk.shape and teacher_topk.shape[:-1] == mask.shape

    # Sampled reverse KL as a clipped policy-gradient term.
    advantage = (teacher - old_log_prob.detach().float()).detach()
    ratio = (log_prob.float() - old_log_prob.detach().float()).exp()
    unclipped = -advantage * ratio
    clipped = -advantage * ratio.clamp(1 - clip_low, 1 + clip_high)
    reverse_kl = torch.maximum(unclipped, clipped)

    # Forward KL on the renormalized teacher top-k, gated by teacher entropy.
    log_mass = torch.logsumexp(teacher_topk, dim=-1, keepdim=True)
    log_q = teacher_topk - log_mass
    forward_kl = (log_q.exp() * (log_q - student_topk)).sum(-1)
    gate = (teacher_entropy >= tau).to(mask.dtype)

    denom = mask.sum().clamp_min(1)

    def masked_mean(values):
        return (values * mask).sum() / denom

    is_weights = rollout_is_weights.detach() if rollout_is_weights is not None else 1.0
    reverse_kl_loss = masked_mean(reverse_kl * is_weights)
    forward_kl_loss = masked_mean(gate * forward_kl * is_weights)
    loss = reverse_kl_loss + alpha * forward_kl_loss
    assert torch.isfinite(loss), "EOPD nonfinite loss"

    metrics = {
        "eopd/rkl_loss": reverse_kl_loss.detach().item(),
        "eopd/fkl_loss": forward_kl_loss.detach().item(),
        "eopd/total_loss": loss.detach().item(),
        "eopd/high_entropy_ratio": masked_mean(gate).item(),
        "eopd/teacher_entropy": masked_mean(teacher_entropy).item(),
        "eopd/teacher_topk_mass": masked_mean(log_mass.squeeze(-1).exp()).item(),
        "eopd/high_entropy_fkl": (
            (forward_kl.detach() * gate * mask).sum() / (gate * mask).sum().clamp_min(1)
        ).item(),
        "eopd/ppo_clip_fraction": masked_mean((clipped > unclipped).float()).item(),
        "eopd/advantage_mean": masked_mean(advantage).item(),
        "eopd/tau": tau,
        "eopd/alpha": alpha,
        "eopd/top_k": float(teacher_topk.shape[-1]),
    }
    return loss, metrics
