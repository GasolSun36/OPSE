# Adapted from E2-OPSD (https://github.com/orionfei/E2-OPSD), MIT License, see licenses/E2-OPSD-MIT.txt.
"""OPSD: the on-policy self-distillation loss of E2-OPSD (stage 4, DISTILL_METHOD=opsd, the default).

Per response token t the student and the frozen teacher are compared on a sparse support: the teacher's top-k
vocabulary entries (k = top_k_distill = 100) plus one "tail" bucket holding the remaining probability mass, so both
distributions over the k + 1 buckets sum to one (distill_add_tail; without it the k entries are renormalised).

The divergence is the generalised Jensen-Shannon divergence with mixing weight beta, with m = (1 - beta) p_S + beta p_T:

    beta = 0      forward KL   KL(p_T || p_S) = sum_v p_T(v) (log p_T(v) - log p_S(v))      (the recipe: beta 0.0)
    beta = 1      reverse KL   KL(p_S || p_T)
    0 < beta < 1  beta KL(p_T || m) + (1 - beta) KL(p_S || m)

Each per-(token, bucket) term is clamped from above at ``vocab_clip`` (jsd_token_clip = 0.05) BEFORE the sum over
buckets, as in the official OPSD implementation. The clip is per element, not per token, and can make a token's
"KL" negative.

The loss is the token mean over the response mask of the per-token divergence, times the rollout importance weights
when given. The veRL fork registers it as policy loss ``opsd``
(third_party/verl_distill/verl/trainer/ppo/core_algos.py: compute_policy_loss_opsd), which reads the config, builds
the support with :func:`add_tail_bucket` (or its dense fallback) and calls :func:`generalized_jsd` and
:func:`masked_token_mean`. The teacher top-k gather itself (teacher forward first, then the student's log-probs at the
teacher's top-k ids) stays in the fork's actor (dp_actor.py), since it is part of the model forward.

The support, the clipped KL and the token mean are shared with EAD (opse.distill.ead_loss). Every operation
below is the same, in the same order, as in the original fork code, so the results are bit-identical
(tests/test_distill_opsd_loss.py).
"""

from typing import Optional

import torch
import torch.nn.functional as F


def token_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of ``values`` over the positions where ``mask`` is set (sum / max(count, 1))."""
    return (values * mask).sum() / mask.sum().clamp(min=1)


def masked_token_mean(per_token_loss: torch.Tensor, response_mask: torch.Tensor,
                      rollout_is_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Scalar loss: token mean over ``response_mask`` of the per-token loss times the rollout IS weights (if any)."""
    if rollout_is_weights is not None:
        per_token_loss = per_token_loss * rollout_is_weights
    return token_mean(per_token_loss, response_mask)


def _tail_log_prob(log_probs: torch.Tensor) -> torch.Tensor:
    """log(1 - sum(exp(log_probs))) over the last dim, keepdim; the mass is clamped below 1 for stability."""
    log_mass = torch.logsumexp(log_probs, dim=-1, keepdim=True)
    log_mass = torch.clamp(log_mass, max=-1e-7)
    return torch.log(-torch.expm1(log_mass))


def add_tail_bucket(student_topk_log_probs: torch.Tensor, teacher_topk_log_probs: torch.Tensor,
                    add_tail: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn aligned top-k log-probs [..., k] into proper distributions.

    add_tail=True (OPSD, EAD): append the log of the remaining mass as bucket k + 1 -> [..., k + 1].
    add_tail=False: renormalise over the k entries instead.
    """
    if add_tail:
        student_tail = _tail_log_prob(student_topk_log_probs)
        teacher_tail = _tail_log_prob(teacher_topk_log_probs)
        student_topk_log_probs = torch.cat([student_topk_log_probs, student_tail], dim=-1)
        teacher_topk_log_probs = torch.cat([teacher_topk_log_probs, teacher_tail], dim=-1)
    else:
        student_topk_log_probs = student_topk_log_probs - torch.logsumexp(
            student_topk_log_probs, dim=-1, keepdim=True
        )
        teacher_topk_log_probs = teacher_topk_log_probs - torch.logsumexp(
            teacher_topk_log_probs, dim=-1, keepdim=True
        )
    return student_topk_log_probs, teacher_topk_log_probs


def clipped_kl(input_log_probs: torch.Tensor, target_log_probs: torch.Tensor,
               vocab_clip: Optional[float] = None) -> torch.Tensor:
    """KL(target || input) per token, with each (token, bucket) term clamped at ``vocab_clip`` before the sum.

    vocab_clip None or <= 0 disables the clamp. Output shape: input shape without the last dim.
    """
    per_vocab = F.kl_div(input_log_probs, target_log_probs, reduction="none", log_target=True)
    if vocab_clip is not None and vocab_clip > 0:
        per_vocab = per_vocab.clamp(max=vocab_clip)
    return per_vocab.sum(-1)


def generalized_jsd(student_log_probs: torch.Tensor, teacher_log_probs: torch.Tensor, beta: float,
                    vocab_clip: Optional[float] = None) -> torch.Tensor:
    """Per-token generalised JSD_beta over aligned log-prob distributions [..., n] -> [...].

    beta 0: forward KL(p_T || p_S); beta 1: reverse KL(p_S || p_T); else the mixture form (module docstring).
    vocab_clip > 0 clamps every per-(token, bucket) term before the sum over buckets (for the mixture form, the
    beta-weighted sum of the two terms is clamped).
    """
    if beta == 0.0:
        return clipped_kl(student_log_probs, teacher_log_probs, vocab_clip)
    if beta == 1.0:
        return clipped_kl(teacher_log_probs, student_log_probs, vocab_clip)

    apply_vocab_clip = vocab_clip is not None and vocab_clip > 0
    beta_tensor = torch.tensor(beta, dtype=student_log_probs.dtype, device=student_log_probs.device)
    mixture_log_probs = torch.logsumexp(
        torch.stack(
            [
                student_log_probs + torch.log1p(-beta_tensor),
                teacher_log_probs + torch.log(beta_tensor),
            ]
        ),
        dim=0)
    if apply_vocab_clip:
        kl_teacher = F.kl_div(mixture_log_probs, teacher_log_probs, reduction="none", log_target=True)
        kl_student = F.kl_div(mixture_log_probs, student_log_probs, reduction="none", log_target=True)
        per_vocab = torch.lerp(kl_student, kl_teacher, beta_tensor)
        return per_vocab.clamp(max=vocab_clip).sum(-1)
    kl_teacher = F.kl_div(mixture_log_probs, teacher_log_probs, reduction="none", log_target=True).sum(-1)
    kl_student = F.kl_div(mixture_log_probs, student_log_probs, reduction="none", log_target=True).sum(-1)
    return torch.lerp(kl_student, kl_teacher, beta_tensor)


def opsd_loss(student_log_probs: torch.Tensor, teacher_log_probs: torch.Tensor, response_mask: torch.Tensor,
              beta: float = 0.0, rollout_is_weights: Optional[torch.Tensor] = None,
              vocab_clip: Optional[float] = 0.05) -> torch.Tensor:
    """Scalar OPSD loss on aligned distributions [batch, len, n] (e.g. from :func:`add_tail_bucket`): token mean over
    ``response_mask`` of :func:`generalized_jsd` (times the rollout IS weights)."""
    per_token_loss = generalized_jsd(student_log_probs, teacher_log_probs, beta, vocab_clip=vocab_clip)
    return masked_token_mean(per_token_loss, response_mask, rollout_is_weights)
