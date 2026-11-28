# Adapted from E2-OPSD (https://github.com/orionfei/E2-OPSD), MIT License, see licenses/E2-OPSD-MIT.txt.
"""EAD: the entropy-aware distillation loss of E2-OPSD (stage 4, DISTILL_METHOD=ead).

Per response token t the student and the frozen teacher are compared on a sparse support: the teacher's top-k
vocabulary entries (k = top_k_distill = 100) plus one "tail" bucket holding the remaining probability mass, so both
distributions over the k + 1 buckets sum to one.

    forward KL   KL(p_T || p_S) = sum_v p_T(v) (log p_T(v) - log p_S(v))
    reverse KL   KL(p_S || p_T) = sum_v p_S(v) (log p_S(v) - log p_T(v))

Each per-(token, bucket) term is clamped from above at ``vocab_clip`` (jsd_token_clip = 0.05) BEFORE the sum over
buckets, as in the official OPSD implementation. The clip is per element, not per token, and can make a token's
"KL" negative. Support, clip and token mean are those of OPSD (opse.distill.opsd_loss), whose forward KL is
EAD's forward branch.

BER (bidirectional entropy routing): with the full-vocabulary entropies H_S, H_T (detached),
gap_t = H_S - H_T; tokens with gap_t > 0 (student more uncertain) use the reverse KL, the others the forward KL.

AGD (adaptive gap damping): each routed term is weighted by gap_t^2 / (gap_t^2 + rms^2), where rms is the root mean
square of gap over the valid tokens of the current micro-batch, summed over data-parallel ranks (all-reduce when
torch.distributed is initialised). Because rms is per micro-batch, the token budget of a micro-batch
(actor_max_token_len_per_gpu with dynamic batching) changes the loss scale.

The loss is the token mean over the response mask of weight * routed KL (times the rollout importance weights when
given). The veRL fork registers it as policy loss ``e2opsd``
(third_party/verl_distill/verl/trainer/ppo/core_algos.py: compute_policy_loss_e2opsd), which reads the config,
builds the top-k + tail support with opse.distill.opsd_loss.add_tail_bucket and calls :func:`ead_loss`. The
teacher top-k gather itself (teacher forward first, then the student's log-probs at the teacher's top-k ids) stays in
the fork's actor (dp_actor.py), since it is part of the model forward.

Every operation below is the same, in the same order, as in the original fork code, so the results are bit-identical
(tests/test_distill_ead_loss.py).
"""

from typing import Optional

import torch

# the clipped KL and the token mean are OPSD's (EAD changes only which KL each token gets, and its weight)
from opse.distill.opsd_loss import clipped_kl, token_mean


def forward_kl(student_log_probs: torch.Tensor, teacher_log_probs: torch.Tensor,
               vocab_clip: Optional[float] = None) -> torch.Tensor:
    """KL(p_T || p_S) per token (mode-covering)."""
    return clipped_kl(student_log_probs, teacher_log_probs, vocab_clip)


def reverse_kl(student_log_probs: torch.Tensor, teacher_log_probs: torch.Tensor,
               vocab_clip: Optional[float] = None) -> torch.Tensor:
    """KL(p_S || p_T) per token (mode-seeking)."""
    return clipped_kl(teacher_log_probs, student_log_probs, vocab_clip)


def agd_rms_gap(entropy_gap: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Root mean square of the (float32) entropy gap over the valid tokens, summed across data-parallel ranks.

    Floored at float32 eps so the AGD denominator is never zero.
    """
    gap_float = entropy_gap.float()
    valid_float = mask.detach().bool().to(dtype=gap_float.dtype)
    local_sq_sum = (gap_float.square() * valid_float).sum()
    local_count = valid_float.sum()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        stats = torch.stack([local_sq_sum, local_count])
        torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.SUM)
        global_sq_sum, global_count = stats.unbind()
    else:
        global_sq_sum, global_count = local_sq_sum, local_count
    eps = torch.finfo(torch.float32).eps
    return torch.sqrt(global_sq_sum / global_count.clamp_min(1.0)).clamp_min(eps)


def ead_per_token_loss(student_log_probs: torch.Tensor, teacher_log_probs: torch.Tensor,
                       student_entropy: torch.Tensor, teacher_entropy: torch.Tensor, mask: torch.Tensor,
                       vocab_clip: Optional[float] = 0.05) -> torch.Tensor:
    """BER-routed, AGD-weighted per-token loss [batch, response_len] (before the mask and the IS weights).

    student_log_probs / teacher_log_probs: aligned distributions over the same support [batch, len, k + 1]; the
    teacher side is detached here. Entropies: full-vocabulary [batch, len], detached here.
    """
    teacher_log_probs = teacher_log_probs.detach()
    fkl = forward_kl(student_log_probs, teacher_log_probs, vocab_clip)
    rkl = reverse_kl(student_log_probs, teacher_log_probs, vocab_clip)

    entropy_gap = student_entropy.detach() - teacher_entropy.detach()
    routed_kl = torch.where(entropy_gap > 0.0, rkl, fkl)

    gap_float = entropy_gap.float()
    rms_gap = agd_rms_gap(entropy_gap, mask)
    denom = torch.sqrt(gap_float.square() + rms_gap.square())
    damping = gap_float.square() / denom.square()
    return damping * routed_kl


def ead_loss(student_log_probs: torch.Tensor, teacher_log_probs: torch.Tensor,
             student_entropy: torch.Tensor, teacher_entropy: torch.Tensor, response_mask: torch.Tensor,
             rollout_is_weights: Optional[torch.Tensor] = None,
             vocab_clip: Optional[float] = 0.05) -> torch.Tensor:
    """Scalar EAD loss: token mean over ``response_mask`` of the per-token loss (times the rollout IS weights)."""
    per_token_loss = ead_per_token_loss(student_log_probs, teacher_log_probs, student_entropy, teacher_entropy,
                                        response_mask, vocab_clip)
    if rollout_is_weights is not None:
        per_token_loss = per_token_loss * rollout_is_weights
    return token_mean(per_token_loss, response_mask)
