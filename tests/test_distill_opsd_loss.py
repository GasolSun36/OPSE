"""CPU equivalence test of the OPSD loss (opse.distill.opsd_loss) against the original inline implementation.

The original is the policy loss ``opsd`` of the unmodified E2-OPSD veRL fork, loaded from the original code
(e2opsd/third_party/verl/verl/trainer/ppo/core_algos.py under OO_ROOT, else third_party/verl/... under E2_ROOT) as a
separate module; the new one is the same registered loss of third_party/verl_distill, which now delegates to
opse.distill.opsd_loss. On random tensors both must give bit-identical losses, metrics and gradients (w.r.t. the
student log-probs), including:
  * sparse top-k + tail (the recipe's path), sparse with renormalisation instead of a tail, the dense fallback with
    the top-k picked in the loss, the dense full vocabulary, and the non-full-logit branch
  * beta 0 (the recipe), 1 and 0.5 (mixture), masked positions, rollout IS weights on/off, the clip on/off

    OO_ROOT=<original research code, not included> PYTHONPATH=$OPSE_ROOT:$VERL_DISTILL python -m pytest -q tests/test_distill_opsd_loss.py
"""
import importlib.util
import os
from types import SimpleNamespace

import torch

OO_ROOT = os.environ.get("OO_ROOT", "")
E2_ROOT = os.environ.get("E2_ROOT", "")
_REL = os.path.join("third_party", "verl", "verl", "trainer", "ppo", "core_algos.py")
ORIGS = ([os.path.join(OO_ROOT, "e2opsd", _REL)] if OO_ROOT else []) + ([os.path.join(E2_ROOT, _REL)] if E2_ROOT else [])


def _skip(msg):
    try:
        import pytest
        pytest.skip(msg)
    except ImportError:
        print("SKIP:", msg)
        raise SystemExit(0)


def _load_original(name):
    for orig in ORIGS:
        if os.path.isfile(orig):
            spec = importlib.util.spec_from_file_location("oo_core_algos_opsd", orig)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)     # its imports resolve to third_party/verl_distill
            assert "opse" not in open(orig).read(), f"{orig} is not the unmodified fork"
            return getattr(mod, name)
    _skip("OO_ROOT / E2_ROOT not set (the original E2-OPSD fork)")


def _new():
    from verl.trainer.ppo import core_algos
    src = open(core_algos.__file__).read()
    assert "from opse.distill import opsd_loss" in src, "fork core_algos does not delegate"
    return core_algos.get_policy_loss_fn("opsd")


def _config(top_k, clip, add_tail, beta=0.0, full_logit=True):
    return SimpleNamespace(policy_loss={"top_k_distill": top_k, "jsd_token_clip": clip, "distill_add_tail": add_tail,
                                        "full_logit_distill": full_logit, "beta": beta})


def _inputs(seed, B=3, T=11, V=257, K=20, path="sparse", masked=True, is_w=True):
    g = torch.Generator().manual_seed(seed)
    student_logits = torch.randn(B, T, V, generator=g) * 2
    teacher_logits = torch.randn(B, T, V, generator=g) * 2
    s_all = torch.log_softmax(student_logits, -1)
    t_all = torch.log_softmax(teacher_logits, -1)
    mask = torch.ones(B, T)
    if masked:
        mask[0, 7:] = 0
        mask[2, :3] = 0
        mask[1, 5] = 0
    common = dict(
        old_log_prob=torch.randn(B, T, generator=g), advantages=torch.randn(B, T, generator=g), response_mask=mask,
        teacher_log_probs=torch.randn(B, T, generator=g) - 1, teacher_entropy=torch.rand(B, T, generator=g) * 3,
        rollout_is_weights=(torch.rand(B, T, generator=g) * 2) if is_w else None,
    )
    log_prob = torch.randn(B, T, generator=g) - 1
    if path == "sparse":
        idx = torch.topk(t_all, K, dim=-1).indices            # teacher-selected support, as dp_actor does
        leaf = torch.gather(s_all, -1, idx).clone().requires_grad_(True)
        common.update(student_topk_log_probs=leaf, teacher_topk_log_probs=torch.gather(t_all, -1, idx),
                      log_prob=log_prob)
    elif path == "dense":
        leaf = s_all.clone().requires_grad_(True)
        common.update(student_all_log_probs=leaf, teacher_all_log_probs=t_all, log_prob=log_prob)
    else:                                                     # non-full-logit: gradient through log_prob
        leaf = log_prob.clone().requires_grad_(True)
        common.update(log_prob=leaf)
    return common, leaf


def _run(fn, seed, cfg, **kw):
    inputs, leaf = _inputs(seed, **kw)
    loss, metrics = fn(loss_agg_mode="token_mean", config=cfg, **inputs)
    loss.backward()
    return loss.detach(), metrics, leaf.grad


def _check(old, new, cfg, **kw):
    for seed in range(4):
        l0, m0, g0 = _run(old, seed, cfg, **kw)
        l1, m1, g1 = _run(new, seed, cfg, **kw)
        assert torch.equal(l0, l1), (seed, kw, l0.item(), l1.item())
        assert torch.equal(g0, g1), (seed, kw, (g0 - g1).abs().max().item())
        assert m0 == m1, (m0, m1)


CASES = [
    dict(top_k=20, clip=0.05, add_tail=True, path="sparse"),            # the recipe: sparse top-k + tail, clip 0.05
    dict(top_k=20, clip=0.05, add_tail=True, path="sparse", masked=False, is_w=False),
    dict(top_k=20, clip=0.0, add_tail=True, path="sparse"),             # no clip
    dict(top_k=20, clip=0.05, add_tail=False, path="sparse"),           # renormalised top-k
    dict(top_k=20, clip=0.05, add_tail=True, path="sparse", beta=1.0),  # reverse KL
    dict(top_k=20, clip=0.05, add_tail=True, path="sparse", beta=0.5),  # mixture, clipped
    dict(top_k=20, clip=0.0, add_tail=True, path="sparse", beta=0.3),   # mixture, unclipped
    dict(top_k=20, clip=0.05, add_tail=True, path="dense"),             # dense fallback, top-k picked in the loss
    dict(top_k=0, clip=0.05, add_tail=True, path="dense"),              # dense, full vocabulary
    dict(top_k=0, clip=0.05, add_tail=True, path="logprob", full_logit=False),   # squared log-prob gap, clipped
    dict(top_k=0, clip=0.0, add_tail=True, path="logprob", full_logit=False),
]


def test_opsd_loss_bit_identical():
    old, new = _load_original("compute_policy_loss_opsd"), _new()
    for case in CASES:
        case = dict(case)
        cfg = _config(case.pop("top_k"), case.pop("clip"), case.pop("add_tail"), case.pop("beta", 0.0),
                      case.pop("full_logit", True))
        _check(old, new, cfg, **case)


def test_ead_shares_the_opsd_support():
    """EAD's forward branch is OPSD's beta-0 divergence on the same support (opse.distill.ead_loss imports it)."""
    from opse.distill import ead_loss as E, opsd_loss as O
    inputs, _ = _inputs(0)
    s, t = O.add_tail_bucket(inputs["student_topk_log_probs"], inputs["teacher_topk_log_probs"])
    assert torch.equal(E.forward_kl(s, t, 0.05), O.generalized_jsd(s, t, 0.0, vocab_clip=0.05))
    assert torch.equal(E.reverse_kl(s, t, 0.05), O.generalized_jsd(s, t, 1.0, vocab_clip=0.05))


def test_opsd_loss_module_matches_formula():
    """opsd_loss on hand-checkable numbers: forward KL with and without the per-entry clip, IS weights, token mean."""
    from opse.distill import opsd_loss as O
    s = torch.log(torch.tensor([[[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]]]))
    t = torch.log(torch.tensor([[[0.6, 0.3, 0.1], [0.2, 0.3, 0.5]]]))
    mask = torch.tensor([[1.0, 1.0]])
    entries = t.exp() * (t - s)
    fkl = entries.sum(-1)
    assert torch.allclose(O.generalized_jsd(s, t, 0.0), fkl) and O.generalized_jsd(s, t, 0.0)[0, 1] == 0
    assert torch.allclose(O.generalized_jsd(s, t, 0.0, vocab_clip=0.05), entries.clamp(max=0.05).sum(-1))
    assert torch.allclose(O.opsd_loss(s, t, mask, vocab_clip=None), fkl.mean())
    w = torch.tensor([[2.0, 1.0]])
    assert torch.allclose(O.opsd_loss(s, t, mask, rollout_is_weights=w, vocab_clip=None), (fkl * w).mean())
    # tail bucket: the remaining mass of a top-2 support
    st, tt = O.add_tail_bucket(s[..., :2], t[..., :2])
    assert torch.allclose(st.exp().sum(-1), torch.ones(1, 2)) and torch.allclose(st[..., 2].exp(), s[..., 2].exp())


if __name__ == "__main__":
    test_opsd_loss_bit_identical()
    test_ead_shares_the_opsd_support()
    test_opsd_loss_module_matches_formula()
    print("OK")
