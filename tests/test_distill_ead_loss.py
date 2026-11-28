"""CPU equivalence test of the EAD loss (opse.distill.ead_loss) against the original inline implementation.

The original is the policy loss ``e2opsd`` of the unmodified E2-OPSD veRL fork, loaded from the original code
(e2opsd/third_party/verl/verl/trainer/ppo/core_algos.py) as a separate module; the new one is the same registered
loss of third_party/verl_distill, which now delegates to opse.distill.ead_loss. On random tensors both must give
bit-identical losses, metrics and gradients (w.r.t. the student log-probs), including:
  * sparse top-k + tail (the hN path), sparse with renormalisation instead of a tail, dense full-vocabulary fallback
  * masked positions, rollout IS weights on/off, the per-element clip on/off
  * the data-parallel all-reduce of AGD's RMS gap, simulated by patching torch.distributed (2 identical ranks)

    OO_ROOT=<original research code, not included> PYTHONPATH=$OPSE_ROOT:$VERL_DISTILL python -m pytest -q tests/test_distill_ead_loss.py
"""
import importlib.util
import os
from types import SimpleNamespace

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OO_ROOT = os.environ.get("OO_ROOT", "")
ORIG = os.path.join(OO_ROOT, "e2opsd", "third_party", "verl", "verl", "trainer", "ppo", "core_algos.py")


def _skip(msg):
    try:
        import pytest
        pytest.skip(msg)
    except ImportError:
        print("SKIP:", msg)
        raise SystemExit(0)


def _load_original():
    if not OO_ROOT or not os.path.isfile(ORIG):
        _skip("OO_ROOT not set")
    spec = importlib.util.spec_from_file_location("oo_core_algos", ORIG)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)     # its imports resolve to third_party/verl_distill, identical outside core_algos
    return mod.compute_policy_loss_e2opsd


def _new():
    from verl.trainer.ppo import core_algos
    assert "opse.distill" in open(core_algos.__file__).read(), "fork core_algos does not delegate"
    return core_algos.get_policy_loss_fn("e2opsd")


def _config(top_k, clip, add_tail):
    return SimpleNamespace(policy_loss={"top_k_distill": top_k, "jsd_token_clip": clip, "distill_add_tail": add_tail,
                                        "full_logit_distill": True})


def _inputs(seed, B=3, T=11, V=257, K=20, sparse=True, masked=True, is_w=True):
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
        student_entropy=torch.rand(B, T, generator=g) * 3,
        rollout_is_weights=(torch.rand(B, T, generator=g) * 2) if is_w else None,
    )
    common["log_prob"] = torch.randn(B, T, generator=g) - 1
    # a few exact ties (gap == 0 -> forward KL, zero AGD weight)
    common["student_entropy"][1, 2] = common["teacher_entropy"][1, 2]
    if sparse:
        idx = torch.topk(t_all, K, dim=-1).indices            # teacher-selected support, as dp_actor does
        leaf = torch.gather(s_all, -1, idx).clone().requires_grad_(True)
        common.update(student_topk_log_probs=leaf, teacher_topk_log_probs=torch.gather(t_all, -1, idx))
    else:
        leaf = s_all.clone().requires_grad_(True)
        common.update(student_all_log_probs=leaf, teacher_all_log_probs=t_all)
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
    dict(top_k=20, clip=0.05, add_tail=True, sparse=True),            # hN: sparse top-k + tail, clip 0.05
    dict(top_k=20, clip=0.05, add_tail=True, sparse=True, masked=False, is_w=False),
    dict(top_k=20, clip=0.0, add_tail=True, sparse=True),             # no clip
    dict(top_k=20, clip=0.05, add_tail=False, sparse=True),           # renormalised top-k
    dict(top_k=20, clip=0.05, add_tail=True, sparse=False),           # dense fallback, top-k picked in the loss
    dict(top_k=0, clip=0.05, add_tail=True, sparse=False),            # dense, full vocabulary
]


def test_ead_loss_bit_identical():
    old, new = _load_original(), _new()
    for case in CASES:
        case = dict(case)
        cfg = _config(case.pop("top_k"), case.pop("clip"), case.pop("add_tail"))
        _check(old, new, cfg, **case)


def test_ead_loss_bit_identical_with_dp_allreduce():
    """torch.distributed initialised: the RMS statistics are all-reduced (here: 2 identical ranks -> doubled)."""
    old, new = _load_original(), _new()
    dist = torch.distributed
    saved = dist.is_available, dist.is_initialized, dist.all_reduce
    calls = []

    def fake_all_reduce(t, op=None):
        calls.append(op)
        t.mul_(2)

    try:
        dist.is_available, dist.is_initialized, dist.all_reduce = (lambda: True), (lambda: True), fake_all_reduce
        _check(old, new, _config(20, 0.05, True), sparse=True)
    finally:
        dist.is_available, dist.is_initialized, dist.all_reduce = saved
    assert calls and len(calls) % 2 == 0


def test_ead_loss_module_matches_formula():
    """ead_loss on hand-checkable numbers: routing, AGD weight and token mean."""
    from opse.distill import ead_loss as E
    s = torch.log(torch.tensor([[[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]]]))
    t = torch.log(torch.tensor([[[0.6, 0.3, 0.1], [0.2, 0.3, 0.5]]]))
    hs, ht = torch.tensor([[1.0, 0.5]]), torch.tensor([[0.5, 0.5]])   # token 0 student more uncertain -> reverse KL
    mask = torch.ones(1, 2)
    per = E.ead_per_token_loss(s, t, hs, ht, mask, vocab_clip=None)
    rkl0 = (s.exp() * (s - t)).sum(-1)[0, 0]
    rms = torch.sqrt(torch.tensor((0.5 ** 2 + 0.0) / 2))
    w0 = 0.25 / (0.25 + rms ** 2)
    assert torch.allclose(per[0, 0], w0 * rkl0) and per[0, 1] == 0
    assert torch.allclose(E.ead_loss(s, t, hs, ht, mask, vocab_clip=None), per.mean())


if __name__ == "__main__":
    test_ead_loss_bit_identical()
    test_ead_loss_bit_identical_with_dp_allreduce()
    test_ead_loss_module_matches_formula()
    print("OK")
