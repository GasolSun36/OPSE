"""CPU equivalence test of the OPSD + EOPD loss (opse.distill.eopd_loss) against the original inline code.

The original is the policy loss ``eopd`` of the unmodified E2-OPSD veRL fork, loaded from the original code
(e2opsd/third_party/verl/verl/trainer/ppo/core_algos.py under OO_ROOT, else third_party/verl/... under E2_ROOT) as a
separate module; the new one is the same registered loss of third_party/verl_distill, which now delegates to
opse.distill.eopd_loss. On random tensors both must give bit-identical losses, metrics and gradients (w.r.t. the
student's sampled-token log-probs and its top-k log-probs), including:
  * the recipe's settings (top-16, tau 0.8, alpha 1.0, clip ratios 0.2 / 0.2 from the actor config's defaults)
  * other tau / alpha / clip ratios, masked positions, rollout IS weights on/off, bfloat16 inputs
  * the top_k_distill assertion

    OO_ROOT=<original research code, not included> PYTHONPATH=$OPSE_ROOT:$VERL_DISTILL python -m pytest -q tests/test_distill_eopd_loss.py
"""
import importlib.util
import os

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
            spec = importlib.util.spec_from_file_location("oo_core_algos_eopd", orig)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)     # its imports resolve to third_party/verl_distill
            assert "opse" not in open(orig).read(), f"{orig} is not the unmodified fork"
            return getattr(mod, name)
    _skip("OO_ROOT / E2_ROOT not set (the original E2-OPSD fork)")


def _new():
    from verl.trainer.ppo import core_algos
    src = open(core_algos.__file__).read()
    assert "from opse.distill import eopd_loss" in src, "fork core_algos does not delegate"
    return core_algos.get_policy_loss_fn("eopd")


class _Cfg(dict):
    """The actor config as the loss sees it: .get() for the clip ratios, .policy_loss for the EOPD keys."""

    def __init__(self, policy_loss, **actor):
        super().__init__(**actor)
        self.policy_loss = policy_loss


def _config(top_k=16, tau=None, alpha=None, **actor):
    pl = {"top_k_distill": top_k, "full_logit_distill": True, "distill_add_tail": False, "jsd_token_clip": 0.0,
          "beta": 0.0, "teacher_temperature": 1.0}
    if tau is not None:
        pl["eopd_entropy_threshold"] = tau
    if alpha is not None:
        pl["eopd_fkl_coef"] = alpha
    return _Cfg(pl, **actor)


def _inputs(seed, B=3, T=11, V=257, K=16, masked=True, is_w=True, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    s_all = torch.log_softmax(torch.randn(B, T, V, generator=g) * 2, -1)
    t_all = torch.log_softmax(torch.randn(B, T, V, generator=g) * 2, -1)
    mask = torch.ones(B, T)
    if masked:
        mask[0, 7:] = 0
        mask[2, :3] = 0
        mask[1, 5] = 0
    y = torch.randint(0, V, (B, T), generator=g)                    # the sampled tokens
    old = torch.gather(s_all, -1, y[..., None])[..., 0]
    new = (old + 0.4 * torch.randn(B, T, generator=g)).to(dtype)    # ratios around 1: some clipped, some not
    idx = torch.topk(t_all, K, dim=-1).indices                     # teacher-selected support, as dp_actor does
    ent = torch.rand(B, T, generator=g) * 2                        # teacher entropies spread around tau
    ent[1, 2] = 0.8                                                 # an exact tie with the default tau
    leaf_lp = new.clone().requires_grad_(True)
    leaf_topk = torch.gather(s_all, -1, idx).to(dtype).clone().requires_grad_(True)
    return dict(
        old_log_prob=old.to(dtype), log_prob=leaf_lp, advantages=torch.randn(B, T, generator=g),
        response_mask=mask, teacher_log_probs=torch.gather(t_all, -1, y[..., None])[..., 0].to(dtype),
        teacher_entropy=ent.to(dtype), teacher_topk_log_probs=torch.gather(t_all, -1, idx).to(dtype),
        student_topk_log_probs=leaf_topk,
        rollout_is_weights=(torch.rand(B, T, generator=g) * 2) if is_w else None,
    ), (leaf_lp, leaf_topk)


def _run(fn, seed, cfg, **kw):
    inputs, leaves = _inputs(seed, **kw)
    loss, metrics = fn(loss_agg_mode="token_mean", config=cfg, **inputs)
    loss.backward()
    return loss.detach(), metrics, [x.grad for x in leaves]


def _check(old, new, cfg, **kw):
    for seed in range(4):
        l0, m0, g0 = _run(old, seed, cfg, **kw)
        l1, m1, g1 = _run(new, seed, cfg, **kw)
        assert torch.equal(l0, l1), (seed, kw, l0.item(), l1.item())
        for a, b in zip(g0, g1):
            assert torch.equal(a, b), (seed, kw, (a - b).abs().max().item())
        assert m0 == m1, (m0, m1)
        assert m1["eopd/ppo_clip_fraction"] > 0 and 0 < m1["eopd/high_entropy_ratio"] < 1, m1


CASES = [
    (dict(), dict()),                                                   # the recipe: defaults of the actor config
    (dict(tau=0.8, alpha=1.0, clip_ratio_low=0.2, clip_ratio_high=0.2), dict()),   # the same, explicit
    (dict(tau=0.8, alpha=1.0), dict(masked=False, is_w=False)),
    (dict(tau=0.5, alpha=0.3, clip_ratio=0.1), dict()),                 # clip_ratio fallback
    (dict(tau=1.2, alpha=2.0, clip_ratio_low=0.1, clip_ratio_high=0.3), dict()),
    (dict(tau=0.8, alpha=1.0), dict(dtype=torch.bfloat16)),
]


def test_eopd_loss_bit_identical():
    old, new = _load_original("compute_policy_loss_eopd"), _new()
    for cfg_kw, in_kw in CASES:
        _check(old, new, _config(**cfg_kw), **in_kw)


def test_eopd_top_k_assertion():
    """Both refuse teacher top-k tensors whose width is not top_k_distill."""
    import pytest
    old, new = _load_original("compute_policy_loss_eopd"), _new()
    for fn in (old, new):
        inputs, _ = _inputs(0)
        with pytest.raises(AssertionError):
            fn(loss_agg_mode="token_mean", config=_config(top_k=100), **inputs)


def test_eopd_loss_module_matches_formula():
    """eopd_loss on hand-checkable numbers: PPO-clipped sampled reverse KL + entropy-gated renormalised forward KL."""
    from opse.distill import eopd_loss as E
    old = torch.tensor([[-1.0, -2.0]])
    new = torch.tensor([[-0.5, -2.0]])                     # token 0: ratio e^0.5 > 1.2 -> clipped side
    teacher = torch.tensor([[-0.2, -3.0]])
    t_top = torch.log(torch.tensor([[[0.5, 0.3], [0.6, 0.2]]]))
    s_top = torch.log(torch.tensor([[[0.4, 0.4], [0.5, 0.1]]]))
    ent = torch.tensor([[1.0, 0.5]])                       # only token 0 is gated in (tau 0.8)
    mask = torch.ones(1, 2)
    loss, m = E.eopd_loss(old, new, teacher, ent, t_top, s_top, mask)
    adv = teacher - old
    ratio = (new - old).exp()
    rkl = torch.maximum(-adv * ratio, -adv * ratio.clamp(0.8, 1.2))
    q = t_top.exp() / t_top.exp().sum(-1, keepdim=True)
    fkl = (q * (q.log() - s_top)).sum(-1)
    expect = rkl.mean() + (fkl * torch.tensor([[1.0, 0.0]])).mean()
    assert torch.allclose(loss, expect), (loss, expect)
    assert m["eopd/high_entropy_ratio"] == 0.5 and m["eopd/top_k"] == 2.0


if __name__ == "__main__":
    test_eopd_loss_bit_identical()
    test_eopd_top_k_assertion()
    test_eopd_loss_module_matches_formula()
    print("OK")
