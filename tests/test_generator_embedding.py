"""opse.common.embedding vs the original emb_diversity.py / emb_dedup.py, on the CPU with a small fake
tokenizer + model injected into both (the real Qwen3-Embedding-4B needs a GPU).

Checks the shared code paths bit for bit: batching / padding / truncation, mean pooling + L2 norm (embed), the
average-linkage cluster share (cluster_share_emb), and the greedy dedup order and threshold (dedup). The original
modules call .cuda(); the test maps that to a no-op.
"""
import random
from types import SimpleNamespace

import numpy as np
import torch

from _gen_helpers import bank_rows, old_module, run_tests

from opse.common import embedding as EMB


class _Batch(dict):
    def to(self, device):
        return self


class _FakeTok:
    """Characters -> ids, right padding to the longest text of the batch, truncation to max_length."""

    def __call__(self, texts, padding=True, truncation=True, max_length=512, return_tensors="pt"):
        ids = [[ord(c) % 997 + 1 for c in t][:max_length] for t in texts]
        L = max(len(x) for x in ids)
        mask = [[1] * len(x) + [0] * (L - len(x)) for x in ids]
        ids = [x + [0] * (L - len(x)) for x in ids]
        return _Batch(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask))


class _FakeModel:
    """last_hidden_state = a fixed embedding of each token plus a smoothed running context (bf16 like the real one)."""

    def __init__(self, d=32):
        g = torch.Generator().manual_seed(0)
        self.table = torch.randn(1000, d, generator=g)

    def __call__(self, input_ids, attention_mask):
        h = self.table[input_ids]
        h = h + 0.3 * torch.cumsum(h, 1) / torch.arange(1, h.shape[1] + 1).view(1, -1, 1)
        return SimpleNamespace(last_hidden_state=h.to(torch.bfloat16))


def _inject(mod, tok, mdl):
    mod._TOK, mod._MDL = tok, mdl


def _restore():
    """Undo the fakes in opse.common.embedding (other tests of the same process may use it)."""
    EMB._TOK = EMB._MDL = None
    EMB.DEVICE = "cuda"


def _texts(n=300):
    rnd = random.Random(0)
    base = [r["problem"] for r in bank_rows(n)]
    out = []
    for t in base:
        out.append(t)
        if rnd.random() < 0.3:      # near duplicates and exact duplicates
            out.append(t if rnd.random() < 0.5 else t.replace("the", "a", 1))
    return out


def _old():
    old_div = old_module("emb_diversity")
    old_dd = old_module("emb_dedup")
    return old_div, old_dd


def test_embed_and_share():
    old_div, old_dd = _old()
    tok, mdl = _FakeTok(), _FakeModel()
    _inject(old_div, tok, mdl)
    _inject(EMB, tok, mdl)
    EMB.DEVICE = "cpu"
    texts = _texts()
    for bs, ml in ((16, 512), (5, 64)):
        a, b = EMB.embed(texts, bs=bs, max_len=ml), old_div.embed(texts, bs=bs, max_len=ml)
        assert a.dtype == b.dtype and np.array_equal(a, b)
        assert np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5)
    rnd = random.Random(3)
    for thr in (0.1, 0.15, 0.3):
        for _ in range(20):
            sub = rnd.sample(texts, rnd.choice([1, 2, 5, 8, 16]))
            assert EMB.cluster_share_emb(sub, thr) == old_div.cluster_share_emb(sub, thr)
    _restore()


def test_dedup():
    old_div, old_dd = _old()
    tok, mdl = _FakeTok(), _FakeModel()
    _inject(old_div, tok, mdl)
    _inject(EMB, tok, mdl)
    EMB.DEVICE = "cpu"
    texts = _texts()
    cuda = torch.Tensor.cuda
    torch.Tensor.cuda = lambda self, *a, **k: self        # the original dedup moves its chunks to the GPU
    try:
        for thr, block in ((0.95, 2048), (0.999, 50), (0.9, 7)):
            new = EMB.dedup(texts, threshold=thr, block=block, return_idx=True)
            old = old_dd.dedup(texts, threshold=thr, block=block, return_idx=True)
            assert new == old, thr
            assert EMB.dedup(texts, threshold=thr, block=block) == [texts[i] for i in new]
        assert len(EMB.dedup(texts, threshold=0.999, return_idx=True)) < len(texts)
    finally:
        torch.Tensor.cuda = cuda
        _restore()


if __name__ == "__main__":
    run_tests(globals())
