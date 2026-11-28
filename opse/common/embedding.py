"""Question embeddings (Qwen3-Embedding-4B) for the reward's diversity / novelty terms and for the bank dedup.

Semantic, not surface-form, similarity: prefix matching, token Jaccard and BLEU clustering all reported a healthy
generator while it was collapsing onto one question reworded many ways; on the same batches the mean embedding cosine
separates collapse (~0.97) from a healthy batch (~0.80).

Pooling (kept on purpose; it is what every reported number was computed with): MEAN pooling of the last hidden state
over the attention mask, inputs truncated to 512 tokens, then L2 normalisation. This is NOT Qwen3-Embedding's native
last-token pooling, and no instruction prefix is used.

  embed(texts)                       [n, d] float32 numpy array of unit vectors
  cluster_share_emb(texts, thr)      per text: share of the batch its average-linkage cluster occupies (cosine
                                     distance threshold thr)
  dedup(texts, thr)                  greedy near-duplicate removal: keep a text iff its cosine to every kept text < thr

The model is EMB_MODEL (env.sh), else $MODEL_DIR/Qwen3-Embedding-4B; it is loaded lazily on first use, in bf16 on
DEVICE (cuda).
"""
import os
from collections import Counter

import numpy as np
import torch

MODEL = os.environ.get("EMB_MODEL") or os.path.join(os.environ.get("MODEL_DIR", "models"), "Qwen3-Embedding-4B")
DEVICE = "cuda"
_TOK = _MDL = None


def _load():
    """Load (once) and return (tokenizer, model)."""
    global _TOK, _MDL
    if _MDL is None:
        from transformers import AutoModel, AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
        _MDL = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True).to(DEVICE).eval()
    return _TOK, _MDL


@torch.no_grad()
def embed(texts, bs=16, max_len=512):
    """Unit-norm mean-pooled embeddings of `texts`, in batches of bs (padding per batch), truncated to max_len tokens."""
    tok, mdl = _load()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(DEVICE)
        h = mdl(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1)
        v = (h * m).sum(1) / m.sum(1).clamp_min(1)
        out.append(torch.nn.functional.normalize(v.float(), dim=-1).cpu())
    return torch.cat(out).numpy()


def cluster_share_emb(texts, threshold=0.15):
    """Share of the batch each text's cluster occupies (agglomerative, average linkage, cosine distance <= threshold).
    A batch of fewer than 2 texts gives 1/n each."""
    from sklearn.cluster import AgglomerativeClustering
    n = len(texts)
    if n < 2:
        return [1.0 / max(n, 1)] * n
    E = embed(texts)
    dist = np.clip(1.0 - E @ E.T, 0, None)
    np.fill_diagonal(dist, 0.0)
    lab = AgglomerativeClustering(n_clusters=None, distance_threshold=threshold,
                                  metric="precomputed", linkage="average").fit_predict(dist)
    size = Counter(lab)
    return [size[x] / n for x in lab]


def dedup(texts, threshold=0.93, block=2048, return_idx=False):
    """Greedy embedding dedup in input order: keep text i iff max cosine to the already-kept texts < threshold.

    O(n * kept); the kept set saturates on a repetitive harvest. Returns the kept texts, or their indices with
    return_idx=True (the first occurrence of each near-duplicate group survives)."""
    E = embed(texts)
    keep, kept_vecs = [], None
    for i in range(0, len(texts), block):
        chunk = torch.tensor(E[i:i + block]).to(DEVICE)
        for j in range(chunk.shape[0]):
            v = chunk[j:j + 1]
            if kept_vecs is None or kept_vecs.shape[0] == 0:
                keep.append(i + j)
                kept_vecs = v.clone()
                continue
            if float((kept_vecs @ v.T).max()) < threshold:
                keep.append(i + j)
                kept_vecs = torch.cat([kept_vecs, v], 0)
    return keep if return_idx else [texts[i] for i in keep]
