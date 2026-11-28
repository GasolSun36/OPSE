"""Harvest shards -> deduplicated (problem, hint) bank, one GPU (embedding dedup).

Dedup looks at the PROBLEM only, in two passes over the shard rows in the order given:

1. embedding pass (GPU): greedy, keep a problem unless its cosine to an already kept one is >= 0.95
   (opse.common.embedding.dedup: Qwen3-Embedding-4B, mean pooling, 512-token truncation, L2 norm);
2. lexical pass on the survivors: keep a problem unless its token-set Jaccard to an already kept one is > 0.7
   (opse.common.text.norm_text / jaccard).

The embedding pass runs first because the pure-Python Jaccard pass is O(n*k) and on a diverse harvest k does not
saturate. The bank is the first ``--n`` survivors of both passes in shard order, so the lexical pass stops as soon as it
has ``--n`` rows (exact, not an approximation). The first hint of a kept problem is kept with it.

    python -m opse.bank.build_bank --out data/banks/hN30_i4.raw.jsonl --n 12000 \\
        gen_out/<exp>/harvest/step30_n6000_s0.jsonl ... step30_n6000_s7.jsonl

Pass the shards in natural order (s0, s1, ..., s9, s10, ...; ``ls | sort -V``): the order decides which duplicate is
kept and which rows fall beyond --n. Output rows: problem, solution (= the hint), messages (user: problem, assistant:
hint; kept for format compatibility with the OPSD/TRL SFT readers, unused by the distillation), htok.
"""
import argparse
import json

from opse.common.text import jaccard, norm_text

EMB_THRESHOLD = 0.95     # cosine >= this is a duplicate
JACCARD_THRESHOLD = 0.7  # token-set Jaccard > this is a duplicate


def lexical_dedup(rows, n=0):
    """Greedy token-set Jaccard dedup of rows (by problem), stopping once n rows are kept (n=0: no limit)."""
    norms, bank = [], []
    for r in rows:
        nt = norm_text(r["problem"])
        if not any(jaccard(nt, s) > JACCARD_THRESHOLD for s in norms):
            norms.append(nt)
            bank.append(r)
            if n and len(bank) >= n:
                break
    return bank


def dedup_rows(rows, n=0, emb_dedup=None):
    """Embedding dedup, then lexical dedup of the survivors. Returns (bank, number of embedding survivors).

    emb_dedup(texts) -> kept indices; default: opse.common.embedding.dedup at cosine 0.95 (needs a GPU)."""
    if emb_dedup is None:
        from opse.common.embedding import dedup

        def emb_dedup(texts):
            return dedup(texts, threshold=EMB_THRESHOLD, return_idx=True)
    keep1 = [rows[i] for i in emb_dedup([r["problem"] for r in rows])]
    return lexical_dedup(keep1, n), len(keep1)


def bank_record(r):
    """One bank row from one harvest row."""
    return {"problem": r["problem"], "solution": r["hint"],
            "messages": [{"role": "user", "content": r["problem"]},
                         {"role": "assistant", "content": r["hint"]}],
            "htok": r.get("htok")}


def main(argv=None, emb_dedup=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="bank jsonl (<bank>.raw.jsonl)")
    ap.add_argument("--n", type=int, default=12000, help="at most this many rows (0: all)")
    ap.add_argument("shards", nargs="+", help="harvest shard jsonl files, in natural order")
    a = ap.parse_args(argv)
    rows = []
    for fn in a.shards:
        with open(fn) as f:
            rows += [json.loads(l) for l in f]
    n_raw = len(rows)
    bank, n_emb = dedup_rows(rows, a.n, emb_dedup)
    tag = ">=" if a.n and len(bank) >= a.n else ""
    print(f"raw {n_raw} -> emb {n_emb} -> jaccard {tag}{len(bank)} (yield {tag}{len(bank) / max(n_raw, 1):.3f}; "
          f"emb-only yield {n_emb / max(n_raw, 1):.3f})")
    if a.n and len(bank) < a.n:
        print(f"WARNING: only {len(bank)} unique problems, fewer than {a.n}")
    with open(a.out, "w") as f:
        for r in bank:
            f.write(json.dumps(bank_record(r), ensure_ascii=False) + "\n")
    print(f"wrote {len(bank)} rows to {a.out}")


if __name__ == "__main__":
    main()
