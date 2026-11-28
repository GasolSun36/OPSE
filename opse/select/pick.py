"""Selection pick (CPU, seconds): the 1600 bank rows with the SMALLEST teacher-student KL.

Pool = bank rows with a finite kl (<kl>/shard*.jsonl, opse.select.score_kl; rows without an eligible student
sample have none). The pool is sorted by kl ascending (ties keep bank order), the first --n_keep rows are taken and
written in BANK order:

  <data_dir>/verl/<name>/train.parquet   the selected bank rows (same schema, index reset)
  <data_dir>/verl/<name>/rows.txt        their bank row ids, one per line

The generator was rewarded for problems whose hint changes the model's next-token distribution; among them, the
selection keeps the questions where the hinted teacher and the student agree most.

    python -m opse.select.pick --data BANK.parquet --kl DIR --name syn_hN [--kl_tokens K] [--data_dir D] [--write]

All score lines must carry one kl_tokens value (a mix, or a line without the field, is refused); with --kl_tokens K
that value must be K (scripts/stage3_select.sh passes its KL_TOKENS). Without --write only the summary is printed.
The "scored rows ..." and "kept ..." lines are grepped by scripts/stage3_select.sh.
"""
import argparse
import glob
import json
import os

import numpy as np

from opse.select.common import record_kl_tokens

N_KEEP = 1600
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_kl(kl_dir, n):
    """(records by row, kl per bank row (NaN when the row has no line or no eligible sample), the set of kl_tokens
    values of the records)."""
    rec = {}
    for f in glob.glob(f"{kl_dir}/shard*.jsonl"):
        with open(f) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:      # a line cut by a killed worker
                    continue
                rec[r["row"]] = r
    ks = {record_kl_tokens(r) for r in rec.values()}
    return rec, np.array([rec[i].get("kl", np.nan) if i in rec else np.nan for i in range(n)], float), ks


def select(kl, n_keep=N_KEEP):
    """(selected bank rows in bank order, pool). Pool = rows with a finite kl; selected = its n_keep smallest kl
    (stable sort: ties keep bank order)."""
    pool = [i for i in range(len(kl)) if np.isfinite(kl[i])]
    return sorted(sorted(pool, key=lambda i: kl[i])[:n_keep]), pool


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="bank parquet (the one scored by score_kl)")
    ap.add_argument("--kl", required=True, help="score_kl dir")
    ap.add_argument("--name", default="syn_hN", help="output dataset name")
    ap.add_argument("--data_dir", default=os.environ.get("DATA_DIR") or os.path.join(_REPO, "data"),
                    help="writes <data_dir>/verl/<name>/ (default: $DATA_DIR)")
    ap.add_argument("--n_keep", type=int, default=N_KEEP)
    ap.add_argument("--kl_tokens", type=int, default=None,
                    help="refuse scores made with another score_kl --kl_tokens (default: accept any one value)")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    import pandas as pd

    df = pd.read_parquet(a.data)
    n = len(df)
    rec, kl, ks = load_kl(a.kl, n)
    if None in ks:
        raise SystemExit(f"{a.kl} holds lines without kl_tokens: not score_kl output")
    if len(ks) > 1:
        raise SystemExit(f"{a.kl} mixes scores of kl_tokens {sorted(ks)}; score into one dir with one value")
    if a.kl_tokens is not None and ks and ks != {a.kl_tokens}:
        raise SystemExit(f"{a.kl} holds scores of kl_tokens {ks.pop()}, not {a.kl_tokens}; use the KL_DIR scored with "
                         f"kl_tokens {a.kl_tokens} (or score it)")
    rows, pool = select(kl, a.n_keep)
    print(f"scored rows: {len(rec)} / {n} | kl_tokens {ks.pop() if ks else '-'} | pool (with kl): {len(pool)}")
    assert len(rows) == a.n_keep or not a.write, len(rows)
    thr = np.max(kl[rows])
    print(f"kept {len(rows)}: kl <= {thr:.4f} | kl mean kept {np.nanmean(kl[rows]):.4f} vs all {np.nanmean(kl):.4f}")
    if a.write:
        out = os.path.join(a.data_dir, "verl", a.name)
        os.makedirs(out, exist_ok=True)
        df.iloc[rows].reset_index(drop=True).to_parquet(f"{out}/train.parquet.tmp")
        os.replace(f"{out}/train.parquet.tmp", f"{out}/train.parquet")
        with open(f"{out}/rows.txt.tmp", "w") as f:       # rows.txt last: it marks a finished pick
            f.write("\n".join(map(str, rows)) + "\n")
        os.replace(f"{out}/rows.txt.tmp", f"{out}/rows.txt")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
