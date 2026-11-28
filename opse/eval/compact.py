"""Compact a 38k paper-protocol eval into a small json, and record the seed manifest an eval must reproduce.

CPU only, standard library only. The compact file is read by opse.eval.table exactly like the eval dir itself
(the table numbers are identical); the original run's base and hN curves were compacted with it (not shipped; the
table reads such files through EVAL_REF_DIR).

An eval dir holds 12 cells seed_<S>_<DS>/rollout_details/{val_step_0.jsonl, eval_metadata_step_0.json} with S in
17 42 1234 and DS in amc23 aime24 aime25 hmmt25 (scripts/lib/eval_cell.sh writes one cell). Locations:
  base model        $OUT_DIR/base/eval
  checkpoint N      $OUT_DIR/<run>/eval/step-N

  python -m opse.eval.compact EVAL_DIR OUT.json
      one eval -> {"_meta": {"ds/seed": {...}}, "<ds>": {"<seed>": {"<prompt_hash>": [acc, ...]}}}
  python -m opse.eval.compact --steps 10:200:10 EVAL_ROOT OUT.json
      EVAL_ROOT = $OUT_DIR/<run>/eval -> {"_meta": {"N": {"ds/seed": {...}}}, "steps": {"N": {"<ds>": {...}}}}
  python -m opse.eval.compact --manifest-ref OUT.json EVAL_DIR [EVAL_DIR ...]
      the expected per-cell hashes (opse/eval/seed_manifest.json); fails unless every given eval agrees

_meta of a cell:
  n                   number of responses
  seed_manifest_hash  per benchmark: n, sampling settings, ordered prompt + ground-truth hashes of the per-benchmark
                      parquet (written by the veRL fork, verl/utils/canonical_eval.py)
  manifest_hash       also covers the base seed
  eval_seed_digest    sha256 over the sorted "prompt_hash sample_idx eval_seed" lines, i.e. the exact per-request
                      sampling seeds; it depends on val_batch_size=32 and the agent-loop worker count, not on the
                      GPU count
acc is 0/1 per response, in file order.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict

DS = ["amc23", "aime24", "aime25", "hmmt25"]
SEEDS = [17, 42, 1234]


def cell_dir(eval_dir, seed, ds):
    """rollout_details dir of one (seed, benchmark) cell."""
    return os.path.join(eval_dir, f"seed_{seed}_{ds}", "rollout_details")


def cell_done(eval_dir, seed, ds):
    """A cell is finished once its val_step_0.jsonl exists and is non-empty."""
    f = os.path.join(cell_dir(eval_dir, seed, ds), "val_step_0.jsonl")
    return os.path.isfile(f) and os.path.getsize(f) > 0


def _num(x):
    x = float(x)
    return int(x) if x.is_integer() else x


def load_cell(eval_dir, seed, ds):
    """({prompt_hash: [acc, ...]}, meta) of one finished (seed, benchmark) cell, or None while it is missing."""
    if not cell_done(eval_dir, seed, ds):
        return None
    d = cell_dir(eval_dir, seed, ds)
    acc, lines = defaultdict(list), []
    with open(os.path.join(d, "val_step_0.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            acc[r["prompt_hash"]].append(_num(r["acc"]))
            lines.append(f"{r['prompt_hash']} {int(r['sample_idx'])} {int(r['eval_seed'])}")
    meta = {"n": len(lines),
            "eval_seed_digest": hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()}
    mf = os.path.join(d, "eval_metadata_step_0.json")
    if os.path.isfile(mf):
        m = json.load(open(mf))
        meta["seed_manifest_hash"] = m.get("seed_manifest_hash")
        meta["manifest_hash"] = m.get("manifest_hash")
    return dict(acc), meta


def compact_eval(eval_dir, partial=False):
    """{"_meta": {"ds/seed": meta}, ds: {str(seed): {prompt_hash: [acc]}}}; None if a cell is missing (unless partial)."""
    out, meta = {}, {}
    for ds in DS:
        for s in SEEDS:
            x = load_cell(eval_dir, s, ds)
            if x is None:
                if partial:
                    continue
                return None
            out.setdefault(ds, {})[str(s)] = x[0]
            meta[f"{ds}/{s}"] = x[1]
    out["_meta"] = meta
    return out


def read_compact(path):
    """{step (int) or None: compact eval} from a file written by this module (None = a single-eval file)."""
    j = json.load(open(path))
    if "steps" in j:
        return {int(k): dict(v, _meta=j.get("_meta", {}).get(k, {})) for k, v in j["steps"].items()}
    return {None: j}


def _steps(spec):
    if ":" in spec:
        a, b, c = (int(x) for x in spec.split(":"))
        return list(range(a, b + 1, c))
    return [int(x) for x in spec.replace(",", " ").split()]


def _dump(obj, path):
    """Write compact json atomically (tmp file + rename)."""
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, separators=(",", ":"), sort_keys=True)
    os.replace(tmp, path)
    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.2f} MB)")


def manifest_ref(paths, out):
    """Write the expected per-cell seed manifest of the evals in `paths` (they must all agree cell by cell)."""
    ref, bad = {}, 0
    for d in paths:
        for ds in DS:
            for s in SEEDS:
                x = load_cell(d, s, ds)
                if x is None:
                    sys.exit(f"missing cell seed_{s}_{ds} in {d}")
                m = x[1]
                cur = {"n": m["n"], "seed_manifest_hash": m["seed_manifest_hash"],
                       "manifest_hash": m["manifest_hash"], "eval_seed_digest": m["eval_seed_digest"]}
                prev = ref.setdefault(f"{ds}/{s}", cur)
                if prev != cur:
                    bad += 1
                    print(f"DIFFERS {d} {ds}/{s}: {cur} vs {prev}", file=sys.stderr)
    if bad:
        sys.exit(f"{bad} cells disagree; not writing {out}")
    per_ds = {ds: {ref[f"{ds}/{s}"]["seed_manifest_hash"] for s in SEEDS} for ds in DS}
    assert all(len(v) == 1 for v in per_ds.values()), per_ds
    _dump({"protocol": "canonical-math-eval-v1, veRL val_only, n=16, T 0.6, top_p 0.95, top_k 20, "
                       "38912 tokens, val_batch_size 32, per-benchmark parquets data/verl/<ds>/val.parquet",
           "checked_against": len(paths),
           "seed_manifest_hash": {ds: per_ds[ds].pop() for ds in DS},
           "cells": ref}, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", help="start:stop:step (inclusive) or a list; compact EVAL_ROOT/step-N for each N")
    ap.add_argument("--manifest-ref", metavar="OUT.json", help="write the expected seed manifest of the given evals")
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args()

    if a.manifest_ref:
        manifest_ref(a.paths, a.manifest_ref)
        return

    if len(a.paths) != 2:
        ap.error("need EVAL_DIR (or EVAL_ROOT with --steps) and OUT.json")
    src, dst = a.paths
    if a.steps:
        steps, meta, missing = {}, {}, []
        for n in _steps(a.steps):
            c = compact_eval(os.path.join(src, f"step-{n}"))
            if c is None:
                missing.append(n)
                continue
            meta[str(n)] = c.pop("_meta")
            steps[str(n)] = c
        if missing:
            sys.exit(f"incomplete steps (fewer than 12 finished cells): {missing}")
        _dump({"_meta": meta, "steps": steps}, dst)
    else:
        c = compact_eval(src)
        if c is None:
            sys.exit(f"{src}: fewer than 12 finished cells")
        _dump(c, dst)


if __name__ == "__main__":
    main()
