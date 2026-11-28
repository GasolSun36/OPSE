"""Check finished 38k-eval cells against the reference seed manifest (opse/eval/seed_manifest.json).

The reference was written by `python -m opse.eval.compact --manifest-ref` from the original base and checkpoint
evals (21 evals, identical cell by cell). It holds hashes only (no prompts, answers or results).

  python -m opse.eval.manifest EVAL_DIR [SEED DS]

EVAL_DIR = $OUT_DIR/base/eval or $OUT_DIR/<run>/eval/step-N; without SEED DS every finished cell is checked. Per cell
it compares
  n                   number of responses
  seed_manifest_hash  n, sampling settings and the ordered prompt / ground-truth hashes of $DATA_DIR/verl/<ds>/val.parquet
                      (benchmark_seed_manifest_hash computes it from the parquet's rows)
  manifest_hash       the above plus the base seed
  eval_seed_digest    the exact per-request sampling seeds; they depend on val_batch_size 32 and the agent-loop worker
                      count, not on the GPU count
writes <cell>/MANIFEST_OK or <cell>/MANIFEST_MISMATCH (the differing fields), and exits 3 if any cell mismatches.

A mismatch means the cell did not run the reference protocol (other parquet, n, sampling or batch layout): its numbers
are not comparable draw for draw with the reference run. Equal hashes do not make the outputs bitwise equal: vLLM is
not batch-invariant, and the bf16 batch composition differs between any two runs.

Reference manifest: $EVAL_REF_DIR/seed_manifest.json if that file exists, else the one shipped in this package.
"""
import hashlib
import json
import os
import sys

from opse.eval.compact import DS, SEEDS, load_cell

FIELDS = ["n", "seed_manifest_hash", "manifest_hash", "eval_seed_digest"]
PACKAGED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seed_manifest.json")
# the protocol part of the eval manifest (third_party/verl_distill: verl/utils/canonical_eval.py protocol_manifest, as
# filled in by RayPPOTrainer._validate from the cell's val_kwargs)
PROTOCOL = {"protocol": "canonical-math-eval-v1", "dataset": "amc23+aime24+aime25+hmmt25",
            "benchmarks": list(DS), "n": 16,
            "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "do_sample": True},
            "question_order": "dataloader-order"}


def ref_path():
    """$EVAL_REF_DIR/seed_manifest.json if it exists, else the manifest shipped with this package."""
    d = os.environ.get("EVAL_REF_DIR")
    if d and os.path.isfile(os.path.join(d, "seed_manifest.json")):
        return os.path.join(d, "seed_manifest.json")
    if not os.path.isfile(PACKAGED):
        sys.exit(f"seed manifest not found: {PACKAGED} (or set EVAL_REF_DIR to a dir holding seed_manifest.json)")
    return PACKAGED


def load_ref():
    with open(ref_path()) as fh:
        return json.load(fh)


def _sha256_json(value):
    """verl.utils.canonical_eval.stable_hash."""
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sha256_text(value):
    """verl.utils.canonical_eval.text_hash (of str(value): a prompt is hashed as the repr of its message list)."""
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def benchmark_seed_manifest_hash(rows):
    """The seed_manifest_hash an eval cell records for a per-benchmark val parquet, from its rows (dicts as
    pyarrow's Table.to_pylist() gives them: prompt = list of {"content", "role"} dicts in that key order). It is the
    hash the veRL fork computes at eval time: PROTOCOL plus, per row in file order, the uid val:<source>:<index> and
    the hashes of the prompt and of the ground truth."""
    samples = []
    for i, r in enumerate(rows):
        src = str(r.get("data_source", "unknown")).lower()
        rm = r.get("reward_model") or {}
        gt = rm.get("ground_truth", "") if isinstance(rm, dict) else ""
        samples.append({"eval_uid": f"val:{src}:{i}", "sample_idx": 0, "data_source": src,
                        "prompt_hash": _sha256_text(r.get("prompt", "")), "ground_truth_hash": _sha256_text(gt)})
    return _sha256_json(dict(PROTOCOL, sample_identities=samples))


def check_meta(meta, ds, seed, ref):
    """List of 'field: got != expected' for one cell's meta (empty = matches)."""
    exp = ref["cells"].get(f"{ds}/{seed}")
    if exp is None:
        return [f"no reference for {ds}/{seed}"]
    return [f"{k}: {meta.get(k)} != {exp[k]}" for k in FIELDS if meta.get(k) != exp[k]]


def main():
    if len(sys.argv) not in (2, 4):
        sys.exit(__doc__)
    d = sys.argv[1]
    cells = [(int(sys.argv[2]), sys.argv[3])] if len(sys.argv) == 4 else [(s, ds) for ds in DS for s in SEEDS]
    ref, bad, n = load_ref(), 0, 0
    for s, ds in cells:
        x = load_cell(d, s, ds)
        if x is None:
            if len(cells) == 1:
                sys.exit(f"{d}/seed_{s}_{ds}: not finished")
            continue
        n += 1
        diff = check_meta(x[1], ds, s, ref)
        cd = os.path.join(d, f"seed_{s}_{ds}")
        for f in ("MANIFEST_OK", "MANIFEST_MISMATCH"):
            if os.path.exists(os.path.join(cd, f)):
                os.remove(os.path.join(cd, f))
        with open(os.path.join(cd, "MANIFEST_MISMATCH" if diff else "MANIFEST_OK"), "w") as fh:
            fh.write("\n".join(diff) + "\n" if diff else "matches the reference seed manifest\n")
        print(f"{'MISMATCH' if diff else 'ok'} seed_{s}_{ds}" + "".join(f"\n    {x}" for x in diff))
        bad += bool(diff)
    print(f"{n} cells checked, {bad} mismatched ({d})")
    sys.exit(3 if bad else 0)


if __name__ == "__main__":
    main()
