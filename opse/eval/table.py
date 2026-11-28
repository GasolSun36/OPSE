# Adapted from E2-OPSD (https://github.com/orionfei/E2-OPSD), MIT License, see licenses/E2-OPSD-MIT.txt.
"""Paper-protocol results table of 38k evals against the base model, plus the paper's Qwen3-4B rows.

Protocol (the paper's Appendix B.3, as in E2-OPSD's Table 5): per benchmark, mean@16 per seed averaged over seeds
17/42/1234; avg4 = unweighted mean of AMC23, AIME24, AIME25, HMMT25. Paired diff vs base per benchmark: per problem, mean over its 48 answers
(3 seeds x 16) minus the base's; mean +- SE over problems; the avg4 SE combines the four per-benchmark SEs
(sqrt(sum SE^2) / 4). Problems are matched by prompt hash. The numbers are computed exactly as E2-OPSD's
strict_eval_table.py does.

Checkpoint selection (the paper's rule): AMC23 is the validation set, AIME24, AIME25 and HMMT25 are the test sets.
scripts/stage5_eval.sh evaluates every requested step of a run (10, 20, .., 200 by default) on AMC23 only, then the
three test sets on the step with the highest AMC23 score. For every run with two or more steps whose AMC23 cells are
complete, the table names that step (mean@16 over the 3 seeds; an exact tie goes to the earlier step); a step with
AMC23 only is shown as an "AMC23 only" row.

  python -m opse.eval.table [TAG ...] [--base auto|DIR|FILE.json] [--ref] [--no-check] [--tsv OUT.tsv]
  python -m opse.eval.table --select RUN STEP [STEP ...]   prints the selected step of RUN among these steps; exits
                                                           3 when one of them has incomplete AMC23 cells

TAG:
  RUN:STEP          $OUT_DIR/RUN/eval/step-STEP (shows "running (k/12 done)" until its 3 AMC23 cells exist, then an
                    "AMC23 only" row until all 12 cells exist)
  RUN               every step-N under $OUT_DIR/RUN/eval, ascending
  @NAME[:STEP]      a compacted curve $EVAL_REF_DIR/NAME_38k.json (written by opse.eval.compact --steps); none is
                    shipped with the repository, so this needs EVAL_REF_DIR
  FILE.json[:STEP]  any file written by opse.eval.compact
default TAG: every stage-4 run of the default names that has evals (syn_opsd_hN, syn_ead_hN, syn_eopd_hN), else @hN
when $EVAL_REF_DIR/hN_38k.json exists.
--ref adds @hN, and for every EAD RUN given the curve of the same name (syn_ead_hN -> @hN), when EVAL_REF_DIR holds
it.
--base auto: $OUT_DIR/base/eval if its 12 cells are finished (bash scripts/stage5_eval.sh base), else
$EVAL_REF_DIR/base_38k.json if it exists (the same 12 cells, compacted), else no base: the table then shows the
absolute scores only, without the paired differences. No base result is shipped with the repository.
Reference values of the original EAD run (not shipped; the tests compare with them when OPSE_REF_DATA holds it): base
avg4 55.6; step 160 avg4 60.7 (+5.1+-1.0); step 200, the highest AMC23 of its 20 steps, avg4 60.0 (+4.4+-1.1).
The "paper" rows are the paper's Qwen3-4B-Instruct-2507 results (Table "objectives": Base, and the method with each
distillation loss at its selected checkpoint): AMC23, AIME24, AIME25, HMMT25, Avg.
Every evaluated cell is checked against the reference seed manifest (opse/eval/seed_manifest.json; n,
seed_manifest_hash, manifest_hash, per-request eval seeds); a row with a mismatching cell is marked '!' and the fields
are listed below the table.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

from opse.eval.compact import DS, SEEDS, compact_eval, read_compact
from opse.eval.manifest import check_meta, load_ref

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# the paper's Qwen3-4B-Instruct-2507 rows: AMC23, AIME24, AIME25, HMMT25, Avg (the paper's Avg, from unrounded scores)
PAPER = {"paper Base": [85.6, 61.4, 47.1, 28.9, 55.7], "paper OPSD": [88.3, 64.8, 51.2, 31.6, 59.0],
         "paper OPSD + EOPD": [85.5, 62.9, 47.4, 29.0, 56.2], "paper EAD": [89.2, 64.8, 56.0, 32.8, 60.7]}
SELECT_DS = "amc23"             # the validation benchmark of the paper's checkpoint rule
DEFAULT_RUNS = ("syn_opsd_hN", "syn_ead_hN", "syn_eopd_hN")   # DISTILL_METHOD opsd (default), ead, eopd
REF_RUN = "syn_ead_hN"          # the run of the reference curve @hN (EAD), when EVAL_REF_DIR holds hN_38k.json
REF_PREFIX = "syn_ead_"         # an EAD run syn_ead_<x> has the reference @<x> when EVAL_REF_DIR holds <x>_38k.json
NO_BASE_HINT = ("bash scripts/stage5_eval.sh base (12 cells, ~60 GPU-h), then rerun this table for the paired "
                "differences vs base")


def out_dir():
    """$OUT_DIR, else <repository>/outputs (the env.sh default)."""
    return os.environ.get("OUT_DIR") or os.path.join(_REPO, "outputs")


def base_eval_dir():
    return os.path.join(out_dir(), "base", "eval")


def run_eval_root(run):
    return os.path.join(out_dir(), run, "eval")


def ref_curve(name):
    """$EVAL_REF_DIR/<name>_38k.json, or None when EVAL_REF_DIR is unset or has no such file."""
    d = os.environ.get("EVAL_REF_DIR")
    f = os.path.join(d, f"{name}_38k.json") if d else None
    return f if f and os.path.isfile(f) else None


def to_table_input(c):
    """compact eval -> (per {ds: {prompt_hash: mean acc over 48}}, seed_mean {(ds, seed): mean@16 in %})."""
    per, seed_mean = {}, {}
    for ds in DS:
        acc = {}
        for s in SEEDS:
            cell = c[ds][str(s)]
            seed_mean[ds, s] = 100 * np.mean([a for v in cell.values() for a in v])
            for k, v in cell.items():
                acc.setdefault(k, []).extend(v)
        per[ds] = {k: np.mean(v) for k, v in acc.items()}
    return per, seed_mean


def n_cells(c):
    return sum(1 for ds in DS for s in SEEDS if str(s) in c.get(ds, {}))


def expand(tag):
    """[(label, compact eval or None, n finished cells)] for one TAG."""
    m = re.fullmatch(r"(.+\.json|@\w+)(?::(\d+))?", tag)
    if m:
        f = m.group(1)
        if f.startswith("@"):
            name = f[1:]
            f = ref_curve(name)
            if f is None:
                sys.exit(f"@{name}: no {name}_38k.json in EVAL_REF_DIR ({os.environ.get('EVAL_REF_DIR') or 'unset'}); "
                         "no reference curve is shipped with the repository")
        name = os.path.basename(f)[:-len("_38k.json")] if f.endswith("_38k.json") else os.path.basename(f)[:-5]
        data = read_compact(f)
        steps = [int(m.group(2))] if m.group(2) else sorted(data, key=lambda k: -1 if k is None else k)
        return [(f"ref {name}" + ("" if k is None else f":{k}"), data[k], 12) for k in steps]
    run, _, step = tag.partition(":")
    root = run_eval_root(run)
    if step:
        dirs = [f"{root}/step-{step}"]
    else:
        dirs = sorted(glob.glob(f"{root}/step-*"), key=lambda d: int(d.rsplit("-", 1)[1]))
    out = []
    for d in dirs:
        c = compact_eval(d, partial=True)
        out.append((f"{run}:{d.rsplit('-', 1)[1]}", c, n_cells(c)))
    return out


def complete(c, ds):
    """Are all seeds of benchmark ds in the compact eval c?"""
    return c is not None and all(str(s) in c.get(ds, {}) for s in SEEDS)


def ds_input(c, ds):
    """One benchmark of a compact eval -> (per {prompt_hash: mean acc over the 48 answers}, {seed: mean@16 in %})."""
    acc, seed_mean = {}, {}
    for s in SEEDS:
        cell = c[ds][str(s)]
        seed_mean[s] = 100 * np.mean([a for v in cell.values() for a in v])
        for k, v in cell.items():
            acc.setdefault(k, []).extend(v)
    return {k: np.mean(v) for k, v in acc.items()}, seed_mean


def amc23_point(c):
    """[acc per DS] with only the AMC23 score (mean@16 over the seeds, %) set, the others NaN."""
    _, sm = ds_input(c, SELECT_DS)
    return [np.mean([sm[s] for s in SEEDS]) if d == SELECT_DS else np.nan for d in DS]


def select_main(run, steps):
    """--select RUN STEP ...: print the selected step (exit 3 if one of the steps has incomplete AMC23 cells)."""
    pts, missing = [], []
    for s in steps:
        c = compact_eval(os.path.join(run_eval_root(run), f"step-{s}"), partial=True)
        if complete(c, SELECT_DS):
            pts.append((s, amc23_point(c)))
        else:
            missing.append(s)
    if missing or not pts:
        print(f"{run}: AMC23 cells incomplete for steps {missing or steps}", file=sys.stderr)
        sys.exit(3)
    print(select_step(pts)[0])


def select_step(pts):
    """The paper's checkpoint rule over [(step, [acc per DS])]: the highest AMC23 score (mean@16 over the seeds, in %).
    Scores are compared after rounding to 1e-6: two steps with the same number of correct answers can differ in the
    last float digits, while one answer more moves the score by 100 / (83 x 16) / 3 ~ 0.025. An exact tie goes to the
    earlier step. Returns (step, acc)."""
    k = DS.index(SELECT_DS)
    return max(pts, key=lambda p: (round(p[1][k], 6), -p[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tags", nargs="*")
    ap.add_argument("--base", default="auto")
    ap.add_argument("--ref", action="store_true", help="also print the reference hN curve (@hN, EAD) and the "
                    "reference curve of each EAD RUN given ($EVAL_REF_DIR/<RUN without syn_ead_>_38k.json), when "
                    "EVAL_REF_DIR holds them")
    ap.add_argument("--no-check", action="store_true", help="skip the seed manifest check")
    ap.add_argument("--tsv", help="also write the rows as TSV (label, n_cells, 4 x acc, avg4, 4 x diff, diff_avg4, se)")
    ap.add_argument("--select", action="store_true", help="print only the selected step of RUN among the STEPs given "
                    "as further arguments (used by scripts/stage5_eval.sh)")
    a = ap.parse_args()
    if a.select:
        if len(a.tags) < 2 or not all(x.isdigit() for x in a.tags[1:]):
            ap.error("--select takes RUN STEP [STEP ...]")
        return select_main(a.tags[0], [int(x) for x in a.tags[1:]])

    if a.base == "auto":
        full = compact_eval(base_eval_dir())
        base_src = base_eval_dir() if full is not None else ref_curve("base")
    else:
        base_src = a.base
    if base_src is None:
        base_c = base = None
    else:
        base_c = read_compact(base_src)[None] if base_src.endswith(".json") else compact_eval(base_src)
        if base_c is None:
            sys.exit(f"base eval {base_src}: fewer than 12 finished cells")
        base = to_table_input(base_c)

    tags = list(a.tags)
    if not tags:
        tags = [r for r in DEFAULT_RUNS if glob.glob(f"{run_eval_root(r)}/step-*")] \
            or (["@hN"] if ref_curve("hN") else [])
    if a.ref:
        n = len(REF_PREFIX)
        for t in list(tags) + [REF_RUN]:
            run = t.split(":")[0]
            if run.startswith(REF_PREFIX) and ref_curve(run[n:]) \
                    and f"@{run[n:]}" not in [x.split(":")[0] for x in tags]:
                tags.append(f"@{run[n:]}")
    rows = ([("base", base_c, 12)] if base_c is not None else []) + [r for t in tags for r in expand(t)]

    ref = None if a.no_check else load_ref()
    if base_c is not None:
        print(f"base: {base_src}")
    else:
        print(f"base: none ({base_eval_dir()} has fewer than 12 finished cells; absolute scores only: "
              f"{NO_BASE_HINT})")
    print(f"{'':22s}" + "".join(f"{d:>20s}" for d in DS) + f"{'avg4':>20s}")
    for name, v in PAPER.items():
        print(f"{name:22s}" + "".join(f"{x:>20.1f}" for x in v))
    problems, tsv, curves = [], [], {}
    for tag, c, n in rows:
        bad = []
        if ref is not None and c is not None:
            for key, meta in c.get("_meta", {}).items():
                ds, s = key.split("/")
                bad += [f"{tag} {key}: {d}" for d in check_meta(meta, ds, s, ref)]
        problems += bad
        mark = "!" if bad else ""
        run, _, step = tag.rpartition(":")
        if n < 12:
            if not complete(c, SELECT_DS):
                print(f"{tag + mark:22s} running ({n}/12 done)")
                continue
            # a validation step: AMC23 only (stage5_eval.sh runs the test sets on the selected step only)
            per_a, sm_a = ds_input(c, SELECT_DS)
            point = amc23_point(c)
            if tag != "base" and run and step.isdigit():
                curves.setdefault(run, []).append((int(step), point))
            cell = f"{point[DS.index(SELECT_DS)]:5.1f}±{np.std([sm_a[s] for s in SEEDS]):.1f}"
            d_a = ""
            if tag != "base" and base is not None:
                p = 100 * np.array([per_a[k] - base[0][SELECT_DS][k] for k in base[0][SELECT_DS]])
                cell += f" ({p.mean():+.1f}±{p.std(ddof=1) / np.sqrt(len(p)):.1f})"
                d_a = f"{p.mean():.3f}"
            print(f"{tag + mark:22s}" + "".join(f"{cell if d == SELECT_DS else '-':>20s}" for d in DS)
                  + f"{'AMC23 only':>20s}")
            tsv.append([tag, n] + [f"{x:.3f}" if d == SELECT_DS else "" for d, x in zip(DS, point)] + [""]
                       + ([d_a if d == SELECT_DS else "" for d in DS] + ["", ""] if base is not None else [""] * 6))
            continue
        per, sm = to_table_input(c)
        acc = [np.mean([sm[ds, s] for s in SEEDS]) for ds in DS]
        sd = [np.std([sm[ds, s] for s in SEEDS]) for ds in DS]
        if tag != "base" and run and step.isdigit():
            curves.setdefault(run, []).append((int(step), acc))
        cells = [f"{x:5.1f}±{e:.1f}" for x, e in zip(acc, sd)]
        tail = f"{np.mean(acc):5.1f}"
        diffs, se = [np.zeros(1)] * 4, [0.0] * 4
        if tag != "base" and base is not None:
            diffs = [100 * np.array([per[ds][k] - base[0][ds][k] for k in base[0][ds]]) for ds in DS]
            se = [p.std(ddof=1) / np.sqrt(len(p)) for p in diffs]
            cells = [f"{c_} ({p.mean():+.1f}±{e:.1f})" for c_, p, e in zip(cells, diffs, se)]
            tail += f" ({np.mean([p.mean() for p in diffs]):+.1f}±{np.sqrt(np.sum(np.square(se))) / len(DS):.1f})"
        print(f"{tag + mark:22s}" + "".join(f"{x:>20s}" for x in cells) + f"{tail:>20s}")
        tsv.append([tag, n] + [f"{x:.3f}" for x in acc] + [f"{np.mean(acc):.3f}"]
                   + ([f"{p.mean():.3f}" for p in diffs] + [f"{np.mean([p.mean() for p in diffs]):.3f}",
                                                            f"{np.sqrt(np.sum(np.square(se))) / len(DS):.3f}"]
                      if base is not None else [""] * 6))
    if not tags:
        print(f"(no evaluated stage-4 run under {out_dir()}: bash scripts/stage5_eval.sh <run> [STEP ...])")
    if base is not None:
        print("cells: mean@16 over 3 seeds ± population SD over seeds; (paired diff vs base ± SE over problems)")
    else:
        print(f"cells: mean@16 over 3 seeds ± population SD over seeds; no base eval, so no paired differences "
              f"({NO_BASE_HINT})")
    for run, pts in curves.items():
        if len(pts) < 2:
            continue
        k = DS.index(SELECT_DS)
        step, acc = select_step(pts)
        steps = sorted(p[0] for p in pts)
        missing = [t for t, _, _ in rows if t.startswith(f"{run}:") and t.rpartition(":")[2].isdigit()
                   and int(t.rpartition(":")[2]) not in steps]
        if missing:
            tail = (f"provisional: {len(missing)} step(s) of the run still lack AMC23 cells "
                    f"({', '.join(m.rpartition(':')[2] for m in missing)})")
        elif np.all(np.isfinite(acc)):
            tail = f"avg4 {np.mean(acc):.1f}"
        else:
            tail = f"its test sets not evaluated yet (bash scripts/stage5_eval.sh {run} evaluates them)"
        print(f"selected {run}:{step} (highest AMC23 of the {len(pts)} evaluated steps {steps[0]}..{steps[-1]}, the "
              f"paper's checkpoint rule): AMC23 {acc[k]:.1f}, {tail}")
    if problems:
        print(f"! {len(problems)} cell(s) do not match the reference seed manifest "
              "(not the reference protocol; see python -m opse.eval.manifest):")
        for p in problems:
            print("   " + p)
    if a.tsv:
        hdr = ["tag", "n_cells"] + DS + ["avg4"] + [f"d_{d}" for d in DS] + ["d_avg4", "se_avg4"]
        with open(a.tsv, "w") as fh:
            fh.write("\t".join(hdr) + "\n" + "".join("\t".join(map(str, r)) + "\n" for r in tsv))


if __name__ == "__main__":
    main()
