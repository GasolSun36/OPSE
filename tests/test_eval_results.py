"""CPU tests of the evaluation result tools (opse.eval.compact / manifest / table):

  * without any base eval or reference curve (the repository ships none) the table shows absolute scores and says
    how to get the paired differences; with a base eval in $OUT_DIR/base/eval it shows them; @NAME without
    EVAL_REF_DIR is refused;
  * with OPSE_REF_DATA (reference/: the original run's compacted evals, through EVAL_REF_DIR): the table of the
    reference curve (@hN vs base_38k.json) shows the published numbers (base avg4 55.6; hN step 160 60.7 (+5.1±1.0);
    step 200 60.0 (+4.4±1.1)) and selects step 200 (the highest AMC23, the paper's rule), and the packaged seed
    manifest is the original one;
  * with OO_ROOT=<original research code, not included>: the original eval_38k_table.py prints byte-identical stdout and
    TSV, apart from the reference rows ("paper ...": the original printed E2-OPSD's) and the checkpoint selection;
  * with E2_OUTPUTS=<original outputs/qwen3_4b_instruct> (read only; the cells are symlinked file by file into a temp
    tree, every write goes there): one real eval (syn_ead_hN step-160 + eval_base)
      - compact -> read_compact gives back exactly compact_eval(dir); the table of the dir equals the table of its
        compact json and the included @hN:160 row;
      - manifest marks all 12 cells MANIFEST_OK; --manifest-ref over base + step-160 reproduces the cells of the
        packaged opse/eval/seed_manifest.json;
      - with OO_ROOT too: the original compact_eval.py writes the same bytes, the original check_eval_manifest.py
        prints the same report, and the original table prints the same rows on the old directory layout;
  * the eval grader re-grades the 8304 stored responses of that eval exactly like the original grader (E2_OUTPUTS;
    row by row with OO_ROOT);
  * a step with missing cells shows "running (k/12 done)".

    PYTHONPATH=$OPSE_ROOT <distill-env python> -m pytest -q tests/test_eval_results.py
    (optional OO_ROOT, E2_OUTPUTS, OPSE_REF_DATA; also runnable as python tests/test_eval_results.py)
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OO_ROOT = os.environ.get("OO_ROOT", "")
E2_OUTPUTS = os.environ.get("E2_OUTPUTS", "")
REF_DATA = os.environ.get("OPSE_REF_DATA", "")
REF = os.path.join(REF_DATA, "reference") if REF_DATA else ""     # EVAL_REF_DIR of the tests that need it
PACKAGED = os.path.join(ROOT, "opse", "eval", "seed_manifest.json")
DS = ["amc23", "aime24", "aime25", "hmmt25"]
SEEDS = [17, 42, 1234]


class Skip(Exception):
    pass


def _skip(msg):
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(msg)
    raise Skip(msg)


def _need_ref(*names):
    """Skip unless OPSE_REF_DATA/reference holds every file in names."""
    if not REF:
        _skip("OPSE_REF_DATA not set (the original run's compacted evals, not included)")
    for n in names:
        if not os.path.isfile(os.path.join(REF, n)):
            _skip(f"missing {os.path.join(REF, n)}")


def _run(args, env_extra=None, cwd=None, check=True):
    env = dict(os.environ, PYTHONPATH=ROOT)
    env.pop("EVAL_REF_DIR", None)
    if REF and os.path.isdir(REF):
        env["EVAL_REF_DIR"] = REF
    env.update(env_extra or {})
    env = {k: v for k, v in env.items() if v is not None}       # env_extra {"K": None} unsets K
    p = subprocess.run([sys.executable] + args, env=env, capture_output=True, text=True, cwd=cwd)
    if check and p.returncode != 0:
        raise AssertionError(f"{args} rc {p.returncode}\n{p.stdout}\n{p.stderr}")
    return p


def _so(mod, *args, **kw):
    return _run(["-m", f"opse.eval.{mod}", *args], **kw)


def _oo(script, *args, **kw):
    if not OO_ROOT:
        _skip("OO_ROOT not set")
    env = dict(kw.pop("env_extra", {}), OURS_ROOT=OO_ROOT)
    return _run([os.path.join(OO_ROOT, script), *args], env_extra=env, **kw)


def _link_eval(src, dst):
    """Mirror the 12 cells of eval dir `src` into `dst`: real dirs, symlinked result files (the source stays
    untouched; MANIFEST_* files land in dst)."""
    for s in SEEDS:
        for ds in DS:
            rd = os.path.join(src, f"seed_{s}_{ds}", "rollout_details")
            od = os.path.join(dst, f"seed_{s}_{ds}", "rollout_details")
            os.makedirs(od)
            for f in ("val_step_0.jsonl", "eval_metadata_step_0.json"):
                if os.path.exists(os.path.join(rd, f)):
                    os.symlink(os.path.join(rd, f), os.path.join(od, f))


def _rows(text):
    """{label: rest of line} of the table rows (everything but the 'base:' source line)."""
    out = {}
    for line in text.splitlines()[1:]:
        m = re.match(r"(\S.{21})(.*)$", line)
        if m and not line.startswith("cells:"):
            out[m.group(1).strip()] = m.group(2)
    return out


def test_table_reference_numbers():
    _need_ref("base_38k.json", "hN_38k.json")
    with tempfile.TemporaryDirectory() as td:
        out = _so("table", "@hN", env_extra={"OUT_DIR": td}).stdout
    rows = _rows(out)
    assert out.splitlines()[0] == f"base: {os.path.join(REF, 'base_38k.json')}"
    assert rows["base"].rstrip().endswith("55.6")
    assert rows["ref hN:160"].rstrip().endswith("60.7 (+5.1±1.0)")
    assert rows["ref hN:200"].rstrip().endswith("60.0 (+4.4±1.1)")
    assert len([k for k in rows if k.startswith("ref hN:")]) == 20
    assert "do not match" not in out
    # the paper's checkpoint rule: the highest AMC23 (step 200: 89.207 vs 89.182 at step 160)
    sel = [line for line in out.splitlines() if line.startswith("selected ")]
    assert sel == ["selected ref hN:200 (highest AMC23 of the 20 evaluated steps 10..200, the paper's checkpoint "
                   "rule): AMC23 89.2, avg4 60.0"], sel


def test_select_step():
    """The paper's checkpoint rule: the highest AMC23; float noise between equal scores is not a lead, and an exact tie
    goes to the earlier step."""
    sys.path.insert(0, ROOT)
    from opse.eval.table import select_step
    a, b = [89.182, 60.0, 50.0, 30.0], [89.182 + 1e-12, 70.0, 50.0, 30.0]
    assert select_step([(160, a), (200, b)])[0] == 160
    assert select_step([(200, b), (160, a)])[0] == 160
    assert select_step([(160, a), (200, [89.207, 0, 0, 0])])[0] == 200
    assert select_step([(10, [85.0, 99, 99, 99]), (20, [85.1, 0, 0, 0])])[0] == 20


def _same_rows(out):
    """A table's stdout without the reference rows and the checkpoint selection (the parts the original lacks)."""
    return [line for line in out.splitlines() if not line.startswith(("paper ", "selected "))]


def test_table_identical_to_original():
    if not OO_ROOT:
        _skip("OO_ROOT not set")
    _need_ref("base_38k.json", "hN_38k.json")
    with tempfile.TemporaryDirectory() as td:
        for tags in (["@hN"], ["@hN:160", "--ref"], ["@hN:200", "--no-check"]):
            a = _so("table", *tags, "--tsv", f"{td}/new.tsv", env_extra={"OUT_DIR": td}).stdout
            b = _oo("e2opsd/jobs/eval_38k_table.py", *tags, "--tsv", f"{td}/old.tsv", env_extra={"OUT_DIR": td}).stdout
            assert _same_rows(a) == _same_rows(b), tags
            assert open(f"{td}/new.tsv").read() == open(f"{td}/old.tsv").read(), tags


def _real_tree(td):
    if not E2_OUTPUTS:
        _skip("E2_OUTPUTS not set")
    step = os.path.join(E2_OUTPUTS, "syn_ead_hN", "eval_strict", "step-160")
    base = os.path.join(E2_OUTPUTS, "eval_base")
    for d in (step, base):
        if not os.path.isdir(d):
            _skip(f"missing {d}")
    new_out = os.path.join(td, "new")                   # OPSE layout
    _link_eval(step, os.path.join(new_out, "syn_ead_hN", "eval", "step-160"))
    _link_eval(base, os.path.join(new_out, "base", "eval"))
    old_out = os.path.join(td, "old")                   # the original code layout
    _link_eval(step, os.path.join(old_out, "qwen3_4b_instruct", "syn_ead_hN", "eval_strict", "step-160"))
    _link_eval(base, os.path.join(old_out, "qwen3_4b_instruct", "eval_base"))
    return new_out, old_out


def test_compact_roundtrip_real_eval():
    sys.path.insert(0, ROOT)
    from opse.eval.compact import compact_eval, read_compact
    with tempfile.TemporaryDirectory() as td:
        new_out, old_out = _real_tree(td)
        _need_ref("hN_38k.json")
        step = os.path.join(new_out, "syn_ead_hN", "eval", "step-160")
        _so("compact", step, f"{td}/one.json")
        _so("compact", "--steps", "160:160:10", os.path.join(new_out, "syn_ead_hN", "eval"), f"{td}/steps.json")
        direct = json.loads(json.dumps(compact_eval(step)))
        assert read_compact(f"{td}/one.json")[None] == direct
        assert read_compact(f"{td}/steps.json")[160] == direct
        # the table of the dir, of its compact json and of the included curve agree
        env = {"OUT_DIR": new_out}
        t_dir = _rows(_so("table", "syn_ead_hN:160", env_extra=env).stdout)
        t_one = _rows(_so("table", f"{td}/one.json", env_extra=env).stdout)
        t_ref = _rows(_so("table", "@hN:160", "--base", os.path.join(new_out, "base", "eval"), env_extra=env).stdout)
        assert t_dir["syn_ead_hN:160"] == t_one["ref one"] == t_ref["ref hN:160"]
        assert t_dir["base"] == t_ref["base"]
        if OO_ROOT:
            old_step = os.path.join(old_out, "qwen3_4b_instruct", "syn_ead_hN", "eval_strict", "step-160")
            _oo("tools/compact_eval.py", old_step, f"{td}/one_old.json")
            assert open(f"{td}/one.json", "rb").read() == open(f"{td}/one_old.json", "rb").read()
            a = _so("table", "syn_ead_hN", "--ref", env_extra=env).stdout
            b = _oo("e2opsd/jobs/eval_38k_table.py", "syn_ead_hN", "--ref", env_extra={"OUT_DIR": old_out}).stdout
            assert _same_rows(a)[1:] == _same_rows(b)[1:]
            assert a.splitlines()[0].endswith("/new/base/eval") and b.splitlines()[0].endswith("/eval_base")


def test_manifest_real_eval():
    with tempfile.TemporaryDirectory() as td:
        new_out, old_out = _real_tree(td)
        step = os.path.join(new_out, "syn_ead_hN", "eval", "step-160")
        p = _so("manifest", step)
        assert p.stdout.rstrip().endswith(f"12 cells checked, 0 mismatched ({step})")
        for s in SEEDS:
            for ds in DS:
                assert os.path.isfile(os.path.join(step, f"seed_{s}_{ds}", "MANIFEST_OK"))
        assert _so("manifest", step, "17", "aime24").stdout.splitlines()[0] == "ok seed_17_aime24"
        # a tampered cell is reported and the exit code is 3
        bad = os.path.join(td, "bad")
        shutil.copytree(step, bad, symlinks=True)
        meta = os.path.join(bad, "seed_42_amc23", "rollout_details", "eval_metadata_step_0.json")
        m = json.load(open(meta))
        os.remove(meta)
        m["manifest_hash"] = "x"
        json.dump(m, open(meta, "w"))
        p = _so("manifest", bad, check=False)
        assert p.returncode == 3 and "MISMATCH seed_42_amc23" in p.stdout and "manifest_hash: x !=" in p.stdout
        assert os.path.isfile(os.path.join(bad, "seed_42_amc23", "MANIFEST_MISMATCH"))
        # the packaged reference manifest is reproduced from these two evals
        _so("compact", "--manifest-ref", f"{td}/mref.json", os.path.join(new_out, "base", "eval"), step)
        mine, included = json.load(open(f"{td}/mref.json")), json.load(open(PACKAGED))
        assert mine["cells"] == included["cells"] and mine["seed_manifest_hash"] == included["seed_manifest_hash"]
        if OO_ROOT:
            old_step = os.path.join(old_out, "qwen3_4b_instruct", "syn_ead_hN", "eval_strict", "step-160")
            a = _so("manifest", step).stdout.replace(step, "D")
            b = _oo("tools/check_eval_manifest.py", old_step).stdout.replace(old_step, "D")
            assert a == b


_REGRADE = r"""
import glob, json, sys
from {mod} import compute_score
out = []
for f in sorted(glob.glob(sys.argv[1] + "/seed_*/rollout_details/val_step_0.jsonl")):
    for line in open(f):
        r = json.loads(line)
        out.append([float(r["acc"]), compute_score(r["data_source"], r["response"], r["ground_truth"])["acc"]])
print(json.dumps(out))
"""


def test_grader_regrades_real_eval():
    """The eval grader (opse.distill.reward.compute_score) on the 8304 stored responses of the real step-160 eval:
    identical to the original src/verl_reward.py row by row (OO_ROOT). Both re-grade 35 stored acc=0 answers as
    correct (\\dfrac{1311}{2017} vs \\frac{1311}{2017} and similar): a property of the grading at eval time, not of
    the port."""
    if not E2_OUTPUTS:
        _skip("E2_OUTPUTS not set")
    step = os.path.join(E2_OUTPUTS, "syn_ead_hN", "eval_strict", "step-160")
    new = json.loads(_run(["-c", _REGRADE.format(mod="opse.distill.reward"), step]).stdout)
    assert len(new) == 8304
    flips = [(a, b) for a, b in new if a != b]
    assert len(flips) <= 35 and all(a == 0.0 and b == 1.0 for a, b in flips), flips[:5]
    if OO_ROOT:
        e2 = os.path.join(OO_ROOT, "e2opsd")
        old = json.loads(_run(["-c", _REGRADE.format(mod="src.verl_reward"), step], cwd=e2,
                              env_extra={"PYTHONPATH": e2}).stdout)
        assert old == new


N_PROBLEMS = {"amc23": 83, "aime24": 30, "aime25": 30, "hmmt25": 30}


def _synthetic_eval(eval_dir, p, datasets=DS, seed=0):
    """Write synthetic cells (16 answers per problem, acc 1 with probability p) for `datasets` x SEEDS into eval_dir;
    return the number of cells written."""
    import random
    rng = random.Random(seed)
    k = 0
    for ds in datasets:
        for s in SEEDS:
            d = os.path.join(eval_dir, f"seed_{s}_{ds}", "rollout_details")
            os.makedirs(d)
            with open(os.path.join(d, "val_step_0.jsonl"), "w") as fh:
                for q in range(N_PROBLEMS[ds]):
                    for i in range(16):
                        fh.write(json.dumps({"prompt_hash": f"{ds}-{q}", "acc": int(rng.random() < p),
                                             "sample_idx": i, "eval_seed": i}) + "\n")
            k += 1
    return k


def test_table_without_base():
    """No base eval and no EVAL_REF_DIR (nothing is shipped): absolute scores only, with the way to get the paired
    differences; once $OUT_DIR/base/eval has its 12 cells, the differences appear. @NAME needs EVAL_REF_DIR."""
    with tempfile.TemporaryDirectory() as td:
        _synthetic_eval(os.path.join(td, "syn_opsd_hN", "eval", "step-10"), 0.6)
        env = {"OUT_DIR": td, "EVAL_REF_DIR": None}
        out = _so("table", "--no-check", "--tsv", f"{td}/t.tsv", env_extra=env).stdout
        lines = out.splitlines()
        assert lines[0].startswith(f"base: none ({td}/base/eval has fewer than 12 finished cells") \
            and "bash scripts/stage5_eval.sh base" in lines[0], out
        rows = _rows(out)
        assert "base" not in rows and "(" not in rows["syn_opsd_hN:10"], out
        assert "no paired differences" in out
        tsv = open(f"{td}/t.tsv").read().splitlines()
        assert tsv[1].split("\t")[:2] == ["syn_opsd_hN:10", "12"] and tsv[1].split("\t")[-6:] == [""] * 6, tsv
        # --ref without EVAL_REF_DIR adds nothing; @hN is refused with a clear message
        assert "ref hN" not in _so("table", "--no-check", "--ref", env_extra=env).stdout
        p = _so("table", "@hN", env_extra=env, check=False)
        assert p.returncode != 0 and "no hN_38k.json in EVAL_REF_DIR (unset)" in p.stderr, p.stderr
        # nothing evaluated at all: paper rows and a hint, exit 0
        out = _so("table", "--no-check", env_extra={"OUT_DIR": os.path.join(td, "none"), "EVAL_REF_DIR": None}).stdout
        assert "paper Base" in out and "no evaluated stage-4 run under" in out, out
        # with a base eval the paired differences appear
        _synthetic_eval(os.path.join(td, "base", "eval"), 0.5, seed=1)
        out = _so("table", "--no-check", env_extra=env).stdout
        assert out.splitlines()[0] == f"base: {td}/base/eval", out
        rows = _rows(out)
        assert "base" in rows and re.search(r"\(\+\d+\.\d±\d\.\d\)$", rows["syn_opsd_hN:10"].rstrip()), out


def test_packaged_seed_manifest():
    """The seed manifest moved into the package unchanged (hashes only)."""
    sys.path.insert(0, ROOT)
    from opse.eval.manifest import load_ref, ref_path
    m = json.load(open(PACKAGED))
    assert sorted(m) == ["cells", "checked_against", "protocol", "seed_manifest_hash"]
    assert len(m["cells"]) == 12 and all(sorted(c) == ["eval_seed_digest", "manifest_hash", "n", "seed_manifest_hash"]
                                         for c in m["cells"].values())
    old = os.environ.pop("EVAL_REF_DIR", None)
    try:
        assert ref_path() == PACKAGED and load_ref() == m
    finally:
        if old is not None:
            os.environ["EVAL_REF_DIR"] = old
    if REF and os.path.isfile(os.path.join(REF, "seed_manifest.json")):
        assert open(PACKAGED, "rb").read() == open(os.path.join(REF, "seed_manifest.json"), "rb").read()


def test_table_partial_step():
    with tempfile.TemporaryDirectory() as td:
        step = os.path.join(td, "syn_ead_hN", "eval", "step-30")
        k = _synthetic_eval(step, 0.5, datasets=DS[1:3])            # 6 of 12 cells, AMC23 missing
        out = _so("table", "syn_ead_hN", "--no-check", env_extra={"OUT_DIR": td}).stdout
        assert f"syn_ead_hN:30{' ' * 9} running ({k}/12 done)" in out
        # the AMC23 cells of a step complete (a validation step of stage5_eval.sh): an AMC23-only row
        step40 = os.path.join(td, "syn_ead_hN", "eval", "step-40")
        _synthetic_eval(step40, 0.5, datasets=DS[:1])
        nobase = {"OUT_DIR": td, "EVAL_REF_DIR": None}          # synthetic problems: no paired base
        out = _so("table", "syn_ead_hN", "--no-check", "--tsv", f"{td}/t.tsv", env_extra=nobase).stdout
        row = [x for x in out.splitlines() if x.startswith("syn_ead_hN:40")][0]
        assert row.rstrip().endswith("AMC23 only") and row.split()[2:5] == ["-", "-", "-"], row
        tsv = [x.split("\t") for x in open(f"{td}/t.tsv").read().splitlines()[1:]]
        assert [r for r in tsv if r[0] == "syn_ead_hN:40"][0][3:6] == ["", "", ""]
        assert _so("table", "--select", "syn_ead_hN", "40", env_extra=nobase).stdout.strip() == "40"
        p = _so("table", "--select", "syn_ead_hN", "30", "40", env_extra=nobase, check=False)
        assert p.returncode == 3 and "AMC23 cells incomplete for steps [30]" in p.stderr, p.stderr
        shutil.rmtree(step40)
        # default tags: every stage-4 run of the default names (syn_opsd_hN, syn_ead_hN, syn_eopd_hN) with an eval dir
        out = _so("table", "--no-check", env_extra={"OUT_DIR": td}).stdout
        assert "syn_ead_hN:30" in out and "syn_opsd_hN" not in out and "ref hN" not in out, out
        os.makedirs(os.path.join(td, "syn_opsd_hN", "eval", "step-10", "seed_17_amc23"))
        out = _so("table", "--no-check", env_extra={"OUT_DIR": td}).stdout
        assert out.index("syn_opsd_hN:10") < out.index("syn_ead_hN:30"), out
        # no stage-4 run evaluated yet: the reference (EAD) curve, when EVAL_REF_DIR holds it
        if REF and os.path.isfile(os.path.join(REF, "hN_38k.json")):
            assert "ref hN:160" in _so("table", "--no-check", env_extra={"OUT_DIR": os.path.join(td, "none")}).stdout


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Skip as e:
                print(f"SKIP {name}: {e}")
            except Exception as e:
                fails += 1
                print(f"FAIL {name}: {e!r}")
    sys.exit(1 if fails else 0)
