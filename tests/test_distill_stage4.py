"""CPU tests of scripts/stage4_distill.sh in DRY_RUN=1 mode (no GPU, no env activation, nothing run):

  * `bash -n` of the stage-4 scripts;
  * DISTILL_METHOD=opsd (also the default) / ead / eopd: exit 0, the run name syn_<method>_hN, and the rendered config
    = configs/distill_qwen3_4b_instruct.yaml + configs/distill_methods/<method>.yaml with the env.sh placeholders
    filled in; the three rendered configs differ only in the method's loss keys; the printed launch and merge commands;
  * a bad DISTILL_METHOD exits 2; a config key set in both files is refused (exit 2);
  * without the eval sets (the config's val_dataset) a dry run reports them and a real run exits 2 before the env;
  * a RUN started with another method is refused (exit 2), whether recorded in <run>/distill_method or only in the
    veRL copy of the config <run>/ckpt/config.yaml (scripts/lib/common.sh: distill_method_of);
  * scripts/merge_watch.sh without RUN arguments refuses a bad DISTILL_METHOD (exit 2) before creating anything;
  * nothing is written to OUT_DIR or LOG_DIR.

    PYTHONPATH=$OPSE_ROOT <distill-env python> -m pytest -q tests/test_distill_stage4.py
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

import yaml

from _ref_data import launcher_data_dir

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "stage4_distill.sh")
NAMES = {"opsd": "OPSD", "ead": "EAD", "eopd": "OPSD + EOPD"}
LOSS_MODE = {"opsd": "opsd", "ead": "e2opsd", "eopd": "eopd"}


def _listing(*dirs):
    out = []
    for d in dirs:
        for r, ds, fs in os.walk(d):
            out += [os.path.join(r, x) for x in ds + fs]
    return sorted(out)


def _run(td, method=None, root=ROOT, **extra):
    env = dict(os.environ, DRY_RUN="1", DATA_DIR=launcher_data_dir(td), OUT_DIR=os.path.join(td, "out"),
               LOG_DIR=os.path.join(td, "logs"), BASE_MODEL=os.path.join(td, "no_base_model"),
               TMPDIR=os.path.join(td, "tmp"), PATH=os.path.dirname(sys.executable) + ":" + os.environ["PATH"])
    for k in ("DISTILL_METHOD", "RUN", "TRAIN_DATASET", "TOTAL_STEPS", "MERGE_STEPS", "EVAL", "RAY_TMP_ROOT"):
        env.pop(k, None)
    os.makedirs(env["TMPDIR"], exist_ok=True)
    if method is not None:
        env["DISTILL_METHOD"] = method
    env.update(extra)
    before = _listing(env["OUT_DIR"], env["LOG_DIR"])
    p = subprocess.run(["bash", os.path.join(root, "scripts", "stage4_distill.sh")], env=env, capture_output=True,
                       text=True)
    assert _listing(env["OUT_DIR"], env["LOG_DIR"]) == before, "a dry run wrote into OUT_DIR / LOG_DIR"
    m = re.search(r"config rendered to (\S+)", p.stdout)
    return p, (m.group(1) if m else None)


def _cmds(out):
    return [l.strip()[2:] for l in out.splitlines() if l.startswith("    + ")]


def test_bash_syntax():
    for s in ("scripts/stage4_distill.sh", "scripts/merge_watch.sh", "scripts/run_pipeline.sh",
              "scripts/lib/run_verl.sh", "scripts/lib/distill_env.sh", "scripts/lib/common.sh"):
        p = subprocess.run(["bash", "-n", os.path.join(ROOT, s)], capture_output=True, text=True)
        assert p.returncode == 0, (s, p.stderr)


def test_dry_run_each_method():
    shared = yaml.safe_load(open(os.path.join(ROOT, "configs", "distill_qwen3_4b_instruct.yaml")))
    rendered = {}
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        for m in (None, "opsd", "ead", "eopd"):
            p, cfg = _run(td, m)
            m = m or "opsd"                                       # unset: the default
            assert p.returncode == 0, p.stdout + p.stderr
            run = f"syn_{m}_hN"
            assert f"[{run}] stage 4 (distillation, {NAMES[m]} = DISTILL_METHOD {m}): {run} on syn_hN, 200 steps" \
                in p.stdout, p.stdout
            assert "DRY_RUN: nothing run" in p.stdout
            c = yaml.safe_load(open(cfg))
            method = yaml.safe_load(open(os.path.join(ROOT, "configs", "distill_methods", f"{m}.yaml")))
            assert not set(shared) & set(method)
            assert set(c) == set(shared) | set(method) and c["method"] == LOSS_MODE[m]
            assert all(c[k] == v for k, v in method.items())
            assert c["output_dir"] == os.path.join(td, "out", run) and c["experiment_name"] == f"qwen3_4b_instruct_{run}"
            assert c["model_path"] == os.path.join(td, "no_base_model") and "${" not in open(cfg).read()
            rendered[m] = c
            cmds = _cmds(p.stdout)
            assert any(c_.startswith("STOP=") and f"merge_watch.sh {run} >> " in c_ for c_ in cmds), cmds
            assert any(f"run_verl.sh {cfg}  trainer.resume_mode=auto train_dataset=syn_hN [resume_dir="
                       f"{os.path.join(td, 'out', run, 'ckpt')}]" in c_ for c_ in cmds), cmds
            assert any(f"--temp-dir=/tmp/ray_distill_{run} " in c_ for c_ in cmds), cmds
    # the methods differ only in their loss settings (and the run name)
    for m in ("ead", "eopd"):
        diff = {k for k in set(rendered["opsd"]) | set(rendered[m])
                if rendered["opsd"].get(k, "<unset>") != rendered[m].get(k, "<unset>")}
        method_keys = set(yaml.safe_load(open(os.path.join(ROOT, "configs", "distill_methods", "opsd.yaml")))) | set(
            yaml.safe_load(open(os.path.join(ROOT, "configs", "distill_methods", f"{m}.yaml"))))
        assert "method" in diff and diff - {"output_dir", "experiment_name"} <= method_keys, (m, diff)


def test_eval_sets_required():
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        data = os.path.join(td, "data_no_eval")
        os.makedirs(os.path.join(data, "verl", "syn_hN"))
        open(os.path.join(data, "verl", "syn_hN", "train.parquet"), "w").close()
        p, cfg = _run(td, "ead", DATA_DIR=data)
        assert p.returncode == 0 and cfg, p.stdout + p.stderr
        assert f"missing eval set(s) {data}/verl/amc23/val.parquet " in p.stdout, p.stdout
        assert "run python scripts/setup/download_eval_data.py" in p.stdout
        model = os.path.join(td, "base_model")
        os.makedirs(model)
        open(os.path.join(model, "config.json"), "w").write("{}")
        env = dict(os.environ, DATA_DIR=data, OUT_DIR=os.path.join(td, "out2"), LOG_DIR=os.path.join(td, "logs2"),
                   BASE_MODEL=model, DISTILL_ACTIVATE="exit 1")
        for k in ("DISTILL_METHOD", "RUN", "TRAIN_DATASET", "TOTAL_STEPS", "DRY_RUN", "EVAL"):
            env.pop(k, None)
        p = subprocess.run(["bash", SCRIPT], env=env, capture_output=True, text=True)
        assert p.returncode == 2 and "missing eval set(s)" in p.stdout and "distillation env" not in p.stdout, \
            p.stdout + p.stderr
        assert not os.path.exists(os.path.join(td, "out2", "syn_opsd_hN", "distill_method"))


def test_bad_method():
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        for bad in ("EAD", "e2opsd", "grpo", "sdpo", "opsd "):
            p, _ = _run(td, bad)
            assert p.returncode == 2 and f"DISTILL_METHOD must be opsd, ead or eopd (got '{bad}')" in p.stderr, \
                p.stdout + p.stderr


def test_overlapping_keys_are_refused():
    """A key in both the shared config and the method file is an error, not a silent override."""
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        copy = os.path.join(td, "repo")
        os.makedirs(copy)
        shutil.copytree(os.path.join(ROOT, "scripts"), os.path.join(copy, "scripts"))
        shutil.copytree(os.path.join(ROOT, "configs"), os.path.join(copy, "configs"))
        shutil.copy(os.path.join(ROOT, "env.sh"), copy)
        with open(os.path.join(copy, "configs", "distill_methods", "eopd.yaml"), "a") as f:
            f.write("learning_rate: 2e-6\n")
        p, cfg = _run(td, "eopd", root=copy)
        assert p.returncode == 2 and cfg is None, p.stdout + p.stderr
        assert "keys set in both" in p.stderr and "learning_rate" in p.stderr, p.stderr


def test_run_started_with_another_method_is_refused():
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        run = os.path.join(td, "out", "syn_ead_hN")
        os.makedirs(run)
        with open(os.path.join(run, "distill_method"), "w") as f:
            f.write("opsd\n")
        p, _ = _run(td, "ead")
        assert p.returncode == 2 and "RUN syn_ead_hN was started with DISTILL_METHOD=opsd, this invocation has " \
            "DISTILL_METHOD=ead" in p.stdout, p.stdout + p.stderr
        p, _ = _run(td, "opsd", RUN="syn_ead_hN")                 # the method it was started with: fine
        assert p.returncode == 0, p.stdout + p.stderr
        # no method file, but veRL's copy of the config (a run dir whose file was lost)
        os.remove(os.path.join(run, "distill_method"))
        os.makedirs(os.path.join(run, "ckpt"))
        with open(os.path.join(run, "ckpt", "config.yaml"), "w") as f:
            f.write("# comment\nmodel_path: /m\nmethod: e2opsd\njsd_token_clip: 0.05\n")
        for m, rc in (("ead", 0), ("opsd", 2), ("eopd", 2)):
            p, _ = _run(td, m, RUN="syn_ead_hN")
            assert p.returncode == rc, (m, p.stdout + p.stderr)
            if rc:
                assert "was started with DISTILL_METHOD=ead" in p.stdout, p.stdout


def test_merge_watch_bad_method():
    """The watcher's default run name comes from DISTILL_METHOD: a bad value exits 2 (it would watch a run that does
    not exist while the real run's checkpoints are pruned unmerged); explicit RUN arguments do not use it."""
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        env = dict(os.environ, OUT_DIR=os.path.join(td, "out"), LOG_DIR=os.path.join(td, "logs"), ONCE="1")
        env.pop("RUNS", None)
        ws = os.path.join(ROOT, "scripts", "merge_watch.sh")
        for bad in ("bad", "EAD", "e2opsd"):
            p = subprocess.run(["bash", ws], env=dict(env, DISTILL_METHOD=bad), capture_output=True, text=True)
            assert p.returncode == 2 and f"DISTILL_METHOD must be opsd, ead or eopd (got '{bad}')" in p.stderr, \
                p.stdout + p.stderr
            assert not os.path.exists(env["OUT_DIR"]) and not os.path.exists(env["LOG_DIR"])
        for m in (None, "opsd", "ead", "eopd"):                     # a valid method: one pass over syn_<m>_hN
            e = dict(env)
            e.pop("DISTILL_METHOD", None)
            if m:
                e["DISTILL_METHOD"] = m
            p = subprocess.run(["bash", ws], env=e, capture_output=True, text=True)
            assert p.returncode == 0 and f"runs [syn_{m or 'opsd'}_hN]" in p.stdout, p.stdout + p.stderr
        p = subprocess.run(["bash", ws, "my_run"], env=dict(env, DISTILL_METHOD="bad"), capture_output=True, text=True)
        assert p.returncode == 0 and "runs [my_run]" in p.stdout, p.stdout + p.stderr


def test_distill_method_of():
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        def of(d):
            return subprocess.run(["bash", "-c", f'source "{ROOT}/scripts/lib/common.sh"; distill_method_of "{d}"'],
                                  capture_output=True, text=True, check=True).stdout
        assert of(os.path.join(td, "none")) == ""
        for method, expect in (("opsd", "opsd"), ("e2opsd", "ead"), ("eopd", "eopd")):
            d = os.path.join(td, method)
            os.makedirs(os.path.join(d, "ckpt"))
            open(os.path.join(d, "ckpt", "config.yaml"), "w").write(f"seed: 42\nmethod: {method}   # x\n")
            assert of(d) == expect
            open(os.path.join(d, "distill_method"), "w").write("eopd\n")   # the record file wins
            assert of(d) == "eopd"


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:
                fails += 1
                print(f"FAIL {name}: {e!r}")
    sys.exit(1 if fails else 0)
