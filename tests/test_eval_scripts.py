"""CPU tests of the evaluation shell scripts (no GPU, no Ray):

  * `bash -n` of scripts/lib/eval_cell.sh, scripts/stage5_eval.sh;
  * eval_cell.sh renders the same `ray start` arguments and the same final veRL command as the original
    eval_seed_job.sh for one cell. `ray` and the final `python3 -m verl.trainer.main_ppo` are replaced by exported
    bash functions that only record their arguments (checked to be active before anything runs); every other step of
    both scripts runs for real (env activation, config rendering, the launcher's argument assembly).
      - with OO_ROOT=<original research code, not included> and RUN_VERL=<OO>/e2opsd/scripts/_run_verl.sh: the argument lists are identical;
      - with the OPSE launcher scripts/lib/run_verl.sh: the resolved Hydra overrides (last one wins) are identical
        except the grader path (src/verl_reward.py -> opse/distill/reward.py, same compute_score), the
        dropped +data.thinking_system_prompt=false (read by neither main_ppo nor the fork) and the added run-dir
        outputs (hydra.run.dir, the loggers' paths in the Ray runtime_env), which only move files;
  * the cell runs outside the checkout: `ray start` and veRL run from the eval dir, every output path of the job
    points into the cell's run dir, and nothing is created in the repository; it needs no training data (veRL's
    train file is the combined benchmark parquet);
  * eval_cell.sh DRY_RUN=1 prints the commands and creates no eval dir (and only reports eval sets that are not
    downloaded); without DRY_RUN a missing eval set exits 2 before anything runs;
  * for every benchmark, the default (unused) train file of a cell holds at least one full train batch: veRL builds
    its train loader with drop_last and asserts it is not empty, even for val_only (needs the downloaded eval sets);
  * stage5_eval.sh DRY_RUN=1 lists, for a stage-4 run, the 3 AMC23 cells per step (the test sets wait for the selected
    step; EVAL_SCOPE=all: the 12 cells per step) with their state (done / ready / waiting-for-model) and the
    paths $OUT_DIR/<run>/hf/step-N -> $OUT_DIR/<run>/eval/step-N, base -> $OUT_DIR/base/eval (12 cells),
    EVAL_MODEL=<dir> NAME STEP -> $OUT_DIR/NAME/eval/step-STEP (and refuses bad EVAL_MODEL uses); without DRY_RUN
    and without the eval sets it exits 2;
  * stage5_eval.sh end to end with stub cells whose scores depend on the step: AMC23 on every step, then AIME24,
    AIME25 and HMMT25 on the step with the highest AMC23 only (an exact tie: the earlier step), the table's AMC23-only
    rows and the selected step, a rerun with nothing to do;
  * stage5_eval.sh end to end with a fake cell script (E2_OUTPUTS): GPU slots, retry of a failed cell, table refresh
    against the base eval in $OUT_DIR/base/eval; the same for an arbitrary model dir (EVAL_MODEL);
  * run_pipeline.sh EVAL=local with a stub cell script: base cells claimed by another live runner (e.g. the pipeline
    of a second method sharing OUT_DIR) do not stop the steps' eval; the pipeline evaluates its steps and exits 1, and
    a rerun once the claims are gone evaluates the base model and exits 0.

    PYTHONPATH=$OPSE_ROOT <distill-env python> -m pytest -q tests/test_eval_scripts.py
    (optional OO_ROOT, E2_OUTPUTS, OPSE_REF_DATA)
    (also runnable as python tests/test_eval_scripts.py)
The distillation env must be activatable through env.sh / env.local.sh (DISTILL_ACTIVATE).
"""
import os
import re
import subprocess
import sys
import tempfile

from _ref_data import REF_DATA, launcher_data_dir, need_eval_sets

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OO_ROOT = os.environ.get("OO_ROOT", "")
SCRIPTS = ["scripts/lib/eval_cell.sh", "scripts/stage5_eval.sh"]

# exported stubs: `ray` records its args; python3 -m verl.trainer.main_ppo records its args; both record their working
# directory; any other python3 call runs the real interpreter. A child bash prefers an exported function over a PATH
# lookup, so env activation (which prepends the env's bin dirs) cannot bypass them.
STUBS = r'''
python3() {
  if [ "$1" = -m ] && [ "$2" = verl.trainer.main_ppo ]; then printf '%s\n' "$@" > "$CAP.cmd"; pwd > "$CAP.cmd_cwd"; return 0; fi
  command python3 "$@"
}
ray() { printf '%s\n' "$@" > "$CAP.ray"; pwd > "$CAP.ray_cwd"; }
export -f python3 ray
[ "$(bash -c 'type -t ray; type -t python3' | tr '\n' ' ')" = "function function " ] || { echo "stubs inactive"; exit 99; }
'''


class Skip(Exception):
    pass


def _skip(msg):
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(msg)
    raise Skip(msg)


def _bash(script, env, cwd=None):
    return subprocess.run(["bash", "-c", script], env=dict(os.environ, **env), capture_output=True, text=True, cwd=cwd)


def test_bash_syntax():
    for s in SCRIPTS:
        p = subprocess.run(["bash", "-n", os.path.join(ROOT, s)], capture_output=True, text=True)
        assert p.returncode == 0, (s, p.stderr)


def _cell(td, tag, script, extra, cwd=None):
    """Run one stubbed cell; return (main_ppo args, ray args)."""
    cap = os.path.join(td, tag)
    out = os.path.join(td, f"eval_{tag}")
    env = {"CAP": cap, "DATA_DIR": launcher_data_dir(td), "OUT_DIR": os.path.join(td, f"out_{tag}"),
           "LOG_DIR": os.path.join(td, "logs"), "RUNTIME_CACHE": os.path.join(td, "cache"),
           "MODEL": "/models/syn_ead_hN/hf/step-160", "OUT": out, "SEED": "17", "DS": "aime24", "NG": "1",
           "EVAL_PORT_KEY": "987", "RAY_TMP_ROOT": os.path.join(td, "raytmp"),
           "BASE_MODEL": "/models/Qwen3-4B-Instruct-2507"}
    env.update(extra)
    p = _bash(STUBS + f'bash "{script}"', env, cwd=cwd)
    assert p.returncode != 99, "stubs inactive"
    if not os.path.exists(cap + ".cmd"):
        if "DISTILL_ACTIVATE failed" in p.stdout + p.stderr:
            _skip("distillation env not available")
        raise AssertionError(f"{tag}: no veRL command recorded\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
    return open(cap + ".cmd").read().splitlines(), open(cap + ".ray").read().splitlines()


def _overrides(cmd):
    """Resolved Hydra overrides of a recorded command: {key without '+': value}, later entries win."""
    assert cmd[:2] == ["-m", "verl.trainer.main_ppo"], cmd[:2]
    res = {}
    for a in cmd[2:]:
        k, _, v = a.partition("=")
        res[k.lstrip("+")] = v
    return res


def test_cell_command_matches_original():
    if not OO_ROOT:
        _skip("OO_ROOT not set")
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        # the original cell passes train_dataset=syn_hN, whose train.parquet its launcher checks for: a placeholder
        # (veRL never reads it in a val_only run), and the same EVAL_TRAIN_DATASET for the OPSE cell
        data = launcher_data_dir(td)
        same = {"DATA_DIR": data, "EVAL_TRAIN_DATASET": "syn_hN"}
        # the original package activates the same distillation env as this checkout's env.sh / env.local.sh (its
        # variable for the activation command is EAD_ACTIVATE)
        act = _bash(f'source "{ROOT}/env.sh" && printf %s "$DISTILL_ACTIVATE"', {}).stdout
        old_cmd, old_ray = _cell(td, "oo", os.path.join(OO_ROOT, "e2opsd/jobs/eval_seed_job.sh"),
                                 dict(same, OURS_ROOT=OO_ROOT, EAD_ACTIVATE=act))
        # the same launcher: argument lists identical
        cmd, ray = _cell(td, "so_oolauncher", os.path.join(ROOT, "scripts/lib/eval_cell.sh"),
                         dict(same, RUN_VERL=os.path.join(OO_ROOT, "e2opsd/scripts/_run_verl.sh")))
        norm = lambda c, t: [a.replace(os.path.join(td, f"eval_{t}"), "OUT") for a in c]
        assert norm(cmd, "so_oolauncher") == norm(old_cmd, "oo")
        assert ray == old_ray
        # the OPSE launcher: same resolved overrides except the grader path
        cmd, ray = _cell(td, "so", os.path.join(ROOT, "scripts/lib/eval_cell.sh"), same)
        assert ray == old_ray
        new, old = _overrides(norm(cmd, "so")), _overrides(norm(old_cmd, "oo"))
        diff = {k: (old.get(k), new.get(k)) for k in set(old) | set(new) if old.get(k) != new.get(k)}
        # data.thinking_system_prompt: the original launcher always added it; verl.trainer.main_ppo and the fork
        # never read it (checked below), so the OPSE launcher drops it
        assert diff.pop("data.thinking_system_prompt", None) in (None, ("false", None)), diff
        assert not subprocess.run(["grep", "-rlq", "thinking_system_prompt", os.path.join(ROOT, "third_party",
                                   "verl_distill", "verl")]).returncode == 0
        reward = diff.pop("reward.custom_reward_function.path")
        assert reward[0] == "src/verl_reward.py" and os.path.samefile(reward[1], os.path.join(
            ROOT, "opse/distill/reward.py")), reward
        # added: every output of the job goes to the cell's run dir (only files move; nothing the eval computes)
        for k, v in RUN_DIR_OVERRIDES.items():
            assert diff.pop(k) == (None, v.format(run="OUT/seed_17_aime24")), k
        assert diff == {}, diff
        for k, v in {"trainer.val_only": "True", "data.val_batch_size": "32", "actor_rollout_ref.rollout.val_kwargs.n":
                     "16", "actor_rollout_ref.rollout.val_kwargs.seed": "17",
                     "actor_rollout_ref.rollout.val_kwargs.temperature": "0.6",
                     "actor_rollout_ref.rollout.val_kwargs.top_p": "0.95",
                     "actor_rollout_ref.rollout.val_kwargs.top_k": "20",
                     "actor_rollout_ref.rollout.custom.val_response_length": "38912",
                     "actor_rollout_ref.rollout.max_model_len": "40960",
                     "data.val_files": os.path.join(data, "verl/aime24/val.parquet"),
                     "data.train_files": os.path.join(data, "verl/syn_hN/train.parquet"),
                     "actor_rollout_ref.model.path": "/models/syn_ead_hN/hf/step-160",
                     "trainer.default_local_dir": "OUT/seed_17_aime24"}.items():
            assert new[k] == v, (k, new[k], v)


RUN_DIR_OVERRIDES = {"hydra.run.dir": "{run}/hydra",
                     "ray_kwargs.ray_init.runtime_env.env_vars.TENSORBOARD_DIR": "{run}/tensorboard_log/",
                     "ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH": "{run}/metrics.jsonl"}


def test_cell_runs_outside_repo():
    """Started from the repository root, a cell starts Ray and veRL in its eval dir, points Hydra's job dir and the
    Ray workers' metrics / TensorBoard paths into its run dir, and creates nothing in the repository."""
    before = sorted(os.listdir(ROOT))
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        cmd, _ = _cell(td, "so", os.path.join(ROOT, "scripts/lib/eval_cell.sh"), {}, cwd=ROOT)
        out = os.path.join(td, "eval_so")
        run = os.path.join(out, "seed_17_aime24")
        assert open(os.path.join(td, "so.ray_cwd")).read().strip() == out
        assert open(os.path.join(td, "so.cmd_cwd")).read().strip() == run
        new = _overrides(cmd)
        for k, v in RUN_DIR_OVERRIDES.items():
            assert new[k] == v.format(run=run), (k, new[k])
        assert "ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_APPEND" not in new   # a fresh run dir
        # no training data needed: the combined benchmark parquet is veRL's (unread) train file
        data = launcher_data_dir(td)
        assert new["data.val_files"] == os.path.join(data, "verl/aime24/val.parquet")
        assert new["data.train_files"] == os.path.join(data, "verl/amc23+aime24+aime25+hmmt25/val.parquet")
        assert os.path.isfile(os.path.join(run, "config.yaml")) and os.path.isfile(os.path.join(run, "train_log.txt"))
    assert sorted(os.listdir(ROOT)) == before


def test_cell_dry_run():
    """A dry run also works before the eval sets are downloaded (it reports them); a real run exits 2."""
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        out = os.path.join(td, "out", "syn_ead_hN", "eval", "step-160")
        env = {"DRY_RUN": "1", "DATA_DIR": os.path.join(td, "no_data"), "OUT_DIR": os.path.join(td, "out"),
               "LOG_DIR": os.path.join(td, "logs"), "MODEL": "/m/hf/step-160", "OUT": out, "SEED": "42", "DS": "hmmt25"}
        p = _bash(f'bash "{ROOT}/scripts/lib/eval_cell.sh"', env)
        if "DISTILL_ACTIVATE failed" in p.stderr:
            _skip("distillation env not available")
        assert p.returncode == 0, p.stdout + p.stderr
        assert "ray start --head" in p.stdout and "trainer.val_only=True" in p.stdout
        assert f"-m opse.eval.manifest {out} 42 hmmt25" in p.stdout
        assert "verl.trainer.main_ppo" in p.stdout                       # the launcher's dry print
        miss = (f"eval_cell.sh: missing eval set(s) {td}/no_data/verl/hmmt25/val.parquet "
                f"{td}/no_data/verl/amc23+aime24+aime25+hmmt25/val.parquet: run python scripts/setup/download_eval_data.py")
        assert miss in p.stderr, p.stderr
        assert not os.path.exists(out)
        # not a dry run: refused before the env (which would create LOG_DIR), Ray or the eval dir
        env.pop("DRY_RUN")
        env["LOG_DIR"] = os.path.join(td, "logs_real")
        p = _bash(f'bash "{ROOT}/scripts/lib/eval_cell.sh"', dict(env, EVAL_PORT_KEY="987"))
        assert p.returncode == 2 and miss in p.stderr, p.stdout + p.stderr
        assert not os.path.exists(out) and not os.path.exists(env["LOG_DIR"])
        # EVAL_TRAIN_DATASET: the combined file is not needed
        p = _bash(f'bash "{ROOT}/scripts/lib/eval_cell.sh"', dict(env, EVAL_PORT_KEY="987", EVAL_TRAIN_DATASET="syn_hN"))
        assert p.returncode == 2 and p.stderr.startswith(
            f"eval_cell.sh: missing eval set(s) {td}/no_data/verl/hmmt25/val.parquet: "), p.stderr


def test_cell_default_train_file_holds_a_batch():
    """veRL's train loader (batch data.gen_batch_size or data.train_batch_size, drop_last=True) asserts it has at least
    one batch, also in a val_only run: for every benchmark, the cell's default train file must have that many rows."""
    import pandas as pd
    data = os.path.dirname(need_eval_sets(_skip))
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        for ds in ("amc23", "aime24", "aime25", "hmmt25"):
            p = _bash(f'bash "{ROOT}/scripts/lib/eval_cell.sh"',
                      {"DRY_RUN": "1", "DATA_DIR": data, "OUT_DIR": os.path.join(td, "out"),
                       "LOG_DIR": os.path.join(td, "logs"), "MODEL": "/m/hf/step-160",
                       "OUT": os.path.join(td, "out", "e"), "SEED": "17", "DS": ds})
            if "DISTILL_ACTIVATE failed" in p.stderr:
                _skip("distillation env not available")
            assert p.returncode == 0, p.stdout + p.stderr
            # the launcher's dry print: the final veRL command, one argument per line (last one wins)
            cmd = p.stdout.split("verl.trainer.main_ppo", 1)[1].split()
            new = {}
            for a in cmd:
                k, eq, v = a.partition("=")
                if eq:
                    new[k.lstrip("+")] = v
            batch = int(new.get("data.gen_batch_size", new["data.train_batch_size"]))
            assert batch == 32, batch
            assert new["data.val_files"] == os.path.join(data, "verl", ds, "val.parquet")
            rows = len(pd.read_parquet(new["data.train_files"]))
            assert rows >= batch, (ds, new["data.train_files"], rows, batch)


def test_stage5_dry_run():
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        o = os.path.join(td, "out")
        for s in (160, 170):
            os.makedirs(os.path.join(o, "syn_ead_hN", "hf", f"step-{s}"))
        open(os.path.join(o, "syn_ead_hN", "hf", "step-160", ".merged"), "w").close()
        done = os.path.join(o, "syn_ead_hN", "eval", "step-160", "seed_17_amc23", "rollout_details")
        os.makedirs(done)
        open(os.path.join(done, "val_step_0.jsonl"), "w").write("{}\n")
        env = {"DRY_RUN": "1", "OUT_DIR": o, "LOG_DIR": os.path.join(td, "logs"), "GPUS": "0,1",
               "DATA_DIR": launcher_data_dir(td)}
        # the paper's protocol: AMC23 only on every step, the test sets later on the selected step
        p = _bash(f'bash "{ROOT}/scripts/stage5_eval.sh" syn_ead_hN 160 170', env)
        if "DISTILL_ACTIVATE failed" in p.stderr:
            _skip("distillation env not available")
        assert p.returncode == 0, p.stdout + p.stderr
        st = re.findall(r"step (\d+) seed (\d+) (\w+): (\S+)  \((\S+)\)", p.stdout)
        assert len(st) == 6 and {x[2] for x in st} == {"amc23"}, p.stdout
        for s, seed, ds, state, cell in st:
            assert cell == os.path.join(o, "syn_ead_hN", "eval", f"step-{s}", f"seed_{seed}_{ds}")
            exp = "waiting-for-model" if s == "170" else ("done" if seed == "17" else "ready")
            assert state == exp, (s, seed, ds, state)
        assert "GPUs [0 1]; 5 cells pending" in p.stdout and "once every AMC23 cell is done" in p.stdout
        assert "first ready cell:" in p.stdout and "RUN_TAG_OVERRIDE=seed_42_amc23" in p.stdout
        # EVAL_SCOPE=all: the four benchmarks on every step
        p = _bash(f'bash "{ROOT}/scripts/stage5_eval.sh" syn_ead_hN 160 170', dict(env, EVAL_SCOPE="all"))
        assert p.returncode == 0, p.stdout + p.stderr
        st = re.findall(r"step (\d+) seed (\d+) (\w+): (\S+)  \((\S+)\)", p.stdout)
        assert len(st) == 24
        for s, seed, ds, state, cell in st:
            assert cell == os.path.join(o, "syn_ead_hN", "eval", f"step-{s}", f"seed_{seed}_{ds}")
            exp = "waiting-for-model" if s == "170" else ("done" if (seed, ds) == ("17", "amc23") else "ready")
            assert state == exp, (s, seed, ds, state)
        assert "GPUs [0 1]; 23 cells pending" in p.stdout
        assert "first ready cell:" in p.stdout and "RUN_TAG_OVERRIDE=seed_17_hmmt25" in p.stdout
        p = _bash(f'bash "{ROOT}/scripts/stage5_eval.sh" base', dict(env, BASE_MODEL=os.path.join(td, "nomodel")))
        assert p.returncode == 0, p.stdout + p.stderr
        assert p.stdout.count("waiting-for-model") == 12 and f"({o}/base/eval/seed_17_amc23)" in p.stdout
        # EVAL_MODEL: any HF model dir, once, under $OUT_DIR/NAME/eval/step-STEP (ready once it has config.json)
        m = os.path.join(td, "released_model")
        os.makedirs(m)
        p = _bash(f'bash "{ROOT}/scripts/stage5_eval.sh" released 160', dict(env, EVAL_MODEL=m))
        assert p.returncode == 0 and p.stdout.count("waiting-for-model") == 12, p.stdout + p.stderr
        open(os.path.join(m, "config.json"), "w").write("{}")
        p = _bash(f'bash "{ROOT}/scripts/stage5_eval.sh" released 160', dict(env, EVAL_MODEL=m))
        st = re.findall(r"step (\d+) seed (\d+) (\w+): (\S+)  \((\S+)\)", p.stdout)
        assert len(st) == 12 and all(x[3] == "ready" for x in st), p.stdout
        assert all(x[4] == os.path.join(o, "released", "eval", "step-160", f"seed_{x[1]}_{x[2]}") for x in st)
        assert f"MODEL_PATH_OVERRIDE={m} " in p.stdout and "train_files=" in p.stdout
        p = _bash(f'bash "{ROOT}/scripts/stage5_eval.sh" released', dict(env, EVAL_MODEL=m))
        assert re.findall(r"step (\d+) seed", p.stdout) == ["0"] * 12          # default STEP label 0
        for args in ("base", "released 160 200", "released x"):                # refused
            p = _bash(f'bash "{ROOT}/scripts/stage5_eval.sh" {args}', dict(env, EVAL_MODEL=m))
            assert p.returncode == 1 and p.stderr.startswith("stage5_eval.sh: "), (args, p.stdout, p.stderr)
        # eval sets not downloaded: a dry run reports them, a real run exits 2 before claiming anything
        nod = dict(env, DATA_DIR=os.path.join(td, "no_data"))
        p = _bash(f'bash "{ROOT}/scripts/stage5_eval.sh" syn_ead_hN 160', nod)
        assert p.returncode == 0 and "download_eval_data.py" in p.stderr, p.stdout + p.stderr
        nod.pop("DRY_RUN")
        p = _bash(f'bash "{ROOT}/scripts/stage5_eval.sh" syn_ead_hN 160', nod)
        assert p.returncode == 2 and p.stderr.startswith(f"stage5_eval.sh: missing eval set(s) {td}/no_data/verl/amc23/"), \
            p.stdout + p.stderr
        assert "run python scripts/setup/download_eval_data.py" in p.stderr
        assert not os.path.exists(os.path.join(o, "syn_ead_hN", "eval", "step-160", "seed_17_aime24.lclaim"))


FAKE_CELL = r"""#!/bin/bash
# stands in for eval_cell.sh: links one cell of a real eval ($SRC) into $OUT; the cell named $FAIL_ONCE fails on its
# first attempt (leaving a partial dir behind, as a crashed run does)
c=$OUT/seed_${SEED}_${DS}
if [ "seed_${SEED}_${DS}" = "$FAIL_ONCE" ] && [ ! -f "$TD/failed_once" ]; then
  touch "$TD/failed_once"; mkdir -p "$c/rollout_details"; exit 1; fi
echo "$CUDA_VISIBLE_DEVICES $NG $EVAL_PORT_KEY $MODEL" >> "$TD/calls"
mkdir -p "$c/rollout_details"
for f in val_step_0.jsonl eval_metadata_step_0.json; do ln -s "$SRC/seed_${SEED}_${DS}/rollout_details/$f" "$c/rollout_details/$f"; done
"""


def _fake_eval_tree(td):
    """(step-160 eval dir of the original EAD run, OUT_DIR under td with the original base eval linked into
    $OUT_DIR/base/eval cell by cell) or skip without E2_OUTPUTS."""
    e2 = os.environ.get("E2_OUTPUTS", "")
    src = os.path.join(e2, "syn_ead_hN", "eval_strict", "step-160")
    base = os.path.join(e2, "eval_base")
    if not e2 or not os.path.isdir(src) or not os.path.isdir(base):
        _skip("E2_OUTPUTS not set")
    o = os.path.join(td, "out")
    for s in (17, 42, 1234):
        for ds in ("amc23", "aime24", "aime25", "hmmt25"):
            od = os.path.join(o, "base", "eval", f"seed_{s}_{ds}", "rollout_details")
            os.makedirs(od)
            for f in ("val_step_0.jsonl", "eval_metadata_step_0.json"):
                os.symlink(os.path.join(base, f"seed_{s}_{ds}", "rollout_details", f), os.path.join(od, f))
    return src, o


def test_stage5_queue_with_fake_cells():
    """The local queue end to end on CPU: claims, the per-GPU slots, a failed attempt moved to .failed/ and retried,
    a rerun that finds nothing to do, and the table refresh, with a fake cell script that links the cells of the real step-160
    eval (E2_OUTPUTS) and the real base eval in $OUT_DIR/base/eval. The resulting table row shows the published
    numbers (and equals the @hN:160 row of the reference curve, with OPSE_REF_DATA)."""
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        src, o = _fake_eval_tree(td)
        os.makedirs(os.path.join(o, "syn_ead_hN", "hf", "step-160"))
        open(os.path.join(o, "syn_ead_hN", "hf", "step-160", ".merged"), "w").close()
        cell = os.path.join(td, "fake_cell.sh")
        open(cell, "w").write(FAKE_CELL)
        env = {"OUT_DIR": o, "LOG_DIR": os.path.join(td, "logs"), "GPUS": "97,98", "KILL_GPU_PROCS": "0",
               "EVAL_CELL": cell, "SRC": src, "TD": td, "FAIL_ONCE": "seed_42_aime25", "DATA_DIR": launcher_data_dir(td)}
        run = lambda: _bash(f'bash "{ROOT}/scripts/stage5_eval.sh" syn_ead_hN 160', env)
        locks = [f"/tmp/eval38k_gpu{g}_{os.environ.get('USER', '')}.lock" for g in (97, 98)]
        stale = [x for x in locks if os.path.exists(x)]
        try:
            _queue_checks(run, td, o)
        finally:
            for x in locks:
                if x not in stale and os.path.exists(x):
                    os.remove(x)


def _queue_checks(run, td, o, name="syn_ead_hN", model=None):
    """Assertions of test_stage5_queue_with_fake_cells (run = one stage5_eval.sh invocation)."""
    model = model or f"{o}/syn_ead_hN/hf/step-160"
    p = run()
    if "DISTILL_ACTIVATE failed" in p.stdout + p.stderr:
        _skip("distillation env not available")
    assert p.returncode == 0, p.stdout + p.stderr
    ev = os.path.join(o, name, "eval", "step-160")
    assert f"FAILED {name} step-160_seed_42_aime25 rc 1" in p.stdout        # retried in the same invocation
    assert "0 cells not done" in p.stdout
    assert len(os.listdir(os.path.join(ev, ".failed"))) == 1                # the crashed attempt, moved aside
    assert not [f for f in os.listdir(ev) if f.endswith(".lclaim")]
    calls = open(os.path.join(td, "calls")).read().splitlines()
    assert len(calls) == 12 and {c.split()[0] for c in calls} <= {"97", "98"}
    assert all(c.split()[1:] in (["1", "797", model], ["1", "798", model]) for c in calls)
    assert re.search(r"table: \S+ \(60\.7 \(\+5\.1±1\.0\)\)", p.stdout), p.stdout   # the queue log line
    p = run()                                                               # resumable: nothing left to do
    assert p.returncode == 0 and "0 cells not done" in p.stdout
    assert len(open(os.path.join(td, "calls")).read().splitlines()) == 12
    table = open(os.path.join(o, name, "eval_38k_table.txt")).read()
    assert table.splitlines()[0] == f"base: {o}/base/eval", table
    row = [x for x in table.splitlines() if x.startswith(f"{name}:160")]
    assert len(row) == 1 and row[0].rstrip().endswith("60.7 (+5.1±1.0)"), table
    ref_dir = os.path.join(REF_DATA, "reference")
    if REF_DATA and os.path.isfile(os.path.join(ref_dir, "hN_38k.json")):
        ref = _bash(f'source "{ROOT}/scripts/lib/distill_env.sh" && python -m opse.eval.table @hN:160',
                    {"OUT_DIR": os.path.join(td, "ref_out"), "LOG_DIR": os.path.join(td, "logs"),
                     "EVAL_REF_DIR": ref_dir}).stdout
        assert row[0][22:] == [x for x in ref.splitlines() if x.startswith("ref hN:160")][0][22:]


def test_stage5_eval_model_with_fake_cells():
    """EVAL_MODEL=<HF model dir> stage5_eval.sh released 160: the same queue for a model dir outside $OUT_DIR (the
    released checkpoint), with the cells of the real step-160 eval (E2_OUTPUTS) standing in: every cell gets that dir
    as MODEL and the table row released:160 shows the published numbers."""
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        src, o = _fake_eval_tree(td)
        m = os.path.join(td, "models", "OPSE-Qwen3-4B-Instruct-2507")
        os.makedirs(m)
        open(os.path.join(m, "config.json"), "w").write("{}")
        cell = os.path.join(td, "fake_cell.sh")
        open(cell, "w").write(FAKE_CELL)
        env = {"OUT_DIR": o, "LOG_DIR": os.path.join(td, "logs"), "GPUS": "97,98", "KILL_GPU_PROCS": "0",
               "EVAL_CELL": cell, "SRC": src, "TD": td, "FAIL_ONCE": "seed_42_aime25", "EVAL_MODEL": m,
               "DATA_DIR": launcher_data_dir(td)}
        run = lambda: _bash(f'bash "{ROOT}/scripts/stage5_eval.sh" released 160', env)
        locks = [f"/tmp/eval38k_gpu{g}_{os.environ.get('USER', '')}.lock" for g in (97, 98)]
        stale = [x for x in locks if os.path.exists(x)]
        try:
            _queue_checks(run, td, o, name="released", model=m)
            assert not os.path.exists(os.path.join(o, "released", "hf"))
        finally:
            for x in locks:
                if x not in stale and os.path.exists(x):
                    os.remove(x)


STEP_CELL = r"""#!/bin/bash
# stands in for eval_cell.sh: records the call and writes a finished cell of two prompts; the second one is solved only
# at step $BEST (so AMC23 is highest there; with BEST unset every step scores the same)
echo "$CUDA_VISIBLE_DEVICES $MODEL $OUT $SEED $DS" >> "$TD/calls"
d=$OUT/seed_${SEED}_${DS}/rollout_details
mkdir -p "$d"
a=0; [ "${MODEL##*step-}" = "${BEST:-}" ] && a=1
printf '{"prompt_hash": "p0", "acc": 1, "sample_idx": 0, "eval_seed": 1}\n{"prompt_hash": "p1", "acc": %s, "sample_idx": 0, "eval_seed": 2}\n' $a > "$d/val_step_0.jsonl"
"""


def _queue_env(td, cell, gpus):
    """Environment of a stubbed stage5_eval.sh run on this machine: the given (fake) GPU ids, the cell stub, a
    distillation env that is the test interpreter (for the table and the selection), and a no-op flock where the
    system has none (macOS)."""
    import shutil
    b = os.path.join(td, "bin")
    os.makedirs(b, exist_ok=True)
    os.symlink(sys.executable, os.path.join(b, "python"))
    if not shutil.which("flock"):
        open(os.path.join(b, "flock"), "w").write("#!/bin/sh\nexit 0\n")
        os.chmod(os.path.join(b, "flock"), 0o755)
    return {"OUT_DIR": os.path.join(td, "out"), "LOG_DIR": os.path.join(td, "logs"), "GPUS": gpus,
            "KILL_GPU_PROCS": "0", "EVAL_CELL": cell, "TD": td, "DATA_DIR": launcher_data_dir(td),
            "DISTILL_ACTIVATE": "true", "PATH": b + os.pathsep + os.environ["PATH"]}


def test_stage5_two_phase_with_stub_cells():
    """A stage-4 run (EVAL_SCOPE=select, the default): AMC23 on every step first, then AIME24, AIME25 and HMMT25 on the
    step with the highest AMC23 only. The table shows the other steps as AMC23-only rows, the selected step in full,
    and names it; a rerun has nothing to do; with equal AMC23 scores the earlier step is selected."""
    gpus = (91, 92)
    locks = [f"/tmp/eval38k_gpu{g}_{os.environ.get('USER', '')}.lock" for g in gpus]
    stale = [x for x in locks if os.path.exists(x)]
    try:
        # an activation command that prints (to stdout) must not leak into the selected step
        for best, expect, activate in (("170", "170", "true"), ("", "160", "true"), ("180", "180", "echo venv ready")):
            with tempfile.TemporaryDirectory(dir="/tmp") as td:
                cell = os.path.join(td, "step_cell.sh")
                open(cell, "w").write(STEP_CELL)
                env = dict(_queue_env(td, cell, ",".join(map(str, gpus))), BEST=best, DISTILL_ACTIVATE=activate)
                o = env["OUT_DIR"]
                for s in (160, 170, 180):
                    os.makedirs(os.path.join(o, "syn_opsd_hN", "hf", f"step-{s}"))
                    open(os.path.join(o, "syn_opsd_hN", "hf", f"step-{s}", ".merged"), "w").close()
                run = lambda: _bash(f'bash "{ROOT}/scripts/stage5_eval.sh" syn_opsd_hN 160 170 180', env)
                p = run()
                assert p.returncode == 0, p.stdout + p.stderr
                assert f"selected step {expect} (highest AMC23 of steps [160 170 180])" in p.stdout, p.stdout
                calls = [c.split() for c in open(os.path.join(td, "calls")).read().splitlines()]
                val = [c for c in calls if c[4] == "amc23"]
                test = [c for c in calls if c[4] != "amc23"]
                assert len(val) == 9 and {c[1].rsplit("-", 1)[1] for c in val} == {"160", "170", "180"}, calls
                assert len(test) == 9 and {c[1].rsplit("-", 1)[1] for c in test} == {expect}, calls
                assert {c[4] for c in test} == {"aime24", "aime25", "hmmt25"}
                assert calls.index(test[0]) > max(calls.index(c) for c in val)        # the test phase comes last
                table = open(os.path.join(o, "syn_opsd_hN", "eval_38k_table.txt")).read()
                rows = {r.split()[0].rstrip("!"): r for r in table.splitlines() if r.startswith("syn_opsd_hN:")}
                assert set(rows) == {"syn_opsd_hN:160", "syn_opsd_hN:170", "syn_opsd_hN:180"}, table
                for s, r in rows.items():
                    assert ("AMC23 only" in r) == (s != f"syn_opsd_hN:{expect}"), (s, r)
                assert f"selected syn_opsd_hN:{expect} (highest AMC23 of the 3 evaluated steps 160..180" in table
                assert "avg4" in [x for x in table.splitlines() if x.startswith("selected ")][0]
                p = run()                                                    # resumable: nothing left to do
                assert p.returncode == 0 and "0 cells not done" in p.stdout, p.stdout
                assert len(open(os.path.join(td, "calls")).read().splitlines()) == 18
    finally:
        for x in locks:
            if x not in stale and os.path.exists(x):
                os.remove(x)


STUB_CELL = r"""#!/bin/bash
# stands in for eval_cell.sh: records the call and writes a non-empty val_step_0.jsonl (a finished cell)
echo "$CUDA_VISIBLE_DEVICES $MODEL $OUT $SEED $DS" >> "$TD/calls"
mkdir -p "$OUT/seed_${SEED}_${DS}/rollout_details"
echo '{"prompt_hash": "x", "acc": 1, "sample_idx": 0, "eval_seed": 0}' > "$OUT/seed_${SEED}_${DS}/rollout_details/val_step_0.jsonl"
"""


def test_pipeline_eval_local_base_claimed_elsewhere():
    """run_pipeline.sh EVAL=local (stage 4 merged) while another live runner holds the 12 base cells: the steps are
    evaluated anyway and the pipeline exits 1 (base incomplete, claims untouched); once the claims are gone, a rerun
    evaluates only the base model and exits 0."""
    import time
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        data = launcher_data_dir(td)
        os.makedirs(os.path.join(data, "verl", "syn_hN"), exist_ok=True)
        open(os.path.join(data, "verl", "syn_hN", "rows.txt"), "w").close()   # a finished selection
        model = os.path.join(td, "models", "Qwen3-4B-Instruct-2507")
        os.makedirs(model)
        open(os.path.join(model, "config.json"), "w").write("{}")
        o = os.path.join(td, "out")
        for s in (160, 200):
            os.makedirs(os.path.join(o, "syn_opsd_hN", "hf", f"step-{s}"))
            open(os.path.join(o, "syn_opsd_hN", "hf", f"step-{s}", ".merged"), "w").close()
        base = os.path.join(o, "base", "eval")
        claims = []
        for seed in (17, 42, 1234):
            for ds in ("amc23", "aime24", "aime25", "hmmt25"):
                c = os.path.join(base, f"seed_{seed}_{ds}.lclaim")
                os.makedirs(c)
                open(os.path.join(c, "owner"), "w").write(f"otherhost 12345 {int(time.time())}\n")
                claims.append(c)
        cell = os.path.join(td, "stub_cell.sh")
        open(cell, "w").write(STUB_CELL)
        env = {"DATA_DIR": data, "OUT_DIR": o, "LOG_DIR": os.path.join(td, "logs"), "BASE_MODEL": model,
               "EMB_MODEL": os.path.join(td, "no_emb_model"), "CKPT_DIR": os.path.join(td, "ckpt"),
               "GEN_OUT": os.path.join(td, "gen_out"), "EVAL": "local", "GPUS": "95,96", "KILL_GPU_PROCS": "0",
               "EVAL_CELL": cell, "TD": td, "DRY_RUN": "0", "TAG": "", "KL_TOKENS": "10", "DISTILL_METHOD": "opsd",
               "EVAL_STEPS": "160 200", "EVAL_BASE": "1", "FOLLOW": "0"}
        run = lambda: _bash(f'bash "{ROOT}/scripts/run_pipeline.sh"', env)
        locks = [f"/tmp/eval38k_gpu{g}_{os.environ.get('USER', '')}.lock" for g in (95, 96)]
        stale = [x for x in locks if os.path.exists(x)]
        try:
            p = run()
            if "distillation env missing or broken" in p.stdout + p.stderr:
                _skip("distillation env not available")
            assert p.returncode == 1, p.stdout + p.stderr
            assert "stage 5 (base): incomplete" in p.stdout and "stage 5 (base) incomplete" in p.stdout, p.stdout
            assert "DONE" not in p.stdout
            calls = open(os.path.join(td, "calls")).read().splitlines()
            # AMC23 on both steps, then the test sets on the selected one (equal scores: the earlier step, 160)
            assert len(calls) == 15 and not [c for c in calls if c.split()[1] == model], calls
            for s, n in ((160, 12), (200, 3)):
                ev = os.path.join(o, "syn_opsd_hN", "eval", f"step-{s}")
                assert len([d for d in os.listdir(ev) if d.startswith("seed_") and not d.endswith(".lclaim")]) == n
            assert all(open(os.path.join(c, "owner")).read().startswith("otherhost ") for c in claims)
            assert not [d for d in os.listdir(base) if not d.endswith(".lclaim")]
            for c in claims:                                     # the other runner is gone (it released its claims)
                os.remove(os.path.join(c, "owner"))
                os.rmdir(c)
            p = run()
            assert p.returncode == 0 and "DONE" in p.stdout and "incomplete" not in p.stdout, p.stdout + p.stderr
            calls = open(os.path.join(td, "calls")).read().splitlines()
            assert len(calls) == 27 and len([c for c in calls[15:] if c.split()[1] == model]) == 12, calls   # + the base model
        finally:
            for x in locks:
                if x not in stale and os.path.exists(x):
                    os.remove(x)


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
