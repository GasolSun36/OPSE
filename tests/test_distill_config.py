"""CPU equivalence tests of the stage-4 launch configuration, for each DISTILL_METHOD (opsd, ead, eopd).

Renders the fully resolved veRL/Hydra config of a stage-4 run, without GPUs or Ray, and compares it:
  ours  scripts/stage4_distill.sh (DRY_RUN=1) renders configs/distill_qwen3_4b_instruct.yaml +
        configs/distill_methods/<method>.yaml; scripts/lib/run_verl.sh (RUN_VERL_DRY_RUN=1) turns it into the veRL
        command with the overrides stage4_distill.sh adds (resumed launch); composed with Hydra exactly as
        opse.distill.train.main does
  oo    E2-OPSD's _run_verl.sh with the overrides and *_OVERRIDE variables of its
        scripts/release/train_qwen3_4b_instruct.sh for the corresponding config (the final `python3 -m` is caught by a
        shim), composed the same way:
          ead   configs/qwen3_4b_instruct/syn_ead_hN.yaml of the original code (OO_ROOT/e2opsd)
          opsd  configs/qwen3_4b_instruct/syn_opsd_gA2.yaml of E2-OPSD (E2_ROOT), launched on syn_hN (train_dataset=)
          eopd  the 4B port of E2-OPSD's configs/release/qwen3_1_7b_thinking/eopd.yaml: syn_opsd_gA2.yaml (the 4B
                synthetic-data recipe) with every key in which the release eopd.yaml differs from the release opsd.yaml
                (method and loss keys, calculate_entropy, save_best_only_keep_latest), launched as the release
                script launches `eopd` (entry src.eopd_main, actor checkpoint.save_contents=[hf_model], KL loss on)
  real  the config the original run printed at its last launch (E2_ROOT/outputs/qwen3_4b_instruct/<run>/train_360/
        train_log.txt): syn_ead_hN for EAD, syn_opsd_gA2 for OPSD (trained on syn_gA2, so its train file differs)
and checks that every key is equal except an explicit list of path / name / dead-switch keys and the run-dir outputs
(EXPECTED_* below), and for EOPD the checkpoint and KL keys of EXPECTED_EOPD (see there).

    OO_ROOT=<original research code> E2_ROOT=<E2-OPSD> PATH=<distill env bin>:$PATH PYTHONPATH=$OPSE_ROOT:$VERL_DISTILL \\
      python -m pytest -q tests/test_distill_config.py        (or: python tests/test_distill_config.py)

The EAD comparison is skipped when OO_ROOT is missing, the OPSD / EOPD ones and the real-run ones when E2_ROOT is.
"""
import ast
import json
import os
import re
import stat
import subprocess
import sys
import tempfile

import yaml

from _ref_data import launcher_data_dir

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OO_ROOT = os.environ.get("OO_ROOT", "")
E2_ROOT = os.environ.get("E2_ROOT", "")
BASE_MODEL = "/models/Qwen3-4B-Instruct-2507"          # any path: only compared, never opened
METHODS = ("opsd", "ead", "eopd")
LOSS_MODE = {"opsd": "opsd", "ead": "e2opsd", "eopd": "eopd"}
REAL_RUN = {"ead": "syn_ead_hN", "opsd": "syn_opsd_gA2"}

# keys that differ by construction (paths and run names), ours vs the original launcher
EXPECTED_PATH_KEYS = {
    "trainer.default_local_dir",            # $OUT_DIR/<run>/ckpt vs .../<run>/train_360
    "trainer.experiment_name",              # logging name
    "trainer.project_name",                 # logging name
    "actor_rollout_ref.rollout.trace.experiment_name",   # interpolated from the trainer's logging names
    "actor_rollout_ref.rollout.trace.project_name",
    "reward.custom_reward_function.path",   # opse/distill/reward.py vs src/verl_reward.py (same function)
}
# dead switches removed from the command line: read only by pruned branches (EGT retrieval and its guard, thinking
# system prompt, which the prompt builders ignore); ead_only_ablation is passed for EAD only
EXPECTED_REMOVED_KEYS = {
    "actor_rollout_ref.rollout.custom.egt",
    "actor_rollout_ref.rollout.custom.thinking_system_prompt",
    "data.thinking_system_prompt",
}
EXPECTED_REMOVED_KEYS_EAD = EXPECTED_REMOVED_KEYS | {"actor_rollout_ref.rollout.custom.ead_only_ablation"}
# added by run_verl.sh so that every output of the job lands in the run dir (Hydra's job dir is not part of the
# composed config; these only tell the Ray workers where metrics.jsonl and tensorboard_log/ are)
RUN_DIR_ENV = "ray_kwargs.ray_init.runtime_env.env_vars."
EXPECTED_ADDED_KEYS = {RUN_DIR_ENV + "TENSORBOARD_DIR", RUN_DIR_ENV + "VERL_FILE_LOGGER_PATH",
                       RUN_DIR_ENV + "VERL_FILE_LOGGER_APPEND"}
# the real runs used the live (pre-port) paths and the live model / data locations
EXPECTED_REAL_KEYS = EXPECTED_PATH_KEYS | {"actor_rollout_ref.model.path",
                                           "actor_rollout_ref.rollout.prometheus.served_model_name",
                                           "data.train_files", "data.val_files"}
# OPSD + EOPD, ours vs E2-OPSD's launch of eopd: (original, ours) of the keys that differ, none of them read by the loss
#  - checkpoints: E2-OPSD's EOPD entry keeps only the best-validation checkpoint as a Hugging Face export
#    (src/hf_best_checkpoint.py: save_contents [hf_model], save_best_only_keep_latest false); it cannot resume and
#    leaves no FSDP checkpoint for scripts/merge_watch.sh. Ours keeps the shared full checkpoints of every method.
#  - use_kl_loss: the release launcher leaves the reference-policy KL term on for eopd, at kl_loss_coef 0 (both); with
#    a zero coefficient it adds exactly 0 to the loss and its gradient, so ours drops it (and the reference worker's
#    forward), as E2-OPSD's 4B launcher does for OPSD and EAD.
EXPECTED_EOPD = {
    "actor_rollout_ref.actor.checkpoint.save_contents": (["hf_model"], ["model", "optimizer", "extra"]),
    "actor_rollout_ref.actor.checkpoint.load_contents": (["hf_model"], ["model", "optimizer", "extra"]),
    "trainer.save_best_only_keep_latest": (False, True),
    "actor_rollout_ref.actor.use_kl_loss": (True, False),
}


def _skip(msg):
    try:
        import pytest
        pytest.skip(msg)
    except ImportError:
        print("SKIP:", msg)
        raise SystemExit(0)


def _python():
    return sys.executable


def _render(template, out, extra_env):
    env = dict(os.environ, **extra_env)
    code = "import os,sys; open(sys.argv[2],'w').write(os.path.expandvars(open(sys.argv[1]).read()))"
    subprocess.run([_python(), "-c", code, template, out], env=env, check=True)


def _env(tmp, **kw):
    env = dict(os.environ)
    # the benchmark parquets and a placeholder syn_hN/train.parquet: the launchers check that both exist
    env.update({"OUT_DIR": os.path.join(tmp, "out"), "DATA_DIR": launcher_data_dir(tmp), "BASE_MODEL": BASE_MODEL,
                "LOG_DIR": os.path.join(tmp, "logs"), "PATH": os.path.dirname(_python()) + ":" + env["PATH"]})
    for k in ("DISTILL_METHOD", "RUN", "TRAIN_DATASET", "TOTAL_STEPS", "DRY_RUN", "RUN_VERL_DRY_RUN"):
        env.pop(k, None)
    env.update(kw)
    return env


def stage4_dry_run(tmp, method, **kw):
    """DRY_RUN=1 of scripts/stage4_distill.sh (DISTILL_METHOD=method unless None): (process, rendered config or None)."""
    env = _env(tmp, DRY_RUN="1", TMPDIR=tmp, **kw)
    if method is not None:
        env["DISTILL_METHOD"] = method
    p = subprocess.run(["bash", os.path.join(ROOT, "scripts", "stage4_distill.sh")], env=env, capture_output=True,
                       text=True)
    m = re.search(r"config rendered to (\S+)", p.stdout)
    return p, (m.group(1) if m else None)


def ours_overrides(tmp, method):
    """Hydra overrides of our resumed launch of `method` (what stage4_distill.sh runs), via the dry runs."""
    run = f"syn_{method}_hN"
    p, cfg = stage4_dry_run(tmp, method)
    assert p.returncode == 0 and cfg, p.stdout + p.stderr
    ckpt = os.path.join(tmp, "out", run, "ckpt")
    launch = (f"bash {ROOT}/scripts/lib/run_verl.sh {cfg}  trainer.resume_mode=auto train_dataset=syn_hN "
              f"[resume_dir={ckpt}]")
    assert launch in p.stdout, p.stdout
    out = subprocess.run(
        ["bash", os.path.join(ROOT, "scripts", "lib", "run_verl.sh"), cfg,
         "trainer.resume_mode=auto", "train_dataset=syn_hN", f"resume_dir={ckpt}"],
        env=_env(tmp, RUN=run, RUN_VERL_DRY_RUN="1", TOTAL_STEPS_OVERRIDE="200"),
        check=True, capture_output=True, text=True).stdout.splitlines()
    args = [a for a in out if not a.startswith("# ")]
    assert args[:3] == ["python3", "-m", "opse.distill.train"], args[:3]
    return args[3:], ckpt


def _eopd_port_yaml(out):
    """The 4B EOPD config: syn_opsd_gA2.yaml with the keys of the release eopd.yaml that differ from the release
    opsd.yaml (except its output_dir / experiment_name naming)."""
    rel = os.path.join(E2_ROOT, "configs", "release", "qwen3_1_7b_thinking")
    eopd = yaml.safe_load(open(os.path.join(rel, "eopd.yaml")))
    opsd = yaml.safe_load(open(os.path.join(rel, "opsd.yaml")))
    delta = {k: v for k, v in eopd.items() if opsd.get(k, "<unset>") != v and k not in ("output_dir", "experiment_name")}
    assert set(delta) == {"method", "jsd_token_clip", "distill_add_tail", "top_k_distill", "teacher_temperature",
                          "eopd_entropy_threshold", "eopd_fkl_coef", "save_best_only_keep_latest",
                          "calculate_entropy"}, delta
    lines, seen = [], set()
    for line in open(os.path.join(E2_ROOT, "configs", "qwen3_4b_instruct", "syn_opsd_gA2.yaml")).read().splitlines():
        key = line.split(":", 1)[0]
        if key in delta:
            line = f"{key}: {json.dumps(delta[key])}"
            seen.add(key)
        lines.append(line)
    lines += [f"{k}: {json.dumps(v)}" for k, v in delta.items() if k not in seen]
    open(out, "w").write("\n".join(lines) + "\n")
    return delta


def _catch(tmp, script, cfg, args, env):
    """Run an E2-OPSD _run_verl.sh with a python3 shim that records the final `python3 -m ...` command."""
    shim_dir = os.path.join(tmp, "shim")
    os.makedirs(shim_dir, exist_ok=True)
    caught = os.path.join(tmp, "oo_cmd.txt")
    shim = os.path.join(shim_dir, "python3")
    with open(shim, "w") as f:
        f.write(f'#!/bin/bash\nif [ "$1" = -m ]; then printf "%s\\n" "$@" > {caught}; exit 0; fi\n'
                f'exec {_python()} "$@"\n')
    os.chmod(shim, os.stat(shim).st_mode | stat.S_IEXEC)
    env = dict(env, PATH=shim_dir + ":" + env["PATH"])
    subprocess.run(["bash", script, cfg] + args, env=env, check=True, capture_output=True, text=True)
    return open(caught).read().splitlines()


def oo_overrides(tmp, method):
    """Hydra overrides of E2-OPSD's launch of the corresponding config (release script + _run_verl.sh)."""
    env = _env(tmp)
    run_dir = os.path.join(tmp, "oo_out", "train_360")
    os.makedirs(run_dir)
    open(os.path.join(run_dir, "latest_checkpointed_iteration.txt"), "w").write("100\n")
    # train_qwen3_4b_instruct.sh: its exports, and its EXTRA list in its order (resumed launch)
    env.update({"OUTPUT_DIR_OVERRIDE": os.path.join(tmp, "oo_out"), "N_GPUS_PER_NODE_OVERRIDE": "8",
                "VLLM_GPU_MEMORY_UTILIZATION_OVERRIDE": "0.5", "FREE_CACHE_ENGINE_OVERRIDE": "false",
                "ENABLE_SLEEP_MODE_OVERRIDE": "false", "WANDB_MODE": "offline"})
    tail = ["trainer.training_step_unit=optimizer", "trainer.total_training_steps=200"]
    if method == "ead":
        root, entry = os.path.join(OO_ROOT, "e2opsd"), "src.self_distill_main"
        cfg = os.path.join(tmp, "oo_syn_ead_hN.yaml")
        _render(os.path.join(root, "configs", "qwen3_4b_instruct", "syn_ead_hN.yaml"), cfg, env)
        args = ["trainer.resume_mode=auto", "+actor_rollout_ref.rollout.custom.ead_only_ablation=true",
                f"resume_dir={run_dir}", "actor_rollout_ref.rollout.max_num_batched_tokens=16384",
                "actor_rollout_ref.actor.use_kl_loss=False"] + tail
    else:
        # E2-OPSD's own 4B configs name the live model and data dir: the same model at our path, our data dir
        root = E2_ROOT
        env["MODEL_PATH_OVERRIDE"] = BASE_MODEL
        user = ["train_dataset=syn_hN", f"data_dir={env['DATA_DIR']}"]
        if method == "opsd":                 # syn_opsd_*: no method EXTRA; KL loss off
            entry = "src.self_distill_main"
            cfg = os.path.join(root, "configs", "qwen3_4b_instruct", "syn_opsd_gA2.yaml")
            args = user + ["trainer.resume_mode=auto", f"resume_dir={run_dir}",
                           "actor_rollout_ref.rollout.max_num_batched_tokens=16384",
                           "actor_rollout_ref.actor.use_kl_loss=False"] + tail
        else:                                # eopd: hf_model checkpoints, KL loss left on
            entry, cfg = "src.eopd_main", os.path.join(tmp, "oo_eopd_4b.yaml")
            _eopd_port_yaml(cfg)
            args = user + ["trainer.resume_mode=auto", "actor_rollout_ref.actor.checkpoint.save_contents=[hf_model]",
                           f"resume_dir={run_dir}", "actor_rollout_ref.rollout.max_num_batched_tokens=16384"] + tail
    args = _catch(tmp, os.path.join(root, "scripts", "_run_verl.sh"), cfg, args, env)
    assert args[:2] == ["-m", entry], args[:2]
    return args[2:]


def compose(overrides):
    """Resolved config as opse.distill.train.main builds it (Hydra compose + the same two migrations)."""
    from hydra import compose as hydra_compose, initialize_config_dir
    from omegaconf import OmegaConf
    from verl.trainer.main_ppo import migrate_legacy_reward_impl
    from opse.distill.train import ensure_legacy_worker_impl, veRL_config_dir

    with initialize_config_dir(config_dir=veRL_config_dir(), version_base=None):
        cfg = hydra_compose(config_name="ppo_trainer", overrides=list(overrides))
    cfg = ensure_legacy_worker_impl(migrate_legacy_reward_impl(cfg))
    return OmegaConf.to_container(cfg, resolve=True)


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def real_config(log):
    """The config dict the original run printed (pprint of the resolved config) at its last launch."""
    lines = open(log, errors="replace").read().splitlines()
    prefix = re.compile(r"^\x1b\[36m\(SelfDistillTaskRunner pid=(\d+)\)\x1b\[0m ?")
    start = [i for i, line in enumerate(lines) if "TaskRunner hostname" in line][-1]
    pid = prefix.match(lines[start]).group(1)
    buf = []
    for line in lines[start + 1:]:
        m = prefix.match(line)
        if not m or m.group(1) != pid:
            continue
        buf.append(line[m.end():])
        if buf[-1].endswith("}"):
            try:
                return ast.literal_eval("\n".join(buf))
            except (SyntaxError, ValueError):
                pass
    raise AssertionError("no config dump found")


def _diff(a, b):
    keys = set(a) | set(b)
    return {k: (a.get(k, "<missing>"), b.get(k, "<missing>")) for k in sorted(keys) if a.get(k, "<m>") != b.get(k, "<m>")}


def _normalise(flat):
    # numbers printed by pprint / composed by Hydra may differ only in int vs float for the same value
    return {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v) for k, v in flat.items()}


def _need(method):
    if method == "ead" and not (OO_ROOT and os.path.isdir(OO_ROOT)):
        _skip("OO_ROOT not set")
    if method != "ead" and not (E2_ROOT and os.path.isfile(os.path.join(E2_ROOT, "scripts", "_run_verl.sh"))):
        _skip("E2_ROOT not set")


# the recipe values shared by every method, and each method's loss keys (actor_rollout_ref.actor.policy_loss.*)
SHARED = {
    "trainer.total_training_steps": 200.0, "trainer.save_freq": 5.0, "trainer.test_freq": -1.0,
    "trainer.save_best_only": True, "trainer.resume_mode": "auto", "data.shuffle": False,
    "data.train_batch_size": 160.0, "actor_rollout_ref.rollout.n": 8.0,
    "actor_rollout_ref.actor.ppo_mini_batch_size": 32.0, "actor_rollout_ref.actor.optim.lr": 1e-6,
    "actor_rollout_ref.actor.optim.lr_warmup_steps": 5.0,
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu": 18432.0,
    "actor_rollout_ref.actor.kl_loss_coef": 0.0, "actor_rollout_ref.actor.calculate_entropy": True,
    "actor_rollout_ref.rollout.gpu_memory_utilization": 0.5,
    "actor_rollout_ref.rollout.free_cache_engine": False,
    "actor_rollout_ref.rollout.enable_sleep_mode": False,
    "actor_rollout_ref.rollout.max_num_batched_tokens": 16384.0,
    "actor_rollout_ref.rollout.custom.privileged_text_mode": "solution_only",
    "actor_rollout_ref.rollout.custom.teacher_enable_thinking": False,
    "algorithm.rollout_correction.rollout_is": "token", "algorithm.rollout_correction.rollout_is_threshold": 2.0,
}
PL = "actor_rollout_ref.actor.policy_loss."
LOSS = {
    "opsd": {PL + "loss_mode": "opsd", PL + "beta": 0.0, PL + "jsd_token_clip": 0.05, PL + "full_logit_distill": True,
             PL + "distill_add_tail": True, PL + "top_k_distill": 100.0, PL + "teacher_mode": "frozen"},
    "ead": {PL + "loss_mode": "e2opsd", PL + "jsd_token_clip": 0.05, PL + "full_logit_distill": True,
            PL + "distill_add_tail": True, PL + "top_k_distill": 100.0, PL + "teacher_mode": "frozen"},
    "eopd": {PL + "loss_mode": "eopd", PL + "beta": 0.0, PL + "jsd_token_clip": 0.0, PL + "full_logit_distill": True,
             PL + "distill_add_tail": False, PL + "top_k_distill": 16.0, PL + "teacher_mode": "frozen",
             PL + "teacher_temperature": 1.0, PL + "eopd_entropy_threshold": 0.8, PL + "eopd_fkl_coef": 1.0,
             "actor_rollout_ref.actor.clip_ratio_low": 0.2, "actor_rollout_ref.actor.clip_ratio_high": 0.2},
}


def _check_vs_original(method):
    _need(method)
    with tempfile.TemporaryDirectory() as tmp:
        overrides, ckpt = ours_overrides(tmp, method)
        ours = _normalise(flatten(compose(overrides)))
        oo = _normalise(flatten(compose(oo_overrides(tmp, method))))
    diff = _diff(oo, ours)
    removed_expected = EXPECTED_REMOVED_KEYS_EAD if method == "ead" else EXPECTED_REMOVED_KEYS
    allowed = EXPECTED_PATH_KEYS | removed_expected | EXPECTED_ADDED_KEYS
    if method == "eopd":
        allowed |= set(EXPECTED_EOPD)
    unexpected = {k: v for k, v in diff.items() if k not in allowed}
    assert not unexpected, json.dumps(unexpected, indent=1, default=str)
    removed = {k for k, (old, new) in diff.items() if new == "<missing>"}
    assert removed == removed_expected, removed
    if method == "eopd":
        assert {k: diff.get(k) for k in EXPECTED_EOPD} == EXPECTED_EOPD, {k: diff.get(k) for k in EXPECTED_EOPD}
    assert ours["reward.custom_reward_function.path"] == os.path.join(ROOT, "opse", "distill", "reward.py")
    assert {k: ours[k] for k in EXPECTED_ADDED_KEYS} == {   # resumed launch: metrics.jsonl is appended to
        RUN_DIR_ENV + "TENSORBOARD_DIR": ckpt + "/tensorboard_log/",
        RUN_DIR_ENV + "VERL_FILE_LOGGER_PATH": ckpt + "/metrics.jsonl", RUN_DIR_ENV + "VERL_FILE_LOGGER_APPEND": "1"}
    for key, value in {**SHARED, **LOSS[method]}.items():
        assert ours[key] == value, (method, key, ours[key], value)
    print(f"{method}, ours vs the original launcher: {len(ours)} keys, differing only in {sorted(diff)}")


def test_opsd_config_matches_original():
    _check_vs_original("opsd")


def test_ead_config_matches_original():
    _check_vs_original("ead")


def test_eopd_config_matches_original():
    _check_vs_original("eopd")


def test_methods_differ_only_in_loss_keys():
    """The three methods share every setting except the policy-loss keys (no reference code needed)."""
    flat = {}
    with tempfile.TemporaryDirectory() as tmp:
        for m in METHODS:
            sub = os.path.join(tmp, m)
            os.makedirs(sub)
            flat[m] = _normalise(flatten(compose(ours_overrides(sub, m)[0])))
    run_keys = {"trainer.default_local_dir", "trainer.experiment_name",
                "actor_rollout_ref.rollout.trace.experiment_name", "data.train_files", "data.val_files"}
    run_keys |= EXPECTED_ADDED_KEYS
    for m in ("ead", "eopd"):
        diff = {k for k in _diff(flat["opsd"], flat[m]) if k not in run_keys}
        a, b = LOSS["opsd"], LOSS[m]
        expect = {k for k in set(a) | set(b) if k.startswith(PL) and a.get(k, "<unset>") != b.get(k, "<unset>")}
        assert diff == expect, (m, sorted(diff), sorted(expect))
    for m in METHODS:
        for key, value in {**SHARED, **LOSS[m]}.items():
            assert flat[m][key] == value, (m, key, flat[m][key], value)


def _check_vs_real(method):
    if not E2_ROOT:
        _skip("E2_ROOT not set")
    log = os.path.join(E2_ROOT, "outputs", "qwen3_4b_instruct", REAL_RUN[method], "train_360", "train_log.txt")
    if not os.path.isfile(log):
        _skip(f"the original run log {log} is missing")
    with tempfile.TemporaryDirectory() as tmp:
        ours = _normalise(flatten(compose(ours_overrides(tmp, method)[0])))
    real = _normalise(flatten(real_config(log)))
    diff = _diff(real, ours)
    removed_expected = EXPECTED_REMOVED_KEYS_EAD if method == "ead" else EXPECTED_REMOVED_KEYS
    unexpected = {k: v for k, v in diff.items() if k not in EXPECTED_REAL_KEYS | removed_expected | EXPECTED_ADDED_KEYS}
    assert not unexpected, json.dumps(unexpected, indent=1, default=str)
    for key, value in {**SHARED, **LOSS[method]}.items():
        assert ours[key] == value and real[key] == value, (key, ours[key], real[key])
    trained_on = REAL_RUN[method].replace(f"_{method}", "")          # syn_hN / syn_gA2
    assert real["data.train_files"].endswith(f"/{trained_on}/train.parquet"), real["data.train_files"]
    print(f"{method}, ours vs the real {REAL_RUN[method]} run: {len(ours)} keys, differing only in {sorted(diff)}")


def test_ead_config_matches_real_run():
    _check_vs_real("ead")


def test_opsd_config_matches_real_run():
    """Our OPSD launch vs the original OPSD run on synthetic data (syn_opsd_gA2: 1600 rows of another bank)."""
    _check_vs_real("opsd")


def test_entry_point_resolves_config():
    """`python -m opse.distill.train <our overrides> --cfg job`, for each method: Hydra (config dir taken from the
    veRL fork on PYTHONPATH) accepts every override of the launch and prints the job config without starting
    anything."""
    for m in METHODS:
        with tempfile.TemporaryDirectory() as tmp:
            overrides = ours_overrides(tmp, m)[0]
        out = subprocess.run([_python(), "-m", "opse.distill.train"] + overrides + ["--cfg", "job"],
                             capture_output=True, text=True, timeout=600, cwd=ROOT)
        assert out.returncode == 0, out.stderr[-3000:]
        cfg = yaml.safe_load(out.stdout[out.stdout.index("actor_rollout_ref:"):])
        pl = cfg["actor_rollout_ref"]["actor"]["policy_loss"]
        assert pl["loss_mode"] == LOSS_MODE[m] and pl["top_k_distill"] == (16 if m == "eopd" else 100), (m, pl)
        assert cfg["trainer"]["total_training_steps"] == 200


def test_validate_config():
    """opse.distill.train.validate_config accepts the three methods of the recipe and refuses the others."""
    import pytest
    from omegaconf import OmegaConf
    from opse.distill.train import validate_config

    def cfg(**pl):
        base = {"loss_mode": "opsd", "teacher_mode": "frozen", "full_logit_distill": True, "top_k_distill": 100}
        return OmegaConf.create({"actor_rollout_ref": {
            "actor": {"policy_loss": {**base, **pl}},
            "rollout": {"custom": {"privileged_text_mode": "solution_only"}}}})

    assert validate_config(cfg()) == "OPSD"
    assert validate_config(cfg(loss_mode="e2opsd")) == "EAD"
    assert validate_config(cfg(loss_mode="eopd", top_k_distill=16)) == "OPSD + EOPD"
    for bad in (dict(loss_mode="vanilla"), dict(loss_mode="sdpo"), dict(teacher_mode="ema"),
                dict(loss_mode="eopd", top_k_distill=0), dict(loss_mode="eopd", full_logit_distill=False)):
        with pytest.raises(ValueError):
            validate_config(cfg(**bad))


EVAL_CELL_ENV = {"EVAL_COMPUTE_ENTROPY_OVERRIDE": "false", "MODEL_PATH_OVERRIDE": "/models/step-160",
                 "N_GPUS_PER_NODE_OVERRIDE": "1", "VLLM_GPU_MEMORY_UTILIZATION_OVERRIDE": "0.6",
                 "FREE_CACHE_ENGINE_OVERRIDE": "false", "ENABLE_SLEEP_MODE_OVERRIDE": "false",
                 "RUN_TAG_OVERRIDE": "seed_17_aime24", "WANDB_MODE": "offline"}
EVAL_CELL_ARGS = ["val_dataset=aime24", "train_dataset=syn_hN", "trainer.resume_mode=disable",
                  "trainer.val_before_train=True", "trainer.val_only=True", "data.val_batch_size=32",
                  "actor_rollout_ref.rollout.val_kwargs.n=16", "actor_rollout_ref.rollout.val_kwargs.seed=17"]


def test_eval_launch_config_matches_original():
    """run_verl.sh is shared with the 38k eval (method grpo, val_only): one eval cell (seed 17, aime24) of our
    launcher vs the original code's _run_verl.sh with the arguments of its eval_seed_job.sh."""
    if not OO_ROOT or not os.path.isdir(OO_ROOT):
        _skip("OO_ROOT not set")
    eval_yaml = os.path.join(ROOT, "configs", "eval_qwen3_4b_instruct.yaml")
    with tempfile.TemporaryDirectory() as tmp:
        env = _env(tmp, OUTPUT_DIR_OVERRIDE=os.path.join(tmp, "eval", "step-160"), **EVAL_CELL_ENV)
        cfg = os.path.join(tmp, "eval.yaml")
        _render(eval_yaml, cfg, env)
        out = subprocess.run(["bash", os.path.join(ROOT, "scripts", "lib", "run_verl.sh"), cfg] + EVAL_CELL_ARGS,
                             env=dict(env, RUN_VERL_DRY_RUN="1"), check=True, capture_output=True,
                             text=True).stdout.splitlines()
        args = [a for a in out if not a.startswith("# ")]
        assert args[:3] == ["python3", "-m", "verl.trainer.main_ppo"], args[:3]
        ours = _normalise(flatten(compose(args[3:])))

        e2 = os.path.join(OO_ROOT, "e2opsd")
        oo_cfg = os.path.join(tmp, "oo_grpo.yaml")
        _render(os.path.join(e2, "configs", "qwen3_4b_instruct", "grpo.yaml"), oo_cfg, env)
        oo_args = _catch(tmp, os.path.join(e2, "scripts", "_run_verl.sh"), oo_cfg, EVAL_CELL_ARGS, env)
        assert oo_args[:2] == ["-m", "verl.trainer.main_ppo"], oo_args[:2]
        oo = _normalise(flatten(compose(oo_args[2:])))
    diff = _diff(oo, ours)
    allowed = {"reward.custom_reward_function.path", "data.thinking_system_prompt",
               RUN_DIR_ENV + "TENSORBOARD_DIR", RUN_DIR_ENV + "VERL_FILE_LOGGER_PATH"}
    unexpected = {k: v for k, v in diff.items() if k not in allowed}
    assert not unexpected, json.dumps(unexpected, indent=1, default=str)
    print(f"eval cell, ours vs the original code: {len(ours)} keys, differing only in {sorted(diff)}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("OK")
