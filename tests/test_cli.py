"""CPU tests of the opse command (opse.cli): flags become the scripts' environment variables, other arguments reach
the scripts unchanged and in order, --dry-run plans without running, and `opse run --dry-run` plans exactly what
`DRY_RUN=1 bash scripts/run_pipeline.sh` plans.

    PYTHONPATH=$OPSE_ROOT <any python with pytest> -m pytest -q tests/test_cli.py
"""
import os
import subprocess
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from opse import cli   # noqa: E402


def _build(*argv):
    return cli.build(list(argv))


def test_every_subcommand_has_its_script():
    for name, (_, runner, script, _, _, flags) in cli.SUBCOMMANDS.items():
        if runner == "module":
            assert os.path.isfile(os.path.join(ROOT, *script.split("."))) or \
                os.path.isfile(os.path.join(ROOT, *script.split(".")) + ".py"), name
        else:
            assert os.path.isfile(os.path.join(ROOT, script)), (name, script)
        for flag, env, _, _ in flags:
            assert flag.startswith("--") and env.isupper(), (name, flag, env)


def test_flags_become_environment_variables():
    name, env, cmd, print_only = _build("distill", "--method", "ead", "--steps", "100", "trainer.foo=1")
    assert name == "distill" and not print_only
    assert env == {"DISTILL_METHOD": "ead", "TOTAL_STEPS": "100"}
    assert cmd == ["bash", os.path.join(ROOT, "scripts/stage4_distill.sh"), "trainer.foo=1"]
    _, env, cmd, _ = _build("run", "--method=eopd", "--tag", "b", "--eval", "local", "--kl-tokens", "0", "--dry-run")
    assert env == {"DISTILL_METHOD": "eopd", "TAG": "b", "EVAL": "local", "KL_TOKENS": "0", "DRY_RUN": "1"}
    assert cmd == ["bash", os.path.join(ROOT, "scripts/run_pipeline.sh")]
    _, env, _, _ = _build("synth", "--print-config", "--env", "GEN_TOTAL_STEPS=2", "smoke")
    assert env == {"GEN_TOTAL_STEPS": "2", "PRINT_CONFIG": "1"}
    _, env, _, _ = _build("eval", "--follow", "syn_opsd_hN")
    assert env == {"FOLLOW": "1"}


def test_other_arguments_pass_through_in_order():
    for argv in (["eval", "--gpus", "0,1", "syn_opsd_hN", "160", "200"],
                 ["eval", "syn_opsd_hN", "160", "--gpus", "0,1", "200"]):
        _, env, cmd, _ = _build(*argv)
        assert env == {"GPUS": "0,1"} and cmd[2:] == ["syn_opsd_hN", "160", "200"], argv
    _, env, cmd, _ = _build("eval", "--model", "/m/dir", "released", "200")
    assert env == {"EVAL_MODEL": "/m/dir"} and cmd[2:] == ["released", "200"]
    # flags the subcommand does not own go to the script, with their values
    _, env, cmd, _ = _build("table", "syn_opsd_hN", "--tsv", "out.tsv", "--base", "auto")
    assert env == {} and cmd == ["bash", "-c", cli.PY_WRAPPER, sys.executable, ROOT, "-m", "opse.eval.table",
                                 "syn_opsd_hN", "--tsv", "out.tsv", "--base", "auto"]
    _, _, cmd, _ = _build("data", "--verify")
    assert cmd[5:] == [os.path.join(ROOT, "scripts/setup/download_eval_data.py"), "--verify"]
    _, env, cmd, _ = _build("distill", "--method", "opsd", "--", "--method", "x")    # after "--": the script's
    assert env == {"DISTILL_METHOD": "opsd"} and cmd[2:] == ["--method", "x"]


def test_bad_command_lines_are_refused():
    for argv in (["run", "--method", "grpo"], ["run", "extra"], ["select", "--env", "NOEQUALS"], ["nosuch"], []):
        with pytest.raises(SystemExit) as e:
            _build(*argv)
        assert e.value.code not in (0, None), argv


def test_dry_run_without_script_support_prints_only():
    for argv in (["models", "--dry-run"], ["table", "--dry-run", "syn_opsd_hN"], ["data", "--dry-run"]):
        p = subprocess.run([sys.executable, "-m", "opse"] + argv, cwd=ROOT, capture_output=True, text=True)
        assert p.returncode == 0 and p.stdout.startswith("+ ") and not p.stderr, (argv, p.stdout, p.stderr)
    assert "DRY_RUN" not in _build("models", "--dry-run")[1]


def test_help():
    p = subprocess.run([sys.executable, "-m", "opse", "--help"], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0 and all(name in p.stdout for name in cli.SUBCOMMANDS), p.stdout
    for name in cli.SUBCOMMANDS:
        p = subprocess.run([sys.executable, "-m", "opse", name, "--help"], cwd=ROOT, capture_output=True, text=True)
        assert p.returncode == 0 and "runs: " in p.stdout, (name, p.stdout, p.stderr)


def test_python_tools_read_env_sh(tmp_path):
    """`opse table` sources env.sh first, so an OUT_DIR set in env.local.sh is the one it reads (and it falls back to
    the running interpreter when the distillation env cannot be activated)."""
    out = tmp_path / "site_out"
    env = {k: v for k, v in os.environ.items() if k not in ("OUT_DIR", "EVAL_REF_DIR")}
    local = os.path.join(ROOT, "env.local.sh")
    if os.path.exists(local):
        pytest.skip("env.local.sh exists in the checkout; not overwriting it")
    try:
        with open(local, "w") as f:
            f.write(f"export OUT_DIR={out}\nexport DISTILL_ACTIVATE=false\n")
        p = subprocess.run([sys.executable, "-m", "opse", "table", "--no-check"], cwd=ROOT, env=env,
                           capture_output=True, text=True)
    finally:
        os.remove(local)
    assert p.returncode == 0, p.stdout + p.stderr
    assert f"{out}/base/eval" in p.stdout and "could not activate the distillation env" in p.stderr, (p.stdout,
                                                                                                    p.stderr)


def _plan(cmd, td, data, extra_env):
    env = dict(os.environ, DATA_DIR=data, OUT_DIR=os.path.join(td, "out"), CKPT_DIR=os.path.join(td, "ckpt"),
               GEN_OUT=os.path.join(td, "gen_out"), LOG_DIR=os.path.join(td, "logs"),
               EMB_MODEL=os.path.join(td, "no_emb"), BASE_MODEL=os.path.join(td, "no_base"), **extra_env)
    for k in ("TAG", "KL_TOKENS", "DISTILL_METHOD", "EVAL", "EVAL_STEPS", "DRY_RUN"):
        env.pop(k, None) if k not in extra_env else None
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    return [line.split("] ", 1)[-1] for line in p.stdout.splitlines()]


def test_run_dry_run_matches_the_script():
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        data = os.path.join(td, "data")
        for n in ("amc23", "aime24", "aime25", "hmmt25", "amc23+aime24+aime25+hmmt25"):
            os.makedirs(os.path.join(data, "verl", n))
            open(os.path.join(data, "verl", n, "val.parquet"), "w").close()
        a = _plan([sys.executable, "-m", "opse", "run", "--method", "ead", "--eval", "local", "--dry-run"], td, data,
                  {})
        b = _plan(["bash", os.path.join(ROOT, "scripts/run_pipeline.sh")], td, data,
                  {"DISTILL_METHOD": "ead", "EVAL": "local", "DRY_RUN": "1"})
        assert a == b and any("stage4_distill.sh" in line for line in a), (a, b)
