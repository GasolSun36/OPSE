"""Generator RL configuration vs the original launcher.

  test_build_prompts       build_prompts writes 4096 rows of the stage-1 messages, the same bytes on every build; it
                           equals the original script's noans train file with the first line of the system prompt (the
                           role line) removed and extra_info.index renumbered genrl_<i>
  test_build_prompts_reference  (OPSE_REF_DATA) the build is byte-identical to the reference run's
                           prompts/GENRL_HINT_NOANS.parquet
  test_hydra_config        the trainer's fully resolved Hydra config (`PRINT_CONFIG=1 scripts/stage1_generator_rl.sh`,
                           i.e. `python -m opse.generator.main --cfg job ...`) equals the config of the original
                           launch (pipeline/arm.sh stage-1 env block for ARM=hN + generator/genrl_job.sh overrides,
                           resolved with the original main_genrl.py) on every key, except the three paths that moved
                           (rule-reward file, train / val parquet location); PRINT_CONFIG builds the train file
                           into an empty DATA_DIR
  test_reward_env          the reward worker's environment from configs/generator_rl.env equals the original hN block
                           on every variable the worker reads
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

from _gen_helpers import OO_ROOT, ROOT, base_model, need_oo, run_tests, skip
from _ref_data import need_ref, ref

REF_PROMPTS = ref("prompts", "GENRL_HINT_NOANS.parquet")


def _md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def _strip_role_line(df):
    """An original train file in the release's form: system prompt without its first line, index genrl_<i>."""
    df = df.copy()
    df["prompt"] = [[{"role": "system", "content": p[0]["content"].split("\n", 1)[1]}, dict(p[1])]
                    for p in df["prompt"]]
    df["extra_info"] = [{"index": f"genrl_{i}"} for i in range(len(df))]
    return df


def test_build_prompts():
    from opse.common import qh_format as QH
    from opse.generator import build_prompts as B
    tmp = tempfile.mkdtemp()
    dst = B.main(["--out_dir", tmp])
    assert os.path.basename(dst) == "GENRL_HINT_NOANS.parquet"
    df = pd.read_parquet(dst)
    assert len(df) == 4096 and all(list(p) == QH.generator_messages() for p in df["prompt"])
    assert list(df["extra_info"]) == [{"index": f"genrl_{i}"} for i in range(4096)]
    assert _md5(B.main(["--out_dir", tempfile.mkdtemp()])) == _md5(dst)
    if not OO_ROOT:
        return
    need_oo()
    # the original script reads its source from and writes into $DATA_DIR/gen_prompts (copied from the original data)
    old_data = tempfile.mkdtemp()
    shutil.copytree(os.path.join(OO_ROOT, "data", "gen_prompts"), os.path.join(old_data, "gen_prompts"))
    out = subprocess.run([sys.executable, os.path.join(OO_ROOT, "generator", "inv_probe",
                                                       "build_genrl_hint_prompts.py"), "noans"],
                         env={**os.environ, "DATA_DIR": old_data}, check=True, capture_output=True, text=True)
    old = out.stdout.split(" rows -> ", 1)[1].split("\n", 1)[0]
    assert pd.read_parquet(dst).to_json(orient="records") == \
        _strip_role_line(pd.read_parquet(old)).to_json(orient="records")


def test_build_prompts_reference():
    from opse.generator import build_prompts as B
    need_ref(REF_PROMPTS, skip=skip)
    dst = B.main(["--out_dir", tempfile.mkdtemp()])
    assert pd.read_parquet(dst).equals(pd.read_parquet(REF_PROMPTS))
    assert _md5(dst) == _md5(REF_PROMPTS)


def _flatten(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


# The original stage-1 environment and overrides, reconstructed from the original scripts themselves: the RLENV block
# of pipeline/arm.sh for ARM=hN (eval'ed), the env part of generator/genrl_job.sh, then its python3 command with the
# interpreter replaced by printf (one override per line). HDATA, the train file's name, is given the release's name;
# the file's contents are compared in test_build_prompts.
_OLD_ARGS = r'''
set -e
OO=$1; BASE_MODEL=$2; CKPT_DIR=$3; GEN_OUT=$4; DATA_DIR=$OO/data; LOG_DIR=$4
E=e2hN_i4; HDATA=GENRL_HINT_NOANS; GSTEPS=30; PORT=35381
RX="GENRL_CONS_A2D=1 GENRL_CONS_SAME=1 GENRL_E2_STUDENT_FMT=eval"
export GENRL_QGATE=1 GENRL_DATA=$HDATA GENRL_HINT_MODE=noans
eval "$(sed -n '/^  RLENV="unset/,/^  export \$RX"/p' $OO/pipeline/arm.sh)"
eval "$RLENV"
REPO=$OO/generator
eval "$(sed -n '/^export GENRL_SOLVER=/,/^export GENRL_DUMP=/p' $REPO/genrl_job.sh)"
[ "$GENRL_SINGLE_NODE" = 1 ] && eval "$(grep '^  export GENRL_ACTOR_GPUS=' $REPO/genrl_job.sh)"
CMD=$(sed -n '/^python3 inv_probe\/main_genrl.py/,/trainer.resume_mode=auto/p' $REPO/genrl_job.sh | sed '1s|^python3 inv_probe/main_genrl.py|printf "%s\\n"|')
if [ "${MODE:-args}" = env ]; then env | grep '^GENRL_' | sort; else eval "$CMD"; fi
'''


CKPT = os.path.join(tempfile.gettempdir(), "opse_test_ckpt")      # only a value in the config: never created


def _old_args(mode="args"):
    tmp = tempfile.mkdtemp()
    out = subprocess.run(["bash", "-c", _OLD_ARGS, "x", OO_ROOT, base_model(), CKPT, tmp],
                         env={**os.environ, "MODE": mode}, capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line]


def _resolve(cmd, cwd, env):
    import yaml
    out = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
    return _flatten(yaml.safe_load(out.stdout))


def test_hydra_config():
    need_oo()
    old_args = _old_args()
    assert any(a.startswith("reward_model.model.path=") for a in old_args) and len(old_args) > 50
    env = {**os.environ}
    # the original entry point resolves its config relative to its own file (generator/verl inside the original code)
    old = _resolve([sys.executable, os.path.join(OO_ROOT, "generator", "inv_probe", "main_genrl.py"), "--cfg", "job"]
                   + old_args, os.path.join(OO_ROOT, "generator"), env)
    data_dir = tempfile.mkdtemp()            # no prompts/: PRINT_CONFIG builds the train file
    new = _resolve(["bash", os.path.join(ROOT, "scripts", "stage1_generator_rl.sh")], ROOT,
                   {**env, "PRINT_CONFIG": "1", "BASE_MODEL": base_model(), "CKPT_DIR": CKPT, "DATA_DIR": data_dir})
    assert set(old) == set(new), set(old) ^ set(new)
    moved = {"custom_reward_function.path", "data.train_files", "data.val_files"}
    diff = {k: (old[k], new[k]) for k in old if old[k] != new[k]}
    assert set(diff) <= moved, {k: diff[k] for k in set(diff) - moved}
    assert os.path.basename(old["data.train_files"]) == os.path.basename(new["data.train_files"]) \
        == "GENRL_HINT_NOANS.parquet"
    assert new["data.train_files"] == os.path.join(data_dir, "prompts", "GENRL_HINT_NOANS.parquet")
    assert len(pd.read_parquet(new["data.train_files"])) == 4096
    assert new["data.val_files"] == new["data.train_files"]
    assert old["custom_reward_function.path"].endswith("genrl_rulereward.py")
    assert new["custom_reward_function.path"].endswith("opse/generator/rule_reward.py")
    # a few values worth seeing in the test itself
    for k, v in {"trainer.total_training_steps": 30, "trainer.save_freq": 5, "actor_rollout_ref.actor.kl_loss_coef":
                 0.02, "actor_rollout_ref.rollout.max_model_len": 4096, "data.max_response_length": 3072,
                 "reward_model.n_gpus_per_node": 4, "trainer.n_gpus_per_node": 4, "actor_rollout_ref.rollout.n": 8,
                 "data.train_batch_size": 8, "trainer.experiment_name": "e2hN_i4"}.items():
        assert new[k] == v, (k, new[k])


# variables the new reward worker / launcher reads, and how the original block spelled them
_READ = ["GENRL_SOLVER", "GENRL_ROLLS", "GENRL_TEMP", "GENRL_TOPP", "GENRL_SAMPLE_TOPK", "GENRL_MAXNEW",
         "GENRL_CONS_TMAXNEW", "GENRL_HINT_MIN", "GENRL_HINT_MAX", "GENRL_CONS_MAXTRUNC", "GENRL_DIVPEN",
         "GENRL_DIVTHRESH", "GENRL_DIV_GROUP", "GENRL_DIV_DIAG", "GENRL_NOV_MEM", "GENRL_NOV_TAU", "GENRL_VLLM_UTIL",
         "GENRL_RESP", "GENRL_QGATE", "GENRL_REWARD", "GENRL_SOLVE_ENGINE", "GENRL_CONS_FIN", "GENRL_CONS_FORM", "GENRL_CONS_TMPL", "GENRL_DIVMODE",
         "GENRL_DATA", "GENRL_GBASE", "GENRL_PROMPT_LEN"]
# read by the worker with these defaults when unset (the original block leaves them unset too)
_UNSET_DEFAULTS = {"GENRL_TOPK": "16", "GENRL_A2D_ROLLS": "4", "GENRL_CHUNK": "128", "GENRL_GRADE_TIMEOUT": "10",
                   "GENRL_VLLM_SEED": "1234", "GENRL_VLLM_EAGER": "0", "GENRL_VLLM_MAXLEN": "0"}
# set by the original hN block to the only values this package implements; the package no longer exports them (the
# reward worker refuses any other value)
_HN_ONLY = {"GENRL_HINT_MODE": "noans", "GENRL_E2_STUDENT_FMT": "eval", "GENRL_CONS_A2D": "1", "GENRL_CONS_SAME": "1"}


def test_reward_env():
    need_oo()
    old = dict(line.split("=", 1) for line in _old_args("env"))
    out = subprocess.run(["bash", "-c", f'source "{ROOT}/env.sh"; for k in $(env | grep "^GENRL_" | cut -d= -f1); do '
                          f'unset $k; done; source "{ROOT}/configs/generator_rl.env"; env | grep "^GENRL_" | sort'],
                         env={**os.environ, "BASE_MODEL": base_model()}, capture_output=True, text=True, check=True)
    new = dict(line.split("=", 1) for line in out.stdout.splitlines() if line)
    for k in _READ:
        assert float(old[k]) == float(new[k]) if old[k].replace(".", "").isdigit() else old[k] == new[k], \
            (k, old.get(k), new.get(k))
    for k, v in _UNSET_DEFAULTS.items():
        assert k not in old or old[k] == v, (k, old[k])
        assert new.get(k, v) == v, (k, new[k])
    for k, v in _HN_ONLY.items():
        assert old[k] == v and k not in new, (k, old.get(k), new.get(k))
    assert "GENRL_CONS_NOGATE" not in new and "GENRL_SAME_ONLY" not in new
    # the worker's own defaults are the hN values too (standalone use without configs/generator_rl.env)
    from opse.generator import reward_worker as RW
    import inspect
    src = inspect.getsource(RW.GenRewardWorker.__init__)
    for k in ("GENRL_ROLLS", "GENRL_TEMP", "GENRL_TOPP", "GENRL_SAMPLE_TOPK", "GENRL_MAXNEW", "GENRL_HINT_MIN",
              "GENRL_HINT_MAX", "GENRL_DIVPEN", "GENRL_DIVTHRESH", "GENRL_DIV_GROUP", "GENRL_NOV_MEM", "GENRL_NOV_TAU"):
        default = src.split(f'"{k}", ', 1)[1].split(")", 1)[0]
        assert float(default) == float(new[k]), (k, default, new[k])


if __name__ == "__main__":
    run_tests(globals())
