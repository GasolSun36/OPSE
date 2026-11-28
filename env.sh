# OPSE environment. Every script under scripts/ sources this file. It only sets paths and the two
# environment-activation commands; nothing is created or installed. Any variable can be overridden by exporting it
# before sourcing, or in env.local.sh next to this file (sourced first; not in the repository, see
# env.local.sh.example). Relative paths are relative to this directory.
#
#   OPSE_ROOT         this directory
#   MODEL_DIR         local Hugging Face snapshots (all jobs run with HF_HUB_OFFLINE=1); see configs/models.txt
#   BASE_MODEL        Qwen3-4B-Instruct-2507: generator init, frozen student/teacher of the reward, selection scoring,
#                     distillation init + frozen teacher, evaluation base
#   EMB_MODEL         Qwen3-Embedding-4B: diversity / novelty terms of the reward, bank dedup (never used for scoring)
#   DATA_DIR          the downloaded evaluation benchmarks (verl/<ds>/val.parquet, written by
#                     scripts/setup/download_eval_data.py; data/README.md) and every dataset the pipeline writes
#                     (prompts/, banks/, verl/syn_*)
#   OUT_DIR           distillation runs and evaluations: $OUT_DIR/<run>/{ckpt,hf/step-N,eval/step-N}; selection
#                     scores filt/
#   CKPT_DIR          generator RL checkpoints <exp>/global_step_N (+ eval_hf/stepN merges, scripts/merge_generator.sh)
#   GEN_OUT           generator reward dumps and harvest shards (<exp>/harvest)
#   LOG_DIR, RUNTIME_CACHE (XDG_CACHE_HOME of all jobs)
#   GEN_ACTIVATE      command that activates the generator env (stage 1-2: generator RL, harvest, bank)
#   DISTILL_ACTIVATE  command that activates the distillation env (bank filters/parquet, selection, distillation,
#                     checkpoint merge, eval)
#   (CONDA_BASE, GEN_ENV, DISTILL_VENV only feed the two defaults above; README.md, "Installation")

OPSE_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [ -f "$OPSE_ROOT/env.local.sh" ]; then source "$OPSE_ROOT/env.local.sh"; fi

MODEL_DIR=${MODEL_DIR:-$OPSE_ROOT/models}
BASE_MODEL=${BASE_MODEL:-$MODEL_DIR/Qwen3-4B-Instruct-2507}
EMB_MODEL=${EMB_MODEL:-$MODEL_DIR/Qwen3-Embedding-4B}

DATA_DIR=${DATA_DIR:-$OPSE_ROOT/data}
OUT_DIR=${OUT_DIR:-$OPSE_ROOT/outputs}
CKPT_DIR=${CKPT_DIR:-$OPSE_ROOT/checkpoints}
GEN_OUT=${GEN_OUT:-$OPSE_ROOT/gen_out}
LOG_DIR=${LOG_DIR:-$OPSE_ROOT/logs}
RUNTIME_CACHE=${RUNTIME_CACHE:-$OPSE_ROOT/runtime_cache}
# a relative path is taken relative to OPSE_ROOT, whatever the working directory (jobs re-source this file from
# their run dirs)
for _v in MODEL_DIR BASE_MODEL EMB_MODEL DATA_DIR OUT_DIR CKPT_DIR GEN_OUT LOG_DIR RUNTIME_CACHE; do
  [[ ${!_v} == /* ]] || printf -v "$_v" '%s' "$OPSE_ROOT/${!_v}"
done
unset _v

if [ -z "${CONDA_BASE:-}" ]; then
  if [ -n "${CONDA_EXE:-}" ]; then CONDA_BASE=$(dirname -- "$(dirname -- "$CONDA_EXE")")
  else CONDA_BASE=$HOME/anaconda3; fi
fi
GEN_ENV=${GEN_ENV:-opse_gen}
DISTILL_VENV=${DISTILL_VENV:-$HOME/venvs/opse_distill}
GEN_ACTIVATE=${GEN_ACTIVATE:-"source $CONDA_BASE/etc/profile.d/conda.sh && conda activate $GEN_ENV"}
DISTILL_ACTIVATE=${DISTILL_ACTIVATE:-"source $DISTILL_VENV/bin/activate"}

# the two veRL forks are never installed; each job puts exactly one of them first on PYTHONPATH
VERL_GENERATOR=$OPSE_ROOT/third_party/verl_generator
VERL_DISTILL=$OPSE_ROOT/third_party/verl_distill

export OPSE_ROOT MODEL_DIR BASE_MODEL EMB_MODEL DATA_DIR OUT_DIR CKPT_DIR GEN_OUT LOG_DIR RUNTIME_CACHE \
  CONDA_BASE GEN_ENV DISTILL_VENV GEN_ACTIVATE DISTILL_ACTIVATE VERL_GENERATOR VERL_DISTILL
true
