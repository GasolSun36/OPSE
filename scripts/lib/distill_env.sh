# Adapted from E2-OPSD (https://github.com/orionfei/E2-OPSD), MIT License, see licenses/E2-OPSD-MIT.txt.
# Distillation environment for stage-4 training (OPSD / EAD / OPSD + EOPD), checkpoint merging and evaluation. Sourced
# (not executed) by scripts/stage4_distill.sh, scripts/merge_watch.sh, scripts/stage5_eval.sh and
# scripts/lib/eval_cell.sh, after env.sh:
#   - activates the distillation env (DISTILL_ACTIVATE; torch, vLLM, flash-attn, ray, transformers, math-verify)
#   - PATH: the env's bin, then its base interpreter's bin (ray and nvcc live there when the env is an overlay venv)
#   - CUDA_HOME: DISTILL_CUDA_HOME if set, else the base interpreter's prefix when it ships nvcc, else unchanged
#   - PYTHONPATH: $OPSE_ROOT and the distillation veRL fork only (exported before any `ray start`, so the Ray
#     workers import opse and that fork)
#   - offline Hugging Face, caches under RUNTIME_CACHE
# Returns 1 (sourced) when the env cannot be activated.
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh" || return 1 2>/dev/null || exit 1
eval "$DISTILL_ACTIVATE" \
  || { echo "distill_env.sh: DISTILL_ACTIVATE failed: $DISTILL_ACTIVATE" >&2; return 1 2>/dev/null || exit 1; }
DISTILL_BASE=$(python -c 'import sys; print(sys.base_prefix)')
export PATH=${VIRTUAL_ENV:+$VIRTUAL_ENV/bin:}$DISTILL_BASE/bin:$PATH
if [ -n "${DISTILL_CUDA_HOME:-}" ]; then export CUDA_HOME=$DISTILL_CUDA_HOME
elif [ -x "$DISTILL_BASE/bin/nvcc" ]; then export CUDA_HOME=$DISTILL_BASE; fi
[ -n "${CUDA_HOME:-}" ] && export LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export XDG_CACHE_HOME=$RUNTIME_CACHE
export PYTHONPATH=$OPSE_ROOT:$VERL_DISTILL
export PYTHON=$(command -v python)
mkdir -p "$LOG_DIR" "$OUT_DIR"
