#!/bin/bash
# Adapted from E2-OPSD (https://github.com/orionfei/E2-OPSD), MIT License, see licenses/E2-OPSD-MIT.txt.
# veRL launcher: reads a flat YAML config (the rendered stage-4 config = configs/distill_qwen3_4b_instruct.yaml +
# configs/distill_methods/<method>.yaml, or configs/eval_qwen3_4b_instruct.yaml), turns it into Hydra overrides of
# veRL's ppo_trainer config and runs one veRL job in the distillation env.
#
#   bash scripts/lib/run_verl.sh <rendered config.yaml> [launcher args / extra Hydra overrides ...]
#
# The config must be rendered first (no ${VAR} placeholders left): scripts/stage4_distill.sh and
# scripts/lib/eval_cell.sh do this. The caller activates the env and starts the Ray head (RAY_ADDRESS); this script
# sets PYTHONPATH itself.
# Relative paths (config, model, data, run dir) are taken relative to the caller's working directory; the veRL job
# itself runs with the run dir as working directory.
#
# Methods (config key `method`), each the policy loss of the same name:
#   opsd    OPSD training (stage 4, DISTILL_METHOD=opsd): python -m opse.distill.train
#   e2opsd  EAD training (stage 4, DISTILL_METHOD=ead): python -m opse.distill.train
#   eopd    OPSD + EOPD training (stage 4, DISTILL_METHOD=eopd): python -m opse.distill.train
#   grpo    plain veRL (verl.trainer.main_ppo, policy loss vanilla); the 38k evaluation runs it with
#           trainer.val_only=True (stage 5)
#
# Launcher args (consumed here, not passed to Hydra): resume_dir=<run dir> (continue that run; it must hold
# latest_checkpointed_iteration.txt and its basename must equal run_tag), train_dataset=, val_dataset=, data_dir=,
# train_files= / data.train_files=, val_files= / data.val_files=, privileged_text_mode=, val_enable_thinking=,
# reward_manager_name=, use_custom_reward_function=, custom_reward_function_path=, custom_reward_function_name=.
# Every other argument is appended as a Hydra override (later overrides win).
#
# Env overrides (win over the config): MODEL_PATH_OVERRIDE, OUTPUT_DIR_OVERRIDE, RUN_TAG_OVERRIDE,
# N_GPUS_PER_NODE_OVERRIDE, TOTAL_STEPS_OVERRIDE, WARMUP_OVERRIDE, SAVE_STEPS_OVERRIDE, EVAL_STEPS_OVERRIDE,
# VLLM_GPU_MEMORY_UTILIZATION_OVERRIDE, FREE_CACHE_ENGINE_OVERRIDE, ENABLE_SLEEP_MODE_OVERRIDE,
# EVAL_COMPUTE_ENTROPY_OVERRIDE, PPO_MICRO_BATCH_PER_GPU_OVERRIDE.
# RUN_VERL_DRY_RUN=1: print the final command (one argument per line) and exit; nothing is created or run.
#
# Run dir: <output_dir>/<run_tag>, holding config.yaml (a copy of the rendered config), train_log.txt,
# metrics.jsonl, tensorboard_log/, hydra/ (Hydra's job dir), the veRL checkpoints global_step_N/ and rollout_details/
# (validation dumps). The metrics and TensorBoard paths reach the Ray workers through the job's runtime_env
# (ray_kwargs.ray_init.runtime_env.env_vars), since a Ray head started before this script does not see its exports.
# A fresh start refuses an existing run dir.
#
# Data: <data_dir>/verl/<train_dataset>/train.parquet and <data_dir>/verl/<val datasets joined by +>/val.parquet.
# Sequence budgets: rollout max_model_len = max_prompt + max(train, val) response; vLLM max_num_batched_tokens =
# rollout_max_num_batched_tokens (default max_prompt + val response); actor micro-batches are packed to
# actor_max_token_len_per_gpu tokens (default max_prompt + train response), which is also the teacher-prompt budget
# of the distillation methods (opse.distill.teacher).
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh" || exit 1
set -eo pipefail
DRY=${RUN_VERL_DRY_RUN:-0}
[ "$DRY" = 1 ] || set -x

CONFIG=${1:?Usage: $0 <config.yaml> [extra overrides...]}
shift  # remaining args are launcher args / extra Hydra overrides
[ -f "$CONFIG" ] || { echo "config not found: $CONFIG" >&2; exit 1; }
[[ $CONFIG == /* ]] || CONFIG=$PWD/$CONFIG
if grep -q '\${\?[A-Za-z_][A-Za-z0-9_]*}\?' <(grep -v '^\s*#' "$CONFIG" | sed 's/#.*//'); then
    echo "$CONFIG still holds \${VAR} placeholders; render it first (scripts/stage4_distill.sh does)" >&2; exit 1
fi

export CUDA_HOME=${CUDA_HOME:-"/usr/local/cuda-12.8"}
export PATH="$CUDA_HOME/bin:$PATH"
if [ -n "${HF_ENDPOINT}" ]; then export HF_ENDPOINT; fi
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export TORCH_NCCL_TRACE_BUFFER_SIZE=${TORCH_NCCL_TRACE_BUFFER_SIZE:-20000}
# Do NOT set TORCH_DISTRIBUTED_DEBUG=DETAIL: its debug process-group wrapper lacks allgather_into_tensor_coalesced,
# which FSDP2/DTensor need when resharding weights to vLLM. The NCCL flight recorder above captures stack traces on a
# collective desync.

# exactly one veRL fork on the path: the distillation fork (verl 0.8, E2-OPSD) next to the opse package
export PYTHONPATH="$OPSE_ROOT:$VERL_DISTILL"

# --- config values: CFG_<key> = str(value) of every top-level key (Python str(), e.g. True / False / 1e-6) ---
for v in $(compgen -v CFG_); do unset "$v"; done   # no stale CFG_* from the caller
eval "$(python3 - "$CONFIG" <<'PY'
import re, shlex, sys, yaml
cfg = yaml.safe_load(open(sys.argv[1])) or {}
for key, value in cfg.items():
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(key)):
        print(f"CFG_{key}={shlex.quote(str(value))}")
PY
)"
Y() { local v="CFG_$1"; if [ -n "${!v+x}" ]; then printf '%s\n' "${!v}"; else printf '%s\n' "${2:-}"; fi; }

METHOD=$(Y method grpo)
MODEL_PATH="${MODEL_PATH_OVERRIDE:-$(Y model_path)}"
SEED=$(Y seed 42)
FULL_DETERMINISM=$(Y full_determinism false)
LR=$(Y learning_rate 1e-5)
NUM_EPOCHS=$(Y num_epochs 30)
TOTAL_TRAINING_STEPS="${TOTAL_STEPS_OVERRIDE:-$(Y total_training_steps "")}"
TRAINING_STEP_UNIT=$(Y training_step_unit rollout)
BS=$(Y per_device_batch_size 4)
GROUP_SIZE=$(Y group_size 4)
MAX_GRAD_NORM=$(Y max_grad_norm 1.0)
WARMUP="${WARMUP_OVERRIDE:-$(Y warmup_steps 50)}"
WEIGHT_DECAY=$(Y weight_decay 0.01)
MAX_TRAIN=$(Y max_train_samples 17000)
SAVE_STEPS="${SAVE_STEPS_OVERRIDE:-$(Y save_steps 200)}"
EVAL_STEPS="${EVAL_STEPS_OVERRIDE:-$(Y eval_steps 100)}"
SAVE_BEST_ONLY=$(Y save_best_only false)
SAVE_BEST_ONLY_KEEP_LATEST=$(Y save_best_only_keep_latest true)
CHECKPOINT_RETENTION_MODE=$(Y checkpoint_retention_mode full)
MAX_PROMPT=$(Y max_prompt_length 2048)
MAX_RESP=$(Y max_completion_length 2048)
VAL_MAX_RESP=$(Y val_max_completion_length 38912)
ACTOR_MAX_TOKEN_LEN=$(Y actor_max_token_len_per_gpu "")
TEMP=$(Y temperature 1.0)
TOP_P=$(Y top_p 0.95)
TOP_K=$(Y top_k_sampling 20)
GPU_MEM="${VLLM_GPU_MEMORY_UTILIZATION_OVERRIDE:-$(Y vllm_gpu_memory_utilization 0.6)}"
FREE_CACHE_ENGINE="${FREE_CACHE_ENGINE_OVERRIDE:-$(Y free_cache_engine true)}"
ENABLE_SLEEP_MODE="${ENABLE_SLEEP_MODE_OVERRIDE:-$(Y enable_sleep_mode true)}"
TP=$(Y vllm_tensor_parallel_size 2)
STUDENT_ENABLE_THINKING=$(Y student_enable_thinking false)
VAL_ENABLE_THINKING=$(Y val_enable_thinking true)
VAL_DO_SAMPLE=$(Y val_do_sample true)
VAL_N=$(Y val_n 12)
VAL_TEMP=$(Y val_temperature 0.6)
VAL_TOP_P=$(Y val_top_p ${TOP_P})
VAL_TOP_K=$(Y val_top_k ${TOP_K})
VAL_BATCH_SIZE=$(Y val_batch_size 16)
PPO_MICRO_BATCH_PER_GPU="${PPO_MICRO_BATCH_PER_GPU_OVERRIDE:-4}"
EVAL_COMPUTE_ENTROPY="${EVAL_COMPUTE_ENTROPY_OVERRIDE:-$(Y eval_compute_entropy false)}"
CALCULATE_ENTROPY=$(Y calculate_entropy true)
ENTROPY_FROM_LOGITS_WITH_CHUNKING=$(Y entropy_from_logits_with_chunking false)
ENTROPY_CHUNK_SIZE=$(Y entropy_chunk_size 2048)
TEACHER_ENABLE_THINKING=$(Y teacher_enable_thinking true)
PROJECT=$(Y project_name opse)
EXPERIMENT_NAME=$(Y experiment_name ${METHOD})
OUTPUT_DIR="${OUTPUT_DIR_OVERRIDE:-$(Y output_dir "")}"
CONFIG_RUN_TAG="${RUN_TAG_OVERRIDE:-$(Y run_tag "")}"
VAL_BEFORE=$(Y val_before_train false)
VAL_ONLY=$(Y val_only false)
PRIVILEGED_TEXT_MODE=$(Y privileged_text_mode solution_only)   # the synthetic rows have no verified answer
SAVE_TRAIN_ROLLOUTS=$(Y save_train_rollouts false)
N_GPUS_PER_NODE=${N_GPUS_PER_NODE_OVERRIDE:-$(Y n_gpus_per_node 8)}
DATA_ROOT=$(Y data_dir "$DATA_DIR")
TRAIN_DATASET=$(Y train_dataset syn_hN)
VAL_DATASET=$(Y val_dataset amc23,aime24,aime25,hmmt25)
TRAIN_FILES=$(Y train_files "")
VAL_FILES=$(Y val_files "")
REWARD_MANAGER_NAME=$(Y reward_manager_name "")
USE_CUSTOM_REWARD_FUNCTION=$(Y use_custom_reward_function true)
CUSTOM_REWARD_FUNCTION_PATH=$(Y custom_reward_function_path "$OPSE_ROOT/opse/distill/reward.py")
CUSTOM_REWARD_FUNCTION_NAME=$(Y custom_reward_function_name compute_score)
NCCL_TIMEOUT=$(Y nccl_timeout 7200)
KL_LOSS_COEF=$(Y kl_loss_coef "")
USE_KL_LOSS=$(Y use_kl_loss True)
RESUME_DIR=""

: "${MODEL_PATH:?model_path missing in $CONFIG (and no MODEL_PATH_OVERRIDE)}"
if [ "$(Y use_lora false | tr '[:upper:]' '[:lower:]')" = "true" ]; then
    echo "use_lora: true is not supported (OPSE trains and evaluates full weights)" >&2; exit 1
fi
if [ "${N_GPUS_PER_NODE}" -le 0 ] || [ "${TP}" -le 0 ] || [ $((N_GPUS_PER_NODE % TP)) -ne 0 ]; then
    echo "n_gpus_per_node (${N_GPUS_PER_NODE}) must be positive and divisible by vllm_tensor_parallel_size (${TP})" >&2
    exit 1
fi
NUM_DP=$((N_GPUS_PER_NODE / TP))
ROLLOUT_BATCH=$((BS * NUM_DP))                    # prompts per rollout round
# ppo_mini_batch_size is counted in prompt groups; veRL multiplies it by the group size (rollout.n)
PPO_MINI_BS=$(Y ppo_mini_batch_size ${ROLLOUT_BATCH})

case "$TRAINING_STEP_UNIT" in
    rollout|optimizer) ;;
    *) echo "training_step_unit must be 'rollout' or 'optimizer', got '${TRAINING_STEP_UNIT}' in ${CONFIG}" >&2; exit 1 ;;
esac
if [ "$TRAINING_STEP_UNIT" = "optimizer" ]; then
    # one rollout round = ROLLOUT_BATCH / PPO_MINI_BS optimizer steps; the step budget must be whole rounds
    if [ $((ROLLOUT_BATCH % PPO_MINI_BS)) -ne 0 ]; then
        echo "optimizer-step mode requires rollout prompt batch (${ROLLOUT_BATCH}) to be divisible by PPO mini-batch (${PPO_MINI_BS})" >&2
        exit 1
    fi
    OPTIMIZER_STEPS_PER_ROLLOUT=$((ROLLOUT_BATCH / PPO_MINI_BS))
    if [ -n "$TOTAL_TRAINING_STEPS" ] && [ "$TOTAL_TRAINING_STEPS" != "None" ] \
        && [ $((TOTAL_TRAINING_STEPS % OPTIMIZER_STEPS_PER_ROLLOUT)) -ne 0 ]; then
        echo "total_training_steps (${TOTAL_TRAINING_STEPS}) must be divisible by optimizer steps per rollout (${OPTIMIZER_STEPS_PER_ROLLOUT})" >&2
        exit 1
    fi
fi
# token budgets are for full sequences: prompt + response
TRAIN_MAX_SEQ_LEN=$((MAX_PROMPT + MAX_RESP))
VAL_MAX_SEQ_LEN=$((MAX_PROMPT + VAL_MAX_RESP))
ROLLOUT_MAX_MODEL_LEN=${TRAIN_MAX_SEQ_LEN}
if [ "${VAL_MAX_SEQ_LEN}" -gt "${ROLLOUT_MAX_MODEL_LEN}" ]; then ROLLOUT_MAX_MODEL_LEN=${VAL_MAX_SEQ_LEN}; fi
if [ -z "${ACTOR_MAX_TOKEN_LEN}" ] || [ "${ACTOR_MAX_TOKEN_LEN}" = "None" ]; then ACTOR_MAX_TOKEN_LEN=${TRAIN_MAX_SEQ_LEN}; fi
LOGPROB_MAX_RESP=${MAX_RESP}
if [ "${VAL_MAX_RESP}" -gt "${LOGPROB_MAX_RESP}" ]; then LOGPROB_MAX_RESP=${VAL_MAX_RESP}; fi
LOGPROB_MAX_SEQ_LEN=$((MAX_PROMPT + LOGPROB_MAX_RESP))
ROLLOUT_MAX_BATCHED_TOKENS=$(Y rollout_max_num_batched_tokens ${VAL_MAX_SEQ_LEN})

if ! [[ "$SEED" =~ ^[0-9]+$ ]]; then
    echo "seed must be a non-negative integer, got '${SEED}' in ${CONFIG}" >&2; exit 1
fi
# PYTHONHASHSEED must be set before Python / Ray workers start; full determinism also selects deterministic
# CUDA / FlashAttention kernels
export PYTHONHASHSEED=${SEED}
if [ "$(echo "$FULL_DETERMINISM" | tr '[:upper:]' '[:lower:]')" = "true" ]; then
    export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-":16:8"}
    export FLASH_ATTENTION_DETERMINISTIC=1
fi

case "$METHOD" in
    opsd|e2opsd|eopd) MAIN=opse.distill.train; LOSS_MODE=$METHOD ;;
    grpo)             MAIN=verl.trainer.main_ppo;    LOSS_MODE=vanilla ;;
    *) echo "Invalid method '${METHOD}' in ${CONFIG}. Allowed values: opsd (OPSD), e2opsd (EAD), eopd (OPSD + EOPD)," \
            "grpo (evaluation)" >&2; exit 1 ;;
esac
if [ -z "$EXPERIMENT_NAME" ] || [ "$EXPERIMENT_NAME" = "None" ]; then EXPERIMENT_NAME="${METHOD}"; fi
if [ -z "$OUTPUT_DIR" ] || [ "$OUTPUT_DIR" = "None" ]; then OUTPUT_DIR="$OUT_DIR/${EXPERIMENT_NAME}"; fi

HYDRA_ARGS=()
for arg in "$@"; do
    case "$arg" in
        resume_dir=*|+resume_dir=*) RESUME_DIR="${arg#*=}" ;;
        train_dataset=*|+train_dataset=*) TRAIN_DATASET="${arg#*=}" ;;
        val_dataset=*|+val_dataset=*) VAL_DATASET="${arg#*=}" ;;
        data_dir=*|+data_dir=*) DATA_ROOT="${arg#*=}" ;;
        train_files=*|+train_files=*|data.train_files=*) TRAIN_FILES="${arg#*=}" ;;
        val_files=*|+val_files=*|data.val_files=*) VAL_FILES="${arg#*=}" ;;
        privileged_text_mode=*|+privileged_text_mode=*) PRIVILEGED_TEXT_MODE="${arg#*=}" ;;
        val_enable_thinking=*|+val_enable_thinking=*) VAL_ENABLE_THINKING="${arg#*=}" ;;
        reward_manager_name=*|+reward_manager_name=*) REWARD_MANAGER_NAME="${arg#*=}" ;;
        use_custom_reward_function=*|+use_custom_reward_function=*) USE_CUSTOM_REWARD_FUNCTION="${arg#*=}" ;;
        custom_reward_function_path=*|+custom_reward_function_path=*) CUSTOM_REWARD_FUNCTION_PATH="${arg#*=}" ;;
        custom_reward_function_name=*|+custom_reward_function_name=*) CUSTOM_REWARD_FUNCTION_NAME="${arg#*=}" ;;
        *) HYDRA_ARGS+=("$arg") ;;
    esac
done
# local paths given relative to the caller's working directory -> absolute (the job runs from the run dir)
absolute_if_exists() { if [[ $1 != /* ]] && [ -e "$1" ]; then printf '%s' "$PWD/$1"; else printf '%s' "$1"; fi; }
MODEL_PATH=$(absolute_if_exists "$MODEL_PATH")
CUSTOM_REWARD_FUNCTION_PATH=$(absolute_if_exists "$CUSTOM_REWARD_FUNCTION_PATH")
TRAIN_FILES=$(absolute_if_exists "$TRAIN_FILES")
VAL_FILES=$(absolute_if_exists "$VAL_FILES")

REWARD_ARGS=()
if [ -n "$REWARD_MANAGER_NAME" ] && [ "$REWARD_MANAGER_NAME" != "None" ]; then
    REWARD_ARGS+=(reward.reward_manager.name=${REWARD_MANAGER_NAME})
fi
if [ "$(echo "$USE_CUSTOM_REWARD_FUNCTION" | tr '[:upper:]' '[:lower:]')" = "true" ] \
    && [ -n "$CUSTOM_REWARD_FUNCTION_PATH" ] && [ "$CUSTOM_REWARD_FUNCTION_PATH" != "None" ] \
    && [ -n "$CUSTOM_REWARD_FUNCTION_NAME" ] && [ "$CUSTOM_REWARD_FUNCTION_NAME" != "None" ]; then
    REWARD_ARGS+=(reward.custom_reward_function.path=${CUSTOM_REWARD_FUNCTION_PATH}
                  reward.custom_reward_function.name=${CUSTOM_REWARD_FUNCTION_NAME})
fi

# --- datasets: <data_dir>/verl/<name>/{train,val}.parquet; a comma list of val sets maps to one joined dir (a+b) ---
[[ $DATA_ROOT == /* ]] || DATA_ROOT=$PWD/$DATA_ROOT
PARQUET_ROOT="${DATA_ROOT%/}/verl"
normalize_dataset_spec() {
    local spec="$1"
    spec="$(echo "$spec" | tr -d '[:space:]')"; spec="${spec#,}"; spec="${spec%,}"
    while [[ "$spec" == *",,"* ]]; do spec="${spec//,,/,}"; done
    printf '%s' "$spec"
}
dataset_spec_key() { local spec; spec="$(normalize_dataset_spec "$1")"; printf '%s' "${spec//,/+}"; }
ensure_dataset_parquet() {   # <split> <target>
    [ -f "$2" ] && return 0
    echo "Missing $1 parquet: $2" >&2; [ "$DRY" = 1 ] || exit 1
}
if [ -z "$TRAIN_FILES" ] || [ "$TRAIN_FILES" = "None" ]; then
    TRAIN_FILES="${PARQUET_ROOT}/${TRAIN_DATASET}/train.parquet"
    ensure_dataset_parquet train "$TRAIN_FILES"
fi
if [ -z "$VAL_FILES" ] || [ "$VAL_FILES" = "None" ]; then
    VAL_DATASET="$(normalize_dataset_spec "$VAL_DATASET")"
    VAL_FILES="${PARQUET_ROOT}/$(dataset_spec_key "$VAL_DATASET")/val.parquet"
    ensure_dataset_parquet val "$VAL_FILES"
fi

# shell-side alias normalisation (opse.common.prompts.normalize_privileged_text_mode does the rest)
PRIVILEGED_TEXT_MODE="$(echo "$PRIVILEGED_TEXT_MODE" | tr '[:upper:]' '[:lower:]' | tr '-' '_')"
case "$PRIVILEGED_TEXT_MODE" in
    solution+answer|solution_and_answer) PRIVILEGED_TEXT_MODE="solution_answer" ;;
    answer|answer_only) PRIVILEGED_TEXT_MODE="answer_only" ;;
esac

abs_path() { python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"; }

# --- run dir: fresh (refuses an existing dir) or resumed (resume_dir=) ---
TEE_ARGS=()
RESUME_ARGS=()
if [ -n "$RESUME_DIR" ] && [ "$RESUME_DIR" != "None" ]; then
    DIR="$(abs_path "${RESUME_DIR%/}")"
    if [ "$DRY" != 1 ]; then
        [ -d "$DIR" ] || { echo "Resume directory does not exist: $DIR" >&2; exit 1; }
        [ -f "$DIR/latest_checkpointed_iteration.txt" ] \
            || { echo "Resume directory is missing latest_checkpointed_iteration.txt: $DIR" >&2; exit 1; }
    fi
    RUN_TAG="$(basename "$DIR")"
    if [ -n "$CONFIG_RUN_TAG" ] && [ "$CONFIG_RUN_TAG" != "None" ] && [ "$RUN_TAG" != "$CONFIG_RUN_TAG" ]; then
        echo "Resume directory tag '${RUN_TAG}' does not match config run_tag '${CONFIG_RUN_TAG}': $DIR" >&2; exit 1
    fi
    TEE_ARGS=(-a)
    RESUME_ARGS+=(trainer.resume_mode=auto)
    export VERL_FILE_LOGGER_APPEND=1
else
    if [ -n "$CONFIG_RUN_TAG" ] && [ "$CONFIG_RUN_TAG" != "None" ]; then
        if [[ ! "$CONFIG_RUN_TAG" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
            echo "Invalid run_tag '${CONFIG_RUN_TAG}'. Use letters, digits, '.', '_' or '-', starting with a letter or digit." >&2
            exit 1
        fi
        RUN_TAG="$CONFIG_RUN_TAG"
    else
        RUN_TAG=$(date +%Y%m%d.%H%M%S)
    fi
    DIR="$(abs_path "${OUTPUT_DIR%/}/${RUN_TAG}")"
    if [ -e "$DIR" ] && [ "$DRY" != 1 ]; then
        echo "Run directory already exists; refusing to overwrite: $DIR" >&2
        echo "To continue that run, pass resume_dir=$DIR explicitly." >&2
        exit 1
    fi
    unset VERL_FILE_LOGGER_APPEND
fi
EXP="${EXPERIMENT_NAME}-${RUN_TAG}"
export TENSORBOARD_DIR="${DIR}/tensorboard_log/"
export VERL_FILE_LOGGER_PATH="${DIR}/metrics.jsonl"
# every output of the job stays in the run dir: Hydra's job dir, and the loggers' paths for the Ray workers
RUN_DIR_ARGS=(hydra.run.dir=${DIR}/hydra
    +ray_kwargs.ray_init.runtime_env.env_vars.TENSORBOARD_DIR=${TENSORBOARD_DIR}
    +ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH=${VERL_FILE_LOGGER_PATH})
if [ -n "${VERL_FILE_LOGGER_APPEND:-}" ]; then   # resumed: append to metrics.jsonl
    RUN_DIR_ARGS+=("+ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_APPEND='1'")
fi
unset WANDB_MODE WANDB_DIR WANDB_PROJECT WANDB_NAME WANDB_RUN_ID WANDB_RESUME   # loggers: console, tensorboard, file

# --- method-specific overrides ---
ALGO=()
if [ "$METHOD" != "grpo" ]; then
    # distillation loss parameters (actor_rollout_ref.actor.policy_loss.*), only the keys the config sets
    for key in eopd_entropy_threshold eopd_fkl_coef beta jsd_token_clip teacher_mode teacher_temperature \
               full_logit_distill distill_add_tail top_k_distill; do
        val=$(Y $key "")
        [ -n "$val" ] && [ "$val" != "None" ] && ALGO+=(+actor_rollout_ref.actor.policy_loss.${key}=${val})
    done
    # teacher-context settings read by opse.distill.train
    ALGO+=(+actor_rollout_ref.rollout.custom.privileged_text_mode=${PRIVILEGED_TEXT_MODE}
           +actor_rollout_ref.rollout.custom.teacher_enable_thinking=${TEACHER_ENABLE_THINKING})
fi
ROLLOUT_CORR=()
for key in rollout_is rollout_is_threshold rollout_is_batch_normalize rollout_rs rollout_rs_threshold; do
    val=$(Y $key "")
    [ -n "$val" ] && [ "$val" != "None" ] && ROLLOUT_CORR+=(algorithm.rollout_correction.${key}=${val})
done
TRAINING_STEP_ARGS=()
if [ -n "$TOTAL_TRAINING_STEPS" ] && [ "$TOTAL_TRAINING_STEPS" != "None" ]; then
    TRAINING_STEP_ARGS+=(trainer.total_training_steps=${TOTAL_TRAINING_STEPS})
fi
WORKER_IMPL=$(Y use_legacy_worker_impl "")
if [ -z "$WORKER_IMPL" ] || [ "$WORKER_IMPL" = "None" ]; then
    case "$METHOD" in grpo) WORKER_IMPL=disable ;; *) WORKER_IMPL=enable ;; esac
fi
# the distillation methods run with a zero KL coefficient; grpo configs set kl_loss_coef explicitly
if [ -n "$KL_LOSS_COEF" ] && [ "$KL_LOSS_COEF" != "None" ]; then
    EFFECTIVE_KL_LOSS_COEF=$KL_LOSS_COEF
else
    case "$METHOD" in opsd|e2opsd|eopd) EFFECTIVE_KL_LOSS_COEF=0 ;; *) EFFECTIVE_KL_LOSS_COEF=0.001 ;; esac
fi

CMD=(python3 -m $MAIN
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    "${RESUME_ARGS[@]}"
    trainer.val_before_train=${VAL_BEFORE}
    trainer.val_only=${VAL_ONLY}
    trainer.training_step_unit=${TRAINING_STEP_UNIT}
    +trainer.seed=${SEED}
    trainer.use_legacy_worker_impl=${WORKER_IMPL}
    trainer.critic_warmup=0
    'trainer.logger=["console","tensorboard","file"]'
    trainer.project_name=${PROJECT}
    trainer.experiment_name=${EXP}
    trainer.default_local_dir=${DIR}
    trainer.n_gpus_per_node=${N_GPUS_PER_NODE}
    trainer.nnodes=1
    trainer.save_freq=${SAVE_STEPS}
    trainer.test_freq=${EVAL_STEPS}
    trainer.save_best_only=${SAVE_BEST_ONLY}
    trainer.save_best_only_keep_latest=${SAVE_BEST_ONLY_KEEP_LATEST}
    trainer.save_train_rollouts=${SAVE_TRAIN_ROLLOUTS}
    trainer.checkpoint_retention_mode=${CHECKPOINT_RETENTION_MODE}
    trainer.eval_compute_entropy=${EVAL_COMPUTE_ENTROPY}
    trainer.total_epochs=${NUM_EPOCHS}
    "${TRAINING_STEP_ARGS[@]}"
    data.train_files=${TRAIN_FILES}
    data.val_files=${VAL_FILES}
    data.train_batch_size=${ROLLOUT_BATCH}
    data.val_batch_size=${VAL_BATCH_SIZE}
    data.train_max_samples=${MAX_TRAIN}
    data.seed=${SEED}
    data.max_prompt_length=${MAX_PROMPT}
    data.max_response_length=${MAX_RESP}
    +data.apply_chat_template_kwargs.enable_thinking=${STUDENT_ENABLE_THINKING}
    +data.val_apply_chat_template_kwargs.enable_thinking=${VAL_ENABLE_THINKING}
    data.filter_overlong_prompts=True
    data.truncation=error
    data.shuffle=False
    actor_rollout_ref.nccl_timeout=${NCCL_TIMEOUT}
    actor_rollout_ref.model.path=${MODEL_PATH}
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.model.lora.merge=False
    actor_rollout_ref.model.lora_rank=0
    actor_rollout_ref.actor.optim.lr=${LR}
    actor_rollout_ref.actor.optim.weight_decay=${WEIGHT_DECAY}
    actor_rollout_ref.actor.optim.lr_warmup_steps=${WARMUP}
    actor_rollout_ref.actor.grad_clip=${MAX_GRAD_NORM}
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BS}
    actor_rollout_ref.actor.data_loader_seed=${SEED}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_PER_GPU}
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ACTOR_MAX_TOKEN_LEN}
    actor_rollout_ref.actor.use_kl_loss=${USE_KL_LOSS}
    actor_rollout_ref.actor.kl_loss_coef=${EFFECTIVE_KL_LOSS_COEF}
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.calculate_entropy=${CALCULATE_ENTROPY}
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=${ENTROPY_FROM_LOGITS_WITH_CHUNKING}
    actor_rollout_ref.actor.entropy_chunk_size=${ENTROPY_CHUNK_SIZE}
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16
    actor_rollout_ref.actor.fsdp_config.seed=${SEED}
    actor_rollout_ref.actor.fsdp_config.full_determinism=${FULL_DETERMINISM}
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    actor_rollout_ref.actor.policy_loss.loss_mode=${LOSS_MODE}
    actor_rollout_ref.rollout.temperature=${TEMP}
    +actor_rollout_ref.rollout.seed=${SEED}
    actor_rollout_ref.rollout.top_p=${TOP_P}
    actor_rollout_ref.rollout.top_k=${TOP_K}
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${LOGPROB_MAX_SEQ_LEN}
    actor_rollout_ref.rollout.tensor_model_parallel_size=${TP}
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM}
    actor_rollout_ref.rollout.n=${GROUP_SIZE}
    actor_rollout_ref.rollout.load_format=safetensors
    actor_rollout_ref.rollout.layered_summon=True
    actor_rollout_ref.rollout.free_cache_engine=${FREE_CACHE_ENGINE}
    +actor_rollout_ref.rollout.enable_sleep_mode=${ENABLE_SLEEP_MODE}
    actor_rollout_ref.rollout.max_model_len=${ROLLOUT_MAX_MODEL_LEN}
    actor_rollout_ref.rollout.max_num_batched_tokens=${ROLLOUT_MAX_BATCHED_TOKENS}
    +actor_rollout_ref.rollout.custom.val_response_length=${VAL_MAX_RESP}
    actor_rollout_ref.rollout.val_kwargs.n=${VAL_N}
    actor_rollout_ref.rollout.val_kwargs.do_sample=${VAL_DO_SAMPLE}
    actor_rollout_ref.rollout.val_kwargs.temperature=${VAL_TEMP}
    actor_rollout_ref.rollout.val_kwargs.top_p=${VAL_TOP_P}
    actor_rollout_ref.rollout.val_kwargs.top_k=${VAL_TOP_K}
    +actor_rollout_ref.rollout.val_kwargs.seed=${SEED}
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${LOGPROB_MAX_SEQ_LEN}
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    actor_rollout_ref.ref.fsdp_config.seed=${SEED}
    actor_rollout_ref.ref.fsdp_config.full_determinism=${FULL_DETERMINISM}
    actor_rollout_ref.ref.strategy=fsdp2
    actor_rollout_ref.ref.fsdp_config.model_dtype=bf16
    critic.data_loader_seed=${SEED}
    critic.fsdp.seed=${SEED}
    critic.fsdp.full_determinism=${FULL_DETERMINISM}
    "${REWARD_ARGS[@]}"
    "${ALGO[@]}"
    "${ROLLOUT_CORR[@]}"
    "${RUN_DIR_ARGS[@]}"
    "${HYDRA_ARGS[@]}")

if [ "$DRY" = 1 ]; then
    echo "# run dir: $DIR"
    printf '%s\n' "${CMD[@]}"
    exit 0
fi
mkdir -p "$DIR"
if [ "$(abs_path "$CONFIG")" != "$(abs_path "$DIR/config.yaml")" ]; then cp "$CONFIG" "$DIR/config.yaml"; fi
cd "$DIR"
"${CMD[@]}" 2>&1 | tee "${TEE_ARGS[@]}" "${DIR}/train_log.txt"
