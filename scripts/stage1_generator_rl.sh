#!/bin/bash
# Stage 1: generator RL. GRPO, 30 steps, of Qwen3-4B-Instruct-2507 writing <problem>/<hint> from a fixed prompt,
# rewarded by the opsdcons reward (opse/generator/reward_worker.py) computed with a frozen copy of the same model.
# One 8-GPU machine, no scheduler needed: a private Ray head on this node, the generator actor on 4 GPUs and the reward
# worker on the other 4 (reward_model.enable_resource_pool).
#
#   bash scripts/stage1_generator_rl.sh [EXP]          EXP default: $GEN_EXP, else e2hN_i4
#   DRY_RUN=1 bash scripts/stage1_generator_rl.sh      print the resolved env and the trainer command, run nothing
#   PRINT_CONFIG=1 bash scripts/stage1_generator_rl.sh build the train file if missing, print the trainer's resolved
#                                                      Hydra config (CPU), train nothing
#
# Settings: configs/generator_rl.env (the hN recipe).
# Input: the train file $DATA_DIR/prompts/GENRL_HINT_NOANS.parquet: 4096 copies of the fixed generator prompt, built
#        on the CPU by python -m opse.generator.build_prompts when it is missing.
# Products: $CKPT_DIR/<EXP>/global_step_{5,10,..,30} (veRL FSDP checkpoints; merge step 30 to HF with
#           scripts/merge_generator.sh), $GEN_OUT/<EXP>/genrl_dump.jsonl.r<rank> (+ .metrics.r<rank>) per reward rank.
# Log: $LOG_DIR/rl_<EXP>.log. Resumable: skipped when $CKPT_DIR/<EXP>/latest_checkpointed_iteration.txt (veRL writes it
# after a complete save; a global_step_N dir alone may be a save cut short) is >= GEN_TOTAL_STEPS (30), or when
# step 30 is already merged (<EXP>/eval_hf/step30/.merged); otherwise up to 3 launches, each resuming from the latest
# checkpoint (trainer.resume_mode=auto). The reward's novelty memory and dump step counter live in process memory and
# restart from empty on a resume.
# Env: GEN_NUM_CPUS = CPUs the Ray head offers (60).
# Exit: 0 done, 1 training failed (rerun to resume), 2 setup error.
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/env.sh" || exit 2
source "$OPSE_ROOT/configs/generator_rl.env" || exit 2
source "$OPSE_ROOT/scripts/lib/common.sh" || exit 2       # ckpt_done
EXP=${1:-${GEN_EXP:-e2hN_i4}}
CK=$CKPT_DIR/$EXP
LOG=$LOG_DIR/rl_$EXP.log
TRAIN=$DATA_DIR/prompts/$GENRL_DATA.parquet
export GENRL_DUMP=$GEN_OUT/$EXP/genrl_dump.jsonl
ts() { date -u +%m-%d_%H:%M; }

# the generator's train file, built on the CPU from the prompt templates (opse/generator/build_prompts.py) when
# missing
build_train_file() {
  [ -f "$TRAIN" ] && return 0
  ( eval "$GEN_ACTIVATE" && cd "$OPSE_ROOT" && PYTHONPATH=$OPSE_ROOT \
      python -m opse.generator.build_prompts --out_dir "$DATA_DIR/prompts" )
}

# The trainer's Hydra overrides (veRL ppo_trainer.yaml), as the array ARGS.
trainer_args() {
  ARGS=(
    hydra.run.dir="$LOG_DIR/hydra/$EXP/$(date -u +%Y%m%d_%H%M%S)"
    algorithm.adv_estimator=grpo
    custom_reward_function.path="$OPSE_ROOT/opse/generator/rule_reward.py"
    custom_reward_function.name=compute_score
    trainer.val_before_train=False
    data.shuffle=False
    data.train_files="$TRAIN"
    data.val_files="$TRAIN"
    data.train_batch_size=8
    data.max_prompt_length=$GENRL_PROMPT_LEN
    data.max_response_length=$GENRL_RESP
    data.filter_overlong_prompts=True
    data.truncation='error'
    data.return_raw_chat=True
    +data.apply_chat_template_kwargs.enable_thinking=False
    actor_rollout_ref.model.path="$GENRL_GBASE"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.ppo_mini_batch_size=8
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$GENRL_PPO_TOKENS
    actor_rollout_ref.actor.entropy_coeff=$GEN_ENT_COEF
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=$GEN_KL_COEF
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.fsdp_config.param_offload=$GENRL_OFFLOAD
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$GENRL_OFFLOAD
    actor_rollout_ref.actor.fsdp_config.model_dtype=fp32
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.gpu_memory_utilization=$GENRL_GPU_UTIL
    actor_rollout_ref.rollout.max_model_len=$((GENRL_PROMPT_LEN + GENRL_RESP))
    actor_rollout_ref.rollout.max_num_batched_tokens=$GENRL_BATCHED_TOKENS
    actor_rollout_ref.rollout.n=8
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    reward_model.enable=True
    reward_model.enable_resource_pool=True
    reward_model.n_gpus_per_node=$GENRL_RM_GPUS
    reward_model.nnodes=1
    reward_model.model.path="$GENRL_SOLVER"
    reward_model.micro_batch_size_per_gpu=1
    trainer.critic_warmup=0
    trainer.logger=console
    trainer.project_name=opd_genrl
    trainer.experiment_name="$EXP"
    trainer.n_gpus_per_node=$GENRL_ACTOR_GPUS
    trainer.nnodes=1
    trainer.save_freq=$GEN_SAVE_FREQ
    trainer.test_freq=-1
    trainer.total_epochs=1
    trainer.total_training_steps=$GEN_TOTAL_STEPS
    trainer.default_local_dir="$CK"
    trainer.resume_mode=auto
  )
}

# one launch of the trainer on a private single-node Ray cluster; run in a subshell
launch() {
  eval "$GEN_ACTIVATE" || exit 2
  # opse and exactly one veRL fork, exported before `ray start` so the Ray workers import the same trees
  export PYTHONPATH=$VERL_GENERATOR:$OPSE_ROOT
  export CUDA_HOME=${CUDA_HOME:-$CONDA_PREFIX}
  # flashinfer / deepspeed JIT link against libcudart: conda's CUDA has no lib64, so point the linker at it
  export LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
  export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=true HYDRA_FULL_ERROR=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
  export VLLM_ATTENTION_BACKEND=FLASH_ATTN
  # NOTE: no PYTORCH_CUDA_ALLOC_CONF=expandable_segments here: vLLM's CuMemAllocator in the generator's rollout
  # asserts against it. The reward worker sets it for its own processes only (reward_worker.py).
  export RAY_memory_usage_threshold=0.99 NCCL_TIMEOUT=7200 TORCH_NCCL_BLOCKING_WAIT=1
  unset RAY_ADDRESS
  ray stop --force 2>/dev/null
  local head_ip
  head_ip=$(hostname -i | awk '{print $1}')
  ray start --head --node-ip-address="$head_ip" --port="$GENRL_RAY_PORT" \
            --num-cpus=${GEN_NUM_CPUS:-60} --num-gpus=8 || exit 1
  sleep 20
  export RAY_ADDRESS="$head_ip:$GENRL_RAY_PORT"
  ray status || { echo "RAY_CLUSTER_FAILED"; exit 1; }
  cd "$OPSE_ROOT" || exit 2
  trainer_args
  python3 -m opse.generator.main "${ARGS[@]}"
  local rc=$?
  ray stop --force 2>/dev/null
  echo "GENRL_DONE rc=$rc"
  exit $rc
}

# after a failed launch: this user's processes left on the GPUs, and the Ray head
free_gpus() {
  local p
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    [ "$(ps -o user= -p "$p" 2>/dev/null)" = "$USER" ] && kill -9 "$p" 2>/dev/null; done
  ray stop --force >/dev/null 2>&1
}

if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "EXP=$EXP CKPT=$CK DUMP=$GENRL_DUMP TRAIN=$TRAIN LOG=$LOG"
  [ -f "$TRAIN" ] || echo "train file missing: would build it (python -m opse.generator.build_prompts" \
    "--out_dir $DATA_DIR/prompts)"
  env | grep -E '^(GENRL_|GEN_)' | sort
  trainer_args; echo "python3 -m opse.generator.main \\"; printf '    %s \\\n' "${ARGS[@]}"
  exit 0
fi
if [ "${PRINT_CONFIG:-0}" = 1 ]; then   # resolve the trainer's Hydra config on the CPU and print it (no Ray, no GPU)
  build_train_file >&2 || { echo "could not build $TRAIN" >&2; exit 2; }
  ( eval "$GEN_ACTIVATE" || exit 2; export PYTHONPATH=$VERL_GENERATOR:$OPSE_ROOT; cd "$OPSE_ROOT" || exit 2
    trainer_args; python3 -m opse.generator.main --cfg job "${ARGS[@]:1}" )
  exit $?
fi

trained() { ckpt_done "$CK" "$GEN_TOTAL_STEPS" || [ -f "$CK/eval_hf/step$GEN_TOTAL_STEPS/.merged" ]; }
if trained; then
  echo "$(ts) stage 1 (generator RL): done ($CK, step $GEN_TOTAL_STEPS)"; exit 0
fi
[ -f "$BASE_MODEL/config.json" ] || { echo "BASE_MODEL $BASE_MODEL has no config.json"; exit 2; }
[ -f "$EMB_MODEL/config.json" ] || { echo "EMB_MODEL $EMB_MODEL has no config.json"; exit 2; }
mkdir -p "$GEN_OUT/$EXP" "$LOG_DIR" "$CKPT_DIR"
build_train_file || { echo "could not build $TRAIN"; exit 2; }
echo "$(ts) stage 1 (generator RL): $EXP, train file $GENRL_DATA, $GEN_TOTAL_STEPS GRPO steps on" \
  "$GENRL_ACTOR_GPUS+$GENRL_RM_GPUS GPUs (log $LOG)" | tee -a "$LOG"
for try in 1 2 3; do
  ( launch ) >> "$LOG" 2>&1
  trained && break
  echo "$(ts) RL launch $try ended without step $GEN_TOTAL_STEPS" >> "$LOG"
  free_gpus; sleep 60
done
trained || { echo "$(ts) stage 1 FAILED (see $LOG); rerun to resume"; exit 1; }
echo "$(ts) stage 1 done: $CK/global_step_$GEN_TOTAL_STEPS" | tee -a "$LOG"
