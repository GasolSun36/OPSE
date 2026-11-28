#!/bin/bash
# Stage 2a: harvest (problem, hint) pairs from the trained generator, one shard per GPU (python -m
# opse.bank.harvest). The step-STEP FSDP checkpoint is first merged to Hugging Face format once.
#
#   bash scripts/stage2_harvest.sh                                   # hN: shards 0-7 x 6000 samples on GPUs 0-7
#   SHARDS="8 9 10 11 12 13 14 15" bash scripts/stage2_harvest.sh    # extra shards (stage2_bank.sh's safeguard)
#   MODEL=$BASE_MODEL N=16 SHARDS=0 GEN_EXP=smoke bash scripts/stage2_harvest.sh   # smoke test: the untrained model
#   DRY_RUN=1 bash scripts/stage2_harvest.sh                         # print the commands only
#
# Env (defaults = the hN recipe):
#   GEN_EXP  generator experiment, as in stage 1: checkpoints $CKPT_DIR/$GEN_EXP/global_step_$STEP, shards
#            $GEN_OUT/$GEN_EXP/harvest (e2hN_i4)
#   STEP     generator checkpoint to harvest (30)
#   N        samples per shard (6000)
#   SHARDS   shard indices (0 1 2 3 4 5 6 7); a shard's sampling seeds are a function of its index only
#   GPUS     GPU ids, one shard per GPU at a time (default: CUDA_VISIBLE_DEVICES, else 0..7)
#   MODEL    harvest this HF model directory instead of merging $CKPT_DIR/$GEN_EXP/global_step_$STEP
#   HARVEST_PORT  base of the per-shard VLLM_PORT (30000; shard s uses HARVEST_PORT + 40*s)
# configs/generator_rl.env is sourced, exactly as in stage 1, so the harvest uses the generator's RL prompt and the
# reward's question / hint gates (GENRL_QGATE=1, hint_answer_gate).
# Products: $GEN_OUT/$GEN_EXP/harvest/step${STEP}_n${N}_s<shard>.jsonl and .jsonl.stats.json (written last = the shard's
# completion marker; a shard that has it is skipped, so a rerun resumes). Logs: $LOG_DIR/harvest/<GEN_EXP>_s<shard>.log.
# Exit: 0 all shards done, 1 a shard or the merge failed, 2 setup error.
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/env.sh" || exit 2
source "$OPSE_ROOT/configs/generator_rl.env" || exit 2     # GENRL_QGATE of stage 1

E=${GEN_EXP:-e2hN_i4}
STEP=${STEP:-30}
N=${N:-6000}
SHARDS=${SHARDS:-0 1 2 3 4 5 6 7}
GPUS=${GPUS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}
GPUS=(${GPUS//,/ })
HARVEST_PORT=${HARVEST_PORT:-30000}
DRY=${DRY_RUN:-0}
H=$GEN_OUT/$E/harvest
L=$LOG_DIR/harvest

if [ $DRY = 1 ]; then x() { echo "    + $*"; }; else x() { eval "$@"; }; fi

if [ $DRY != 1 ]; then
  eval "$GEN_ACTIVATE" || { echo "GEN_ACTIVATE failed: $GEN_ACTIVATE" >&2; exit 2; }
  mkdir -p "$H" "$L"
fi
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME=$RUNTIME_CACHE
if [ -n "${CONDA_PREFIX:-}" ]; then        # the generator env ships the CUDA toolkit (vLLM / flashinfer JIT)
  export CUDA_HOME=$CONDA_PREFIX
  export LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
fi
export PYTHONPATH=$OPSE_ROOT     # no veRL fork needed: vLLM + transformers only

# ---- shards still to do (a shard with its .stats.json is complete)
todo=()
for s in $SHARDS; do
  [ -f "$H/step${STEP}_n${N}_s$s.jsonl.stats.json" ] && { echo "shard $s: done"; continue; }
  todo+=($s)
done
[ ${#todo[@]} = 0 ] && { echo "harvest done: all shards of $E step $STEP exist in $H"; exit 0; }

# ---- the generator as a Hugging Face model
if [ -n "${MODEL:-}" ]; then
  M=$MODEL
else
  M=$CKPT_DIR/$E/eval_hf/step$STEP
  if [ ! -f "$M/.merged" ]; then
    echo "merging $CKPT_DIR/$E/global_step_$STEP -> $M"
    x "bash $OPSE_ROOT/scripts/merge_generator.sh $E $STEP" \
      || { echo "merge of $E step $STEP failed" >&2; exit 1; }
  fi
fi
[ $DRY = 1 ] || [ -f "$M/config.json" ] || { echo "no model at $M" >&2; exit 2; }

# ---- one shard per GPU, in waves of ${#GPUS[@]}
k=0
for s in "${todo[@]}"; do
  g=${GPUS[$((k % ${#GPUS[@]}))]}
  echo "shard $s on GPU $g -> $H/step${STEP}_n${N}_s$s.jsonl (log $L/${E}_s$s.log)"
  x "CUDA_VISIBLE_DEVICES=$g VLLM_PORT=$((HARVEST_PORT + 40 * s)) python -m opse.bank.harvest --model $M \
--out $H/step${STEP}_n${N}_s$s.jsonl --n $N --shard $s > $L/${E}_s$s.log 2>&1 &"
  k=$((k + 1))
  [ $((k % ${#GPUS[@]})) = 0 ] && x wait
done
x wait

[ $DRY = 1 ] && exit 0
rc=0
for s in $SHARDS; do
  [ -f "$H/step${STEP}_n${N}_s$s.jsonl.stats.json" ] || { echo "shard $s FAILED (see $L/${E}_s$s.log)" >&2; rc=1; }
done
[ $rc = 0 ] && echo "harvest done: $(cat $H/step${STEP}_n${N}_s*.jsonl | wc -l) rows kept in $H"
exit $rc
