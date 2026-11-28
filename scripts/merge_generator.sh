#!/bin/bash
# Convert one generator RL checkpoint (veRL FSDP shards) to a Hugging Face model for the harvest.
#
#   bash scripts/merge_generator.sh [EXP] [STEP]       EXP default: $GEN_EXP, else e2hN_i4; STEP default 30
#   -> $CKPT_DIR/<EXP>/eval_hf/step<STEP>/ (+ .merged when complete)
#
# Safe to call from several harvest shards at once: the first caller takes a mkdir lock and merges, the others wait
# for its .merged marker (and fail if the merger died without writing it). CPU only (veRL's model_merger).
# Exit: 0 merged (or already merged), 1 failure.
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/env.sh" || exit 1
EXP=${1:-${GEN_EXP:-e2hN_i4}}
STEP=${2:-30}
CK=$CKPT_DIR/$EXP
M=$CK/eval_hf/step$STEP
if [ -f "$M/.merged" ]; then echo "merged: $M"; exit 0; fi
[ -d "$CK/global_step_$STEP/actor" ] || { echo "no generator checkpoint $CK/global_step_$STEP/actor"; exit 1; }
mkdir -p "$CK/eval_hf"          # the lock below is a plain mkdir: without the parent every caller would wait forever
if mkdir "$M.lock" 2>/dev/null; then
  trap 'rmdir "$M.lock" 2>/dev/null' EXIT
  (
    eval "$GEN_ACTIVATE" || exit 1
    export PYTHONPATH=$VERL_GENERATOR:$OPSE_ROOT
    cd "$VERL_GENERATOR" && python -m verl.model_merger merge --backend fsdp \
      --local_dir "$CK/global_step_$STEP/actor" --target_dir "$M"
  ) && [ -f "$M/config.json" ] && touch "$M/.merged"
else
  echo "waiting for another merger of $M"
  while [ ! -f "$M/.merged" ] && [ -d "$M.lock" ]; do sleep 20; done
fi
[ -f "$M/.merged" ] || { echo "merge of $CK/global_step_$STEP FAILED"; exit 1; }
echo "merged: $M"
