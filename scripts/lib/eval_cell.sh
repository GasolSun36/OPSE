#!/bin/bash
# Adapted from E2-OPSD (https://github.com/orionfei/E2-OPSD), MIT License, see licenses/E2-OPSD-MIT.txt.
# One cell of the 38k paper-protocol eval: one (seed, benchmark) of one model on NG GPUs, through veRL val_only
# (E2-OPSD paper Table 5: n=16, T 0.6, top_p 0.95, top_k 20, 38912 response tokens, no thinking; grader
# opse.distill.reward, the boxed-answer scorer). Normally started by scripts/stage5_eval.sh (local queue); by
# hand:
#
#   CUDA_VISIBLE_DEVICES=3 EVAL_PORT_KEY=703 MODEL=$OUT_DIR/syn_opsd_hN/hf/step-160 OUT=$OUT_DIR/syn_opsd_hN/eval/step-160 \
#     SEED=17 DS=aime24 bash scripts/lib/eval_cell.sh
#   DRY_RUN=1 MODEL=... OUT=... SEED=17 DS=aime24 bash scripts/lib/eval_cell.sh   # print the commands, run nothing
#
# Seeds. The val batch is 32 prompts (E2-OPSD used 4) so that one GPU finishes in hours. The sampling settings are
# E2-OPSD's, but the per-request seeds depend on the batch layout (uid val-batch-{i}; upstream veRL also resets
# rollout_n per agent-worker chunk, so a few seeds collide): the realisation is the one of the reference run (also
# batch 32), not E2-OPSD's exact draws. Per-request seeds hash (seed, manifest, problem uid, sample index), so the
# realisation does not depend on NG. After the eval the cell is checked against the reference seed manifest
# opse/eval/seed_manifest.json (python -m opse.eval.manifest: writes <cell>/MANIFEST_OK or
# MANIFEST_MISMATCH; this script exits 3 on mismatch).
# Equal manifests do not make two runs bitwise equal: vLLM is not batch-invariant.
#
# Env:
#   MODEL               merged HF model dir ($OUT_DIR/<run>/hf/step-N, or $BASE_MODEL)
#   OUT                 eval dir of that model ($OUT_DIR/<run>/eval/step-N, or $OUT_DIR/base/eval)
#   SEED                17 | 42 | 1234
#   DS                  amc23 | aime24 | aime25 | hmmt25 (per-benchmark parquet $DATA_DIR/verl/<DS>/val.parquet, written
#                       by python scripts/setup/download_eval_data.py; a missing eval file exits 2)
#   NG                  GPUs (1)
#   VAL_BS              val batch size (32; do not change, it is part of the per-request seeds)
#   EVAL_TRAIN_DATASET  veRL loads a train parquet even for val_only; it enters neither the manifest nor the seeds, the
#                       prompts nor the grading, but its loader must hold one full train batch (data.train_batch_size =
#                       32 rows; the 30-row AIME / HMMT files do not). Default: the combined benchmark file
#                       $DATA_DIR/verl/amc23+aime24+aime25+hmmt25/val.parquet (173 rows), so a cell needs no training
#                       data. A name here uses $DATA_DIR/verl/<name>/train.parquet instead.
#   EVAL_PORT_KEY       integer keying this cell's Ray ports and temp dir (required); concurrent cells on one host
#                       need keys distinct mod 300 and mod 20000
#   EVAL_NUM_CPUS       CPUs of the cell's Ray head (16)
#   RAY_TMP_ROOT        parent of Ray's temp dir (/tmp; Ray's socket paths must stay short)
#   RUN_VERL            the veRL launcher (scripts/lib/run_verl.sh; only tests point it elsewhere)
#   DRY_RUN=1           render the config into a temp dir, print the Ray, launcher and manifest commands and the
#                       final veRL command (run_verl.sh RUN_VERL_DRY_RUN=1), run nothing (no GPU, no Ray, no eval dir;
#                       distill_env.sh still creates LOG_DIR and OUT_DIR); a missing eval file is only reported
# Output: $OUT/seed_${SEED}_${DS}/rollout_details/val_step_0.jsonl (+ eval_metadata_step_0.json; the run dir also
# holds train_log.txt, metrics.jsonl, tensorboard_log/ and hydra/). Ray and veRL run with $OUT as working directory.
# The launcher refuses an existing $OUT/seed_${SEED}_${DS}, so callers move a crashed attempt aside first
# (stage5_eval.sh does).
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh" || exit 1
source "$OPSE_ROOT/scripts/lib/common.sh" || exit 1       # eval_sets_missing
set -eo pipefail
: "${MODEL:?}" "${OUT:?}" "${SEED:?}" "${DS:?}"
[[ $OUT == /* ]] || OUT=$PWD/$OUT                             # absolute: the cell runs from $OUT
[[ $MODEL == /* ]] || [ ! -e "$MODEL" ] || MODEL=$PWD/$MODEL
DRY=${DRY_RUN:-0}
NG=${NG:-1}
RUN_VERL=${RUN_VERL:-$OPSE_ROOT/scripts/lib/run_verl.sh}
JK=${EVAL_PORT_KEY:-}
if [ -z "$JK" ]; then
  [ "$DRY" = 1 ] && JK=0 || { echo "set EVAL_PORT_KEY (an integer, distinct per concurrent cell)" >&2; exit 1; }
fi
MISSING_EVAL=$(eval_sets_missing "$DS" $([ -n "${EVAL_TRAIN_DATASET:-}" ] || echo amc23+aime24+aime25+hmmt25))
if [ -n "$MISSING_EVAL" ]; then
  echo "eval_cell.sh: missing eval set(s) $MISSING_EVAL: run python scripts/setup/download_eval_data.py" >&2
  [ "$DRY" = 1 ] || exit 2
fi

# distillation env (activation, PATH, CUDA_HOME, offline HF, caches, PYTHON) and PYTHONPATH=$OPSE_ROOT:$VERL_DISTILL,
# exported before `ray start` so the Ray workers import opse and the distillation veRL fork
source "$OPSE_ROOT/scripts/lib/distill_env.sh" || exit 1

# render the config's ${VAR} placeholders from env.sh (per-cell temp name, then rename: concurrent cells render the
# same file)
CONFIG=$OUT_DIR/.configs/eval_qwen3_4b_instruct.yaml
[ "$DRY" = 1 ] && CONFIG=$(mktemp -d)/eval_qwen3_4b_instruct.yaml
mkdir -p "$(dirname "$CONFIG")"
"$PYTHON" - "$OPSE_ROOT/configs/eval_qwen3_4b_instruct.yaml" "$CONFIG.$JK.$$" <<'RENDER'
import os, re, sys
text = os.path.expandvars(open(sys.argv[1]).read())
left = re.findall(r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?", text)
if left:
    raise SystemExit(f"unset variables in {sys.argv[1]}: {sorted(set(left))} (source env.sh)")
open(sys.argv[2], "w").write(text)
RENDER
mv -f "$CONFIG.$JK.$$" "$CONFIG"

# a private Ray head per cell: several 1-GPU cells can share a node, and a default ray.init() would join another
# cell's cluster on port 6379. Every per-node Ray port is offset by the key too (two heads on one node clashed on the
# default 10002/10003).
RP=$(( 20000 + JK % 20000 ))
B=$(( 30000 + (JK % 300) * 100 ))
RAY_TMP=${RAY_TMP_ROOT:-/tmp}/ray_$JK
RAY_ARGS=(--head --port=$RP --include-dashboard=false --temp-dir=$RAY_TMP --num-gpus=$NG
  --num-cpus=${EVAL_NUM_CPUS:-16} --disable-usage-stats --node-manager-port=$B --object-manager-port=$((B+1))
  --ray-client-server-port=$((B+2)) --dashboard-agent-grpc-port=$((B+3)) --dashboard-agent-listen-port=$((B+4))
  --metrics-export-port=$((B+5)) --runtime-env-agent-port=$((B+6)) --min-worker-port=$((B+10))
  --max-worker-port=$((B+99)))
# eval_compute_entropy is a logging-only metric; on one GPU its log-prob pass over 38k-token answers OOMs
VERL_ENV=(EVAL_COMPUTE_ENTROPY_OVERRIDE=false MODEL_PATH_OVERRIDE=$MODEL WANDB_MODE=offline
  N_GPUS_PER_NODE_OVERRIDE=$NG VLLM_GPU_MEMORY_UTILIZATION_OVERRIDE=0.6 FREE_CACHE_ENGINE_OVERRIDE=false
  ENABLE_SLEEP_MODE_OVERRIDE=false OUTPUT_DIR_OVERRIDE=$OUT RUN_TAG_OVERRIDE=seed_${SEED}_${DS})
if [ -n "${EVAL_TRAIN_DATASET:-}" ]; then TRAIN_ARG=train_dataset=$EVAL_TRAIN_DATASET
else TRAIN_ARG=train_files=$DATA_DIR/verl/amc23+aime24+aime25+hmmt25/val.parquet; fi
VERL_ARGS=(val_dataset=$DS $TRAIN_ARG
  trainer.resume_mode=disable trainer.val_before_train=True trainer.val_only=True
  data.val_batch_size=${VAL_BS:-32} actor_rollout_ref.rollout.val_kwargs.n=16
  actor_rollout_ref.rollout.val_kwargs.seed=$SEED)

if [ "$DRY" = 1 ]; then
  echo "config: $CONFIG"
  echo "RAY_ADDRESS=127.0.0.1:$RP ray start ${RAY_ARGS[*]}"
  echo "${VERL_ENV[*]} bash $RUN_VERL $CONFIG ${VERL_ARGS[*]}"
  echo "$PYTHON -m opse.eval.manifest $OUT $SEED $DS"
  echo "# the veRL command run_verl.sh would run (RUN_VERL_DRY_RUN=1):"
  env "${VERL_ENV[@]}" RUN_VERL_DRY_RUN=1 bash "$RUN_VERL" "$CONFIG" "${VERL_ARGS[@]}"
  rm -rf "$(dirname "$CONFIG")"
  exit 0
fi

stop_ray() {   # this cell's Ray processes only (a plain `ray stop` would kill other cells' heads)
  pkill -f -- "${RAY_TMP}(/| |\$)" 2>/dev/null; pkill -f -- "--gcs-address=[0-9.]+:$RP( |\$)" 2>/dev/null
  pkill -f -- "--gcs_server_port=$RP( |\$)" 2>/dev/null; true
}
trap stop_ray EXIT
mkdir -p "$OUT"
cd "$OUT"                     # working dir of Ray and veRL: nothing is written next to the code
ray start "${RAY_ARGS[@]}" > /dev/null
export RAY_ADDRESS=127.0.0.1:$RP
env "${VERL_ENV[@]}" bash "$RUN_VERL" "$CONFIG" "${VERL_ARGS[@]}"
"$PYTHON" -m opse.eval.manifest "$OUT" "$SEED" "$DS"
