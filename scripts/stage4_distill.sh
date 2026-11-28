#!/bin/bash
# Adapted from E2-OPSD (https://github.com/orionfei/E2-OPSD), MIT License, see licenses/E2-OPSD-MIT.txt.
# Stage 4: on-policy self-distillation of Qwen3-4B-Instruct-2507 on the selected rows
# ($DATA_DIR/verl/syn_hN/train.parquet), 200 optimizer steps on one 8-GPU node, with the checkpoint merger
# (scripts/merge_watch.sh) running alongside. The config's val_dataset is the combined eval file
# $DATA_DIR/verl/amc23+aime24+aime25+hmmt25/val.parquet (veRL loads it; no validation runs during training): the eval
# sets must have been downloaded first (python scripts/setup/download_eval_data.py; checked up front, exit 2).
# Three methods (DISTILL_METHOD), differing only in the loss settings (configs/distill_methods/<method>.yaml); the data,
# prompts, batch, schedule, checkpoints and memory placement are shared (configs/distill_qwen3_4b_instruct.yaml):
#   opsd   OPSD (default): forward KL on the teacher's top-100 + tail, per-entry clip 0.05
#   ead    EAD: OPSD's support and clip, forward / reverse KL routed by the entropy gap, AGD-weighted
#   eopd   OPSD + EOPD: PPO-clipped sampled reverse KL + entropy-gated forward KL on the teacher's top-16
#
#   bash scripts/stage4_distill.sh [extra Hydra overrides ...]                     # OPSD, run syn_opsd_hN
#   DISTILL_METHOD=ead bash scripts/stage4_distill.sh                              # EAD, run syn_ead_hN
#   DRY_RUN=1 DISTILL_METHOD=eopd bash scripts/stage4_distill.sh   # print the decisions and the commands; run nothing
#
# A rerun of the same command resumes: training continues from the latest checkpoint, and a run whose final step is
# trained only gets its final merge. Up to LAUNCHES launches per invocation; a launch that dies (e.g. a transient Ray
# port clash) is retried after freeing this user's GPU processes. Each launch starts a private Ray head.
#
# Output layout ($OUT_DIR/$RUN):
#   distill_method           the method this run was started with (a RUN is never resumed with another one)
#   distill_config.yaml      the shared config + the method's loss settings, with the env.sh placeholders filled in
#                            (what run_verl.sh reads)
#   ckpt/                    the veRL run dir: config.yaml, train_log.txt, metrics.jsonl, tensorboard_log/, hydra/,
#                            global_step_N/ (FSDP checkpoints; save_best_only keeps only step 5 and the latest),
#                            latest_checkpointed_iteration.txt
# Ray and the trainer run with $OUT_DIR/$RUN as working directory, so nothing is written next to the code.
#   hf/step-N/               Hugging Face weights of step N (N = 10, 20, .., 200) + .merged, by scripts/merge_watch.sh
#   eval/step-N/             evaluation of step N (stage 5, scripts/stage5_eval.sh)
#
# Env (all optional):
#   DISTILL_METHOD opsd (default) | ead | eopd
#   RUN            run name (syn_<DISTILL_METHOD>_hN: syn_opsd_hN, syn_ead_hN, syn_eopd_hN)
#   TRAIN_DATASET  training parquet $DATA_DIR/verl/<name>/train.parquet (syn_hN)
#   TOTAL_STEPS    optimizer steps (200; a multiple of 5 = steps per rollout round). The schedule is warmup 5 then a
#                  constant LR with a sequential sampler, so a shorter run is a prefix of the 200-step run.
#   MERGE_STEPS    steps converted to hf/ (10 20 .. TOTAL_STEPS); MERGE_WATCH=0 disables the watcher (then nothing
#                  but step 5 and the final step survive)
#   EVAL           none (default) | local: passed to the watcher, which then runs scripts/stage5_eval.sh on this
#                  machine's GPUs once training has ended (see scripts/merge_watch.sh); the base model is not
#                  evaluated here (bash scripts/stage5_eval.sh base, or run_pipeline.sh EVAL=local)
#   EVAL_STEPS     merged steps evaluated with EVAL=local (default: MERGE_STEPS): AMC23 on each, then the test sets
#                  on the one with the highest AMC23 (scripts/stage5_eval.sh). scripts/run_pipeline.sh
#                  runs this script with EVAL=none and evaluates in its own stage 5
#   LAUNCHES       launch attempts (3)
#   DISTILL_RAY_PORT  GCS port of the private Ray head (default 21000 + a hash of RUN mod 3000)
#   RAY_TMP_ROOT   parent of the Ray temp dir (/tmp; Ray socket paths must stay short)
# Logs: $LOG_DIR/train_$RUN.log (training), $LOG_DIR/merge_watch_$RUN.log (merger), $LOG_DIR/stage4_$RUN.log (this
# script's progress).
# Training is complete when ckpt/latest_checkpointed_iteration.txt (veRL writes it after a complete save) is >=
# TOTAL_STEPS, or hf/step-TOTAL_STEPS/.merged exists; a global_step_N dir alone may be a save cut short.
# One stage4_distill.sh per RUN: the lock dir $OUT_DIR/$RUN/.stage4.lock (owner "host pid") is taken over when its
# owner is gone (same host and pid dead; scripts/lib/common.sh).
# Exit: 0 = TOTAL_STEPS trained and merged, 1 = training or merging incomplete (rerun to resume), 2 = setup error
#       (also: bad DISTILL_METHOD, RUN started with another method, or eval sets not downloaded), 3 = another live
#       stage4_distill.sh holds the lock of this RUN (retry later). DRY_RUN=1 reports a missing model, training set or
#       eval set and exits 0.
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/env.sh" || exit 2
source "$OPSE_ROOT/scripts/lib/common.sh" || exit 2       # ckpt_done, lock_take, distill_method_of, eval_sets_missing
DISTILL_METHOD=${DISTILL_METHOD:-opsd}
case $DISTILL_METHOD in
  opsd) METHOD_NAME=OPSD ;; ead) METHOD_NAME=EAD ;; eopd) METHOD_NAME="OPSD + EOPD" ;;
  *) echo "DISTILL_METHOD must be opsd, ead or eopd (got '$DISTILL_METHOD')" >&2; exit 2 ;;
esac
export RUN=${RUN:-syn_${DISTILL_METHOD}_hN}
TRAIN_DATASET=${TRAIN_DATASET:-syn_hN}
TOTAL_STEPS=${TOTAL_STEPS:-200}
MERGE_STEPS=${MERGE_STEPS:-$(seq -s ' ' 10 10 $TOTAL_STEPS)}
MERGE_WATCH=${MERGE_WATCH:-1}
EVAL=${EVAL:-none}
EVAL_STEPS=${EVAL_STEPS:-$MERGE_STEPS}
LAUNCHES=${LAUNCHES:-3}
DRY=${DRY_RUN:-0}
NGPUS=8                                   # n_gpus_per_node of configs/distill_qwen3_4b_instruct.yaml
R=$OUT_DIR/$RUN
CK=$R/ckpt
CFG=$R/distill_config.yaml
STOPF=$LOG_DIR/merge_watch_$RUN.stop

[[ "$RUN" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "RUN must be letters, digits, . _ - (got '$RUN')" >&2; exit 2; }
[[ "$TOTAL_STEPS" =~ ^[0-9]+$ ]] && [ "$TOTAL_STEPS" -gt 0 ] && [ $((TOTAL_STEPS % 5)) = 0 ] \
  || { echo "TOTAL_STEPS must be a positive multiple of 5 (got '$TOTAL_STEPS')" >&2; exit 2; }
case $EVAL in none|local) ;; *) echo "EVAL must be none or local (got '$EVAL')" >&2; exit 2 ;; esac

ts() { date -u +%m-%d_%H:%M; }
if [ "$DRY" = 1 ]; then
  log() { echo "$(ts) [$RUN] $*"; }
  x() { echo "    + $*"; }
else
  mkdir -p "$LOG_DIR" "$R"
  log() { echo "$(ts) [$RUN] $*" | tee -a "$LOG_DIR/stage4_$RUN.log"; }
  x() { eval "$@"; }
fi

log "stage 4 (distillation, $METHOD_NAME = DISTILL_METHOD $DISTILL_METHOD): $RUN on $TRAIN_DATASET," \
    "$TOTAL_STEPS steps, merge [$MERGE_STEPS], eval $EVAL$([ "$EVAL" = none ] || echo " [$EVAL_STEPS]")"
# a RUN keeps the method it was started with: a resume with another method would mix two losses in one run
recorded=$(distill_method_of "$R")
if [ -n "$recorded" ] && [ "$recorded" != "$DISTILL_METHOD" ]; then
  log "RUN $RUN was started with DISTILL_METHOD=$recorded, this invocation has DISTILL_METHOD=$DISTILL_METHOD; use" \
      "another RUN (or DISTILL_METHOD=$recorded to resume it)"; exit 2
fi
[ -f "$BASE_MODEL/config.json" ] || { log "BASE_MODEL $BASE_MODEL has no config.json (scripts/setup/download_models.sh)"; [ "$DRY" = 1 ] || exit 2; }
[ -f "$DATA_DIR/verl/$TRAIN_DATASET/train.parquet" ] \
  || { log "missing $DATA_DIR/verl/$TRAIN_DATASET/train.parquet (stage 3)"; [ "$DRY" = 1 ] || exit 2; }
MISSING_EVAL=$(eval_sets_missing)
[ -z "$MISSING_EVAL" ] || { log "missing eval set(s) $MISSING_EVAL (the config's val_dataset reads the combined" \
  "file; stage 5 the others): run python scripts/setup/download_eval_data.py"; [ "$DRY" = 1 ] || exit 2; }

if [ "$DRY" != 1 ]; then
  source "$OPSE_ROOT/scripts/lib/distill_env.sh" || { log "distillation env not available (DISTILL_ACTIVATE=$DISTILL_ACTIVATE)"; exit 2; }
  python -c 'import ray, torch, vllm' >/dev/null 2>&1 || { log "distillation env broken: cannot import ray / torch / vllm"; exit 2; }
  # one stage-4 process per RUN (two would share checkpoints and GPUs): a lock dir holding "host pid"
  LOCK=$R/.stage4.lock
  lock_take "$LOCK" $$ \
    || { log "another stage4_distill.sh holds $LOCK ($(cat "$LOCK/owner" 2>/dev/null)); retry later, or remove it if that run is gone"; exit 3; }
  WPID=""
  trap '[ -n "$WPID" ] && kill $WPID 2>/dev/null; rm -rf "$LOCK"' EXIT
  trap 'exit 143' TERM; trap 'exit 130' INT
  # checked again under the lock (another process may have started this RUN meanwhile), then recorded
  recorded=$(distill_method_of "$R")
  if [ -n "$recorded" ] && [ "$recorded" != "$DISTILL_METHOD" ]; then
    log "RUN $RUN was started with DISTILL_METHOD=$recorded; use another RUN"; exit 2
  fi
  [ -n "$recorded" ] || echo "$DISTILL_METHOD" > "$R/distill_method" || { log "cannot write $R/distill_method"; exit 2; }
  cd "$R" || { log "cannot enter $R"; exit 2; }   # working dir of Ray and the trainer (core files, relative writes)
fi

# render the config: the shared settings + the method's loss settings (no key in both), with the env.sh placeholders
# (and RUN) filled in; DRY_RUN renders into a temp dir
render_config() {   # <shared config> <method config> <output>
  "${PYTHON:-python3}" - "$1" "$2" "$3" <<'RENDER'
import os, re, sys
import yaml
shared, method, out = sys.argv[1:4]
keys = [set((yaml.safe_load(open(f)) or {}).keys()) for f in (shared, method)]
if keys[0] & keys[1]:
    raise SystemExit(f"keys set in both {shared} and {method}: {sorted(keys[0] & keys[1])}")
label = "configs/distill_methods/" + os.path.basename(method)
text = open(shared).read().rstrip("\n") + f"\n\n# ---- method settings ({label})\n" + open(method).read()
text = os.path.expandvars(text)
left = re.findall(r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?", text)
if left:
    raise SystemExit(f"unset variables in {shared} / {method}: {sorted(set(left))} (source env.sh)")
open(out, "w").write(text)
RENDER
}
[ "$DRY" = 1 ] && CFG=$(mktemp -d)/distill_config.yaml
render_config "$OPSE_ROOT/configs/distill_qwen3_4b_instruct.yaml" \
  "$OPSE_ROOT/configs/distill_methods/$DISTILL_METHOD.yaml" "$CFG" || { log "could not render $CFG"; exit 2; }
[ "$DRY" = 1 ] && log "config rendered to $CFG (RUN_VERL_DRY_RUN=1 bash scripts/lib/run_verl.sh $CFG prints the veRL command)"

ray_stop_own() {   # this launch's Ray processes only (their command lines carry its temp dir or its GCS port)
  pkill -f -- "${RAY_TMP}(/| |\$)" 2>/dev/null; pkill -f -- "--gcs-address=[0-9.]+:$RAY_PORT( |\$)" 2>/dev/null
  pkill -f -- "--gcs_server_port=$RAY_PORT( |\$)" 2>/dev/null; true
}
free_gpus() {      # after a failed launch: this user's processes left on the GPUs, and Ray heads
  local p
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    [ "$(ps -o user= -p $p 2>/dev/null)" = "$USER" ] && kill -9 $p 2>/dev/null; done
  ray stop --force >/dev/null 2>&1   # a surviving head on the same port fails every retry
}
# private Ray head per launch: a stale cluster on the node would otherwise be joined by ray.init()
RAY_PORT=${DISTILL_RAY_PORT:-$(( 21000 + $(printf '%s' "$RUN" | cksum | cut -d' ' -f1) % 3000 ))}
RAY_TMP=${RAY_TMP_ROOT:-/tmp}/ray_distill_${RUN}

launch() {   # one training launch (fresh or resumed); extra Hydra overrides come first, the recipe settings last
  local extra=(trainer.resume_mode=auto train_dataset=$TRAIN_DATASET)
  if [ -d "$CK" ]; then
    # resumable once veRL has completed one save (latest_checkpointed_iteration.txt, which run_verl.sh requires for
    # resume_dir); before that the run dir holds at most a partial first save
    if ckpt_done "$CK" 1; then
      echo "resuming $CK"; extra+=("resume_dir=$CK")
    else
      echo "removing checkpoint-less run dir from a failed start: $CK"; rm -rf "$CK"
    fi
  fi
  ray start --head --port=$RAY_PORT --include-dashboard=false --temp-dir=$RAY_TMP --num-gpus=$NGPUS \
    --disable-usage-stats > /dev/null || return 1
  RAY_ADDRESS=127.0.0.1:$RAY_PORT TOTAL_STEPS_OVERRIDE=$TOTAL_STEPS \
    bash "$OPSE_ROOT/scripts/lib/run_verl.sh" "$CFG" "$@" "${extra[@]}"
  local rc=$?
  ray_stop_own
  return $rc
}

WATCH="STOP=$STOPF STEPS='$MERGE_STEPS' EVAL_STEPS='$EVAL_STEPS' LAST=$TOTAL_STEPS EVAL=$EVAL \
bash $OPSE_ROOT/scripts/merge_watch.sh $RUN >> $LOG_DIR/merge_watch_$RUN.log 2>&1"
trained() { ckpt_done "$CK" "$TOTAL_STEPS" || [ -f "$R/hf/step-$TOTAL_STEPS/.merged" ]; }
if trained; then
  log "training done ($CK/latest_checkpointed_iteration.txt >= $TOTAL_STEPS or $R/hf/step-$TOTAL_STEPS merged)"
  if [ ! -f "$R/hf/step-$TOTAL_STEPS/.merged" ]; then
    x "ONCE=1 $WATCH"                 # the last checkpoint is never pruned; with EVAL=local the watcher then evaluates
  elif [ "$EVAL" = local ]; then      # already merged: no watcher runs, so evaluate here
    x "EVAL_MODEL= bash $OPSE_ROOT/scripts/stage5_eval.sh $RUN $EVAL_STEPS >> $LOG_DIR/merge_watch_$RUN.log 2>&1"
  fi
else
  log "training: $TOTAL_STEPS steps on $NGPUS GPUs (200 steps take ~22 h on 8 A100; log $LOG_DIR/train_$RUN.log)"
  if [ "$DRY" = 1 ]; then
    [ "$MERGE_WATCH" = 1 ] && x "$WATCH &"
    x "launch $*   # up to $LAUNCHES launches, each resumes from the latest checkpoint; per launch:"
    x "  ray start --head --port=$RAY_PORT --temp-dir=$RAY_TMP --num-gpus=$NGPUS"
    x "  RAY_ADDRESS=127.0.0.1:$RAY_PORT TOTAL_STEPS_OVERRIDE=$TOTAL_STEPS bash $OPSE_ROOT/scripts/lib/run_verl.sh $CFG $* trainer.resume_mode=auto train_dataset=$TRAIN_DATASET [resume_dir=$CK]"
    x "sleep 190; touch $STOPF; wait   # the watcher merges the final checkpoint once it is 3 min old, then exits"
  else
    [ "$MERGE_WATCH" = 1 ] && { eval "$WATCH &"; WPID=$!; }
    for try in $(seq $LAUNCHES); do
      launch "$@" >> "$LOG_DIR/train_$RUN.log" 2>&1 && break
      echo "$(ts) [stage4] $RUN launch $try failed, retrying in 60 s" >> "$LOG_DIR/train_$RUN.log"
      free_gpus; sleep 60
    done
    if [ -n "$WPID" ]; then
      sleep 190                       # merge_watch.sh skips a checkpoint with files younger than 3 min
      touch "$STOPF"; wait $WPID; WPID=""
    fi
  fi
fi
[ "$DRY" = 1 ] && { log "DRY_RUN: nothing run"; exit 0; }
trained || { log "training stopped before step $TOTAL_STEPS (see $LOG_DIR/train_$RUN.log); rerun to resume"; exit 1; }
if [ "$MERGE_WATCH" = 1 ]; then
  [ -f "$R/hf/step-$TOTAL_STEPS/.merged" ] || { log "step $TOTAL_STEPS not merged (see $LOG_DIR/merge_watch_$RUN.log); rerun"; exit 1; }
fi
log "done: $(ls -d "$R"/hf/step-*/.merged 2>/dev/null | wc -l) merged checkpoints in $R/hf"
exit 0
