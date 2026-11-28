#!/bin/bash
# Checkpoint merger of a stage-4 distillation run (any DISTILL_METHOD; CPU only): converts the FSDP checkpoints of
# $OUT_DIR/<run>/ckpt/global_step_N to Hugging Face weights at $OUT_DIR/<run>/hf/step-N (+ an empty .merged marker),
# which is what the evaluation reads.
#
# Why it must run DURING training: the stage-4 config saves every 5 steps with save_best_only and no in-training
# validation, so at each save veRL deletes every global_step_* except the first (step 5) and the latest. A checkpoint
# survives one rollout round (~33 min on 8 x A100); a step not merged by then is lost. scripts/stage4_distill.sh
# starts this watcher next to the training; it can also run as a separate CPU process on any machine that sees the
# filesystem.
#
#   bash scripts/merge_watch.sh [RUN ...]       # default RUN syn_<DISTILL_METHOD>_hN (syn_opsd_hN); loops until step
#                                               # LAST of every run is merged (or the STOP file appears)
#   ONCE=1 bash scripts/merge_watch.sh RUN      # one pass (e.g. to merge the final checkpoint after training)
#
# Env:
#   RUNS          space list used when no RUN arguments are given (default syn_${DISTILL_METHOD:-opsd}_hN; without
#                 RUN arguments and RUNS, a DISTILL_METHOD other than opsd / ead / eopd exits 2)
#   STEPS         steps to merge (default 10 20 .. 200)
#   EVAL_STEPS    EVAL=local: the merged steps that get evaluated (default: STEPS). scripts/stage4_distill.sh passes its
#                 EVAL_STEPS (default: every merged step) here.
#   LAST          stop once this step of every run is merged (default 200)
#   FULL          steps whose whole checkpoint (incl. optimizer and dataloader state) is also copied to
#                 <run>/stash/global_step_N, e.g. to branch a run later (default none). Stashed checkpoints are
#                 merged like the live ones.
#   MERGE_EVERY   seconds between passes (600)
#   ONCE=1        a single pass
#   STOP          stop file (default $LOG_DIR/merge_watch.stop; removed at start). Once it appears: wait until no
#                 checkpoint file is younger than 3 min (at most 5 min), do a last pass and exit. Touch it when training
#                 has finished; not needed when training reached LAST (the watcher then exits by itself).
#   EVAL          none (default) | local: after the loop ends, run scripts/stage5_eval.sh RUN EVAL_STEPS... on this
#                 machine's GPUs.
# Logs: progress on stdout; one merge log per step at $LOG_DIR/merge_<run>_<step>.log.
#
# Merge safety: rank 0 writes fsdp_config.json after its own shards without waiting for the other ranks, so a
# checkpoint under ckpt/ is merged only when <run>/ckpt/latest_checkpointed_iteration.txt (written by veRL after the
# complete save) is >= its step, its fsdp_config.json exists AND none of its files changed in the last 3 minutes.
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/env.sh" || exit 1
source "$OPSE_ROOT/scripts/lib/common.sh" || exit 1       # ckpt_done
O=$OUT_DIR
if [ $# = 0 ] && [ -z "${RUNS:-}" ]; then       # the default run name comes from DISTILL_METHOD
  case ${DISTILL_METHOD:-opsd} in opsd|ead|eopd) ;;
    *) echo "DISTILL_METHOD must be opsd, ead or eopd (got '$DISTILL_METHOD')" >&2; exit 2 ;; esac
fi
RUNS=${*:-${RUNS:-syn_${DISTILL_METHOD:-opsd}_hN}}
STEPS=" ${STEPS:-$(seq -s ' ' 10 10 200)} "
EVAL_STEPS=" ${EVAL_STEPS:-$STEPS} "
LAST=${LAST:-200}
FULL=" ${FULL:-} "
EVAL=${EVAL:-none}
STOP=${STOP:-$LOG_DIR/merge_watch.stop}
case $EVAL in none|local) ;; *) echo "EVAL must be none or local (got '$EVAL')" >&2; exit 2 ;; esac
mkdir -p "$O" "$LOG_DIR"
rm -f "$STOP"                 # a STOP file left by an earlier run would end this watcher after one pass
ts() { date -u +%m-%d_%H:%M; }
young() { [ -n "$(find "$1" -newermt '-3 min' -print -quit 2>/dev/null)" ]; }   # any file changed in the last 3 min

merge_pass() {
  local run ck s hf
  left=0
  for run in $RUNS; do
    [ -f $O/$run/hf/step-$LAST/.merged ] || left=1
    for ck in $O/$run/ckpt/global_step_* $O/$run/stash/global_step_*; do
      [ -d $ck ] || continue
      s=${ck##*_}; hf=$O/$run/hf/step-$s
      # a live checkpoint counts once veRL's tracker says its save completed (a stash copy was made from one)
      [[ $ck == */ckpt/* ]] && ! ckpt_done $O/$run/ckpt $s && continue
      if [[ "$FULL" == *" $s "* ]] && [[ $ck == */ckpt/* ]] && [ -f $ck/actor/fsdp_config.json ] \
         && [ ! -f $O/$run/stash/global_step_$s/.full ] && ! young $ck; then
        mkdir -p $O/$run/stash && cp -a $ck $O/$run/stash/ && touch $O/$run/stash/global_step_$s/.full \
          && echo "$(ts) full copy $run step $s"
      fi
      [[ "$STEPS" == *" $s "* ]] || continue
      [ -f $hf/.merged ] && continue
      [ -f $ck/actor/fsdp_config.json ] || continue
      young $ck && continue
      echo "$(ts) merge $run step $s"
      ( source "$OPSE_ROOT/scripts/lib/distill_env.sh" && \
        python3 -m verl.model_merger merge --backend fsdp --local_dir $ck/actor --target_dir $hf ) \
        > $LOG_DIR/merge_${run}_$s.log 2>&1 \
        && touch $hf/.merged \
        || echo "$(ts) merge FAILED $run step $s ($LOG_DIR/merge_${run}_$s.log)"
    done
  done
}

echo "$(ts) merge_watch start: runs [$RUNS] steps [$STEPS] last $LAST full [$FULL] eval $EVAL$([ $EVAL = none ] || echo " steps [$EVAL_STEPS]")"
exec 9>$O/.merge_watch.lock   # one pass at a time across watchers sharing OUT_DIR
while true; do
  flock 9; merge_pass; flock -u 9
  [ $left = 0 ] && break
  [ "${ONCE:-0}" = 1 ] && break
  for _ in $(seq $(( ${MERGE_EVERY:-600} / 10 ))); do [ -f $STOP ] && break; sleep 10; done
  if [ -f $STOP ]; then
    # merge_pass skips a checkpoint with files younger than 3 min, so a STOP touched right after training would drop
    # the final step: first wait (at most 5 min) until no checkpoint file is that young
    for _ in $(seq 30); do
      busy=0
      for run in $RUNS; do
        [ -n "$(find $O/$run/ckpt -mindepth 1 -newermt '-3 min' -print -quit 2>/dev/null)" ] && busy=1
      done
      [ $busy = 0 ] && break; sleep 10
    done
    flock 9; merge_pass; flock -u 9; echo "$(ts) STOP file $STOP"; break
  fi
done
exec 9>&-
echo "$(ts) merge_watch end: merged $(for r in $RUNS; do echo -n "$r:"; ls -d $O/$r/hf/step-*/.merged 2>/dev/null | wc -l; done)"
if [ $EVAL = local ]; then
  for run in $RUNS; do EVAL_MODEL= bash "$OPSE_ROOT/scripts/stage5_eval.sh" $run $EVAL_STEPS; done
fi
