# Shared shell helpers, sourced (not executed) by scripts/run_pipeline.sh, scripts/stage1_generator_rl.sh,
# scripts/stage3_select.sh, scripts/stage4_distill.sh, scripts/stage5_eval.sh, scripts/merge_watch.sh and
# scripts/lib/eval_cell.sh. Defines functions only.
#
#   ckpt_done ROOT N        0 if the veRL run dir ROOT holds a COMPLETE checkpoint of step >= N. veRL (both forks,
#                           RayPPOTrainer._save_checkpoint) writes ROOT/latest_checkpointed_iteration.txt only after
#                           every rank's shards, the dataloader state and the trainer state of global_step_<step> are
#                           saved, so a global_step_N dir alone (a save cut short by a crash) does not count.
#   lock_take DIR PID       take the mkdir lock DIR (owner file: "host pid"); 0 = ours now, 1 = held by a live owner.
#                           A held lock is taken over when lock_stale says its owner is gone.
#   lock_stale H P          0 if the owner "H P" is gone: H is this host and process P is dead. An owner on another
#                           host is never considered gone (remove its lock by hand if that host died).
#   distill_method_of DIR   the DISTILL_METHOD (opsd / ead / eopd) the stage-4 run dir DIR was started with: the
#                           content of DIR/distill_method (written by scripts/stage4_distill.sh at the first start),
#                           else the `method:` of the config veRL copied to DIR/ckpt/config.yaml (method opsd ->
#                           opsd, e2opsd -> ead, eopd -> eopd); empty when DIR has neither (a run not started yet).
#   eval_sets_missing [NAME ...]
#                           the eval parquets $DATA_DIR/verl/<NAME>/val.parquet that do not exist, space-separated
#                           (empty = all there). Default NAMEs: amc23 aime24 aime25 hmmt25 amc23+aime24+aime25+hmmt25,
#                           the five files scripts/setup/download_eval_data.py writes (the repository ships no data).

ckpt_done() {   # ckpt_done ROOT N
  local t
  t=$({ tr -d '[:space:]' < "$1/latest_checkpointed_iteration.txt"; } 2>/dev/null)
  [[ "$t" =~ ^[0-9]+$ ]] && [ "$t" -ge "$2" ]
}

lock_stale() {  # lock_stale HOST PID
  [ -n "$1" ] && [ "$1" = "$(hostname -s)" ] && [ -n "$2" ] && ! kill -0 "$2" 2>/dev/null
}

lock_take() {   # lock_take DIR PID
  local d=$1 pid=$2 h="" p=""
  if ! mkdir "$d" 2>/dev/null; then
    [ -d "$d" ] || return 1                           # mkdir failed for another reason (no parent, permissions)
    { read -r h p _ < "$d/owner"; } 2>/dev/null
    if [ -z "$h" ]; then
      # no owner line: just created by another taker, or its taker died before writing it; stale after 5 min
      [ -n "$(find "$d" -maxdepth 0 -mmin +5 2>/dev/null)" ] || return 1
    elif ! lock_stale "$h" "$p"; then
      return 1
    fi
    rm -rf "$d"; mkdir "$d" 2>/dev/null || return 1
  fi
  echo "$(hostname -s) $pid" > "$d/owner"
}

eval_sets_missing() {   # eval_sets_missing [NAME ...]
  local n f m=""
  for n in ${@:-amc23 aime24 aime25 hmmt25 amc23+aime24+aime25+hmmt25}; do
    f=$DATA_DIR/verl/$n/val.parquet
    [ -f "$f" ] || m="$m $f"
  done
  printf '%s' "${m# }"
}

distill_method_of() {   # distill_method_of DIR
  local m=""
  if [ -f "$1/distill_method" ]; then
    m=$(tr -d '[:space:]' < "$1/distill_method")
  elif [ -f "$1/ckpt/config.yaml" ]; then
    m=$(sed -n 's/^method:[[:space:]]*\([A-Za-z0-9_]*\).*/\1/p' "$1/ckpt/config.yaml" | head -1)
    [ "$m" = e2opsd ] && m=ead
  fi
  printf '%s' "$m"
}
