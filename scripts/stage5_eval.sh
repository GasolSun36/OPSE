#!/bin/bash
# Stage 5: the 38k paper-protocol evaluation of merged stage-4 checkpoints (or the base model, or any Hugging Face model
# dir) on this machine's GPUs, as a local queue. A cell = one seed (17 42 1234) x one benchmark (n=16, 38912 tokens;
# scripts/lib/eval_cell.sh), one cell per GPU at a time (the per-request seeds do not depend on the GPU count).
#
# A stage-4 RUN is evaluated with the paper's checkpoint rule, in two phases (EVAL_SCOPE=select, the default):
#   1. validation: AMC23 (3 cells) on every requested step;
#   2. test: once every AMC23 cell is done, the step with the highest AMC23 score (python -m opse.eval.table --select;
#      an exact tie goes to the earlier step) gets the test sets AIME24, AIME25 and HMMT25 (9 cells).
# EVAL_SCOPE=all evaluates the four benchmarks on every requested step instead. The base model and an EVAL_MODEL dir
# always get the four benchmarks (12 cells).
#
#   bash scripts/stage5_eval.sh RUN [STEP ...]        # RUN = syn_opsd_hN (default steps: $STEPS = 10 20 .. 200)
#   bash scripts/stage5_eval.sh base                  # the base model $BASE_MODEL, once
#   EVAL_MODEL=<HF model dir> bash scripts/stage5_eval.sh NAME [STEP]   # any model dir (e.g. a downloaded
#                                                     # checkpoint), once, as NAME:STEP (STEP: a label, default 0)
#   FOLLOW=1 bash scripts/stage5_eval.sh syn_opsd_hN  # keep waiting for checkpoints (next to scripts/merge_watch.sh)
#   DRY_RUN=1 bash scripts/stage5_eval.sh syn_opsd_hN  # list the cells and their state, run nothing
#
# Input:  model of RUN step N = $OUT_DIR/RUN/hf/step-N (used once it has .merged; scripts/merge_watch.sh writes it);
#         base = $BASE_MODEL, EVAL_MODEL = that dir (used once it has config.json);
#         the eval sets $DATA_DIR/verl/{amc23,aime24,aime25,hmmt25,amc23+aime24+aime25+hmmt25}/val.parquet, written by
#         python scripts/setup/download_eval_data.py (the repository ships no data; checked up front, exit 2).
# Output: $OUT_DIR/RUN/eval/step-N/seed_S_DS/rollout_details/val_step_0.jsonl, base: $OUT_DIR/base/eval/seed_S_DS/...,
#         EVAL_MODEL: $OUT_DIR/NAME/eval/step-STEP/seed_S_DS/...;
#         the table of the finished steps vs base in $OUT_DIR/RUN/eval_38k_table.txt (python -m opse.eval.table;
#         base = $OUT_DIR/base/eval once its 12 cells are finished: run `stage5_eval.sh base` once; until then the
#         table shows absolute scores without the paired differences), refreshed whenever a step's AMC23 cells or
#         all its cells are complete; its last lines name the selected step.
# Logs:   $LOG_DIR/eval38k/queue_<host>.log (progress), $LOG_DIR/eval38k/RUN/step-N_seed_S_DS.log (one per attempt).
#
# Env (all optional):
#   STEPS               steps to evaluate ("10 20 .. 200"); positional STEP arguments win
#   EVAL_SCOPE          select (default: AMC23 on every step, then the test sets on the selected step) | all (the four
#                       benchmarks on every step, e.g. for a four-benchmark curve over training); ignored for base and
#                       EVAL_MODEL; any other value exits 1, also with DRY_RUN
#   EVAL_MODEL          evaluate this Hugging Face model dir instead of RUN's checkpoints: one STEP (a label, default
#                       0), results and table under $OUT_DIR/NAME as for a stage-4 run (not with RUN base)
#   GPUS                GPU indices, comma or space list (default $CUDA_VISIBLE_DEVICES, else every GPU nvidia-smi lists)
#   FOLLOW=1            when nothing is claimable, poll every POLL s (600) until every requested cell is done or given
#                       up, or the file $STOP exists (default $LOG_DIR/eval38k/eval_38k.stop)
#   RETRIES             failed attempts per cell before giving up (2)
#   CLAIM_TTL           seconds after which another host's claim is considered stale (86400)
#   EVAL_PORT_KEY_BASE  the cell on GPU g uses Ray key EVAL_PORT_KEY_BASE+g (700 -> ports 20700+g and 40000+100g..)
#   KILL_GPU_PROCS      1: after each cell, kill this user's processes still on that GPU (vLLM workers can outlive Ray)
#   EVAL_CELL           the per-cell script (scripts/lib/eval_cell.sh; only tests point it elsewhere)
#   plus eval_cell.sh's EVAL_TRAIN_DATASET
# Exit: 0 = every requested cell is done (EVAL_SCOPE=select: the AMC23 cells of every step and the test cells of the
#       selected step); 1 = some cell is not done at the end (model not merged yet, claimed by another runner, or
#       given up after RETRIES failures; the end-of-run line counts each kind; the test phase waits for every AMC23
#       cell), or no GPU;
#       2 = the eval sets are not downloaded. DRY_RUN=1 exits 0 unless the arguments are invalid (a missing eval set is
#       reported).
# Resumable and shareable: a cell with a non-empty val_step_0.jsonl is done; a GPU slot claims a cell with
# mkdir <cell>.lclaim (owner: host pid time) and holds a per-GPU flock, so several stage5_eval.sh on one host never
# share a GPU and several hosts can share one output tree. A crashed attempt's dir is moved to <eval dir>/.failed/ (the
# launcher refuses to overwrite it) and retried up to RETRIES times; delete <cell>.lfail to retry a cell given up on.
# Cost (8xA100, trained checkpoints, one GPU per cell): AMC23 ~3.5 h, AIME24/25 ~5 h, HMMT25 ~6.5 h per cell. A run
# with the default 20 steps: ~210 GPU-h of AMC23 cells (60 cells, ~26-28 h of an 8-GPU node), then ~50 GPU-h of
# test cells on the selected step (9 cells, ~10 h); the base model's 12 cells are ~60 GPU-h, once. EVAL_SCOPE=all
# costs ~60 GPU-h per step.
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/env.sh" || exit 1
source "$OPSE_ROOT/scripts/lib/common.sh" || exit 1       # eval_sets_missing
RUN=${1:?usage: stage5_eval.sh RUN|base [STEP ...]  or  EVAL_MODEL=<HF model dir> stage5_eval.sh NAME [STEP]}; shift
EVAL_MODEL=${EVAL_MODEL:-}
if [ -n "$EVAL_MODEL" ]; then
  [ "$RUN" != base ] || { echo "stage5_eval.sh: EVAL_MODEL needs a NAME other than base" >&2; exit 1; }
  [ $# -le 1 ] || { echo "stage5_eval.sh: EVAL_MODEL takes one STEP label (got: $*)" >&2; exit 1; }
  [[ "${1:-0}" =~ ^[0-9]+$ ]] || { echo "stage5_eval.sh: the STEP label must be an integer (got '$1')" >&2; exit 1; }
  [[ $EVAL_MODEL == /* ]] || EVAL_MODEL=$PWD/$EVAL_MODEL
  STEPS=${1:-0}
else
  STEPS=${*:-${STEPS:-$(seq -s ' ' 10 10 200)}}
fi
[[ "$RUN" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "stage5_eval.sh: bad RUN / NAME '$RUN'" >&2; exit 1; }
DRY=${DRY_RUN:-0}
MISSING_EVAL=$(eval_sets_missing)
if [ -n "$MISSING_EVAL" ]; then
  echo "stage5_eval.sh: missing eval set(s) $MISSING_EVAL: run python scripts/setup/download_eval_data.py" >&2
  [ "$DRY" = 1 ] || exit 2
fi
SEEDS="17 42 1234"
DSS="hmmt25 aime25 aime24 amc23"          # longest first, so the slowest cells start early
VAL_DSS="amc23"                           # the validation set: the checkpoint rule
TEST_DSS="hmmt25 aime25 aime24"           # the test sets: the selected step only
SCOPE=${EVAL_SCOPE:-select}
# PHASE: all = every benchmark on every step (base, EVAL_MODEL, EVAL_SCOPE=all); val = AMC23 on every step;
# test = the test sets on the selected step $SEL
if [ "$RUN" = base ] || [ -n "$EVAL_MODEL" ]; then PHASE=all
else
  case $SCOPE in select) PHASE=val ;; all) PHASE=all ;;
    *) echo "stage5_eval.sh: EVAL_SCOPE must be select or all (got '$SCOPE')" >&2; exit 1 ;; esac
fi
SEL=""
RETRIES=${RETRIES:-2}
CLAIM_TTL=${CLAIM_TTL:-86400}
KEY0=${EVAL_PORT_KEY_BASE:-700}
EVAL_CELL=${EVAL_CELL:-$OPSE_ROOT/scripts/lib/eval_cell.sh}
GPUS=${GPUS:-${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr '\n' ' ')}}
GPUS=${GPUS//,/ }
HOST=$(hostname -s)
L=$LOG_DIR/eval38k
QL=$L/queue_$HOST.log
STOP=${STOP:-$L/eval_38k.stop}
if [ "$DRY" = 1 ]; then log() { echo "[stage5 $RUN] $*"; }
else mkdir -p "$L/$RUN"; log() { echo "$(date -u +%m-%d_%H:%M) $*" | tee -a "$QL"; }; fi

# cells of the current PHASE: "<eval dir> <model dir> <seed> <ds> <step>", steps ascending (base: one pseudo step 0)
cells() {
  local s m out seed ds steps dss
  case $PHASE in
    val)  steps=$STEPS; dss=$VAL_DSS ;;
    test) steps=$SEL; dss=$TEST_DSS ;;
    *)    steps=$([ "$RUN" = base ] && echo 0 || echo $STEPS); dss=$DSS ;;
  esac
  for s in $steps; do
    if [ "$RUN" = base ]; then m=$BASE_MODEL; out=$OUT_DIR/base/eval
    elif [ -n "$EVAL_MODEL" ]; then m=$EVAL_MODEL; out=$OUT_DIR/$RUN/eval/step-$s
    else m=$OUT_DIR/$RUN/hf/step-$s; out=$OUT_DIR/$RUN/eval/step-$s; fi
    for seed in $SEEDS; do for ds in $dss; do echo "$out $m $seed $ds $s"; done; done
  done
}
# the selected step: the highest AMC23 score among STEPS, once their AMC23 cells are all done (else fails)
select_step() {
  local out
  out=$( ( source "$OPSE_ROOT/scripts/lib/distill_env.sh" > /dev/null \
           && python -m opse.eval.table --select "$RUN" $STEPS ) < /dev/null | tail -n 1 ) || return 1
  [[ "$out" =~ ^[0-9]+$ ]] || return 1
  echo "$out"
}
done_cell() { [ -s "$1/seed_$2_$3/rollout_details/val_step_0.jsonl" ]; }
model_ready() { { { [ "$RUN" = base ] || [ -n "$EVAL_MODEL" ]; } && [ -f "$1/config.json" ]; } || [ -f "$1/.merged" ]; }
n_fail() { cat "$1.lfail" 2>/dev/null | wc -l; }

claim() {     # claim <cell path>: 0 if this slot now owns it; a dead local owner or an expired claim is taken over
  local c=$1.lclaim h p t
  if [ -d "$c" ]; then
    { read h p t < "$c/owner"; } 2>/dev/null     # owner not written yet (claim just made): age from the dir's mtime
    t=${t:-$(stat -c %Y "$c" 2>/dev/null || date +%s)}
    if { [ "$h" = "$HOST" ] && ! kill -0 "$p" 2>/dev/null; } || [ $(( $(date +%s) - ${t:-0} )) -gt "$CLAIM_TTL" ]; then
      rm -rf "$c"; fi
  fi
  mkdir "$c" 2>/dev/null || return 1
  echo "$HOST ${BASHPID:-$(exec sh -c 'echo $PPID')} $(date +%s)" > "$c/owner"   # this slot's pid (bash 3.2: no BASHPID)
}

table() {     # refresh RUN's table once the step in eval dir $1 has all cells of this phase (val: its AMC23 cells)
  local out=$1 seed ds T=$OUT_DIR/$RUN/eval_38k_table.txt
  [ "$RUN" = base ] && return
  for seed in $SEEDS; do for ds in $([ "$PHASE" = val ] && echo $VAL_DSS || echo $DSS); do
    done_cell "$out" $seed $ds || return; done; done
  ( exec 7>"$OUT_DIR/$RUN/.table.lock"; flock 7
    source "$OPSE_ROOT/scripts/lib/distill_env.sh" && python -m opse.eval.table "$RUN" > "$T" 2>&1 ) < /dev/null
  log "table: $T ($(grep "^$RUN:${out##*-}[! ]" "$T" | awk '{ if ($0 ~ /AMC23 only/) print "AMC23", $2, ($3 ~ /^\(/ ? $3 : "");
    else if ($NF ~ /\)$/) print $(NF-1), $NF; else print "avg4", $NF }'))"
}

slot() {      # one GPU: claim and run cells until none is claimable (FOLLOW: until all are done or given up)
  local g=$1 out m seed ds s c n tag rc
  exec 8>/tmp/eval38k_gpu${g}_$USER.lock          # node-local: one slot per GPU on this host
  flock -n 8 || { log "gpu $g: in use by another stage5_eval.sh on $HOST, skipped"; return; }
  while true; do
    n=0
    while read out m seed ds s; do
      c=$out/seed_${seed}_${ds}
      done_cell "$out" $seed $ds && continue
      model_ready "$m" || continue                                    # checkpoint not merged (yet)
      [ "$(n_fail "$c")" -ge "$RETRIES" ] && continue                 # gave up on this cell
      mkdir -p "$out"
      claim "$c" || continue
      done_cell "$out" $seed $ds && { rm -rf "$c.lclaim"; continue; }   # finished by another slot meanwhile
      if [ -e "$c" ]; then mkdir -p "$out/.failed"; mv "$c" "$out/.failed/seed_${seed}_${ds}.$(date +%m%d%H%M%S)"; fi
      n=$((n + 1)); tag=step-${s}_seed_${seed}_${ds}
      log "gpu $g: $RUN $tag"
      ( export CUDA_VISIBLE_DEVICES=$g NG=1 EVAL_PORT_KEY=$((KEY0 + g)) MODEL=$m OUT=$out SEED=$seed DS=$ds
        bash "$EVAL_CELL" 8>&- ) < /dev/null > "$L/$RUN/$tag.log" 2>&1
      rc=$?
      if [ "${KILL_GPU_PROCS:-1}" = 1 ]; then
        for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $g 2>/dev/null); do
          [ "$(ps -o user= -p $p 2>/dev/null)" = "$USER" ] && kill -9 $p 2>/dev/null; done
      fi
      if done_cell "$out" $seed $ds; then
        [ $rc = 3 ] && log "gpu $g: done $RUN $tag but MANIFEST_MISMATCH ($c/MANIFEST_MISMATCH)" \
                    || log "gpu $g: done $RUN $tag"
        table "$out"
      else
        log "gpu $g: FAILED $RUN $tag rc $rc (see $L/$RUN/$tag.log)"; echo "$(date -u +%m-%d_%H:%M)" >> "$c.lfail"
      fi
      rm -rf "$c.lclaim"
    done < <(cells)
    if [ $n = 0 ]; then                    # nothing this slot could claim now
      [ "${FOLLOW:-0}" = 1 ] && [ ! -f "$STOP" ] && [ "$(pending)" -gt 0 ] || break
      sleep "${POLL:-600}"                 # FOLLOW: wait for new merges / other slots' cells
    fi
  done
}

pending() {   # cells neither done nor given up (FOLLOW waits for these)
  local out m seed ds s k=0
  while read out m seed ds s; do
    done_cell "$out" $seed $ds && continue
    [ "$(n_fail "$out/seed_${seed}_${ds}")" -ge "$RETRIES" ] && continue
    k=$((k + 1))
  done < <(cells)
  echo $k
}
gave_up() {   # cells not done that failed RETRIES times (delete <cell>.lfail to retry them)
  local out m seed ds s k=0
  while read out m seed ds s; do
    done_cell "$out" $seed $ds && continue
    [ "$(n_fail "$out/seed_${seed}_${ds}")" -ge "$RETRIES" ] && k=$((k + 1))
  done < <(cells)
  echo $k
}

list_cells() { # the cells of the current PHASE and their state (sets first = the first ready cell)
  local out m seed ds s c st
  while read out m seed ds s; do
    c=$out/seed_${seed}_${ds}
    if done_cell "$out" $seed $ds; then st=done
    elif [ "$(n_fail "$c")" -ge "$RETRIES" ]; then st=gave-up
    elif ! model_ready "$m"; then st=waiting-for-model
    elif [ -d "$c.lclaim" ]; then st="claimed ($(cat "$c.lclaim/owner" 2>/dev/null))"
    else st=ready; first=${first:-"$m $out $seed $ds"}; fi
    log "step $s seed $seed $ds: $st  ($c)"
  done < <(cells)
}

if [ "$DRY" = 1 ]; then       # the cells and their state, then the cell command of the first runnable one
  first=""
  list_cells
  npend=$(pending)
  if [ "$PHASE" = val ]; then
    if [ "$npend" = 0 ] && [ "$(gave_up)" = 0 ]; then
      if SEL=$(select_step 2>/dev/null) && [ -n "$SEL" ]; then
        log "selected step $SEL (highest AMC23 of steps [$STEPS]): its test cells"
        PHASE=test; list_cells; npend=$((npend + $(pending)))
      else
        log "every AMC23 cell is done, but the selection failed (python -m opse.eval.table --select $RUN $STEPS" \
            "needs the distillation env)"
      fi
    else
      log "test cells (AIME24 AIME25 HMMT25 x 3 seeds): on the step with the highest AMC23 score, once every AMC23" \
          "cell is done"
    fi
  fi
  log "GPUs [$GPUS]; $npend cells pending"
  if [ -n "$first" ]; then
    read m out seed ds <<< "$first"
    log "first ready cell:"
    DRY_RUN=1 MODEL=$m OUT=$out SEED=$seed DS=$ds NG=1 EVAL_PORT_KEY=$KEY0 bash "$EVAL_CELL"
  fi
  exit 0
fi

[ -n "${GPUS// /}" ] || { echo "stage5_eval.sh: no GPUs (set GPUS or CUDA_VISIBLE_DEVICES)" >&2; exit 1; }
log "stage5 eval start: $RUN steps [$([ "$RUN" = base ] && echo 0 || echo $STEPS)]${EVAL_MODEL:+ model $EVAL_MODEL}" \
    "$([ "$PHASE" = val ] && echo "AMC23, then the test sets on the selected step" || echo "all four benchmarks")" \
    "GPUs [$GPUS] follow ${FOLLOW:-0}"
for g in $GPUS; do slot $g & done
wait
pend=$(pending); gave=$(gave_up); left=$((pend + gave)); note=""
if [ "$PHASE" = val ]; then
  if [ "$left" = 0 ]; then
    if SEL=$(select_step) && [ -n "$SEL" ]; then
      log "selected step $SEL (highest AMC23 of steps [$STEPS]): test sets AIME24 AIME25 HMMT25 on it"
      PHASE=test
      for g in $GPUS; do slot $g & done
      wait
      pend=$(pending); gave=$(gave_up); left=$((pend + gave))
    else
      log "selection failed (python -m opse.eval.table --select $RUN $STEPS)"; left=1; note="; no step selected"
    fi
  else
    note="; the test sets wait for every AMC23 cell"
  fi
fi
log "stage5 eval end: $RUN, $left cells not done ($gave given up after $RETRIES failed attempts: delete their" \
    "<cell>.lfail to retry; $pend not merged yet or claimed elsewhere$note)"
[ "$RUN" = base ] || log "table: $OUT_DIR/$RUN/eval_38k_table.txt"
[ "$left" = 0 ]
