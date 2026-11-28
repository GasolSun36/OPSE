#!/bin/bash
# The whole OPSE recipe for Qwen3-4B-Instruct-2507 on ONE 8-GPU machine (no scheduler needed): generator RL ->
# harvest -> bank -> selection -> on-policy self-distillation (-> evaluation). Every stage is skipped once its product
# exists, so rerunning the same command resumes.
#
#   bash scripts/run_pipeline.sh                    # the whole recipe, from generator RL to distillation (OPSD)
#   DISTILL_METHOD=ead bash scripts/run_pipeline.sh # the same with EAD (or eopd: OPSD + EOPD) as stage 4
#   EVAL=local bash scripts/run_pipeline.sh         # ... then the 38k evaluation: base model, AMC23 on steps 10..200, test sets on the best
#   TAG=b bash scripts/run_pipeline.sh              # a second, independent run (every name gets the suffix _b)
#   DRY_RUN=1 bash scripts/run_pipeline.sh          # print each stage's decision and commands; run nothing
#
# Stages (the scripts are documented in their headers and in docs/PIPELINE.md):
#   1   generator RL       scripts/stage1_generator_rl.sh   -> $CKPT_DIR/$GEN_EXP/global_step_30
#                          (its train file $DATA_DIR/prompts/GENRL_HINT_NOANS.parquet is built first if missing)
#   2a  harvest            scripts/stage2_harvest.sh        -> $GEN_OUT/$GEN_EXP/harvest/step30_n6000_s{0..7}
#   2b  bank               scripts/stage2_bank.sh           -> $DATA_DIR/banks/$BANK{.raw,}.jsonl, $DATA_DIR/verl/$DS
#   3   selection          scripts/stage3_select.sh         -> $OUT_DIR/filt/score_kl_$FTAG (KL scores),
#                                                              $DATA_DIR/verl/$NAME/{train.parquet,rows.txt}
#                          (KL on 4 student samples per row, each generated for only KL_TOKENS = 512 tokens)
#   4   distillation       scripts/stage4_distill.sh        -> $OUT_DIR/$RUN/hf/step-{10,20,..,200}
#                          (DISTILL_METHOD: opsd = OPSD, the default; ead = EAD; eopd = OPSD + EOPD)
#   5   38k evaluation     EVAL=local: scripts/stage5_eval.sh on this machine's GPUs after training (the base model,
#                          then EVAL_STEPS), then the results table (python -m opse.eval.table)
# Needs the eval sets in $DATA_DIR/verl (python scripts/setup/download_eval_data.py; the repository ships no data):
# stage 4 loads the combined file as its val_dataset and stage 5 evaluates on them. Checked at start unless stage 4 is
# done and EVAL=none (exit 2; DRY_RUN=1 only reports them).
# Skips: stages 1-2 when $DATA_DIR/verl/$DS/train.parquet or the selection $DATA_DIR/verl/$NAME/rows.txt exists
# (stages 1 and 2a also when the raw bank $DATA_DIR/banks/$BANK.raw.jsonl exists), stage 3 when
# $DATA_DIR/verl/$NAME/rows.txt exists, stage 4 when $OUT_DIR/$RUN/hf/step-200/.merged exists. A bank or selection
# already in DATA_DIR under these names is used as is (a selection alone needs neither the embedding model nor the
# generator env).
#
# Names (TAG unset / TAG=<t>):
#   GEN_EXP  e2hN_i4      generator RL experiment     e2hN_i4_<t>
#   BANK     hN30_i4      problem bank                hN30_i4_<t>
#   DS       syn_hN_i4    bank parquet                syn_hN_i4_<t>
#   FTAG     hN           selection scores            hN_<t>
#   NAME     syn_hN       selection (training set)    syn_hN_<t>
#   RUN      syn_<m>_hN   distillation run            syn_<m>_hN_<t>      (<m> = DISTILL_METHOD: opsd, ead, eopd)
# The products of stages 1-3 (generator, bank, selection) are shared by the three methods: a run with another
# DISTILL_METHOD and the same TAG reuses them and runs only stage 4.
# Settings are recorded at the first start and checked at every later one (a mismatch exits 2):
#   * the selection's: KL_TOKENS (as kl_tokens=<K>), in
#     $DATA_DIR/verl/$NAME/selection_settings.txt, written before stage 1 when this pipeline builds the selection.
#     Every RUN of the same TAG, whatever its method, must use these values (another TAG builds another selection).
#     A selection already in DATA_DIR without this file (built outside the pipeline) is used as is, checked only
#     against the pipeline_settings.txt of the other RUNs of this TAG and the kl_tokens of its scores in
#     $OUT_DIR/filt/score_kl_$FTAG, where they exist.
#   * the RUN's: DISTILL_METHOD (as distill_method=<m>) plus the selection's settings, in
#     $OUT_DIR/$RUN/pipeline_settings.txt, so a resumed run never mixes settings (stage4_distill.sh also keeps
#     $OUT_DIR/$RUN/distill_method and never resumes a run dir with another method).
# Locks: one pipeline per RUN, and one per selection while stages 1-3 still have to run (a second method started
# meanwhile exits 1; rerun it once stage 3 is done).
#
# Env:
#   DISTILL_METHOD  stage 4: opsd (default) | ead | eopd (scripts/stage4_distill.sh); a bad value exits 2
#   TAG           optional name suffix (letters / digits)
#   EVAL          none (default) | local (stage 5, see above)
#   EVAL_STEPS    steps evaluated by EVAL=local (default "10 20 .. 200", every merged checkpoint), with the paper's
#                 checkpoint rule: AMC23 on each of them (~10 GPU-h per step), then AIME24 / AIME25 / HMMT25 on the
#                 step with the highest AMC23 accuracy (~50 GPU-h); see scripts/stage5_eval.sh
#   EVAL_SCOPE    passed to scripts/stage5_eval.sh: select (default, as above) | all = the four benchmarks on every
#                 step (~60 GPU-h per step)
#   EVAL_BASE     with EVAL=local: 1 (default) = first evaluate the base model ($OUT_DIR/base/eval, 12 cells, ~60 GPU-h,
#                 once; skipped when already done), which the table needs for the paired differences; 0 = skip it
#                 (the table then shows absolute scores only, until `bash scripts/stage5_eval.sh base` has run).
#                 Base cells claimed by another runner (e.g. the pipeline of another method sharing OUT_DIR) do not
#                 hold up the steps: they are evaluated anyway, and the pipeline exits 1 at the end (rerun to resume)
#   GPUS          GPU ids for stages 2a / 3 / 5 (default: all); stages 1 and 4 use the 8 GPUs of the machine
#   KL_TOKENS     stage 3: tokens generated and scored per student sample (default 512, the paper's L); 0 or "all" =
#                 KL over the full responses (up to 16384 tokens, ~6 h on 8 A100)
# Logs: $LOG_DIR/pipeline/pipeline_<RUN>.log (this script) and the per-stage logs named there.
# Exit: 0 = done (stage 4 trained and step 200 merged; EVAL=local: every requested cell evaluated), also for DRY_RUN=1,
#       1 = a stage failed or is incomplete, or another live run_pipeline.sh / stage4_distill.sh holds this RUN's lock
#           or (stages 1-3 to run) this selection's lock (rerun to resume; EVAL=local: also when a cell was given up
#           after RETRIES failures),
#       2 = setup error (missing model / env / eval sets, bad settings incl. DISTILL_METHOD, RUN or selection
#           recorded with other settings).
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/env.sh" || exit 2
source "$OPSE_ROOT/scripts/lib/common.sh" || exit 2       # ckpt_done, lock_take, eval_sets_missing
S=$OPSE_ROOT/scripts
DRY=${DRY_RUN:-0}
L=$LOG_DIR/pipeline

# ----------------------------------------------------------------------------------------------------------- names
TAG=${TAG:-}
if [ -n "$TAG" ] && ! [[ "$TAG" =~ ^[A-Za-z0-9]+$ ]]; then echo "TAG must be letters/digits only, got '$TAG'" >&2; exit 2; fi
SFX=${TAG:+_$TAG}
M=${DISTILL_METHOD:-opsd}
case $M in opsd|ead|eopd) ;; *) echo "DISTILL_METHOD must be opsd, ead or eopd (got '$M')" >&2; exit 2 ;; esac
case $M in opsd) MNAME=OPSD ;; ead) MNAME=EAD ;; eopd) MNAME="OPSD + EOPD" ;; esac
GEN_EXP=e2hN_i4$SFX
BANK=hN30_i4$SFX
DS=syn_hN_i4$SFX
FTAG=hN$SFX                            # selection scores: $OUT_DIR/filt/score_kl_$FTAG
NAME=syn_hN$SFX
RUN=syn_${M}_hN$SFX
GSTEP=30                               # generator checkpoint harvested
NS=200                                 # stage-4 optimizer steps
EVAL=${EVAL:-none}; [ "$EVAL" = 0 ] && EVAL=none
case $EVAL in none|local) ;; *) echo "EVAL must be none or local (got '$EVAL')" >&2; exit 2 ;; esac
EVAL_STEPS=${EVAL_STEPS:-$(echo $(seq 10 10 $NS))}   # every merged checkpoint (the paper's protocol)
EVAL_BASE=${EVAL_BASE:-1}
case $EVAL_BASE in 0|1) ;; *) echo "EVAL_BASE must be 0 or 1 (got '$EVAL_BASE')" >&2; exit 2 ;; esac
K=${KL_TOKENS:-512}                    # stage 3; "all" = 0 = full responses
[ "$K" = all ] && K=0
[[ "$K" =~ ^[0-9]{1,6}$ ]] && K=$((10#$K)) && [ "$K" != 1 ] \
  || { echo "KL_TOKENS must be 0, all or an integer >= 2 (got '${KL_TOKENS}')" >&2; exit 2; }
export KL_TOKENS=$K                    # read by stage 3
export GEN_EXP                         # read by stages 1, 2a, 2b

# the selection's settings (shared by every RUN of this TAG) and the RUN's, recorded at their first start
SELSETTINGS="kl_tokens=$KL_TOKENS"
SELREC=$DATA_DIR/verl/$NAME/selection_settings.txt
SETTINGS="distill_method=$M $SELSETTINGS"
SETF=$OUT_DIR/$RUN/pipeline_settings.txt
SELDONE=$DATA_DIR/verl/$NAME/rows.txt  # a finished selection

ts() { date -u +%m-%d_%H:%M; }
if [ $DRY = 1 ]; then
  log() { echo "$(ts) [$RUN] $*"; }
  x() { echo "    + $*"; }
else
  mkdir -p $L
  log() { echo "$(ts) [$RUN] $*" | tee -a $L/pipeline_$RUN.log; }
  x() { eval "$@"; }
fi
distill_py() { ( eval "$DISTILL_ACTIVATE" && PYTHONPATH=$OPSE_ROOT:$VERL_DISTILL "$@" ); }

# one pipeline per RUN at a time: a lock dir holding "host pid"; a lock whose process died on this host is taken over
# (scripts/lib/common.sh). Held by a live owner: exit 1 (retry later). While stages 1-3 still have to run, the
# selection is locked too, so two methods started together do not build the shared products twice.
LOCK=$L/.pipeline_$RUN.lock
SLOCK=""                               # the selection lock, while this process holds it
if [ $DRY != 1 ]; then
  lock_take $LOCK $$ \
    || { echo "another run_pipeline.sh holds $LOCK ($(cat $LOCK/owner 2>/dev/null)); retry later, or remove it if that run is gone"; exit 1; }
  trap 'rm -rf $LOCK $SLOCK' EXIT
  trap 'exit 143' TERM; trap 'exit 130' INT
  if [ ! -f $SELDONE ]; then
    lock_take $L/.selection_$NAME.lock $$ \
      || { log "another run_pipeline.sh builds the selection $NAME ($L/.selection_$NAME.lock: $(cat $L/.selection_$NAME.lock/owner 2>/dev/null));" \
               "rerun once its stage 3 is done, or remove the lock if that run is gone"; exit 1; }
    SLOCK=$L/.selection_$NAME.lock
  fi
fi

# refuse a RUN that an earlier start recorded with other settings
if [ -f $SETF ] && [ "$(cat $SETF)" != "$SETTINGS" ]; then
  log "RUN $RUN was started with [$(cat $SETF)], this invocation has [$SETTINGS]; use another TAG (or remove $SETF if" \
      "that run's products are gone)"; exit 2
fi
# refuse a selection (and its generator / bank) built, or being built, with other settings: every method of this TAG
# trains on it
if [ -f $SELREC ]; then
  if [ "$(cat $SELREC)" != "$SELSETTINGS" ]; then
    log "selection $NAME (stages 1-3 of this TAG, shared by every DISTILL_METHOD) was started with [$(cat $SELREC)], this" \
        "invocation has [$SELSETTINGS]; use that KL_TOKENS, or another TAG (or remove $SELREC if" \
        "the products of stages 1-3 are gone)"; exit 2
  fi
elif [ -f $SELDONE ]; then
  # a selection without a record (built outside this pipeline): check what is known about it, i.e. the settings
  # recorded by the RUNs of this TAG that trained on it and the kl_tokens of its scores
  for m2 in opsd ead eopd; do
    f=$OUT_DIR/syn_${m2}_hN$SFX/pipeline_settings.txt
    [ -f $f ] || continue
    s2=$(cat $f); s2=${s2#distill_method=* }
    if [ "$s2" != "$SELSETTINGS" ]; then
      log "selection $NAME is used by RUN syn_${m2}_hN$SFX with [$s2] ($f), this invocation has [$SELSETTINGS]; use" \
          "that KL_TOKENS, or another TAG"; exit 2
    fi
  done
  k0=""
  for f in $OUT_DIR/filt/score_kl_$FTAG/shard*.jsonl; do
    [ -s "$f" ] || continue
    k0=$(head -n 1 "$f" | grep -oE '"kl_tokens": *[0-9]+' | grep -oE '[0-9]+$'); break
  done
  if [ -n "$k0" ] && [ "$k0" != "$KL_TOKENS" ]; then
    log "selection $NAME was picked from scores of kl_tokens=$k0 ($OUT_DIR/filt/score_kl_$FTAG), this invocation has" \
        "kl_tokens=$KL_TOKENS; use KL_TOKENS=$k0, or another TAG"; exit 2
  fi
  log "selection $NAME has no $SELREC (not built by this pipeline): used as is"
fi

NEED_GEN=0                             # stages 1-2 still to run (not when the selection or the bank parquet exists)
[ -f $SELDONE ] || [ -f $DATA_DIR/verl/$DS/train.parquet ] || NEED_GEN=1
log "start on $(hostname -s)${TAG:+ (TAG $TAG)} | generator $GEN_EXP | bank $BANK | parquet $DS | selection $NAME |" \
    "distillation $RUN ($MNAME) | eval $EVAL$([ $EVAL = none ] || echo " [$([ $EVAL_BASE = 1 ] && echo "base ")$EVAL_STEPS]")"
log "settings: $SETTINGS"
if [ ! -f $BASE_MODEL/config.json ]; then
  log "BASE_MODEL $BASE_MODEL has no config.json (bash scripts/setup/download_models.sh)"; [ $DRY = 1 ] || exit 2
fi
if [ $NEED_GEN = 1 ] && [ ! -f $EMB_MODEL/config.json ]; then
  log "EMB_MODEL $EMB_MODEL has no config.json (bash scripts/setup/download_models.sh)"; [ $DRY = 1 ] || exit 2
fi
if [ ! -f $OUT_DIR/$RUN/hf/step-$NS/.merged ] || [ $EVAL != none ]; then   # stage 4 (val_dataset) and stage 5 read them
  MISSING_EVAL=$(eval_sets_missing)
  if [ -n "$MISSING_EVAL" ]; then
    log "eval sets missing ($MISSING_EVAL): run python scripts/setup/download_eval_data.py"; [ $DRY = 1 ] || exit 2
  fi
fi
if [ $DRY != 1 ] && ! distill_py python -c 'import ray, torch, vllm, opse' >/dev/null 2>&1; then
  log "distillation env missing or broken (DISTILL_ACTIVATE=$DISTILL_ACTIVATE; scripts/setup/setup_distill_env.sh)"; exit 2
fi
if [ $NEED_GEN = 1 ] && [ $DRY != 1 ]; then
  ( eval "$GEN_ACTIVATE" && python -c 'import ray, torch, vllm' ) >/dev/null 2>&1 \
    || { log "generator env missing or broken (GEN_ACTIVATE=$GEN_ACTIVATE; scripts/setup/setup_gen_env.sh)"; exit 2; }
fi
if [ ! -f $SELREC ] && [ ! -f $SELDONE ] && [ $DRY != 1 ]; then   # this pipeline builds the selection: record its settings
  mkdir -p $DATA_DIR/verl/$NAME && echo "$SELSETTINGS" > $SELREC || { log "cannot write $SELREC"; exit 2; }
  log "recorded [$SELSETTINGS] in $SELREC"
fi
if [ ! -f $SETF ] && [ $DRY != 1 ]; then      # first start of this RUN that passed the setup checks
  mkdir -p $OUT_DIR/$RUN && echo "$SETTINGS" > $SETF || { log "cannot write $SETF"; exit 2; }
  log "recorded [$SETTINGS] in $SETF"
fi

# --------------------------------------------------------------------------------------------- 1 / 2a / 2b generator
if [ -f $SELDONE ]; then
  log "stages 1-2 (generator RL, harvest, bank): not needed (selection $DATA_DIR/verl/$NAME exists)"
elif [ $NEED_GEN = 0 ]; then
  log "stages 1-2 (generator RL, harvest, bank): done ($DATA_DIR/verl/$DS)"
else
  if [ -f $DATA_DIR/banks/$BANK.raw.jsonl ]; then
    log "stages 1-2a (generator RL, harvest): done (raw bank $DATA_DIR/banks/$BANK.raw.jsonl)"
  else
    if ckpt_done $CKPT_DIR/$GEN_EXP $GSTEP || [ -f $CKPT_DIR/$GEN_EXP/eval_hf/step$GSTEP/.merged ]; then
      log "stage 1 (generator RL): done ($CKPT_DIR/$GEN_EXP)"
    else
      log "stage 1 (generator RL): $GEN_EXP, 30 GRPO steps on 4+4 GPUs (~4 h; log $LOG_DIR/rl_$GEN_EXP.log)"
      x "bash $S/stage1_generator_rl.sh $GEN_EXP" || { log "stage 1 FAILED (see $LOG_DIR/rl_$GEN_EXP.log); rerun to resume"; exit 1; }
    fi
    log "stage 2a (harvest): 8 shards x 6000 from step $GSTEP (~1 h; logs $LOG_DIR/harvest/)"
    x "STEP=$GSTEP bash $S/stage2_harvest.sh" || { log "stage 2a FAILED (see $LOG_DIR/harvest/); rerun to resume"; exit 1; }
  fi
  log "stage 2b (bank): dedup -> simple filters -> $DATA_DIR/verl/$DS (log $LOG_DIR/bank/$BANK.log)"
  x "STEP=$GSTEP BANK=$BANK DS=$DS bash $S/stage2_bank.sh" || { log "stage 2b FAILED (see $LOG_DIR/bank/$BANK.log); rerun to resume"; exit 1; }
fi

# ------------------------------------------------------------------------------------------------------- 3 selection
if [ -f $SELDONE ]; then
  log "stage 3 (selection): done ($DATA_DIR/verl/$NAME)"
else
  log "stage 3 (selection): KL pass on the GPUs ($([ $KL_TOKENS = 0 ] && echo "KL over full student responses, ~6 h on 8 A100" \
    || echo "KL on 4 student samples per row, each generated for only $KL_TOKENS tokens")) ->" \
    "$OUT_DIR/filt/score_kl_$FTAG -> the 1600 smallest KL -> $DATA_DIR/verl/$NAME"
  # every stage-3 setting explicit: a KL_DIR / STAGES / SHARDS / NSH exported for a standalone stage-3 run must not leak in
  x "DATA=$DATA_DIR/verl/$DS/train.parquet TAG=$FTAG KL_DIR=$OUT_DIR/filt/score_kl_$FTAG STAGES='kl pick' SHARDS= NSH=" \
    "NAME=$NAME KL_TOKENS=$KL_TOKENS bash $S/stage3_select.sh" \
    || { log "stage 3 FAILED (see $LOG_DIR/select/); rerun to resume"; exit 1; }
fi
[ $DRY = 1 ] || [ -f $SELDONE ] || { log "stage 3: no $SELDONE"; exit 1; }
[ -z "$SLOCK" ] || { rm -rf $SLOCK; SLOCK=""; }   # the selection is done: other methods may use it now

# ---------------------------------------------------------------------------------------------------- 4 distillation
if [ -f $OUT_DIR/$RUN/hf/step-$NS/.merged ]; then
  log "stage 4 ($MNAME $RUN): done ($OUT_DIR/$RUN/hf)"
else
  log "stage 4 ($MNAME $RUN): $NS optimizer steps on 8 GPUs (200 steps take ~22 h on 8 A100; log $LOG_DIR/train_$RUN.log), steps" \
      "10, 20, .. merged into $OUT_DIR/$RUN/hf"
  x "DISTILL_METHOD=$M RUN=$RUN TRAIN_DATASET=$NAME TOTAL_STEPS=$NS EVAL=none bash $S/stage4_distill.sh"
  rc=$?
  # stage4_distill.sh: 1 incomplete, 2 setup error, 3 its lock is held by a live stage4_distill.sh (retry later -> 1)
  [ $DRY = 1 ] || [ $rc = 0 ] || { log "stage 4 incomplete (exit $rc; see $LOG_DIR/stage4_$RUN.log); rerun to resume"; exit $([ $rc = 2 ] && echo 2 || echo 1); }
fi
[ $DRY = 1 ] || { log "stage 4 done: $(ls -d $OUT_DIR/$RUN/hf/step-*/.merged 2>/dev/null | wc -l) merged checkpoints"; touch $L/done_$RUN; }

# ------------------------------------------------------------------------------------------------------------ 5 eval
BASE_INCOMPLETE=0
case $EVAL in
  none)  log "stage 5 (38k eval): not requested (EVAL=local, or later: bash scripts/stage5_eval.sh $RUN [STEP ...])" ;;
  local) if [ $EVAL_BASE = 1 ]; then
           log "stage 5 (38k eval, local): base model $BASE_MODEL, 12 cells, once (~60 GPU-h; EVAL_BASE=0 skips it)"
           # base cells claimed by another runner (e.g. the pipeline of another DISTILL_METHOD sharing OUT_DIR) or given
           # up leave this call incomplete: the steps are evaluated anyway, and the pipeline exits 1 at the end
           x "EVAL_MODEL= bash $S/stage5_eval.sh base" \
             || { BASE_INCOMPLETE=1; log "stage 5 (base): incomplete (cells claimed by another runner or given up; see" \
                    "$LOG_DIR/eval38k/); evaluating the steps first"; }
         else
           log "stage 5: base model not evaluated (EVAL_BASE=0): the table has no paired differences until" \
               "bash scripts/stage5_eval.sh base has run"
         fi
         if [ "${EVAL_SCOPE:-select}" = all ]; then
           log "stage 5 (38k eval, local): $RUN, the four benchmarks on steps [$EVAL_STEPS] (12 cells each; EVAL_SCOPE=all)"
         else
           log "stage 5 (38k eval, local): $RUN, AMC23 on steps [$EVAL_STEPS] (3 cells each), then AIME24 AIME25" \
               "HMMT25 on the step with the highest AMC23 (9 cells); one cell per GPU"
         fi
         # stage5_eval.sh exits 1 while a cell is not done, including cells given up after RETRIES failed attempts
         x "EVAL_MODEL= bash $S/stage5_eval.sh $RUN $EVAL_STEPS" || { log "stage 5 incomplete (see $LOG_DIR/eval38k/; a cell given" \
           "up after RETRIES failures is retried once its <cell>.lfail is deleted); rerun to resume"; exit 1; } ;;
esac
if [ $EVAL != none ] && [ $DRY != 1 ]; then
  distill_py python -m opse.eval.table $RUN 2>&1 | tee -a $L/pipeline_$RUN.log
fi
if [ $BASE_INCOMPLETE = 1 ]; then
  log "stage 5 (base) incomplete: $OUT_DIR/base/eval has cells claimed by another runner or given up after RETRIES" \
      "failures (see $LOG_DIR/eval38k/; delete a given-up cell's <cell>.lfail to retry it); rerun to resume"
  exit 1
fi
log "DONE"
exit 0
