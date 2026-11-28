#!/bin/bash
# Stage 2b: harvest shards -> bank (embedding + Jaccard dedup, <= 12000 rows) -> Ask-to-Distill simple filters ->
# veRL parquet. Run after scripts/stage2_harvest.sh.
#
#   bash scripts/stage2_bank.sh                                      # hN names: e2hN_i4 -> hN30_i4 -> syn_hN_i4
#   GEN_EXP=e2hN_i4_b BANK=hN30_i4_b DS=syn_hN_i4_b bash scripts/stage2_bank.sh   # names of run_pipeline.sh TAG=b
#   DRY_RUN=1 bash scripts/stage2_bank.sh                            # print the decisions and commands only
#
# Env (defaults = the hN recipe: bank hN30_i4, parquet syn_hN_i4):
#   GEN_EXP, STEP, HN  harvest shards $GEN_OUT/$GEN_EXP/harvest/step${STEP}_n${HN}_s*.jsonl (e2hN_i4, 30, 6000)
#   BANK           $DATA_DIR/banks/$BANK.raw.jsonl (dedup) and $BANK.jsonl (+ .simple_filter.json) (hN30_i4)
#   DS             $DATA_DIR/verl/$DS/train.parquet; must start with syn_ (syn_hN_i4)
#   BANK_N         dedup keeps at most this many rows (12000)
#   BANK_GPU       GPU of the embedding dedup (default: first of CUDA_VISIBLE_DEVICES, else 0)
#   MIN_ROWS       safeguard: if the filtered bank has fewer rows, shards 8-15 are harvested (stage2_harvest.sh) and
#                  the bank is rebuilt from all 16 shards (2200; 0 disables). The 1600-row selection needs headroom.
# Every existing product is kept, so a rerun resumes: with the parquet present the script does nothing; with the raw
# bank present the dedup is skipped; with the filtered bank present the filter is.
# Envs: the dedup runs in the generator env (GEN_ACTIVATE, GPU); the filter and the parquet in the distillation env
# (DISTILL_ACTIVATE, CPU; the parquet's bytes depend on its pandas / pyarrow versions, its rows do not).
# Logs: $LOG_DIR/bank/<BANK>.log. Exit: 0 done, 1 a step failed, 2 setup error.
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/env.sh" || exit 2

E=${GEN_EXP:-e2hN_i4}
STEP=${STEP:-30}
HN=${HN:-6000}
BANK=${BANK:-hN30_i4}
DS=${DS:-syn_hN_i4}
BANK_N=${BANK_N:-12000}
G=${CUDA_VISIBLE_DEVICES:-0}
BANK_GPU=${BANK_GPU:-${G%%,*}}
MIN_ROWS=${MIN_ROWS:-2200}
DRY=${DRY_RUN:-0}
H=$GEN_OUT/$E/harvest
B=$DATA_DIR/banks
P=$DATA_DIR/verl/$DS/train.parquet
LOGF=$LOG_DIR/bank/$BANK.log
case $DS in syn_*) ;; *) echo "DS must start with syn_ (got '$DS')" >&2; exit 2 ;; esac

if [ $DRY = 1 ]; then
  log() { echo "[stage2_bank $BANK] $*"; }
  x() { echo "    + $*"; }
else
  mkdir -p "$B" "$LOG_DIR/bank"
  log() { echo "[stage2_bank $BANK] $*" | tee -a "$LOGF"; }
  x() { eval "$@"; }
fi
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME=$RUNTIME_CACHE
export PYTHONPATH=$OPSE_ROOT     # no veRL fork needed in this stage
gen_py() { ( eval "$GEN_ACTIVATE" && "$@" ); }    # generator-env python, in a subshell
distill_py() { ( eval "$DISTILL_ACTIVATE" && "$@" ); }    # distillation-env python, in a subshell
nrows() { [ -f "$1" ] && wc -l < "$1" || echo 0; }

shards() {   # the harvest shards in natural order (s0 .. s9 s10 ..): the order decides which duplicate is kept
  ls $H/step${STEP}_n${HN}_s*.jsonl 2>/dev/null | sort -V
}
mkbank() {   # dedup every harvest shard of the step, then the simple filters
  local f fs
  fs=$(shards)
  if [ -z "$fs" ] && [ $DRY = 1 ]; then
    log "no harvest shards yet (scripts/stage2_harvest.sh writes them)"; fs="$H/step${STEP}_n${HN}_s<0..7>.jsonl"
  fi
  [ -n "$fs" ] || { log "no harvest shards $H/step${STEP}_n${HN}_s*.jsonl (run scripts/stage2_harvest.sh)"; return 2; }
  for f in $fs; do   # a shard without its stats file was cut off
    [ $DRY = 1 ] || [ -f $f.stats.json ] \
      || { log "incomplete harvest shard $f (no .stats.json); rerun stage2_harvest.sh"; return 1; }
  done
  log "dedup $(echo $fs | wc -w) shards -> $B/$BANK.raw.jsonl"
  x "CUDA_VISIBLE_DEVICES=$BANK_GPU gen_py python -m opse.bank.build_bank --out $B/_tmp_$BANK.raw.jsonl \
--n $BANK_N $(echo $fs) >> $LOGF 2>&1 && mv $B/_tmp_$BANK.raw.jsonl $B/$BANK.raw.jsonl" || return 1
  simple_filter
}
simple_filter() {
  log "simple filters $B/$BANK.raw.jsonl -> $B/$BANK.jsonl"
  x "distill_py python -m opse.bank.simple_filter --bank $B/$BANK.raw.jsonl --out $B/$BANK.jsonl >> $LOGF 2>&1"
}

if [ -f "$P" ]; then
  log "done: $P exists"; exit 0
fi
if [ ! -f $B/$BANK.raw.jsonl ]; then
  mkbank || { r=$?; log "bank FAILED (see $LOGF)"; exit $r; }
elif [ ! -f $B/$BANK.jsonl ]; then
  log "raw bank $B/$BANK.raw.jsonl exists ($(nrows $B/$BANK.raw.jsonl) rows): dedup skipped"
  simple_filter || { log "simple_filter FAILED (see $LOGF)"; exit 1; }
else
  log "bank $B/$BANK.jsonl exists ($(nrows $B/$BANK.jsonl) rows): dedup and filter skipped"
fi

# safeguard: too few rows for the 1600-row selection -> harvest shards 8-15 and rebuild the bank from all shards
if [ $DRY != 1 ] && [ "$MIN_ROWS" -gt 0 ] && [ $(nrows $B/$BANK.jsonl) -lt $MIN_ROWS ]; then
  S15=$H/step${STEP}_n${HN}_s15.jsonl.stats.json
  if [ ! -f $S15 ] || [ $B/$BANK.raw.jsonl -ot $S15 ]; then
    log "bank has $(nrows $B/$BANK.jsonl) rows < $MIN_ROWS: harvesting shards 8-15 and rebuilding it"
    GEN_EXP=$E STEP=$STEP N=$HN SHARDS="8 9 10 11 12 13 14 15" \
      bash $OPSE_ROOT/scripts/stage2_harvest.sh >> $LOGF 2>&1 \
      || { log "harvest of shards 8-15 FAILED (see $LOGF, $LOG_DIR/harvest/)"; exit 1; }
    mkbank || { r=$?; log "bank rebuild FAILED (see $LOGF)"; exit $r; }
  else
    log "WARNING: bank has $(nrows $B/$BANK.jsonl) rows < $MIN_ROWS even with shards 8-15"
  fi
fi

log "parquet $B/$BANK.jsonl -> $P"
x "distill_py python -m opse.bank.build_parquet --bank $B/$BANK.jsonl --name $DS >> $LOGF 2>&1" \
  || { log "build_parquet FAILED (see $LOGF)"; exit 1; }
[ $DRY = 1 ] || log "done: bank $(nrows $B/$BANK.raw.jsonl) -> $(nrows $B/$BANK.jsonl) rows (simple filters) -> $P"
exit 0
