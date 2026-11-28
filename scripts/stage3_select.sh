#!/bin/bash
# Stage 3: selection. Bank parquet -> teacher-student KL of every row on 4 student samples -> the 1600 rows with the
# SMALLEST KL -> $DATA_DIR/verl/$NAME/{train.parquet,rows.txt}. Runs on one machine without a scheduler; see "Cluster
# use" for spreading the GPU pass over 1-GPU jobs.
#
#   bash scripts/stage3_select.sh                     # full run on the local GPUs (48 shards; see below)
#   KL_TOKENS=all TAG=hN_full NAME=syn_hN_full bash scripts/stage3_select.sh   # KL over the full responses instead
#   STAGES=pick bash scripts/stage3_select.sh         # CPU only: (re-)pick from complete scores in $KL_DIR
#   DRY_RUN=1 bash scripts/stage3_select.sh           # print the stage decisions and commands, run nothing
#
# KL_TOKENS (default 512, the paper's L): each student sample is GENERATED for only its first KL_TOKENS tokens
# (vLLM max_tokens = KL_TOKENS) and its KL is the mean over those tokens; a sample ended by EOS earlier also counts if
# it has >= 2 tokens. The pass is therefore cheap. KL_TOKENS=0 (or "all"): full responses up to 16384 tokens, KL
# averaged over every response token; only finished samples count (a response cut at 16384 tokens does not).
#
# Stages (STAGES; default "kl pick"):
#   kl     python -m opse.select.score_kl --kl_tokens $KL_TOKENS over the 48 shards (--nshards 48, other flags at
#          their defaults, which fix the vLLM engine seed 1234 + shard, the per-request seeds and the generate batches,
#          so reruns batch identically). GPU slot g runs shards g, g+NG, g+2NG, ... one after the other (NG = number
#          of GPUs). Output $KL_DIR/shard<i>.jsonl.
#   pick   python -m opse.select.pick --write --name $NAME --kl_tokens $KL_TOKENS (log
#          $LOG_DIR/select/pick_$NAME.txt; scores of another KL_TOKENS in $KL_DIR are refused, exit 1). If
#          $DATA_DIR/verl/$NAME/rows.txt already exists and FORCE!=1 it is not overwritten: the pick is redone into a
#          temp dir and compared (prints REPRODUCED or DIFFERS; exit 1 when rows.txt differs).
# Every stage is resumable: a complete shard (every one of its rows has a parseable line scored with the same
# KL_TOKENS) is skipped, an incomplete one resumes row by row, a failed one is retried (RETRIES), and rerunning the
# same command continues. A shard file holding scores of another KL_TOKENS makes its shard fail: use a different KL_DIR
# (or TAG) per value. A rerun gives a statistically equivalent selection, not an identical one: vLLM is not
# batch-invariant.
#
# Env (all optional; paths from env.sh):
#   DATA        bank parquet          default $DATA_DIR/verl/syn_hN_i4/train.parquet
#   TAG         score dir tag         default hN
#   KL_DIR      KL scores             default $OUT_DIR/filt/score_kl_$TAG
#   KL_TOKENS   tokens generated and scored per student sample (512); 0 or "all" = full responses up to 16384 tokens
#   NAME        output dataset        default syn_hN -> $DATA_DIR/verl/$NAME/{train.parquet,rows.txt}
#   GPUS        GPU ids, comma or space list  default $CUDA_VISIBLE_DEVICES, else every GPU nvidia-smi lists
#   SHARDS      shard ids this invocation runs (default 0..47)
#   RETRIES     attempts per shard per invocation (2)
#   PORT_BASE   VLLM_PORT = PORT_BASE + 50*slot (default 35000 + 50*(PID % 500), so concurrent invocations on one host
#               rarely meet; set distinct values to rule it out)
#   NSH         number of shards (48; keep it: the engine seeds and the batching depend on it)
#   FORCE=1     overwrite an existing $DATA_DIR/verl/$NAME
#
# Cluster use (each shard is an independent, resumable command; any scheduler):
#   for i in $(seq 0 47); do
#     <submit 1 GPU> "SHARDS=$i STAGES=kl PORT_BASE=$((35000 + 50*i)) bash $OPSE_ROOT/scripts/stage3_select.sh"
#   done
#   STAGES=pick bash scripts/stage3_select.sh                            # CPU, seconds, after all 48 finished
# Several shards per job work too (SHARDS="0 8 16"), and runners on several nodes may share the output dir: a shard is
# claimed with mkdir $KL_DIR/locks/<i> (owner "host pid"). A claim whose process died on this host is taken over; a
# claim from another host is respected (remove $KL_DIR/locks/<i> by hand if that host died). A shard skipped because a
# live runner holds it is not done, so the invocation exits 1 (rerun later).
# Time: with KL_TOKENS=512 a shard generates at most 512 tokens per sample, a small fraction of a full response
# (an estimate of minutes per shard on one A100, not measured). KL_TOKENS=0 takes ~0.8 h per shard on one A100 for the
# hN bank, ~6 h over 8 GPUs.
# Exit: 0 = the requested stages are done; 1 = a shard failed or is held by another runner, the KL scores are not
# complete yet, the scores in KL_DIR were made with another KL_TOKENS (pick refuses them), or the pick DIFFERS (rerun
# to resume); 2 = environment not available or bad KL_TOKENS.
# Environment: the distillation env (DISTILL_ACTIVATE: vllm, torch, transformers, pandas, pyarrow), PYTHONPATH =
# $OPSE_ROOT:$VERL_DISTILL. Logs: $LOG_DIR/select/stage3_<host>.log (progress), $KL_DIR/logs/shard<i>.log (per
# shard).
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/env.sh" || exit 2
source "$OPSE_ROOT/scripts/lib/common.sh" || exit 2       # lock_take
set -o pipefail

DRY=${DRY_RUN:-0}
NSH=${NSH:-48}
TAG=${TAG:-hN}
NAME=${NAME:-syn_hN}
DATA=${DATA:-$DATA_DIR/verl/syn_hN_i4/train.parquet}
K=${KL_TOKENS:-512}                   # "all" = 0 = full responses
[ "$K" = all ] && K=0
[[ "$K" =~ ^[0-9]{1,6}$ ]] && K=$((10#$K)) && [ "$K" != 1 ] \
  || { echo "KL_TOKENS must be 0, all or an integer >= 2 (got '${KL_TOKENS}')" >&2; exit 2; }
KL_DIR=${KL_DIR:-$OUT_DIR/filt/score_kl_$TAG}
STAGES=${STAGES:-kl pick}
SHARDS=${SHARDS:-$(seq -s ' ' 0 $((NSH - 1)))}
RETRIES=${RETRIES:-2}
PORT_BASE=${PORT_BASE:-$((35000 + ($$ % 500) * 50))}
L=$LOG_DIR/select
if [ "$DRY" = 1 ]; then
  log() { echo "[stage3 $NAME] $*"; }
else
  mkdir -p "$L"
  LOG=$L/stage3_$(hostname -s).log
  log() { echo "$(date -u +%m-%d_%H:%M) [stage3 $NAME] $*" | tee -a "$LOG"; }
fi

# distillation env: the venv's bin, then its base interpreter's bin (ray, nvcc); CUDA_HOME from that base when it ships
# nvcc (DISTILL_CUDA_HOME overrides); offline HF; per-job caches under RUNTIME_CACHE
eval "$DISTILL_ACTIVATE" || { echo "DISTILL_ACTIVATE failed: $DISTILL_ACTIVATE" >&2; exit 2; }
DISTILL_BASE=$(python -c 'import sys; print(sys.base_prefix)') || exit 2
export PATH=${VIRTUAL_ENV:+$VIRTUAL_ENV/bin:}$DISTILL_BASE/bin:$PATH
if [ -n "${DISTILL_CUDA_HOME:-}" ]; then export CUDA_HOME=$DISTILL_CUDA_HOME
elif [ -x "$DISTILL_BASE/bin/nvcc" ]; then export CUDA_HOME=$DISTILL_BASE; fi
[ -n "${CUDA_HOME:-}" ] && export LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export XDG_CACHE_HOME=$RUNTIME_CACHE
export PYTHONPATH=$OPSE_ROOT:$VERL_DISTILL

if [ -f "$DATA" ]; then
  NROW=$(python -c "import pyarrow.parquet as pq, sys; print(pq.ParquetFile(sys.argv[1]).metadata.num_rows)" "$DATA") || exit 1
elif [ "$DRY" = 1 ]; then
  NROW=-1; log "bank parquet not found: $DATA (stage 2 writes it); every shard is listed as to do"
else
  log "bank parquet not found: $DATA (run scripts/stage2_bank.sh)"; exit 1
fi
if [ "$K" = 0 ]; then KMODE="full responses up to 16384 tokens, finished samples only"
else KMODE="each student sample generated for only $K tokens"; fi
case " $STAGES " in *" kl "*) KINFO=" | kl_tokens $K ($KMODE)" ;; *) KINFO="" ;; esac
log "stages: $STAGES | bank $DATA ($([ "$NROW" -ge 0 ] && echo "$NROW rows" || echo "not written yet")) | scores $KL_DIR$KINFO"

# complete K DIR i [i ...]: every row of each shard has a parseable line in DIR/shard<i>.jsonl (cut lines do not count)
# scored with kl_tokens K; K "-" accepts any value. No bank yet (NROW -1): never.
complete() {
  python - "$NROW" "$NSH" "$@" <<'EOF'
import json, sys
nrow, nsh, k, d = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
if nrow < 0:
    sys.exit(1)
for i in map(int, sys.argv[5:]):
    got = set()
    try:
        for l in open(f"{d}/shard{i}.jsonl"):
            try:
                r = json.loads(l)
                if k == "-" or r.get("kl_tokens") == int(k):
                    got.add(r["row"])
            except Exception:
                pass
    except FileNotFoundError:
        pass
    if not set(range(i, nrow, nsh)) <= got:
        sys.exit(1)
EOF
}
missing() { local k=$1 d=$2 i out=""; for i in $(seq 0 $((NSH - 1))); do complete "$k" "$d" "$i" || out="$out $i"; done; echo $out; }

claim() {     # claim DIR i: mkdir lock, owner "host pid"; a gone owner is taken over (scripts/lib/common.sh)
  mkdir -p "$1/locks"
  lock_take "$1/locks/$2" $BASHPID
}

# worker DIR SLOT GPU SHARD...: one GPU, its shards one after the other
worker() {
  local d=$1 slot=$2 gpu=$3; shift 3
  local cache=${TMPDIR:-/tmp}/opse_select_$$_g$slot child="" i="" own="" try rc=0
  # own = the shard whose claim this worker holds (never remove another runner's claim)
  trap '[ -n "$child" ] && kill "$child" 2>/dev/null && wait "$child"; [ -n "$own" ] && rm -rf "$d/locks/$own"; rm -rf "$cache"; exit 143' TERM INT
  for i in "$@"; do
    complete "$K" "$d" "$i" && continue
    # held by a live runner: not done here, so this worker (and the invocation) fails and the caller retries later
    claim "$d" "$i" || { log "shard $i of $(basename "$d") is claimed by another runner ($(cat "$d/locks/$i/owner" 2>/dev/null)), skipped (not done)"; rc=1; continue; }
    own=$i
    for try in $(seq 1 "$RETRIES"); do
      log "KL shard $i on GPU $gpu (attempt $try)"
      # private vLLM / inductor caches per GPU slot: concurrent compiles must not share a cache dir
      CUDA_VISIBLE_DEVICES=$gpu VLLM_PORT=$((PORT_BASE + slot * 50)) \
        VLLM_CACHE_ROOT=$cache/vllm TORCHINDUCTOR_CACHE_DIR=$cache/inductor \
        python -m opse.select.score_kl --data "$DATA" --shard "$i" --nshards "$NSH" --kl_tokens "$K" \
        --out "$d" >> "$d/logs/shard$i.log" 2>&1 &
      child=$!; wait $child; child=""
      complete "$K" "$d" "$i" && break
      log "shard $i attempt $try failed (see $d/logs/shard$i.log)"
    done
    complete "$K" "$d" "$i" || rc=1
    rm -rf "$d/locks/$i" "$cache"; own=""
  done
  return $rc
}

gpu_pass() {  # gpu_pass DIR
  local d=$1 g slot j pids=() rc=0 todo=() i
  for i in $SHARDS; do complete "$K" "$d" "$i" || todo+=("$i"); done
  if [ ${#todo[@]} = 0 ]; then log "KL: shards [$SHARDS] already complete"; return 0; fi
  local gl=${GPUS:-${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr '\n' ' ')}}
  read -r -a G <<< "${gl//,/ }"
  if [ "$DRY" = 1 ]; then
    [ ${#G[@]} -gt 0 ] || G=(0)
    log "KL: ${#todo[@]} shard(s) to run on GPUs ${G[*]} -> $d ($KMODE; vLLM max_tokens" \
      "$([ "$K" = 0 ] && echo 16384 || echo "$K"))"
    for j in "${!todo[@]}"; do
      echo "    + [GPU ${G[$((j % ${#G[@]}))]}] python -m opse.select.score_kl --data $DATA --shard ${todo[$j]}" \
        "--nshards $NSH --kl_tokens $K --out $d"
    done
    return 0
  fi
  [ ${#G[@]} -gt 0 ] || { log "no GPU found (set GPUS)"; return 1; }
  [ -f "$BASE_MODEL/config.json" ] || { log "BASE_MODEL not found: $BASE_MODEL"; return 1; }
  mkdir -p "$d/logs"
  log "KL: ${#todo[@]} shard(s) to run on GPUs ${G[*]} -> $d ($KMODE)"
  trap 'kill "${pids[@]}" 2>/dev/null; wait; exit 130' INT TERM
  for slot in "${!G[@]}"; do
    local mine=()
    for j in "${!todo[@]}"; do [ $((j % ${#G[@]})) = "$slot" ] && mine+=("${todo[$j]}"); done
    [ ${#mine[@]} -gt 0 ] && { worker "$d" "$slot" "${G[$slot]}" "${mine[@]}" & pids+=($!); }
  done
  for j in "${pids[@]}"; do wait "$j" || rc=1; done
  trap - INT TERM
  return $rc
}

PICK=(python -m opse.select.pick --data "$DATA" --kl "$KL_DIR" --name "$NAME" --kl_tokens "$K" --write)
for st in $STAGES; do
  case $st in
    kl)
      gpu_pass "$KL_DIR" \
        || { log "KL pass: some shards failed or are held by another runner; rerun to resume"; exit 1; } ;;
    pick)
      dst=$DATA_DIR/verl/$NAME
      if [ "$DRY" = 1 ]; then echo "    + ${PICK[*]} (data_dir $DATA_DIR; compare-only if $dst/rows.txt exists)"; continue; fi
      # complete with any kl_tokens value here; pick refuses a mix and a value other than $K (logged from its last line)
      m=$(missing - "$KL_DIR"); [ -z "$m" ] || { log "KL shards not complete yet:$m"; exit 1; }
      if [ -f "$dst/rows.txt" ] && [ "${FORCE:-0}" != 1 ]; then
        tmp=$(mktemp -d); log "$dst exists: re-picking into a temp dir to compare (FORCE=1 overwrites)"
        "${PICK[@]}" --data_dir "$tmp" > "$L/pick_${NAME}.check.txt" 2>&1 \
          || { log "pick failed: $(tail -n 1 "$L/pick_${NAME}.check.txt") (see $L/pick_${NAME}.check.txt)"; rm -rf "$tmp"
               exit 1; }
        grep -E '^(scored rows|kept)' "$L/pick_${NAME}.check.txt" | while read -r l; do log "$l"; done
        if cmp -s "$tmp/verl/$NAME/rows.txt" "$dst/rows.txt"; then
          rc=0; log "REPRODUCED: same $(wc -l < "$dst/rows.txt") rows as $dst/rows.txt"
          if cmp -s "$tmp/verl/$NAME/train.parquet" "$dst/train.parquet"; then log "train.parquet byte-identical"
          else log "note: train.parquet bytes differ (same rows; pandas / pyarrow versions change the file metadata)"; fi
        else
          rc=1; log "DIFFERS from $dst/rows.txt: $(comm -12 <(sort "$tmp/verl/$NAME/rows.txt") <(sort "$dst/rows.txt") | wc -l) rows in common"
        fi
        rm -rf "$tmp"; [ $rc = 0 ] || exit 1
      else
        log "pick -> $dst"
        "${PICK[@]}" --data_dir "$DATA_DIR" > "$L/pick_$NAME.txt" 2>&1 \
          || { log "pick failed: $(tail -n 1 "$L/pick_$NAME.txt") (see $L/pick_$NAME.txt)"; exit 1; }
        grep -E '^(scored rows|kept)' "$L/pick_$NAME.txt" | while read -r l; do log "$l"; done
      fi ;;
    *) log "unknown stage $st (kl pick)"; exit 1 ;;
  esac
done
log "done: $STAGES"
