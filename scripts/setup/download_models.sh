#!/bin/bash
# Download the models of configs/models.txt into $MODEL_DIR/<dir name> at the pinned revisions.
#   bash scripts/setup/download_models.sh        (needs huggingface-cli or hf; HF_TOKEN / HF_ENDPOINT if required)
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh" || exit 1
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
if ! command -v huggingface-cli >/dev/null && ! command -v hf >/dev/null; then eval "$GEN_ACTIVATE" >/dev/null 2>&1; fi
if command -v huggingface-cli >/dev/null; then CLI=(huggingface-cli download)
elif command -v hf >/dev/null; then CLI=(hf download)
else echo "no huggingface-cli / hf on PATH (pip install 'huggingface_hub[cli]')"; exit 1; fi
mkdir -p "$MODEL_DIR"
grep -v '^\s*#' "$OPSE_ROOT/configs/models.txt" | while read dir repo rev _; do
  [ -z "$dir" ] && continue
  echo "== $repo @ $rev -> $MODEL_DIR/$dir"
  "${CLI[@]}" "$repo" --revision "$rev" --local-dir "$MODEL_DIR/$dir" < /dev/null || { echo "FAILED: $repo"; exit 1; }
  [ -f "$MODEL_DIR/$dir/config.json" ] || { echo "no config.json in $MODEL_DIR/$dir"; exit 1; }
done
