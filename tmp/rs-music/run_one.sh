#!/usr/bin/env bash
# Run one SliceAr training job inside tmp/rs-music/runs/<run_name>.
# usage: ./run_one.sh <run_name> <cfg_name> [corpus_dir] [src_run]
set -euo pipefail
ws=$(cd "$(dirname "$0")" && pwd)
run=$1
cfg=$2
corpus=${3:-/shared/data/runescape}
src=${4:-}

dir="$ws/runs/$run"
mkdir -p "$dir"
if [ -n "$src" ]; then
  [ -d "$ws/runs/$src" ] || { echo "missing source run: runs/$src"; exit 1; }
  for f in ar-model.bpk ar-optim.bpk ar-training_state.json; do
    [ -f "$ws/runs/$src/$f" ] && cp -f "$ws/runs/$src/$f" "$dir/$f"
  done
  # Copy newest history pair so train_harness::resume finds step/epoch
  latest_m=$(ls -1t "$ws/runs/$src"/ar-model-e*.bpk 2>/dev/null | head -n 1 || true)
  if [ -n "$latest_m" ]; then
    base=$(basename "$latest_m")
    cp -f "$latest_m" "$dir/$base"
    opt_name="${base/ar-model-/ar-optim-}"
    [ -f "$ws/runs/$src/$opt_name" ] && cp -f "$ws/runs/$src/$opt_name" "$dir/$opt_name"
  fi
fi

cp -f "$ws/cubecl.toml" "$dir/cubecl.toml"
cd "$dir"
"$ws/bin/midi-gen" \
  --stage ar --training \
  --artifacts-path "$dir" \
  --corpus "$corpus" \
  -m "$ws/cfg/$cfg/model_config.json" \
  -c "$ws/cfg/$cfg/training_config.json" \
  >> "$dir/stdout.log" 2>&1
