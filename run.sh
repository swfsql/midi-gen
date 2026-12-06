#!/usr/bin/env bash

# The repo is the directory of this script.
PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

if [ -z "$1" ] || [ -z "$2" ]; then
  echo "usage: $0 <artifacts-dir> <corpus-dir>"; exit 1
fi
ARTIFACTS=$(realpath -m "$1")
CORPUS=$(realpath -m "$2")
[ -d "$CORPUS" ] || { echo "corpus dir not found: $CORPUS"; exit 1; }
BIN="$ARTIFACTS/midi-gen"

mkdir -p "$ARTIFACTS" || { echo "mkdir failed, stopping"; exit 1; }

cd "$PROJECT" || { echo "project dir not found: $PROJECT"; exit 1; }

# Pre-flight check (same features as the build, so it actually de-risks it; debug
# profile ⇒ fails faster than the release build would). Drop to a bare
# `cargo check` if you'd rather have a quicker, default-features sanity gate.
echo "cargo check…"
cargo check --features "backend-cuda,fusion" \
  || { echo "check failed, stopping"; exit 1; }

# Compile ONCE, then run a frozen copy from the artifacts dir so later relaunches
# reuse this exact binary (no recompile) and it's archived next to its output.

# echo "building debug binary…"
# cargo build --features "backend-cuda" \
#   || { echo "build failed, stopping"; exit 1; }

echo "building release binary…"
cargo build --release --features "backend-cuda" \
  || { echo "build failed, stopping"; exit 1; }

# echo "building release (fusion) binary…"
# cargo build --release --features "backend-cuda,fusion" \
#   || { echo "build failed, stopping"; exit 1; }
 
# echo "building release (fusion+autotune) binary…"
# cargo build --release --features "backend-cuda,fusion,dev-autotune" \
#   || { echo "build failed, stopping"; exit 1; }

cp -f target/release/midi-gen "$BIN" \
  || { echo "binary copy failed, stopping"; exit 1; }
cp -f cubecl.toml "$ARTIFACTS/cubecl.toml" \
  || { echo "cubecl.toml copy failed, stopping"; exit 1; }
echo "binary + cubecl.toml copied to $ARTIFACTS"

# Snapshot the exact code state the binary was built from (commit + clean/dirty +
# uncommitted diff) so runs can be compared and reproduced later.
{
  echo "date:     $(date -Is)"
  echo "branch:   $(git rev-parse --abbrev-ref HEAD)"
  echo "commit:   $(git rev-parse HEAD)"
  echo "subject:  $(git log -1 --format=%s)"
  if [ -n "$(git status --porcelain)" ]; then
    echo "worktree: DIRTY"
    echo
    git status --short
    echo
    git diff HEAD
  else
    echo "worktree: clean"
  fi
} > "$ARTIFACTS/git-status.txt" \
  || { echo "git snapshot failed, stopping"; exit 1; }
echo "git snapshot written to $ARTIFACTS/git-status.txt"

# Run from $ARTIFACTS so the binary finds its sibling cubecl.toml (max_streams=1,
# the VRAM-leak guard). $BIN, --artifacts-path and --corpus are absolute, so cwd is free.
cd "$ARTIFACTS" || { echo "artifacts dir not found: $ARTIFACTS"; exit 1; }

while true; do
  "$BIN" \
    --stage ar --training --artifacts-path "$ARTIFACTS" --corpus "$CORPUS" \
    || { echo "non-zero exit, stopping"; break; }
  [ -f "$ARTIFACTS/ar-COMPLETE" ] && { echo "complete"; break; }
  echo "graceful 2h finalize — relaunching"
done