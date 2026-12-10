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

# Run a debug check before the release build so errors fail fast.
# Includes fusion to catch feature-gated errors too.
echo "cargo check…"
cargo check --features "backend-cuda,fusion" \
  || { echo "check failed, stopping"; exit 1; }

# Build once, then run the copied binary from the artifacts directory.
# Relaunches reuse this archived binary without a rebuild.
echo "building release binary…"
cargo build --release --features "backend-cuda" \
  || { echo "build failed, stopping"; exit 1; }

# Optional release feature sets:
# cargo build --release --features "backend-cuda,fusion" \
#   || { echo "build failed, stopping"; exit 1; }
#
# cargo build --release --features "backend-cuda,fusion,dev-autotune" \
#   || { echo "build failed, stopping"; exit 1; }

cp -f target/release/midi-gen "$BIN" \
  || { echo "binary copy failed, stopping"; exit 1; }
cp -f cubecl.toml "$ARTIFACTS/cubecl.toml" \
  || { echo "cubecl.toml copy failed, stopping"; exit 1; }
echo "binary + cubecl.toml copied to $ARTIFACTS"

# Save the git commit and working-tree diff next to the artifacts.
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

# Run from $ARTIFACTS so the binary reads its sibling cubecl.toml
# (max_streams = 1 prevents a VRAM leak).
cd "$ARTIFACTS" || { echo "artifacts dir not found: $ARTIFACTS"; exit 1; }

while true; do
  "$BIN" \
    --stage ar --training --artifacts-path "$ARTIFACTS" --corpus "$CORPUS" \
    || { echo "non-zero exit, stopping"; break; }
  [ -f "$ARTIFACTS/ar-COMPLETE" ] && { echo "complete"; break; }
  echo "graceful 2h finalize — relaunching"
done
