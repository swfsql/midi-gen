#!/usr/bin/env bash
# usage: kaggle/kpush.sh [budget-hours]   (default 10.5)
# Pushes kaggle/kqueue.txt to private Kaggle GPU kernel swfsql/rs-music-runner.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ws=$(dirname "$here")
owner=$(tr -d '\n' < "$here/owner.txt")
kernel=$owner/rs-music-runner
corpus_ds=$owner/rs-midi-corpus
budget=$(python3 -c "print(round(${1:-10.5} * 3600))")

status=$("$here/kg.sh" kernels status "$kernel" 2>&1 || true)
case "$status" in
  *QUEUED*|*RUNNING*|*queued*|*running*) echo "busy: $status"; exit 1 ;;
esac

lines=$(grep -v '^#' "$here/kqueue.txt" | grep -v '^[[:space:]]*$' || true)
[ -n "$lines" ] || { echo "kqueue.txt has no lines"; exit 1; }
[ -x "$ws/bin/midi-gen" ] || { echo "missing $ws/bin/midi-gen (build CUDA release binary first)"; exit 1; }

ts=$(date +%Y%m%d-%H%M%S)
pay=/tmp/rs-kaggle-push-$ts
mkdir -p "$pay/ws/bin" "$pay/ws/runs" "$pay/data" "$pay/kernel"
cp "$ws/bin/midi-gen" "$pay/ws/bin/"
cp "$ws/cubecl.toml" "$pay/ws/"
cp "$ws"/*.sh "$ws"/*.py "$pay/ws/"
cp -r "$ws/cfg" "$pay/ws/"
printf '%s\n' "$lines" > "$pay/ws/kqueue.txt"
echo "$budget" > "$pay/ws/kaggle-budget.txt"

tar czf "$pay/data/payload.tgz.bin" -C "$pay/ws" .
echo "$ts" > "$pay/data/batch-$ts.txt"
payset=$owner/rs-pay-$ts
cat > "$pay/data/dataset-metadata.json" <<EOF
{"title": "rs-pay-$ts", "id": "$payset", "licenses": [{"name": "CC0-1.0"}]}
EOF
echo "payload: $(du -h "$pay/data/payload.tgz.bin" | cut -f1)"
"$here/kg.sh" datasets create -p "$pay/data"
live=
for _ in $(seq 120); do
  s=$("$here/kg.sh" datasets status "$payset" 2>&1 || true)
  if [ "$s" = ready ] && "$here/kg.sh" datasets files "$payset" 2>/dev/null | grep -q "batch-$ts.txt"; then
    live=1
    break
  fi
  sleep 5
done
[ -n "$live" ] || { echo "payload dataset $payset not live: $s"; exit 1; }

sed "s/^EXPECTED_BATCH = None$/EXPECTED_BATCH = \"$ts\"/" "$here/runner.py" > "$pay/kernel/runner.py"
grep -q "^EXPECTED_BATCH = \"$ts\"$" "$pay/kernel/runner.py" || { echo "runner.py missing EXPECTED_BATCH"; exit 1; }
cat > "$pay/kernel/kernel-metadata.json" <<EOF
{"id": "$kernel", "title": "rs-music-runner", "code_file": "runner.py",
 "language": "python", "kernel_type": "script", "is_private": true,
 "enable_gpu": true, "enable_tpu": false, "enable_internet": false,
 "dataset_sources": ["$corpus_ds", "$payset"],
 "competition_sources": [], "kernel_sources": [], "model_sources": []}
EOF

out=$("$here/kg.sh" kernels push -p "$pay/kernel" -t 43200 2>&1 || true)
echo "$out"
if ! grep -q "successfully pushed" <<< "$out" && grep -q "404" <<< "$out" && grep -q "SaveKernel" <<< "$out"; then
  echo "SaveKernel 404: trying REST fallback (push_rest.py)"
  out=$("$here/kg.sh" --exec python3 -I "$here/push_rest.py" "$pay/kernel" 43200 2>&1 || true)
  echo "$out"
fi
grep -q "successfully pushed" <<< "$out" || { echo "kernel push refused: batch $ts not pushed"; exit 1; }
{ echo "== $ts $pay"; printf '%s\n' "$lines"; } >> "$here/kbatches.txt"
: > "$here/kqueue.txt"
echo "pushed batch $ts ($(wc -l <<< "$lines") lines)"
