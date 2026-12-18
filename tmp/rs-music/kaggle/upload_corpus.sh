#!/usr/bin/env bash
# Upload /shared/data/runescape/*.mid once as private Kaggle dataset swfsql/rs-midi-corpus.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
owner=$(tr -d '\n' < "$here/owner.txt")
ds="$owner/rs-midi-corpus"
stage="/tmp/rs-midi-corpus-upload"
rm -rf "$stage"
mkdir -p "$stage"
(cd /shared/data/runescape && tar czf "$stage/runescape-mids.tgz" *.mid)
cat > "$stage/dataset-metadata.json" <<EOF
{"title": "rs-midi-corpus", "id": "$ds", "licenses": [{"name": "CC0-1.0"}]}
EOF
echo "Packed corpus: $(du -h "$stage/runescape-mids.tgz" | cut -f1)"
status=$("$here/kg.sh" datasets status "$ds" 2>&1 || true)
if [ "$status" = "ready" ]; then
  echo "Dataset $ds already exists and is ready."
else
  "$here/kg.sh" datasets create -p "$stage"
  for _ in $(seq 60); do
    s=$("$here/kg.sh" datasets status "$ds" 2>&1 || true)
    if [ "$s" = "ready" ]; then
      echo "Dataset $ds is ready."
      break
    fi
    sleep 5
  done
fi
