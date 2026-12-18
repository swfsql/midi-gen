#!/usr/bin/env bash
# usage: kaggle/kg.sh <kaggle CLI args>
#        kaggle/kg.sh --exec <command> [args]
# Uses the Kaggle token at /shared/projects/burn-mamba/.kaggle/access_token by path only.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
token_file="/shared/projects/burn-mamba/.kaggle/access_token"
[ -f "$token_file" ] || { echo "missing kaggle token file"; exit 1; }
KAGGLE_API_TOKEN=$(tr -d '\n' < "$token_file")
owner=unknown
[ -f "$here/owner.txt" ] && owner=$(tr -d '\n' < "$here/owner.txt")
export KAGGLE_API_TOKEN KAGGLE_USERNAME=$owner KAGGLE_KEY=unused
if [ "${1-}" = --exec ]; then
  shift
  exec "$@"
fi
exec kaggle "$@"
