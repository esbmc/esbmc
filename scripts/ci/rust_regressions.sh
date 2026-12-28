#!/usr/bin/env bash
# Run every Rust fixture under Bitwuzla and Z3: rust_regressions.sh <esbmc>
set -uo pipefail

esbmc=$(realpath "$1")
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

check() {
  local name status=0 output limit=120
  # A fixture pinned to Bitwuzla has run in the first pass.
  [[ $1 == *--z3 ]] && grep -q -- --bitwuzla "$2" && return
  grep -q "^THOROUGH" "$2" && limit=300
  name=$(basename "$(dirname "$2")")
  output=$(python3 regression/testing_tool.py --tool="$1" \
    --regression=rust-frontend --file="$name" \
    --modes CORE KNOWNBUG THOROUGH --timeout "$limit" 2>&1) || status=1
  (( status == 0 )) || output+=$'\n'"::error::$name failed with $1"
  printf '%s\n' "$output"
  return "$status"
}
export -f check

status=0
# Bitwuzla is the default solver; an explicit --bitwuzla would reject
# --ir before the Rust option guard runs.
for tool in "$esbmc" "$esbmc --z3"; do
  printf '%s\n' regression/rust-frontend/*/test.desc |
    xargs -P "$(nproc)" -I{} bash -c 'check "$@"' _ "$tool" {} || status=1
done
exit $status
