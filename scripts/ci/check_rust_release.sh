#!/usr/bin/env bash
# Check that a released ESBMC verifies Rust with nothing but the toolchain that
# its own error message asks for: check_rust_release.sh <esbmc>
set -euo pipefail

esbmc=$(realpath "$1")
fixtures=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../regression/rust-frontend" && pwd)

expect() {
  local wanted=$1 fixture=$2 output
  shift 2
  output=$(cd "$fixtures/$fixture" && "$esbmc" main.rs "$@" 2>&1) || true
  if ! grep -q -- "$wanted" <<< "$output"; then
    printf '%s\n' "$output" "::error::$fixture $*: no '$wanted'"
    exit 1
  fi
  echo "$fixture $*: $wanted"
}

if [[ "$(uname -s)" == Linux ]]; then
  echo "glibc needed by the helper: $(objdump -T "$(dirname "$esbmc")/esbmc-rust-driver" |
    grep -o 'GLIBC_[0-9.]*' | sort -Vu | tail -1)"
fi

install='rustup toolchain install nightly-[0-9-]* --profile minimal'
expect "ERROR: .*$install" github_13430_pass
command=$(cd "$fixtures/github_13430_pass" && "$esbmc" main.rs 2>&1 | grep -o "$install") || true
$command

for solver in --bitwuzla --z3; do
  expect '^VERIFICATION SUCCESSFUL$' github_13430_pass "$solver"
  expect '^VERIFICATION FAILED$' github_13430_fail "$solver"
done
