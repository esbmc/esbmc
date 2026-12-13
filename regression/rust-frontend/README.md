# Experimental Rust frontend regressions

This experimental frontend supports standalone Rust 2021 files on native
Linux x86_64. It links the pinned Rust compiler as a shared library and passes
typed MIR to C++ over a C ABI. The frontend lowers that MIR to IREP2 function
bodies for shared GOTO conversion. It is off by default and runs from the build
tree only. An unrecoverable compiler abort also terminates ESBMC.
Cargo projects, user-defined calls, arrays, references, unsafe code, and
formatted panic messages are not supported by this first slice.

Install the toolchain yourself, then add these options to a normal ESBMC build:

```sh
rustup toolchain install nightly-2026-05-01 --profile minimal -c rustc-dev -c llvm-tools
cmake -S . -B build -G Ninja -DENABLE_RUST_FRONTEND=ON \
  -DRUSTC="$(rustup which --toolchain nightly-2026-05-01 rustc)" \
  -DENABLE_BITWUZLA=ON -DENABLE_Z3=ON
cmake --build build
```

With the frontend enabled, the fixtures are registered with CTest on Linux.
From the repository root:

```sh
ctest --test-dir build -R '^regression/rust-frontend/' --output-on-failure
```

To run each fixture with both solvers:

```sh
ESBMC="$PWD/build/src/esbmc/esbmc"
export LOG_DIR="$(mktemp -d)"
for solver in bitwuzla z3; do
  for descriptor in regression/rust-frontend/*/test.desc; do
    name=$(basename "$(dirname "$descriptor")")
    python3 regression/testing_tool.py --tool="\"$ESBMC\" --$solver" \
      --regression=rust-frontend --file="$name" --modes CORE --timeout 45 || exit 1
  done
  grep -A 20 '^\[Counterexample\]' "$LOG_DIR/rust-frontend_symbolic_sum_fail"
done
```

The runner checks each `test.desc` and saves output under `LOG_DIR`. After each
solver run, inspect `rust-frontend_symbolic_sum_fail`: the concrete values for
`x` and `y` must sum to 42; no particular pair is required. The tuple must be
rejected by the frontend, malformed source must produce a compiler diagnostic
without a verification verdict, and the successful loop must report an
inductive-step solution rather than finish unwinding.

The normal Rust parse lifecycle rejects incompatible verification options,
including integer/real encoding, depth limits, disabled assertions or unwinding
assertions, partial loops, isolated k-induction phases and witness validation.
Mixed-language inputs are not supported. The shared driver
handles `--preprocess` before language selection: it invokes the C preprocessor
when the old frontend is enabled and otherwise emits no preprocessed source.
Neither result is a Rust verification. It also launches `--k-induction-parallel`
workers before language selection; each worker reaches the Rust option guard
and is rejected. Neither mode establishes a Rust proof.

For example, check the guards without interpreting an error as a proof:

```sh
for flag in --ir --ir-ieee --no-assertions --no-unwinding-assertions \
            --partial-loops --base-case --forward-condition --inductive-step; do
  if "$ESBMC" regression/rust-frontend/unsupported_tuple/main.rs "$flag" --z3 \
      > "$LOG_DIR/rust-flag.log" 2>&1; then
    echo "Unexpected success for $flag"; exit 1
  fi
  grep -F "Rust does not support" "$LOG_DIR/rust-flag.log" || exit 1
done
```
