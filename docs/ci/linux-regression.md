# Linux PR regression CI

The Linux tests of the PR workflow (`.github/workflows/ci-pull-request.yml`)
run as:

```
Linux / Build ESBMC (llvm-22 DebugOpt) ─► 9 regression executors ─┐
Linux / CPython regression check ─────────────────────────────┼─► Linux / Regression summary
Style and CI helper checks ───────────────────────────────────┘
```

- `linux-build` and `cpython-check` start together.
- The module jobs (`linux-regression`) depend only on `linux-build` and run
  the regression from its bundle, without rebuilding or waiting for CPython.
- The producer uploads the bundle before running its non-regression tests.
  Only that test step uses `continue-on-error`: its report is judged by the
  summary, so a test failure does not suppress the module jobs. Build,
  planning and bundle failures still block them.
- `Linux / Regression summary` always runs and is the required check of the Linux
  tests. It fails unless the build, the CPython check, `checks` and every
  module job succeeded, and every report holds the producer's plan and bundle
  with no problem. `checks` runs the partition, bundle, gate, harness-skip
  and timing-report tests and the style checks independently of the build, so a
  style failure fails the summary too; its complexity report is advisory.

This replaces the `static llvm-22 DebugOpt` jobs for rest, Python, NumPy
and other Python suites with one shared build.
The native C/C++ and tool regressions are also split into four executors.

## Skipped jobs

`changes` passes the PR's changed paths to `scripts/ci/ci_changes.py`. A PR
that only touches documentation skips the build, the regression, CPython,
Rust, coverage and summary jobs; GitHub counts a skipped required check as
passed. The Rust job is also skipped when no changed path can alter its
result. A path the script does not know runs every job.

When only Python code changed (`src/python-frontend/`, `unit/python-frontend/`
and the Python regression suites), the plan's scope is `python`: native tests
with no Python file in their directory are left out, and the rest run in
`native-1` alone. A small C/C++ sample (`PYTHON_SCOPE_SAMPLE`) stays, because the
Python frontend also runs code during C/C++ verification. The summary derives
the expected reports from the same scope. Such a run cannot refresh the native
timing profile.

When only the Rust frontend changed (`src/rust-frontend/` and
`regression/rust-frontend/`), the Rust job is the only build and test job that
runs, since no other builds that frontend. The summary then requires the Rust job, `changes` and
`checks` instead of the build and its reports.

## What runs where

The PR baseline is `ctest -LE python-intensive` after `cmake
-DESBMC_REGRESS_TIMEOUT=120 build`, which keeps the 120s budget, the 2x/3x
exceptions in `regression/CMakeLists.txt` and the 30s CTest grace.
`linux_tests.py plan` refuses a build tree whose CMake cache holds another
`ESBMC_REGRESS_TIMEOUT` (`REGRESS_TIMEOUT` in `scripts/ci/ci_selection.py`),
so the budget cannot be lost by dropping the reconfigure. Tests without the
`regression` label keep their own CTest timeout, as in the job this replaces.

| Executor | CTest selection |
|---|---|
| `producer` (in `linux-build`) | `-LE '^(regression)$'`: unit tests and other tests without the `regression` label |
| `numpy` | `-L '^(numpy/)$'` |
| `python-1`, `python-2`, `python-3` | `-L '^(python/)$'`, `-I i,,3` |
| `python-benchmarks` | quixbugs, humaneval, mopsa, consensus, ai-generated-code, python-coverage, python-contracts, typeevalpy |
| `native-1..4` | all remaining `regression` tests, including every `esbmc-cpp*` suite and tools |

Every module also excludes `python-intensive/`. The modules and their shard
counts live in `MODULES` and `NATIVE_SHARD_COUNT` in `scripts/ci/ci_selection.py`; Python has three
shards, NumPy one, and the native remainder four. Native tests use a
deterministic longest-processing-time (LPT) plan using
`scripts/ci/native-timing-profile.json`. The producer explicitly selects this
profile through `NATIVE_TIMING_PROFILE`; local planning uses the same default.
A missing or invalid configured profile is an error. `plan --bootstrap` is an
explicit local option for unit weights and identifies that mode in the plan.
The PR workflow uses measured weights.

Positive durations below one second keep their measured values. A new,
renamed, previously skipped or zero-duration test uses the maximum measured
duration under its test-name parent, or the global maximum if that parent has
no positive measurement. Removed tests never enter the current inventory.
The plan records the source, predicted per-shard sums and fallback counts.
These sums estimate work; they are not predicted CTest wall times of the parallel runs.
`linux_tests.py plan` asks CTest for each selection and fails unless the
producer and the shards cover the baseline exactly once; it also fails on a
test with `DEPENDS`, `FIXTURES_*`, `RESOURCE_LOCK`, `RUN_SERIAL` or `PROCESSORS`,
which striping ignores. `RESOURCE_GROUPS` supports the existing single
`mem:1` through `mem:8` requests from `regression/MEMORY_COST`; other requests
are rejected. Several `-LE` options are ANDed by CTest, which is why
each exclusion is one anchored regex.

Native planning writes one exact test-name list per shard under
`build/ci-shards/`. CTest 3.31 uses `--tests-from-file`; older local CTest
versions use an escaped exact-name regex. In both cases the restored inventory
is compared with the producer's names, commands, labels, environment and
budgets. The list files are included in the bundle.
Raw list contents are validated before packaging and before either selection
path: empty, duplicate, unknown or missing names fail even if CTest would
deduplicate or ignore them.

Each executor supplies CTest with a memory resource specification using
available GiB minus one GiB per parallel slot, with a floor of eight GiB,
as in the previous Linux jobs. Resource requirements travel in the plan and
are checked again after restore. The producer also preserves per-test
address-space limits: 6144 MiB for `python`, 4096 MiB for `numpy`, `quixbugs`,
`humaneval` and `typeevalpy`, and 8192 MiB otherwise. These are configured
with `ESBMC_REGRESS_MEMORY_LIMIT_<suite>` and remain unchanged for the 2x/3x
timeout tiers. Other workflow callers keep the global memory-limit default.

CTest's `-I i,,k` does not select nothing when a module has fewer than `k`
tests: it repeats tests of another shard. The partition check rejects that.

## The bundle

`linux_tests.py bundle` packs, relative to the workspace:

- every `CTestTestfile.cmake` and the files they include, Catch2 discovery
  files among them;
- the executables the shard commands name inside the build tree, and the
  shared libraries of the build tree they load;
- `ci-bundle/`: metadata (checkout SHA, run, attempt, CTest version, image,
  plan digest, workspace path).

Unit-test executables stay out: their tests run on the producer. CTest records
absolute paths, so `linux_tests.py restore` refuses a bundle built in another
workspace path, a digest other than the producer's, sources checked out at
another commit than the bundle's, member paths that leave the workspace, a
tool that is not executable, and a library `ldd` cannot resolve. `pr-bundle`
needs `ubuntu-24.04`, the runner the shards use.

Before running, `linux_tests.py preflight` checks the plan digest, that the
restored tree selects exactly the planned tests with the same commands,
labels, environment and budgets, and that the harness's dynamic capabilities
(`host_cxx_headers`, `mfp8`, ...) and `z3` on `PATH` match the producer. A
mismatch fails the shard; it never becomes a new skip.

`scripts/ci/linux-runtime.sh` installs what a shard runner needs (Z3, JDK,
multilib, the Python packages); `scripts/build.sh` takes its Python packages
from the same script.

The reusable build adds two inputs: `linux-test-layout` (default `legacy`)
and `check-python-regressions` (default `true`). Other callers keep running
their tests and CPython check in the build job unless they opt in.

## Results and the summary

Each executor runs `ctest --no-tests=error --output-junit` (`-j3` in the shards, `-j2` in the producer) under
`linux_tests.py run`, which samples the job's cgroup memory once a second and
writes `report.json` into the artifact `linux-result-<executor>-<attempt>`.
The same artifact retains the resource specification, selected inventory,
JUnit and per-test `timing.json`, produced by `regression_timing_report.py`
even when tests fail. Timing summaries appear in each executor's job summary.
A run passes only when:

- CTest exited 0;
- every selected test has exactly one JUnit case, and no other case exists;
- each case passed, or was skipped with `SKIP_RETURN_CODE=10` for a reason
  the harness gives: a mode outside `--modes`, or a `REQUIRES` capability
  absent from the build's static set or the producer's probes.

A failure, a `Timeout`, a "Not Run" (missing executable), a repeated name or a
truncated file fails it. The JUnit counters are not used: CTest counts a
missing executable as skipped.

`Linux / Regression summary` fails unless the build, the CPython check,
`checks` and every module job succeeded, the producer published its plan and bundle digests,
and the latest report of the producer and of
every shard carries the producer's plan digest and bundle digest with no
problem. A successful `linux-build` is not proof that producer tests passed:
the summary rejects their failed, missing or incomplete report. CPython
remains mandatory in the summary, but its failure no longer hides regression
results. Re-running a failed shard reuses the producer's bundle and publishes
a new attempt; the latest artifact counts even if it has no report. Producer
reports also carry the current bundle digest, so rebuilding cannot reuse an
old green producer report. An expired bundle means a new run.
The producer test step has a 45-minute limit; a timeout leaves a failed or
missing report that the summary rejects. If producer tests fail, use
"Re-run all jobs": "Re-run failed jobs" does not rerun the green build job.
An observed OOM-kill event also fails the summary, even when CTest exits
successfully. If the cgroup counter is unavailable, the report shows `n/a`;
the summary cannot establish whether an OOM kill occurred in that case.
The summary shows each native shard's predicted work, observed per-test sum,
largest test, skips, fallbacks and profile source. The longest observed CTest
executor is identified separately; unavailable queue, setup and download
measurements remain `n/a`.

## Updating the measured profile

The checked-in profile uses run
[46777198704](https://github.com/esbmc/esbmc/actions/runs/46777198704), attempt 1,
with CTest 3.31.6, llvm-22 DebugOpt, `-j2` and image
`ubuntu-24.04 20261122.23.1`. It covers 13,107 native cases: 13,076 executed
measurements and 31 justified skips. Three executions were accepted timeouts
under existing KNOWNBUG expectations; their measured costs remain in the
profile. A passed harness result does not mean the corresponding known bug is
fixed. No budget or expectation changes as a result of this profile.

Provenance distinguishes the PR head SHA
`1c6428e4ef704d623fa3ae40438b65a4a12c1b86` from the checked-out merge SHA
`04418d4a7984bf8a97f8e379f84046aa7aeb9444`. Artifact IDs and archive digests,
plan/bundle identities, source inventory checksum, configuration and creation
time are retained in the JSON. They describe this historical measurement,
not the current inventory or a controlled before/after experiment.

To regenerate it while the artifacts remain available, download the original
result ZIPs named `<artifact-id>.zip`, extract their result directories, and
obtain `ci-bundle/plan.json` from the producer result artifact. The bundle ZIP
contains `linux-regression-bundle.tar.zst`. For this profile the result IDs
are 15558201607 (`cpp`), 15559118965 (`c-and-tools`), and 15557720349
(`producer`); the bundle artifact ID is 15557151147. Use authenticated
`gh api repos/esbmc/esbmc/actions/artifacts/<id>/zip` to retain original ZIP
bytes. The profile's `provenance` object can serve as `metadata.json`:

```sh
python3 scripts/ci/native_timing_profile.py \
  --out scripts/ci/native-timing-profile.json \
  --plan evidence/producer/ci-bundle/plan.json \
  --metadata evidence/metadata.json --archives-dir evidence \
  --bundle evidence/bundle/linux-regression-bundle.tar.zst \
  evidence/cpp evidence/c-and-tools
```

The command validates ZIP digests against the API metadata, compares extracted
timing/report bytes with those ZIPs, verifies the producer bundle hash, and
reads its checkout, CTest, run, attempt and plan metadata. All source reports
must be complete, successful and free of OOM events. Exactly one layout is
accepted: the old pair or all four native executors. Skips remain in source
coverage but provide no measurement. Future updates use artifacts from one
complete new run and its API provenance; PR jobs never fetch historical runs.
Regeneration from the same inputs is deterministic. Once artifacts expire,
refresh from a complete new run rather than reconstructing missing evidence.

## Required check and rollback

An administrator must update branch protection or the applicable ruleset:

1. Require `Linux / Regression summary` and obtain a successful run on the current
   PR revision before merging. Older PRs must update their base or rerun
   with a revision containing the new workflow; an old green check is not
   evidence for the new gate.
2. Remove any required checks corresponding to these four removed jobs;
   keep unrelated required checks unchanged:

| Removed job | Previous check name |
|---|---|
| `build-ubuntu` | `static llvm-22 DebugOpt / Build ESBMC (ubuntu-24.04)` |
| `build-ubuntu-python` | `static llvm-22 DebugOpt (python) / Build ESBMC (ubuntu-24.04)` |
| `build-ubuntu-numpy` | `static llvm-22 DebugOpt (numpy) / Build ESBMC (ubuntu-24.04)` |
| `build-ubuntu-pyother` | `static llvm-22 DebugOpt (pyother) / Build ESBMC (ubuntu-24.04)` |

The summary includes `checks`; a separate required helper check is not
necessary. A failed, cancelled, skipped or missing helper job fails the summary.
For rollback, revert the replacement commits and restore the previous required
checks together, without leaving a period with no Linux test gate.

The native four-shard change itself does not change branch protection. To roll
it back, restore the previous `cpp`/`c-and-tools` selection and executor names
in a single reviewed commit, including matching gate/tests. Keep the shared
build and the required summary. The original activation commit also contains
other changes, so reverting that commit alone is not a complete rollback.

## Sizing

Measured in [run 46777198704](https://github.com/esbmc/esbmc/actions/runs/46777198704)
on 2026-12-02 UTC, after #11228, with the previous two-NumPy/two-Python
layout. CTest minutes come from `Total Test time (real)`; job minutes span
the first and last log timestamps and exclude time queued before the job.

| Previous module job | CTest minutes | Job minutes |
|---|---|---|
| `numpy-1` | 24.0 | 25.3 |
| `numpy-2` | 24.0 | 25.3 |
| `python-1` | 56.0 | 57.8 |
| `python-2` | 40.9 | 75.8 |
| `c-and-tools` | 47.2 | 48.1 |
| `python-benchmarks` | 8.7 | 10.5 |
| `cpp` | 25.5 | 26.8 |

In `python-2`, runtime installation ran from 00:38:45 to 01:12:42 UTC
(about 34 minutes). Its 76-minute job was not 76 minutes of tests.

The new layout assigns one runner to NumPy, three to Python, one to the Python
benchmarks and four to the native remainder, keeping `-j2` and all test
budgets unchanged. The native lists are balanced from the versioned measured
profile. Measure the new layout before claiming a wall-time improvement: an
extra shard cannot fix a slow runtime installation or runner queue. The older
sizing simulation predates #11228 and is no longer the sizing baseline.

Acceptance of a performance gain still requires two comparable green runs of
the new layout, with no OOM events, lost cases or additional skips. Record
queue, preparation, transport, CTest time and runner image separately when
available. Local partition checks prove coverage, not a reduction in total CI
time; Python or runner availability can remain the critical path.

## Commands

Run the helper suite on **Linux** with Python, CMake/CTest, Git, `tar`,
`zstd` and `ldd` installed. It exercises Linux packaging and `/proc` memory
accounting and is not a macOS test suite. Use a virtual environment for its
workflow-parser dependency:

```sh
python3 -m venv /tmp/esbmc-ci-tests
. /tmp/esbmc-ci-tests/bin/activate
python3 -m pip install PyYAML==6.0.4
python3 -m unittest discover -s scripts/ci/tests -p 'test_*.py'
python3 scripts/ci/test_regression_timing_report.py
python3 scripts/ci/native_timing_profile.py --help
python3 scripts/ci/linux_tests.py plan --build-dir build --out plan.json
```

Run the helpers with both a recent CTest (the CI uses 3.31.6) and an older
supported local CTest to exercise file and regex selection. Source archives
are needed only for profile regeneration, not for planning or normal tests.

Skip tests invoke `regression/testing_tool.py` through CTest, using small
Python programs for executable cases. They check actual mode/capability skips,
execution when allowed, timeout-cap handling and rejection of inconsistent
inventory/probe records. No ESBMC build is needed for these harness checks.
