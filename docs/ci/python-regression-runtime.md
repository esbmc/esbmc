# Python and NumPy regression runtime

**Updated:** 2026-12-01. The NumPy suite (2609 tests) takes about 60 % less
time than before #11228. #11307 bundles the parser's bytecode, which takes
about 0.25 s off a trivial Python program. No test was removed.

| NumPy suite (#11228) | Before | After |
|---|---|---|
| Tests in CI, at `-j3` | 103 to 115 min | 44 min (median of 7 runs, 36 to 53) |
| Local wall time, at `-j3` (median of 3 rounds) | 5885 s | 2091 s |
| Local summed time (median of 3 rounds) | 17639 s | 6255 s |
| Median test, local | 6.4 to 7.4 s | 2.0 to 2.2 s |
| Trivial NumPy program, local | 5.6 s | 1.6 s |

| Bytecode, local samples (#11307) | Without | With |
|---|---|---|
| 500 `python/` tests, summed time | | 22.0 to 22.9 % less |
| 500 `python/` tests, median test | 0.880 s | 0.625 s |
| 150 `numpy/` tests, summed time | | 6.8 to 8.5 % less |
| 150 `numpy/` tests, median test | 2.258 s | 2.004 s |
| Trivial Python program | 0.718 s | 0.467 s |

## Done

The cost was not slow tests but work every test repeated.

- **Parsed models are cached at build time** (`parser/model_cache.py`, #11228).
  A different interpreter, parser source or model, or a damaged entry, falls
  back to parsing. Since #11307 an incremental build also rebuilds the cache
  when a bundled module is removed.
- **Only the model functions a program can reach are converted**
  (`module/model_reach.cpp`, `converter/converter_model_reach.cpp`, #11228). A
  call or reference to one left out is an internal error.
  `--python-all-model-functions` converts all of them, as does a run with
  several files on the command line.
- **The parser's bytecode is bundled** (`scripts/parser_bytecode.py`, #11307).
  Every run writes the parser to a new directory, where CPython compiled about
  76 modules again. The bytecode is hash-checked (PEP 552): a changed source or
  another Python version compiles as before, and so gains nothing. The binary
  grows 2.5 MB (0.35 %), and a run writes 5.09 MB instead of 2.76 MB.
- **Per-test timings in CI** (`scripts/ci/regression_timing_report.py`): the
  summary of the Python and NumPy jobs and their `python-timing-<run>-<attempt>`
  and `numpy-timing-<run>-<attempt>` artifacts.
- **The CPython check of the Python tests has its own job** (#11307), which
  needs no ESBMC build. A failure there no longer fails the Python job; it
  fails the new check. Neither is required to merge.

Checked for #11228, over about 13,100 tests of the Python-frontend suites:

- The parser's JSON is the same with and without the cache, apart from a few
  dict-comprehension programs whose output already varied between runs.
- The GOTO program, after normalising temporary identifiers, paths and
  instruction numbers, is the same with and without the reachability cut,
  apart from the functions left out, the initialisation of globals nothing
  refers to any more, programs that vary between runs anyway and, in 174
  tests, the order of uncaught-exception properties (#7778).
- The NumPy suite passes in every round, before and after. The other suites
  ran in full only with the change: 16 failures in 10498 tests at a 120 s cap.
  Run alone, each of the 16 gives the same result with the previous binary: 15
  fail with both and one `cmath` test passes with both.

Checked for #11307:

- No verdict differs in the samples above, run with both binaries.
- The parser's JSON is the same with and without the bytecode in 13100 of 13116
  programs. The other 16 vary between runs without it too.
- The full suites ran locally only with the bytecode: `numpy/` passes 2609 of
  2609, `python/` 9947 of 9950. The three failures need Boolector, which that
  build does not have, and fail without the bytecode too. No verdict differs
  from an older full `python/` round in the 9933 tests both have.
- The CPython check's old step and new job both passed in runs 46577480744 and
  46656341609, on the same revision each. Both run `check_python_tests.sh`,
  which chooses tests from the files alone: 8131 run and 1808 ignored at the
  revision of this update, counted locally. The two logs were not compared
  test by test.

## Remaining

Nothing is needed to keep the gain. Limits and decisions:

- **The full-suite gain of the bytecode is not established.** Full rounds were
  compared only with rounds of other days and revisions: the summed time was
  6.5 % lower in `python/` and 3.4 to 12.5 % higher in `numpy/`, while the
  paired samples gain in both. It should be below the samples', as slow tests
  barely change.
- **The Python job has no CI time with the bytecode yet.**
- **Not tested:** Windows, macOS, another CPython through `--python`, and a
  build directory whose Python changes.
- **These jobs do not hold up a merge.** The required check is the default job.
- **Splitting the NumPy job is not planned.** It is not expected to shorten a
  PR: in the runs of #11228 below the Python job took 37 to 94 minutes longer.
  The opt-in shards of #11228 never ran in CI and were removed in #11258.
- **The comparisons above do not run in CI.** They were one-off scripts. For
  the reachability cut the guard at run time is the internal error.

## Could be done

None is started, and the gains are estimates.

1. **Split the Python job.** It outlasted the NumPy job in every run below. Its
   timings are now reported; the shard planner would come back from before
   #11258.
2. **Build once for all test jobs.** The default, Python, NumPy and other-Python
   jobs each build the same configuration; the NumPy one spends 11 to 26
   minutes on it. Testing one shared build saves runner time and makes
   splitting a job cheap, but the tests then wait for the build job.
3. **Cut the fixed cost that is left:** 0.47 s for a trivial Python program
   with the bytecode. Profile it first; for NumPy, loading only the model
   functions the program can reach is one candidate.
4. **Shrink the slow linear algebra tests.** The 26 to 29 tests over 10 s are
   1 % of the NumPy suite and about 10 % of its summed time.
5. **Make the parser's output reproducible** for dict comprehensions
   (`dictcomp_over_items`, `github_5444_dictcomp_*`, QuixBugs `knapsack`). No
   speed gain: it lets the JSON comparison run in CI.

## Measurements

### NumPy suite, #11228

CI, in minutes, from the Actions API on 2026-11-29: the last run of #11228 and
six runs of other PRs started after its merge. The NumPy job passed in all.
They differ in revision, runner and ccache state, so they are not a controlled
comparison.

| Run | NumPy tests | Build | NumPy job | Python job |
|---|---|---|---|---|
| 46289086147 (#11228) | 39.3 | 21.5 | 61.5 | 155.1 |
| 46308898265 | 40.0 | 25.7 | 66.1 | 127.9 |
| 46311355626 | 50.2 | 13.1 | 63.7 | 100.6 |
| 46311931243 | 44.4 | 12.0 | 56.9 | 125.4 |
| 46313845141 | 47.1 | 13.7 | 61.3 | 137.0 |
| 46318869930 | 35.6 | 12.3 | 48.5 | 99.7 |
| 46323566923 | 52.8 | 13.3 | 66.7 | 103.6 |
| Median | 44.4 | 13.3 | 61.5 | 125.4 |

Local: i7-1360P, 15.6 GB, RelWithDebInfo, Bitwuzla and Z3, Python 3.12.3,
CTest 3.28.3; `-L '^numpy/$' -LE python-intensive` at `-j3`, 120 s and 4096 MB
per test, before and after rounds alternating. The host was busy during the
first before round.

| Round | Wall s | Sum s | Median s | Max s | Failed |
|---|---|---|---|---|---|
| before 1 | 6685 | 20033 | 7.38 | 60.1 | 0 |
| before 2 | 5885 | 17639 | 6.58 | 49.8 | 0 |
| before 3 | 5825 | 17460 | 6.37 | 50.5 | 0 |
| after 1 | 2180 | 6523 | 2.21 | 48.5 | 0 |
| after 2 | 2091 | 6255 | 2.14 | 46.8 | 0 |
| after 3 | 2002 | 5990 | 2.04 | 44.8 | 0 |

### Bytecode and CPython check, #11307

CI, in minutes, the steps' durations from the Actions API. Run 46577480744 has
only the CI changes, 46656341609 also the bytecode. They differ in revision,
runner and ccache state, so they are not a controlled comparison.

| Step | 46577480744 | 46656341609 |
|---|---|---|
| NumPy tests | 40.7 | 36.4 |
| NumPy build | 11.1 | 13.7 |
| Python tests | 118.6 | not recorded |
| Python build | 14.3 | 12.1 |
| CPython check, old step | 9.7 | 6.3 |
| CPython check, new job | 7.0 | 9.9 |

In run 46577480744 the 9950 `python/` tests took 13877.52 s summed and 6961.61 s
of wall time at `-j2`. One failed, `irep2_empty_source_index`, from #11291 and
fixed by #11309.

Local samples: CORE tests drawn with seed 20261201, at `-j3`, three pairs of
rounds with the two binaries interleaved, before the branch was rebased. Summed
time with the bytecode against without it, by pair: `python/` -22.6, -22.9 and
-22.0 %, all 500 tests faster; `numpy/` -8.1, -6.8 and -8.5 %, 148 of 150
faster. No timeouts.

Local full rounds with the bytecode, later and after a rebase: `numpy/` at
`-j3`, 2253 s of wall time and 6741 s summed; `python/` at `-j6`, 2488 s of wall
time, and 14535 s summed over the 9933 tests it shares with the older round,
which took 15541 s.
