# NumPy regression runtime

**Updated:** 2026-11-30. The NumPy suite (2609 tests) takes about 60 % less
time than before #11228, with no test removed and no regression found.

| | Before | After |
|---|---|---|
| NumPy tests in CI, at `-j3` | 103 to 115 min | 44 min (median of 7 runs, 36 to 53) |
| Local wall time, at `-j3` (median of 3 rounds) | 5885 s | 2091 s |
| Local summed time (median of 3 rounds) | 17639 s | 6255 s |
| Median test, local | 6.4 to 7.4 s | 2.0 to 2.2 s |
| Trivial NumPy program, local | 5.6 s | 1.6 s |

## Done

The cost was not slow tests: every test parsed and converted the whole `numpy`
and `math` models.

- **Parsed models are cached at build time** (`parser/model_cache.py`). A
  different interpreter, parser source or model, or a damaged entry, falls
  back to parsing.
- **Only the model functions a program can reach are converted**
  (`module/model_reach.cpp`, `converter/converter_model_reach.cpp`). A call or
  reference to one left out is an internal error.
  `--python-all-model-functions` converts all of them, as does a run with
  several files on the command line.
- **Per-test timings in CI** (`scripts/ci/regression_timing_report.py`): the
  NumPy job's summary and its `numpy-timing-<run>-<attempt>` artifact.

Checked over about 13,100 tests of the Python-frontend suites:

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

## Remaining

Nothing is needed to keep the gain. Decisions and limits:

- **Splitting the NumPy job is not planned.** It is not expected to shorten a
  PR: in the runs below the Python job took 37 to 94 minutes longer. The opt-in
  shards of #11228 never ran in CI and were removed in #11258.
- **The comparisons above do not run in CI.** They were one-off scripts. At
  run time the guard is the internal error.

## Could be done

By expected effect; none is started, and the gains are estimates.

1. **Split the Python job.** It outlasted the NumPy job in every run below. The
   timing report is not specific to NumPy, but this job has no timing evidence
   yet, and the shard planner would come back from before #11258. Outside the
   NumPy work.
2. **Build once for all test jobs.** The default, Python, NumPy and other-Python
   jobs each build the same configuration; the NumPy one spends 12 to 26
   minutes on it. Testing one shared build saves runner time and makes
   splitting a job cheap, but the tests then wait for the build job.
3. **Cut the fixed cost that is left.** A trivial NumPy program takes 1.6 s and
   a trivial Python one 0.6 s; over 2609 tests the difference is about 40 % of
   the summed time. Of that 1 s, about 0.55 s is parsing (1.0 s against 0.4 s
   with `--parse-tree-only`) and the rest conversion. Profile it first;
   loading only the model functions the program can reach is one candidate.
4. **Shrink the slow linear algebra tests.** The 26 to 29 tests over 10 s are
   1 % of the suite and about 10 % of its summed time, so this saves runner
   time in today's job too, but less than the items above.
5. **Make the parser's output reproducible** for dict comprehensions
   (`dictcomp_over_items`, `github_5444_dictcomp_*`, QuixBugs `knapsack`). No
   speed gain: it lets the JSON comparison run in CI.

## Measurements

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
