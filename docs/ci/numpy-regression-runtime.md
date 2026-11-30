# NumPy regression runtime

What the NumPy regression costs, why, and what this work changed. The suite
was dominated by a fixed cost every test paid, not by slow tests: a trivial
NumPy program spent most of its run converting the `numpy` and `math`
operational models.

## Where the time went

Before the change, on the measurement host below:

| | Time |
|---|---|
| Trivial NumPy program (`import numpy`, one array, one assert) | 5.6 s |
| Trivial Python program | 0.7 s |
| of the NumPy one: parser canonicalising `numpy.py` and `math.py` | 1.2 s |
| of the NumPy one: converting every function of both models | 2.8 s |
| Median NumPy regression test | 6.4 to 7.4 s |
| Largest single test | 0.3 % of the suite's summed time |

## What changed

- **Canonicalised models are built once** (`parser/model_cache.py`). The
  parser's canonical form of each model depends only on the model and on the
  parser's own sources, so the build computes it for every model and bundles
  it into `esbmc`. A run takes it when the interpreter, the parser sources and
  the model are those it was built from, and parses as before otherwise. The
  JSON the parser hands the converter is unchanged.
- **Only reachable model functions are converted**
  (`module/model_reach.cpp`, `converter/converter_model_reach.cpp`). A
  module-level function of an imported model is converted only if the
  program, a non-model module, model code outside functions, an already
  included function, or the converter itself (`np.array`, `np.transpose`,
  `__ESBMC_*` helpers) names it. A call to one left out is an internal error,
  never a bodyless function. `--python-all-model-functions` converts all of
  them.
- **Timing evidence in CI** (`scripts/ci/regression_timing_report.py`). The
  NumPy job publishes its JUnit file, inventory, per-test durations and run
  configuration as the `numpy-timing-<run>-<attempt>` artifact and a summary.
- **Balanced shards, opt-in** (`scripts/ci/regression_shards.py`). A PR
  labelled `ci:numpy-shards` also runs the NumPy selection as two parts
  planned by LPT over `scripts/ci/numpy_test_weights.json`, and a
  `NumPy regression shards` check that fails on a missing, cancelled or
  incomplete part or a divergent plan. The workflow runs on the default
  `pull_request` events, so the label takes effect at the next push.

No regression test was removed, migrated to a unit test or minimised: no
byte-identical or normalised duplicate exists, and with the fixed cost gone
the slowest tests are still below 0.3 % each of the summed time.

## Measurements

Host: Intel i7-1360P (16 threads), 15.6 GB, Ubuntu, RelWithDebInfo, Bitwuzla
and Z3, Python 3.12.3, CTest 3.28.3. Each round is the CI NumPy selection
(`-L '^numpy/$' -LE python-intensive`, 2609 tests) at `-j3`,
`ESBMC_REGRESS_TIMEOUT=120`, 4096 MB per test and the CI memory resource
budget. Before and after rounds alternate, the before rounds running the
binary built from the parent of the frontend changes.

| Round | Wall s | Sum s | Median s | p95 s | Max s | Failed |
|---|---|---|---|---|---|---|
| before 1 | 6685 | 20033 | 7.38 | 8.61 | 60.1 | 0 |
| before 2 | 5885 | 17639 | 6.58 | 6.98 | 49.8 | 0 |
| before 3 | 5825 | 17460 | 6.37 | 7.86 | 50.5 | 0 |
| after 1 | 2180 | 6523 | 2.21 | 2.63 | 48.5 | 0 |
| after 2 | 2091 | 6255 | 2.14 | 2.52 | 46.8 | 0 |
| after 3 | 2002 | 5990 | 2.04 | 2.40 | 44.8 | 0 |

The medians fall from 5885 s to 2091 s of wall time and from 17639 s to
6255 s of summed time, 64.5 % each, against targets of 30 % and 35 % fixed
before either change. Round 1 before ran while the host did other work; the
other five did not. Three rounds give the spread, not a significance test.

The CI runner is not this host: the public PR runs before the change spent
103 to 115 minutes in the NumPy job's tests and 9.5 to 16.8 minutes building.
The timing artifact measures the change there.

## Validation

- **Parser output.** For each of the 13,093 tests of every Python-frontend
  suite, the JSON the parser writes with and without the cache was compared.
  All agree except the entry module of a few dict-comprehension programs,
  whose output already varies from run to run without the cache; for those,
  both paths produce the same set of outputs over repeated runs.
- **GOTO program.** For each test of every Python-frontend suite, the GOTO
  program (`--goto-functions-only`) with and without
  `--python-all-model-functions` was compared function by function, after
  normalising temporary counters, temporary directories and instruction
  numbers. The only differences are the functions left out, the
  initialisation of globals nothing refers to any more, and, in 174 tests,
  the order of the uncaught-exception properties in `__ESBMC_main`, which
  `remove_exceptions` takes from string-interning order (#7778). Tests whose
  two runs differ also differ between two runs without the change.
- **Verdicts.** The NumPy suite passes in every round above, and again with
  the final binary (2004 s). The other Python-frontend suites (`python/`,
  QuixBugs, HumanEval, TypeEvalPy, contracts, MOPSA, consensus, coverage,
  AI-generated, LLM and `python-intensive`, 10498 runs at a 120 s cap and
  `-j6`) fail the same 16 tests with and without the change: six in
  `python/` fail alike with the parent's binary, and the `python-intensive`
  `cmath` ones run close to the cap (each passes or times out alike for both
  binaries when run alone).
- **Several files on the command line** convert every model function, since
  a further file's imports reach the module pool only after the first model
  is converted (`regression/python/model_reach_extra_file_*`).

## Rolling back

- `--python-all-model-functions` restores converting every model function.
- A cache built for another interpreter or other parser sources is ignored;
  removing `model_cache.pickle` from the bundle (`src/python-frontend/
  CMakeLists.txt`) restores parsing every model.
- The shard jobs run only with the `ci:numpy-shards` label.

## Not done

- **Shards are not active.** Turning them on needs CI measurements of the
  shards against the single job on the same revision and the runner cost of a
  second build. Then, in this order: drop the label condition so the shard
  jobs and `NumPy regression shards` run on every PR (a skipped job can
  satisfy a required check), see one complete run pass, and only then have an
  administrator replace the required check `static llvm-22 DebugOpt (numpy)`
  with `NumPy regression shards`. The shard jobs need CTest 3.29 for
  `--tests-from-file`; their helper test fails first on an older one.
  Re-running only a failed part is supported: the aggregate takes each part's
  evidence from its latest attempt in the run.
- **The Python job stays on the PR's critical path** (98 to 157 minutes in
  the same runs); it also imports the models and should benefit, unmeasured.
- **Weights** come from this host's after rounds; the CI artifact should
  replace them.
- **The comparisons above are not in the tree.** The parser-JSON and GOTO
  comparisons were one-off scripts with host-specific paths and heuristic
  normalisation; nothing checks in CI that a predicted-unreachable function is
  one a full conversion would also leave unused. What guards it at run time is
  the internal error on a call or reference to a function left out.

## Found on the way, outside NumPy

- **The parser's output varies between runs** for some dict-comprehension
  programs (`regression/python/dictcomp_over_items`,
  `github_5444_dictcomp_*`, `param_dict_tuple_comp`, `typed_dict_defaultdict`,
  QuixBugs `knapsack` and `shortest_path*`): two runs of the same parser on
  the same file write different entry-module JSON, with or without these
  changes. Verdicts agree, but the converted program is not reproducible.
- **The order of the uncaught-exception properties follows string interning**
  in `remove_exceptions`, so any change to what the frontend converts first
  can renumber those claims, as #7778 noted.
