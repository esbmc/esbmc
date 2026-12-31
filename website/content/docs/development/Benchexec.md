---
title: Benchexec
---

## Reading a run

In BenchExec's output directory (`results/` for the command on
[Running ESBMC on SV-COMP Benchmarks](/docs/development/running-sv-comp), the
unzipped `esbmc-output/` of a CI run):

- **Summary.** `tail results/*.txt` prints the counts of correct and incorrect
  results for each run definition.
- **Tables.** BenchExec's
  [table-generator](https://github.com/sosy-lab/benchexec/blob/master/doc/table-generator.md)
  turns the `*.results.*.xml.bz2` files into HTML or CSV, and can put several
  runs side by side.
- **Per-task logs.** `*.logfiles.zip` holds ESBMC's full output for each task.
- **Two runs.** `scripts/competitions/results_analysis/analyze_esbmc_results.py`
  compares the CSV tables of two runs; see
  [SV-COMP and Test-COMP](/docs/development/sv-comp-and-test-comp-faq).

## Comparing two runs

A score difference between two runs says something about a change only when
the runs are comparable:

- **Same setup.** The timeout and `ESBMC_OPTS` are inputs of the
  `Run Benchexec` workflow, recorded with the CPU and RAM in the `<result …>`
  element of every results XML. A 30 s run and a 900 s run are not comparable,
  and neither are runs with different strategies.
- **Right branch, recent baseline.** `gh run list --workflow "Run Benchexec"`
  shows the branch of each run. Master changes daily, so a baseline more than a
  few days older than the run it is compared with also measures master's drift.
- **Per task, not per total.** Diff the per-task `status` and `category` of the
  two results XML files. If the tasks a change appears to lose were also lost by
  another branch's run from the same period, the change is not the cause.
- **Read the log before blaming the verifier.** `VERIFICATION FAILED` followed
  by `Unknown` means `esbmc-wrapper.py` could not classify ESBMC's output, not
  that ESBMC missed the bug. The wrapper's `parse_result()` matches substrings
  of that output, so a change to what ESBMC prints can change the score
  (`python3 scripts/competitions/svcomp/test_esbmc_wrapper.py` tests the
  parsing).

These rules are kept in
[`docs/agents/svcomp.md`](https://github.com/esbmc/esbmc/blob/master/docs/agents/svcomp.md).
