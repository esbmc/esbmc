---
title: SV-COMP and Test-COMP
---


# Analyzing the results

To compare two runs of ESBMC on the SV-COMP benchmarks, export each run's
results as CSV with BenchExec's table-generator (see
[Benchexec](/docs/development/benchexec)), then run
`scripts/competitions/results_analysis/analyze_esbmc_results.py` on the two
files:

```sh
python3 scripts/competitions/results_analysis/analyze_esbmc_results.py file1.csv file2.csv
```

The script prints an analysis of the two runs and exits.

When reading per-task logs, note two things about `esbmc-wrapper.py`. It prints
`ERROR`, which benchexec scores as an error rather than unknown, when ESBMC exits
on a signal or with exit code 70 and printed no verdict, timeout or
out-of-memory line (#10394). It also lower-cases `TRUE`, `FALSE` and `DONE` in
the ESBMC output it echoes, so only its own verdict line carries those words
(#10669).

# Creating ESBMC release

Put all the files into a folder called `esbmc` and archive that folder. Note
that:

1. The `esbmc` folder itself must be in the archive.
2. An archive made on macOS must not contain a `__MACOSX` folder.

One archive serves both competitions. `scripts/competitions/svcomp/esbmc-wrapper.py` treats a run as Test-Comp when it is given `-o`/`--coverage` or a `COVER(...)` property file; it then runs ESBMC with `--generate-testcase` inside `test-suite/`, where the test cases are written. Any other run takes the SV-COMP path. Pass `-n` to print the ESBMC command line without running it.
