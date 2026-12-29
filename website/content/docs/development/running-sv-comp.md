---
title: Running ESBMC on SV-COMP Benchmarks
---

At SV-COMP, ESBMC runs through `scripts/competitions/svcomp/esbmc-wrapper.py`.
The wrapper reads the task's property file, chooses ESBMC's options for that
property, and prints the verdict in the form the competition scores. This page
runs one task by hand, then a whole category with BenchExec.

## One task

The wrapper runs `./esbmc`, so put it in a directory next to an ESBMC binary, as
the competition archive does:

```sh
mkdir esbmc-run && cd esbmc-run
cp /path/to/build/src/esbmc/esbmc .
cp /path/to/esbmc/scripts/competitions/svcomp/esbmc-wrapper.py .
```

Tasks and property files come from
[sv-benchmarks](https://gitlab.com/sosy-lab/benchmarking/sv-benchmarks): the C
tasks are under `c/` and the property files under `c/properties/`. Each task's
`.yml` file names its input file, the properties to check with the expected
verdict for each, and its data model. `ILP32` is the wrapper's default, `-a 32`;
an `LP64` task needs `-a 64`.

The reachability property file, `unreach-call.prp`, reads:

```
CHECK( init(main()), LTL(G ! call(reach_error())) )
```

This task, `task.c`, calls `reach_error` when `x` is 15:

```c
extern void abort(void);
void reach_error(void) { abort(); }
extern int __VERIFIER_nondet_int(void);

void __VERIFIER_assert(int cond)
{
  if (!cond)
  {
  ERROR:
    reach_error();
  }
}

int main(void)
{
  int x = __VERIFIER_nondet_int();
  if (x > 10 && x < 20)
    __VERIFIER_assert(x != 15);
  return 0;
}
```

```sh
python3 esbmc-wrapper.py -p unreach-call.prp -s kinduction task.c
```

ESBMC's own output comes first, and the last line is the verdict, here
`FALSE_REACH`. Pass `-n` to see the ESBMC command line the wrapper builds. For
`unreach-call` it disables the checks the property does not ask for (bounds,
pointer, alignment and division-by-zero checks) and adds
`--interval-analysis-extrapolate-under-approximate`, which assumes that
integers do not overflow while widening (see
[Interval Analysis](/docs/theory/interval-analysis#limitations)). A `TRUE` is
relative to these options. With `x != 25` in place of `x != 15` the verdict is `TRUE`. Each
run also writes `witness.graphml` and `witness.yml` to the current directory,
replacing the previous run's.

| Option | Meaning |
| ------ | ------- |
| `-p FILE` | Property file. Required. |
| `-a 32` or `-a 64` | Data model. The default is 32. |
| `-s kinduction`, `falsi`, `incr` or `fixed` | k-induction, falsification or incremental BMC. `fixed`, the default, is k-induction too. For a program that can start a thread, ESBMC's `--sv-comp` switches to incremental BMC itself. |
| `-n` | Print the ESBMC command line without running it. |
| `-v` | Print ESBMC's version. |
| `--witness FILE` with `--validate-violation-witness` or `--validate-correctness-witness` | Validate a YAML witness instead of verifying. |
| `-o branch`, `branch-function` or `condition` | Test-Comp: generate tests for this coverage criterion. |

For C tasks the wrapper recognises the `unreach-call`, `valid-memsafety`,
`valid-memcleanup`, `no-overflow`, `no-data-race` and `termination` property
files. It also reads the Python properties that `esbmc.xml` runs, and prints
`Unsupported Property` for any other file. A C violation is reported as
`FALSE_REACH`, `FALSE_DEREF`, `FALSE_FREE`, `FALSE_MEMTRACK`,
`FALSE_MEMCLEANUP`, `FALSE_OVERFLOW`, `FALSE_DATARACE` or `FALSE_TERMINATION`.
`Unknown`, `Timed out` and `ERROR` mean there is no verdict.

To check a witness, keep a copy of it and pass it back with the task:

```sh
cp witness.yml violation.yml
python3 esbmc-wrapper.py -p unreach-call.prp --witness violation.yml \
  --validate-violation-witness task.c
```

The verdict is again `FALSE_REACH`, because the witness leads to the violation.

## A category with BenchExec

[BenchExec](https://github.com/sosy-lab/benchexec) runs every task of a set in
a container under a time and memory limit. It runs on Linux only.
`scripts/competitions/svcomp/esbmc.xml` has one run definition per SV-COMP
property, such as `SV-COMP27_unreach-call` and `SV-COMP27_valid-memsafety`.
Each reads its task sets and property file from `$HOME/sv-benchmarks`, allows
15 minutes and 6 GB per task, and passes `-s kinduction` to the wrapper.
`custom.xml` is a smaller run over the tasks in `custom-reach.set`, which must be
copied to `$HOME/sv-benchmarks/c/` first.

From a directory that holds `esbmc`, `esbmc-wrapper.py` and `esbmc.xml`:

```sh
benchexec esbmc.xml -r SV-COMP27_unreach-call -t C.unreach-call.Arrays -o results/
```

`-r` selects a run definition and `-t` one of its task sets; without them
BenchExec runs the whole file.

### The `Run Benchexec` workflow

CI measures the competition score with the manually dispatched `Run Benchexec`
workflow (`.github/workflows/dispatch-benchexec.yml`). It builds ESBMC on
Ubuntu 24.04, checks out the requested SV-Benchmarks ref on a self-hosted
BenchExec runner, and runs `scripts/benchexec.sh`, which copies `esbmc`,
`esbmc-wrapper.py` and `esbmc.xml` into one directory and calls
`benchexec ./esbmc.xml --container -N 27 -T $TIMEOUT` with `-r` or `-t` as
selected. Its inputs are:

| Input | Default | Effect |
| ----- | ------- | ------ |
| `timeout` | `30` | Seconds per task, passed to BenchExec's `-T`; this overrides the 15 minutes in `esbmc.xml` |
| `options` | empty | Exported as `ESBMC_OPTS`; ESBMC reads options from that variable with the lowest priority, below the command line and a configuration file (`src/util/config/cmdline.cpp`) |
| `svbenchmarks` | `7d5d1ce45812…` (`main` of 23 December 2026) | Git branch, tag or commit of SV-Benchmarks |
| `mode` | `Full` | `Full` (every run definition), `RunSet` or `Task` |
| `runset`, `task` | | The run definition or task set for `RunSet` and `Task` mode |
| `validate`, `validator`, `witness` | | Validate the witnesses afterwards with CPAchecker or ESBMC |

27 runs in parallel at 6 GB each fit the 168 GiB runner; a runner with fewer
cores or less memory sets `BENCHEXEC_PARALLEL`. The results are uploaded as the
`esbmc-result` artifact. The job summary also lists the tasks that finished
within 5% of the time limit (`marginal_timeouts.py`), since those can flip on
any timing change. The Python categories are scored by the separate
`dispatch-python-score.yml` workflow, which weighs task sets the way the
competition does (`scripts/competitions/svcomp/python_score.py`,
[#12785](https://github.com/esbmc/esbmc/pull/12785)).

[Benchexec](/docs/development/benchexec) describes how to read and compare the
results, and [SV-COMP and Test-COMP](/docs/development/sv-comp-and-test-comp-faq)
how to analyse two runs.
