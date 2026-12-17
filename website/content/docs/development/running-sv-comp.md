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
`FALSE_REACH`. With `x != 25` in place of `x != 15` the verdict is `TRUE`. Each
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
BenchExec runs the whole file. `scripts/benchexec.sh` is what CI runs: it sets
up that directory and adds `--container`, a number of parallel runs (`-N`) and a
time limit (`-T`). [Benchexec](/docs/development/benchexec) and
[SV-COMP and Test-COMP](/docs/development/sv-comp-and-test-comp-faq) describe
reading the results.
