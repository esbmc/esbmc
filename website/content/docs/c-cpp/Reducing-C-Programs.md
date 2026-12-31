---
title: Reducing C Programs
---


When reporting an issue, try to reduce the failing program with [C-Reduce](https://embed.cs.utah.edu/creduce/) first. On Ubuntu it is available with `apt install creduce`.


# Structure

The usual structure for you to run c-reduce is:

- `main.i` (file containing the issue)
- `test.sh` (script that will be executed by c-reduce)
- `esbmc` (binary that contains the issue)

# Generating a preprocessed file

To generate a `.i` from a `.c` file, use Clang, preferably the version ESBMC was built against, since ESBMC's C frontend is built on it:

`clang -E main.c > main.i`

# Creating the script for c-reduce

Write a script that exits with code 0 if, and only if, the failure you want to keep occurs. The Cookbook section below has examples.

# Running

1. Ensure that `test.sh` has execution permission: `chmod +x test.sh`
1. Check that `esbmc` is on the `PATH`: `esbmc --version`.
1. Choose the number of parallel jobs for creduce to suit your machine; the example below uses 9.

Then run:

`creduce --n 9 test.sh main.i`

The original file will be saved as `main.i.orig` and after finishing the file `main.i` will contain the reduced program.

# Cookbook

Here are some scripts for common issues:

## Segmentation Fault, Abort, and similar issues

Test the exit status of esbmc (`$?`):

```bash
#!/bin/bash
esbmc main.i
if [ $? -eq 139 ] # Segmentation fault
then
    exit 0
fi

exit 1
```

## When ESBMC throws a message but exits normally

This example checks whether the output contains `Unexpected side-effect statement`.
It uses `--goto-functions-only`, which stops before verification; replace it with the options that trigger your message.

```bash
#!/bin/bash
esbmc main.i --goto-functions-only >esbmc_out.txt 2>&1
grep 'Unexpected side-effect statement' esbmc_out.txt >/dev/null 2>&1
```

## When ESBMC fails but other tools find the result correctly

In this example, ESBMC reports `VERIFICATION FAILED` while CBMC reports `VERIFICATION SUCCESSFUL`. Adapt the commands and verdicts to your case.

```bash
#!/bin/bash

esbmc race-1_1-join.c --incremental-bmc --context-bound 2 --no-pointer-check --no-bounds-check  --no-div-by-zero-check --no-slice --yices --no-por >esbmc_out.txt 2>&1
cbmc race-1_1-join.c >cbmc_out.txt 2>&1
grep 'VERIFICATION FAILED' esbmc_out.txt >/dev/null 2>&1 &&\
grep 'VERIFICATION SUCCESSFUL' cbmc_out.txt >/dev/null 2>&1
```
