---
title: Config
weight: 3
---

ESBMC supports specifying options through TOML-formatted config files. To use a
config file, export an environment variable:

```sh
export ESBMC_CONFIG_FILE="path/to/config.toml"
```

If no environment file is specified, then the default locations will be checked:

- Windows: `%userprofile%\esbmc.toml`
- UNIX: `~/.config/esbmc.toml`

If nothing is found, then nothing is loaded. If `ESBMC_CONFIG_FILE` names a file
that does not exist, ESBMC stops with `ERROR: Config: File not found: PATH`. If
you set the environment variable to the empty string, then it disables the
entire config file loading process.

```sh
export ESBMC_CONFIG_FILE=""
```

Each key is the long name of a command-line option without the leading `--`.
Options that take a value take a TOML string or integer (`unwind = 3`,
`witness-output = "w"`); flags take `true` or `false`, and `false` is the same
as leaving the key out. A string for a flag, or a boolean for an option that
takes a value, stops ESBMC with an error. A key that names no option is ignored
without a warning, so check the `[CONFIG] loaded KEY = VALUE` lines ESBMC prints
for every key it read.

Options given on the command line override the config file, and the config file
overrides the `ESBMC_OPTS` environment variable. For example, with
`unwind = 3` in the config file, `esbmc file.c --unwind 5` unwinds 5 times, and
`ESBMC_OPTS="--unwind 7"` is ignored.

{{< details title="Example Config File" closed="true" >}}

```toml {filename="esbmc.toml"}
interval-analysis = true
goto-unwind = true
unlimited-goto-unwind = true
k-induction = true
state-hashing = true
add-symex-value-sets = true
k-step = 2
floatbv = true
unlimited-k-steps = false
max-k-step = 100
memory-leak-check = true
context-bound = 2
```

{{< /details >}}

{{< callout type="info" >}} When submitting a GitHub issue, make sure to include
the content of your config file if you are using one. {{< /callout >}}

