---
title: Setup
weight: 1
---

## Ubuntu

The easiest way to install ESBMC on Ubuntu is through our official
[PPA](https://launchpad.net/~esbmc/+archive/ubuntu/esbmc), which provides
releases for automatic installation:

```sh
sudo add-apt-repository ppa:esbmc/esbmc
sudo apt update
sudo apt install esbmc
```

This method is recommended for general users and supports Ubuntu 24.04 (Noble).
The PPA no longer updates Ubuntu 22.04 (Jammy); its last package there is ESBMC
8.3.0. The packaging dropped Jammy because ESBMC uses C++23 `std::unreachable`,
which Jammy's GCC 11 does not provide.

## Homebrew (macOS and Linux)

```sh
brew install esbmc
```

This installs `esbmc` together with the Z3 and Bitwuzla SMT solvers, which the
formula depends on.

## GitHub Release

You can also download the latest binary for Linux, Windows or macOS from the
[releases page](https://github.com/esbmc/esbmc/releases), then save and unzip it
on your disk.

Once unzipped, read the license before running ESBMC. The archive unpacks into a
`release` directory with a `README` and three subdirectories:

- `bin`: the ESBMC binary (on Windows, `esbmc.exe` and `libz3.dll`);
- `include`: `esbmc.h`, which gives user-facing names to ESBMC's verification
  intrinsics for hand-written harnesses;
- `license`: the ESBMC, Z3, Boolector and Boost licenses (every archive has all
  four, whichever solvers it has built in).

The macOS archive also has `lib`, with the libraries `esbmc` loads: keep it next
to `bin`. To verify C or C++ on macOS, install Apple's command line tools
(`xcode-select --install`), which provide the system headers.

### SMT solvers

ESBMC links its SMT solvers into the binary when it is built. `--boolector`,
`--z3` and the other solver options select one of those built-in solvers, so a
solver executable on `PATH` does not add one. A solver the binary lacks is
reported as:

```
ERROR: The boolector solver has not been built into this version of ESBMC, sorry
```

The exception is the SMT-LIB backend: with
`--smtlib --smtlib-solver-prog "boolector --incremental"`, ESBMC starts that
program and talks to it over a pipe (see
[Supported SMT backends](/docs/usage#smt-backends)). ESBMC implements the pipe
only on Unix, so the Windows build has no SMT-LIB backend.

As of ESBMC 9.0, the release archives have these solvers built in (set by
`scripts/build.sh` and, for Windows, `scripts/build.ps1`):

| Archive                 | Built-in solvers              | SMT-LIB backend |
| ----------------------- | ----------------------------- | --------------- |
| `esbmc-linux.zip`       | Bitwuzla, Boolector, Z3, CVC5 | yes             |
| `esbmc-linux-armv8.zip` | Bitwuzla, Boolector, Z3       | yes             |
| `esbmc-macos.zip`       | Bitwuzla, Boolector, Z3       | yes             |
| `esbmc-windows.zip`     | Z3                            | no              |

With no solver option, ESBMC uses Bitwuzla, or Z3 on Windows.
`esbmc --list-solvers` prints the solvers a binary has.

For a solver an archive lacks, build ESBMC from source following the
[Build Guide](/docs/development/building). To build Boolector in, add
`-DENABLE_BOOLECTOR=On` to a configure step that has
`-DDOWNLOAD_DEPENDENCIES=On`, and CMake downloads and builds Boolector; or pass
`-DBoolector_DIR=<prefix>` to use Boolector 3.2.0 or newer installed under
`<prefix>`. The other solvers have matching options (`-DENABLE_CVC5=On`,
`-DCVC5_DIR=<prefix>`, and so on); see
[Building with all solvers](/docs/development/building#building-with-all-solvers).
Neither route works on Windows yet: the download step runs Boolector's shell
scripts and `make`, and Boolector's Windows instructions build it with MinGW,
which ESBMC's MSVC build does not support linking
([#1801](https://github.com/esbmc/esbmc/issues/1801)). To use Boolector on
Windows, run the Linux archive under
[WSL](https://learn.microsoft.com/windows/wsl/install).

### ARM64 builds

`esbmc-linux-armv8.zip` is the Linux ARM64 (aarch64) build. It is static and
self-contained like the x86_64 build, but a few features are unavailable on
ARM64. Each is tracked by a GitHub issue; if the issue is closed, the limitation
has been lifted and this page is simply out of date.

| Limitation                                    | Tracked by |
| --------------------------------------------- | ---------- |
| `--32` fails: no 32-bit libc headers on ARM64 | [#5267]    |
| Solidity unavailable: `_BitInt` caps at 128   | [#7344]    |
| Interval analysis differs from x86_64         | [#5267]    |
| CVC5 not built in                             | [#7230]    |
| `--goto-contractor` not built in              | [#7230]    |

Solidity needs `_BitInt(256)` for `uint256`, above what ARM64 Clang supports.

Solidity and interval analysis are the same on macOS Apple Silicon, which is
also ARM64. `--32` is not: that build keeps the bundled 32-bit libc, so the
`--32` tests run there. The macOS build includes `--goto-contractor`; like
Linux ARM64, it has no CVC5.

Both Linux assets (x86_64 and ARM64) build against the same LLVM 22, using
trimmed prebuilt archives that contain only the static libraries and headers
ESBMC's static link consumes. The aarch64 archive is produced by a
[reproducible trim script](https://github.com/esbmc/llvm) hosted in the
`esbmc/llvm` repository.

## Docker

[`scripts/docker/Dockerfile`](https://github.com/esbmc/esbmc/blob/master/scripts/docker/Dockerfile)
builds an Ubuntu 24.04 image around the release binary. It picks the x86_64 or
ARM64 asset to match the image, so it runs natively on Apple Silicon, and it
checks the download against the SHA-256 digest from the release page. From a
checkout of the repository:

```sh
docker build -t esbmc scripts/docker
docker run --rm --user "$(id -u):$(id -g)" -v "${PWD}:/work" \
  esbmc file.c --incremental-bmc
```

The image runs `esbmc` with the arguments you give it, in `/work`, where `-v`
mounts the current directory, so file paths are relative to it; `--user` makes
any file ESBMC writes there, such as a witness, yours rather than root's. The
image contains only ESBMC and the C headers ESBMC parses, about 1 GB in all. On
an ARM64 host the ARM64 limitations above apply. The Dockerfile pins the ESBMC
binary, `ESBMC_VERSION`, but not the Ubuntu packages. To build another release,
pass its tag and the digests of both Linux assets:

```sh
docker build -t esbmc:v8.8 \
  --build-arg ESBMC_VERSION=v8.8 \
  --build-arg ESBMC_SHA256_AMD64=<digest of esbmc-linux.zip> \
  --build-arg ESBMC_SHA256_ARM64=<digest of esbmc-linux-armv8.zip> \
  scripts/docker
```

[#5267]: https://github.com/esbmc/esbmc/issues/5267
[#7230]: https://github.com/esbmc/esbmc/issues/7230
[#7344]: https://github.com/esbmc/esbmc/issues/7344
