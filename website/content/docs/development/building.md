---
title: Build Guide
weight: 1
---

ESBMC builds on Linux, macOS, FreeBSD and Windows. Pick your platform below and
follow the steps. Each tab produces a working `esbmc` with the Z3 solver; the
heavier dependencies (LLVM/Clang, fmt, nlohmann-json, yaml-cpp and immer) are
downloaded and built automatically with `-DDOWNLOAD_DEPENDENCIES=1` where the
platform supports it.

ESBMC needs CMake 3.22 or newer, a C++23 compiler, and LLVM/Clang 18 or newer;
22 is the newest supported version. CMake stops with an error on an LLVM older
than 18 and warns on one newer than 22 (`CMakeLists.txt`,
`scripts/cmake/SetupLocalLLVM.cmake`).

> [!NOTE] At least 6 GB of RAM is recommended. ESBMC is distributed mainly under
> the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

When no solver is named on the command line, ESBMC uses the first one built in,
in the order Bitwuzla, Boolector, Z3, CVC4, CVC5, MathSAT, Yices
(`src/solvers/solve.cpp`). `scripts/build.sh` builds Bitwuzla, so it is the
default there. To add it to the builds below, pass `-DENABLE_BITWUZLA=On`; with
`-DDOWNLOAD_DEPENDENCIES=On` CMake downloads and builds Bitwuzla 0.9.0, which
needs Meson (`src/solvers/bitwuzla/CMakeLists.txt`).

Contributors validate a change with both Bitwuzla and Z3
(`docs/agents/regression-tests.md`). CI checks that the C and C++ lines a pull
request changes are formatted with clang-format 23
(`scripts/install-format-hook.sh` installs a pre-commit hook, and `--fix`
reformats committed lines); Python follows `.style.yapf`.
`python3 scripts/complexity/ccn_report.py --gate` reports the cyclomatic
complexity a branch adds; the check is advisory for now. `AGENTS.md` in the
repository root collects these rules.

Always configure into `build/` or a subdirectory of it, as every command on
this page does. Never run CMake in the repository root: `.gitignore` covers
only `build/`, so an in-tree build leaves hundreds of untracked files.

For a build with several solvers, or CHERI/fuzzing support, see
[Building with all solvers](#building-with-all-solvers) and
[Advanced](#advanced).

## Build ESBMC

{{< tabs >}}

{{< tab name="Ubuntu / Debian" >}} {{% steps %}}

### Install prerequisites

```sh
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build git bison flex python3 libboost-all-dev g++-multilib
```

LLVM/Clang, Z3 and the libraries fmt, nlohmann-json, yaml-cpp and immer are
fetched by `-DDOWNLOAD_DEPENDENCIES=1`, so they are not installed here.

### Get the source

```sh
git clone https://github.com/esbmc/esbmc.git
cd esbmc
```

### Configure and build

```sh
cmake -GNinja -Bbuild -DDOWNLOAD_DEPENDENCIES=1 -DENABLE_Z3=1
ninja -C build
```

The binary is written to `build/src/esbmc/esbmc`.

{{% details title="Optional: run the regression tests" closed="true" %}} Add the
testing flags when configuring, then run ctest:

```sh
CXX=g++ CC=gcc cmake -GNinja -Bbuild -DDOWNLOAD_DEPENDENCIES=1 -DENABLE_Z3=1 -DBUILD_TESTING=On -DENABLE_REGRESSION=On
ninja -C build
ctest --test-dir build -j"$(nproc)" -L esbmc --timeout 120
```

{{% /details %}}

{{% details title="Optional: enable a frontend or extra solvers" closed="true" %}}
For Python, Solidity or IBEX support see
[Optional frontends](#optional-frontends). For a multi-solver build see
[Building with all solvers](#building-with-all-solvers). {{% /details %}}

{{% /steps %}} {{< /tab >}}

{{< tab name="Fedora" >}} {{% steps %}}

### Install prerequisites

```sh
sudo dnf install gcc-c++ cmake ninja-build git bison flex python3 boost-devel z3-devel glibc-devel.i686 libstdc++-devel.i686
```

LLVM/Clang, fmt, nlohmann-json, yaml-cpp and immer are fetched by
`-DDOWNLOAD_DEPENDENCIES=1`; Z3 comes from the system `z3-devel` package. The
flag is required on Fedora because `immer` has no Fedora package.
`glibc-devel.i686` and `libstdc++-devel.i686` are the 32-bit C runtime headers
used to build ESBMC's 32-bit operational models.

### Get the source

```sh
git clone https://github.com/esbmc/esbmc.git
cd esbmc
```

### Configure and build

```sh
CXX=g++ CC=gcc cmake -GNinja -Bbuild -DDOWNLOAD_DEPENDENCIES=1 -DENABLE_Z3=1 -DBUILD_TESTING=On -DENABLE_REGRESSION=On
ninja -C build
```

The binary is written to `build/src/esbmc/esbmc`.

{{% details title="Optional: skip 32-bit support" closed="true" %}} If you do
not need 32-bit verification, drop the two `.i686` packages and add
`-DENABLE_BUNDLE_LIBC_32BIT=Off`. {{% /details %}}

{{% details title="Optional: enable a frontend or extra solvers" closed="true" %}}
For Python, Solidity or IBEX support see
[Optional frontends](#optional-frontends). For a multi-solver build see
[Building with all solvers](#building-with-all-solvers). {{% /details %}}

{{% /steps %}} {{< /tab >}}

{{< tab name="macOS" >}} {{% steps %}}

### Install prerequisites

```sh
brew install llvm@21 z3 boost cmake ninja python bison
```

> [!NOTE] On macOS, `-DDOWNLOAD_DEPENDENCIES` downloads no LLVM. Without
> `-DLLVM_DIR` it uses Homebrew's `llvm@22`.

### Get the source

```sh
git clone https://github.com/esbmc/esbmc.git
cd esbmc
```

### Configure and build

```sh
cmake -GNinja -Bbuild -DDOWNLOAD_DEPENDENCIES=1 -DENABLE_Z3=1 \
  -DLLVM_DIR=$(brew --prefix llvm@21)/lib/cmake/llvm \
  -DClang_DIR=$(brew --prefix llvm@21)/lib/cmake/clang \
  -DZ3_DIR=$(brew --prefix z3)
ninja -C build
```

The binary is written to `build/src/esbmc/esbmc`.

{{% details title="Easiest: use the helper script" closed="true" %}} The
repository ships `scripts/build-esbmc-mac.sh`, which creates the build folder,
optionally installs Boolector/Bitwuzla, and installs `esbmc` globally:

```sh
./scripts/build-esbmc-mac.sh
```

{{% /details %}}

{{% details title="Xcode SDK" closed="true" %}} A full Xcode or the Command Line
Tools SDK is required — macOS keeps the C library headers inside the SDK rather
than in `/usr/include`. CMake detects it automatically (`CMAKE_OSX_SYSROOT`,
then `xcrun --show-sdk-path`) and stores it in `C2GOTO_SYSROOT`; pass
`-DC2GOTO_SYSROOT=<path to MacOSX.sdk>` only to override that choice. If
`xcrun --show-sdk-path` fails, install the tools with `xcode-select --install`.

A build that ends up with no SDK fails while generating the libc models, with
`complex.c:1:10: fatal error: 'complex.h' file not found`. {{% /details %}}

{{% /steps %}} {{< /tab >}}

{{< tab name="FreeBSD" >}} {{% steps %}}

### Install prerequisites

```sh
pkg install git cmake ninja python3 z3 bison flex boost-all
```

ESBMC needs 32-bit libraries on FreeBSD — make sure the `lib32` set is
installed. ESBMC's CI does not build on FreeBSD, so these steps are not tested
regularly.

### Provide an LLVM/Clang toolchain

ESBMC needs LLVM/Clang 18 or newer, and neither ESBMC's LLVM download nor the
upstream LLVM releases provide a FreeBSD build of those versions. Install the
`llvm18` package, which places LLVM and Clang (with their CMake files) under
`/usr/local/llvm18`:

```sh
pkg install llvm18
```

### Get the source, configure and build

```sh
git clone https://github.com/esbmc/esbmc.git && cd esbmc
cmake -GNinja -Bbuild -DDOWNLOAD_DEPENDENCIES=1 -DENABLE_Z3=1 -DZ3_DIR=/usr/local \
  -DLLVM_DIR=/usr/local/llvm18/lib/cmake/llvm -DClang_DIR=/usr/local/llvm18/lib/cmake/clang
ninja -C build
```

The binary is written to `build/src/esbmc/esbmc`.

{{% /steps %}} {{< /tab >}}

{{< tab name="Windows" >}} {{% steps %}}

### Install the toolchain

- [Visual Studio](https://visualstudio.microsoft.com/) with the **Desktop
  development with C++** workload (install the English language pack even on
  non-English systems).
- [Chocolatey](https://chocolatey.org/) and
  [vcpkg](https://github.com/microsoft/vcpkg) (integrate vcpkg with your
  system).
- Check the repository out with **LF** line endings — CRLF will not work.

### Install dependencies

```bat
vcpkg.exe install boost-filesystem:x64-windows-static boost-dll:x64-windows-static boost-multiprecision:x64-windows-static boost-date-time:x64-windows-static boost-test:x64-windows-static boost-multi-index:x64-windows-static boost-crc:x64-windows-static boost-property-tree:x64-windows-static boost-process:x64-windows-static boost-uuid:x64-windows-static boost-program-options:x64-windows-static boost-iostreams:x64-windows-static
choco install winflexbison gnuwin32-coreutils.portable
```

LLVM/Clang (the upstream 22.1.4 Windows release) and Z3 are fetched by
`-DDOWNLOAD_DEPENDENCIES=On`, so they are not installed here.

### Configure and build

From PowerShell in the source tree, with vcpkg installed at `C:\vcpkg`:

```powershell
mkdir build
cd build
cmake.exe .. -A x64 -DVCPKG_TARGET_TRIPLET=x64-windows-static -DCMAKE_TOOLCHAIN_FILE=C:\vcpkg\scripts\buildsystems\vcpkg.cmake -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_INSTALL_PREFIX:PATH=C:/deps/esbmc -DDOWNLOAD_DEPENDENCIES=On -DENABLE_Z3=ON -DENABLE_SMTLIB=OFF
cmake --build . --target INSTALL --config RelWithDebInfo
```

The `INSTALL` target puts the binary at `C:\deps\esbmc\bin\esbmc.exe`, from
`CMAKE_INSTALL_PREFIX`. This mirrors `scripts/build.ps1`, which ESBMC's Windows
CI runs; the script additionally enables the Python, Solidity and Jimple
frontends and the regression tests.

{{% details title="Build inside WSL" closed="true" %}} With
[WSL](https://docs.microsoft.com/en-us/windows/wsl/install-win10) you can build
ESBMC exactly as on Linux — follow the **Ubuntu / Debian** tab. {{% /details %}}

{{% /steps %}} {{< /tab >}}

{{< /tabs >}}

## Debugging the C++ frontend

A debug build of Clang greatly helps when debugging ESBMC's Clang-based C++
converter, since it lets you step into the Clang AST as ESBMC walks it. See
[Rafael's guide](https://github.com/esbmc/esbmc/wiki/Windows-Build#llvm) for
building LLVM from source.

## Dependency reference

| package   | required | minimum checked by CMake | version in the recipes on this page |
| --------- | -------- | ------------------------ | ----------------------------------- |
| clang     | yes      | 18                       | 18 to 22                            |
| boost     | yes      | not checked              | 1.77 or newer                       |
| CMake     | yes      | 3.22                     |                                     |
| Bitwuzla  | no       | 0.4                      | 0.9.0                               |
| Boolector | no       | 3.2.0                    | 3.2.3                               |
| CVC4      | no       | 1.6                      | commit `b826fc8ae95fc`              |
| CVC5      | no       | 1.0.2                    | 1.1.2                               |
| MathSAT   | no       | 5.5.4                    | 5.5.4                               |
| Yices     | no       | 2.6.1                    | 2.6.4 (2.7 also supported)          |
| Z3        | no       | 4.8.9                    | 4.13.3                              |

The minimum versions come from the `*_MIN_VERSION` checks in
`src/solvers/*/CMakeLists.txt` and can change between releases. For all
available CMake options, see
[Options.cmake](https://github.com/esbmc/esbmc/blob/master/scripts/cmake/Options.cmake).

## Building with sanitizers

`-DENABLE_SANITIZERS=<list>` instruments the build, independently of
`CMAKE_BUILD_TYPE`. It accepts a comma- or semicolon-separated list drawn from
`address`, `thread`, `leak`, `memory` and `undefined` (the `asan` / `tsan` /
`lsan` / `msan` / `ubsan` spellings are accepted too), and an unknown name is a
configure error:

```sh
cmake -GNinja -Bbuild -S . -DDOWNLOAD_DEPENDENCIES=On -DENABLE_Z3=On \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_SANITIZERS=address,undefined
```

Only the instrumentation comes from this option; the optimisation and debug
level stay with the build type, so any build type can be sanitized. ASan is
built with `-fsanitize-recover=address`, so — combined with
`ASAN_OPTIONS=halt_on_error=0` — a run reports several findings instead of
aborting on the first. The older `-DCMAKE_BUILD_TYPE=Sanitizer` with
`-DSANITIZER_TYPE=ASAN`, and `scripts/build.sh -s ASAN`, still work.

## Building with profile-guided optimization

With Clang or AppleClang, `-DESBMC_PGO=generate` builds an instrumented
`esbmc` that writes a profile on every run, and `-DESBMC_PGO=use` rebuilds
it with those profiles merged. Train it on programs like the ones you verify:

```sh
cmake -GNinja -Bbuild-gen -S . <your options> -DESBMC_PGO=generate
ninja -C build-gen esbmc
LLVM_PROFILE_FILE=$PWD/prof/esbmc-%p.profraw build-gen/src/esbmc/esbmc file.c
llvm-profdata merge -o esbmc.profdata prof/*.profraw
cmake -GNinja -Bbuild -S . <your options> -DESBMC_PGO=use \
  -DESBMC_PGO_PROFILE=$PWD/esbmc.profdata
ninja -C build esbmc
```

Use the `llvm-profdata` that matches the compiler (`xcrun llvm-profdata` with
AppleClang). `ESBMC_PGO` cannot be combined with `ENABLE_COVERAGE`, and other
compilers build without it, with a warning. How much it helps depends on how
closely the training runs match the programs you verify.

## Optional frontends

These are extra CMake flags added to the configure step in any platform tab
above.

{{% details title="Python" closed="true" %}} Add `-DENABLE_PYTHON_FRONTEND=On`
to the configure step:

```sh
cmake -GNinja -Bbuild -DDOWNLOAD_DEPENDENCIES=1 -DENABLE_Z3=1 -DENABLE_PYTHON_FRONTEND=On
```

`ast2json` is vendored in the source tree, so no `pip install` is needed.
Optionally install [mypy](https://mypy-lang.org/) (e.g. `pipx install mypy`) for
Python type checks. {{% /details %}}

{{% details title="Solidity" closed="true" %}} Add
`-DENABLE_SOLIDITY_FRONTEND=On` to the configure step. The Solidity frontend
verifies smart contracts against predefined safety properties (bounds, overflow,
underflow) and user-defined assertions. {{% /details %}}

{{% details title="Java and Kotlin (Jimple)" closed="true" %}} Add
`-DENABLE_JIMPLE_FRONTEND=On` to the configure step. The frontend reads Jimple
converted to JSON; see [Java and Kotlin](/docs/jimple) for producing the input.
{{% /details %}}

{{% details title="Ladder Diagram (IEC 61131-3)" closed="true" %}} Add
`-DENABLE_LD_FRONTEND=On` to the configure step; see
[Ladder Diagram usage](/docs/ld/usage). {{% /details %}}

{{% details title="Rust (experimental)" closed="true" %}} Add
`-DENABLE_RUST_FRONTEND=On -DRUSTC=<absolute path to rustc>` to the configure
step ([#12025](https://github.com/esbmc/esbmc/pull/12025)), or pass `-R ON` to
`scripts/build.sh`, which also installs the toolchain through `rustup`. The configure step
(`src/rust-frontend/CMakeLists.txt`) stops with an error unless:

- the host is Linux x86_64 or macOS arm64;
- `RUSTC` is the pinned nightly toolchain, `nightly-2026-05-01` (rustc commit
  `f53b654a8`), with its `rustc-dev` component installed.

`ninja install` puts `esbmc-rust-driver` next to `esbmc`. Keep the two together.
The helper links glibc dynamically even with `-DBUILD_STATIC=On`, so it needs a
glibc at least as new as the build machine's.
{{% /details %}}

{{% details title="IBEX (interval constraint solving)" closed="true" %}} Enables
`--goto-contractor`. Install IBEX following its
[instructions](http://ibex-team.github.io/ibex-lib/install.html), then:

```sh
cmake -GNinja -Bbuild -DENABLE_GOTO_CONTRACTOR=ON -DIBEX_DIR=path-to-ibex
```

With `-DDOWNLOAD_DEPENDENCIES=On` and no `IBEX_DIR`, CMake downloads and builds
IBEX 2.9.1 itself. That works on Linux x86_64 and macOS arm64, where
`scripts/build.sh` turns the contractor on; IBEX's bundled math library does not
support Linux ARM64 or Intel macOS.

{{% /details %}}

## API documentation

Add `-DBUILD_DOC=On` to the configure step to build the Doxygen API reference
alongside ESBMC (requires `doxygen` and `graphviz`). See the
[API Reference](/docs/development/api-reference) guide for details.

## Building with all solvers

ESBMC supports **Bitwuzla**, **Boolector**, **CVC4**, **CVC5**, **MathSAT**,
**Yices 2** and **Z3**. All are optional, but without at least one solver ESBMC
cannot verify most programs. For a single-solver build, the platform tabs above
are enough.

ESBMC can additionally drive **Bitwuzllob** — Bitwuzla running on the massively
parallel [Mallob](https://satres.kikit.kit.edu/) platform — as an external
process; see [Using Bitwuzllob](#using-bitwuzllob) below. It needs no build-time
setup (the backend is enabled by default, `-DENABLE_BITWUZLLOB=ON`).

The recipe below mirrors the multi-solver build used in ESBMC's CI: build each
solver into the project directory, then point the configure step at them. Build
only the solvers you need.

{{% steps %}}

### Prepare a Clang/LLVM toolchain

For a static build, let ESBMC download Clang/LLVM:

```sh
ESBMC_CLANG=-DDOWNLOAD_DEPENDENCIES=On
ESBMC_STATIC=ON
```

A static build passes `-static` to the linker, so every system library ESBMC
(and the downloaded LLVM) depends on must be available as a static archive.
On Ubuntu, make sure the `.a` variants are installed, e.g. `sudo apt-get install
zlib1g-dev` (provides `libz.a`); without it the configure step fails with
`ld: attempted static link of dynamic object .../libz.so`. If in doubt, use the
shared build below, or drive the static build through `./scripts/build.sh`,
which provisions the static toolchain the same way ESBMC's release CI does.

For a shared build, use the system LLVM/Clang instead. Because this recipe does
not pass `-DDOWNLOAD_DEPENDENCIES`, the fmt, nlohmann-json, yaml-cpp and immer
libraries must also come from the system. Use **Clang 18 or newer**: current
ESBMC uses the C++23 explicit-object-parameter ("deducing this") API added in
Clang 18, so older toolchains such as `llvm-16` no longer compile it and fail
with `'clang::CXXMethodDecl' has no member named
'isExplicitObjectMemberFunction'`. ESBMC's CI builds this configuration with
Clang 21; any version `>= 18` works. Ubuntu example:

```sh
sudo apt-get install libclang-18-dev libclang-cpp18-dev \
  libfmt-dev nlohmann-json3-dev libyaml-cpp-dev libimmer-dev
ESBMC_CLANG="-DLLVM_DIR=/usr/lib/llvm-18/lib/cmake/llvm -DClang_DIR=/usr/lib/cmake/clang-18"
ESBMC_STATIC=OFF
```

`libclang-18-dev` ships `/usr/lib/cmake/clang-18/ClangConfig.cmake`, which
`find_package(Clang)` needs; without it the configure step fails with
`Could not find a package configuration file provided by "Clang"`. Depending on
how your system LLVM was packaged you may also need `libzstd-dev` and
`libcurlpp-dev`, which its CMake targets pull in. If your distribution does not
package Clang 18 or newer, install one from <https://apt.llvm.org> and bump the
version number in the package names and paths above.

Keep `LLVM_DIR` and `Clang_DIR` on the **same** toolchain version. Mixing them
(e.g. `LLVM_DIR` on `llvm-16` while `Clang_DIR` is `clang-18`) links
`libLLVM-16` against `libclang-cpp-18` and fails late with
`undefined reference … DSO missing from command line`; ESBMC now stops such a
configuration at CMake time. When switching compiler versions, reconfigure in a
fresh build directory — a stale `CMakeCache.txt` keeps the old paths.

### Build the solvers

{{% details title="Boolector" closed="true" %}}

```sh
git clone --depth=1 --branch=3.2.3 https://github.com/boolector/boolector && cd boolector && ./contrib/setup-lingeling.sh && ./contrib/setup-btor2tools.sh && ./configure.sh --prefix $PWD/../boolector-release && cd build && make -j9 && make install && cd ../..
```

{{% /details %}}

{{% details title="Z3" closed="true" %}}

```sh
# Linux
wget https://github.com/Z3Prover/z3/releases/download/z3-4.13.3/z3-4.13.3-x64-glibc-2.35.zip && unzip z3-4.13.3-x64-glibc-2.35.zip && mv z3-4.13.3-x64-glibc-2.35 z3
# macOS
brew install z3 && cp -rp $(brew info z3 | egrep "/usr[/a-zA-Z\.0-9]+ " -o) z3
```

{{% /details %}}

{{% details title="Bitwuzla" closed="true" %}} Requires MPFR >= 4.2.1
(`apt-get install libmpfr-dev` / `brew install mpfr`) and Meson
(`pip install meson`).

```sh
git clone --depth=1 --branch=0.9.0 https://github.com/bitwuzla/bitwuzla.git && cd bitwuzla && ./configure.py --prefix $PWD/../bitwuzla-release && cd build && meson install && cd ../..
```

{{% /details %}}

{{% details title="CVC4 (Linux only)" closed="true" %}}

```sh
pip3 install toml && git clone https://github.com/CVC4/CVC4.git && cd CVC4 && git reset --hard b826fc8ae95fc && ./contrib/get-antlr-3.4 && ./configure.sh --optimized --prefix=../cvc4 --static --no-static-binary && cd build && make -j4 && make install && cd ../..
```

{{% /details %}}

{{% details title="CVC5" closed="true" %}}

```sh
pip3 install toml && git clone https://github.com/CVC5/CVC5.git && cd CVC5 && git switch --detach cvc5-1.1.2 && ./configure.sh --prefix=../cvc5 --auto-download --static --no-static-binary && cd build && make -j4 && make install && cd ../..
```

{{% /details %}}

{{% details title="MathSAT" closed="true" %}}

```sh
# Linux
wget http://mathsat.fbk.eu/release/mathsat-5.5.4-linux-x86_64.tar.gz -O mathsat.tar.gz && tar xf mathsat.tar.gz && mv mathsat-5.5.4-linux-x86_64 mathsat
# macOS
wget http://mathsat.fbk.eu/release/mathsat-5.5.4-darwin-libcxx-x86_64.tar.gz -O mathsat.tar.gz && tar xf mathsat.tar.gz && mv mathsat-5.5.4-darwin-libcxx-x86_64 mathsat && ln -s /usr/local/include/gmp.h mathsat/include/gmp.h
```

{{% /details %}}

{{% details title="Yices (Linux)" closed="true" %}} Yices needs a static GMP
first:

```sh
wget https://gmplib.org/download/gmp/gmp-6.1.2.tar.xz && tar xf gmp-6.1.2.tar.xz && cd gmp-6.1.2 && ./configure --prefix $PWD/../gmp --disable-shared ABI=64 CFLAGS=-fPIC CPPFLAGS=-DPIC && make -j4 && make install && cd ..
git clone https://github.com/SRI-CSL/yices2.git && cd yices2 && git checkout Yices-2.6.4 && autoreconf -fi && ./configure --prefix $PWD/../yices --with-static-gmp=$PWD/../gmp/lib/libgmp.a && make -j9 && make static-lib && make install && cp ./build/x86_64-pc-linux-gnu-release/static_lib/libyices.a ../yices/lib && cd ..
```

{{% /details %}}

### Configure and build ESBMC

Pass the directories of the solvers you built. Drop the flags for any solver you
skipped.

```sh
cd esbmc && cmake -GNinja -Bbuild -DBUILD_TESTING=On -DENABLE_REGRESSION=On \
  $ESBMC_CLANG -DBUILD_STATIC=${ESBMC_STATIC:-ON} \
  -DBoolector_DIR=$PWD/../boolector-release -DZ3_DIR=$PWD/../z3 \
  -DENABLE_MATHSAT=ON -DMathsat_DIR=$PWD/../mathsat \
  -DENABLE_YICES=On -DYices_DIR=$PWD/../yices -DCVC4_DIR=$PWD/../cvc4 \
  -DCVC5_DIR=$PWD/../cvc5 \
  -DGMP_DIR=$PWD/../gmp -DBitwuzla_DIR=$PWD/../bitwuzla-release \
  -DCMAKE_INSTALL_PREFIX:PATH=$PWD/../release
ninja -C build && ninja -C build install
```

`ninja -C build install` puts ESBMC in a `release` folder next to the `esbmc`
checkout (`$PWD/../release` above), so from the checkout the binary is
`../release/bin/esbmc`. Before installing, the same binary is at
`build/src/esbmc/esbmc`. Add `-DCMAKE_BUILD_TYPE=Debug` to enable ESBMC's
internal assertions.

{{% /steps %}}

## Using Bitwuzllob

Bitwuzllob (Schreiber, Niemetz, Preiner — TACAS'26) integrates Bitwuzla into
the massively parallel Mallob platform, distributing the bit-blasted SAT
queries across hundreds of cores. Mallob is an MPI program that cannot be
linked into ESBMC, so the `--bitwuzllob` backend writes the verification
condition to an SMT-LIB2 file and runs Mallob's one-shot *mono* mode on it as
an external process. Notes:

- **Linux only** (Mallob supports x86/ARM Linux). Build Mallob with the SMT
  application engine following the artifact of the TACAS'26 paper
  (https://doi.org/10.5281/zenodo.17478480), and make sure the `mallob` binary
  and its MPI runtime are available.
- The command is configurable via `--bitwuzllob-prog`; every `%f` is replaced
  by the formula file (default: `mallob -mono=%f -mono-app=SMT`). For example:
  `esbmc file.c --bitwuzllob --bitwuzllob-prog "mpirun -np 8 mallob -mono=%f -mono-app=SMT"`.
- A terminated mono process cannot answer model queries, so building a
  counterexample additionally needs a local interactive SMT-LIB2 solver via
  `--bitwuzllob-model-prog` (e.g. `"z3 -in"` or `"bitwuzla"`); it replays the
  same formula and serves the `(get-value ...)` queries. Alternatively pass
  `--result-only` to skip the counterexample.
- One-shot mono mode serves a single `(check-sat)`, so incremental strategies
  (`--incremental-bmc`, `--k-induction`, ...) are rejected — use a linked
  solver such as `--bitwuzla` for those. Like Bitwuzla, Bitwuzllob is
  bit-vector-only and cannot serve `--ir`/`--ir-ieee`.

## Advanced

{{% details title="Build in a Docker container" closed="true" %}} A minimal
Debian-based image that builds ESBMC with Z3, letting
`-DDOWNLOAD_DEPENDENCIES=1` fetch LLVM/Clang and the libraries:

```dockerfile
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build git bison flex \
      python3 libboost-all-dev g++-multilib \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth=1 https://github.com/esbmc/esbmc.git /esbmc
WORKDIR /esbmc
RUN cmake -GNinja -Bbuild -DDOWNLOAD_DEPENDENCIES=1 -DENABLE_Z3=1 \
    && ninja -C build
```

Build the image with `docker build -t esbmc .`; the binary is at
`/esbmc/build/src/esbmc/esbmc`. {{% /details %}}

{{% details title="Shared (dynamic) builds" closed="true" %}} A non-static ESBMC
links against system libraries/solvers. Shared linking is the default when CMake
is invoked with `-DBUILD_STATIC=Off` (or the variable unset).

When Clang is built with `CLANG_LINK_CLANG_DYLIB=On`, ESBMC links the dynamic
`libclang-cpp` and does not bundle Clang's headers. Header bundling is
controlled by `ESBMC_CLANG_HEADERS_BUNDLED` (`On`/`Off`/`detect`); the default
`detect` bundles headers only for static Clang links. Not bundling speeds up
source translation by avoiding a temporary header-extraction directory, but
ESBMC must be recompiled when the system Clang is updated. {{% /details %}}

{{% details title="CHERI-C support (experimental)" closed="true" %}}
CHERI-enabled ESBMC uses
[CHERI Clang](https://github.com/CTSRD-CHERI/llvm-project) (release 20210817,
clang 13). Build it, then configure ESBMC against it:

> [!WARNING]
>
> ESBMC's configure step rejects LLVM/Clang older than 18, so
> this clang 13 recipe (and the `clang-cheri-17` archive that
> `-DESBMC_CHERI=On -DDOWNLOAD_DEPENDENCIES=On` fetches) currently fails at
> configure time with `ESBMC requires LLVM/Clang >= 18`.

```sh
wget https://github.com/CTSRD-CHERI/llvm-project/archive/refs/tags/cheri-rel-20210817.tar.gz
sudo apt-get install lld
tar xf cheri-rel-20210817.tar.gz && mkdir clang13 && cd llvm-project-cheri-rel-20210817 && mkdir build && cd build
cmake -GNinja -S ../llvm -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_PROJECTS='llvm;clang' -DLLVM_INSTALL_BINUTILS_SYMLINKS=TRUE -DLLVM_ENABLE_LIBXML2=FALSE -DLLVM_ENABLE_ZLIB=FALSE '-DLLVM_TARGETS_TO_BUILD=AArch64;ARM;Mips;RISCV;X86;host' -DCMAKE_INSTALL_PREFIX=../../clang13
ninja && ninja install && cd ../..
ESBMC_CLANG=$(echo -D{LLVM,Clang}_DIR=$PWD/clang13)
```

A CHERI sysroot is needed for programs that use the C standard library. The
[cheribuild](https://github.com/CTSRD-CHERI/cheribuild) tool is the recommended
way to obtain one:

```sh
git clone https://github.com/CTSRD-CHERI/cheribuild.git && cd cheribuild && python3 cheribuild.py cheribsd-sdk-riscv64-purecap -d
```

Then configure ESBMC with:

```sh
-DESBMC_CHERI=On -DESBMC_CHERI_HYBRID_SYSROOT=<path> -DESBMC_CHERI_PURECAP_SYSROOT=<path>
```

e.g. `<path>` pointing at `$HOME/cheri/output/sdk/sysroot-riscv64-purecap`.
{{% /details %}}

{{% details title="Fuzzing targets" closed="true" %}} ESBMC ships libFuzzer
targets. They must be built with Clang, so configure ESBMC to use it and enable
fuzzing:

```sh
cmake -GNinja -Bbuild -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DENABLE_FUZZER=1
```

Passing the compiler options for the first time clears the CMake cache, so some
variables may need to be re-set. {{% /details %}}
