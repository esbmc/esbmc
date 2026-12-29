#!/usr/bin/env bash

set -euo pipefail

on_error() {
  local line="$1"
  local cmd="$2"
  echo "[x] build.sh failed at line ${line}: ${cmd}" >&2
}
trap 'on_error "$LINENO" "$BASH_COMMAND"' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

OS="$(uname -s)"
ARCH="$(uname -m)"

SUDO=""
if [[ "$(id -u)" -ne 0 ]]; then
  SUDO="sudo"
fi

# Set arguments that should be available for every OS.
BASE_ARGS=(
  "-DDOWNLOAD_DEPENDENCIES=On"
  "-GNinja"
  "-DENABLE_CSMITH=On"
  "-DBUILD_TESTING=On"
  "-DENABLE_REGRESSION=On"
  "-DENABLE_SOLIDITY_FRONTEND=On"
  "-DENABLE_JIMPLE_FRONTEND=On"
  "-DENABLE_PYTHON_FRONTEND=On"
  "-DCMAKE_INSTALL_PREFIX:PATH=$ROOT_DIR/release"
)

SOLVER_FLAGS=(
  "-DENABLE_BOOLECTOR=On"
  "-DENABLE_YICES=Off"
  "-DENABLE_BITWUZLA=On"
  "-DENABLE_GOTO_CONTRACTOR=On"
  "-DACADEMIC_BUILD=Off"
)

COMPILER_ENV=()

STATIC=""
COVERAGE=OFF
LINKER=""
RUST=OFF
PORTABLE=OFF
# The frontend links this exact compiler; see src/rust-frontend/CMakeLists.txt.
RUST_TOOLCHAIN="nightly-2026-05-01"
# ESBMC uses Clang-18 APIs (e.g. isExplicitObjectMemberFunction); 18 is the
# minimum supported toolchain on every platform (mirrors
# MIN_SUPPORTED_LLVM_VERSION_MAJOR in CMakeLists.txt).
MIN_CLANG_VERSION=18
CLANG_VERSION="$MIN_CLANG_VERSION"

GMP_VERSION="6.3.0"
GMP_TARBALL="gmp-${GMP_VERSION}.tar.xz"
DEPS_CACHE_DIR="$ROOT_DIR/.deps"
GMP_ARCHIVE_PATH="$DEPS_CACHE_DIR/$GMP_TARBALL"

PLATFORM_CONFIGURED=0
FETCH_DONE=0

PACKAGE_INSTALL_CMD=()

error() {
  echo "error: $*" >&2
  exit 1
}

log() {
  echo "[~] $*"
}

validate_clang_version() {
  if ! [[ "$CLANG_VERSION" =~ ^[0-9]+$ ]]; then
    error "invalid clang version '$CLANG_VERSION': expected numeric major version"
  fi

  if (( CLANG_VERSION < MIN_CLANG_VERSION )); then
    error "ESBMC requires llvm/clang >= ${MIN_CLANG_VERSION}; got $CLANG_VERSION"
  fi
}

require_on_off() {
  local opt_name="$1"
  local opt_value="$2"
  if [[ "$opt_value" != "ON" && "$opt_value" != "OFF" ]]; then
    error "invalid value '$opt_value' for $opt_name: expected ON or OFF"
  fi
}

run_with_sudo() {
  if [[ -n "$SUDO" ]]; then
    "$SUDO" "$@"
  else
    "$@"
  fi
}

ensure_build_dir() {
  mkdir -p build
}

configure_project() {
  ensure_build_dir
  cd build
  local cmake_args=(
    "${BASE_ARGS[@]}"
    "${SOLVER_FLAGS[@]}"
    "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"
  )
  local cmd=()
  if [[ ${#COMPILER_ENV[@]} -gt 0 ]]; then
    cmd=(env "${COMPILER_ENV[@]}" cmake .. "${cmake_args[@]}")
  else
    cmd=(cmake .. "${cmake_args[@]}")
  fi

  printf "Running CMake:"
  printf " %q" "${cmd[@]}"
  echo
  # GitHub's release CDN fails single requests (HTTP 618). A failed fetch
  # leaves no stamp, so configuring again retries just that download.
  local attempt
  for attempt in 1 2 3; do
    "${cmd[@]}" 2>&1 | tee cmake-configure.log && break
    grep -qE 'download failed|Failed to download|unable to access|Could not resolve host' cmake-configure.log ||
      error "CMake configure failed"
    [[ $attempt -lt 3 ]] || error "CMake configure failed to download a dependency 3 times"
    log "A dependency download failed; configuring again in 30 s"
    sleep 30
  done
  cd "$ROOT_DIR"
}

check_configured_build() {
  [[ -f "$ROOT_DIR/build/CMakeCache.txt" ]] || error "build is not configured. Run '$0 deps [flags]' first"
}

download_file_with_fallback() {
  local output="$1"
  shift
  local url

  for url in "$@"; do
    echo "Trying $url ..."
    if command -v wget >/dev/null 2>&1; then
      if wget -q --show-progress -O "$output" "$url"; then
        return 0
      fi
    fi
  done

  return 1
}

fetch_gmp_source() {
  mkdir -p "$DEPS_CACHE_DIR"

  if [[ -f "$GMP_ARCHIVE_PATH" ]]; then
    log "Using cached $GMP_TARBALL"
    return
  fi

  log "Fetching $GMP_TARBALL"
  download_file_with_fallback \
    "$GMP_ARCHIVE_PATH" \
    "https://ftp.gnu.org/gnu/gmp/$GMP_TARBALL" \
    "https://mirrors.kernel.org/gnu/gmp/$GMP_TARBALL" \
    "https://ftpmirror.gnu.org/gmp/$GMP_TARBALL" \
    || error "failed to download $GMP_TARBALL"
}

# Configure flags once per invocation.
prepare_platform_config() {
  if [[ "$PLATFORM_CONFIGURED" -eq 1 ]]; then
    return
  fi

  case "$OS" in
    Linux)
      if [[ -z "$STATIC" ]]; then
        STATIC=ON
      fi

      if [[ "$STATIC" == "OFF" ]]; then
        BASE_ARGS+=(
          "-DClang_DIR=/usr/lib/cmake/clang-$CLANG_VERSION"
          "-DLLVM_DIR=/usr/lib/llvm-$CLANG_VERSION/lib/cmake/llvm"
          "-DZ3_DIR=/usr"
        )
        log "Configuring shared Ubuntu build with Clang-$CLANG_VERSION frontend"
      else
        log "Configuring static Ubuntu build"
      fi

      # GCC 14 is the modules baseline; see the TODO in CMakeLists.txt.
      if [[ ${#COMPILER_ENV[@]} -eq 0 && -z "${CC:-}${CXX:-}" ]]; then
        COMPILER_ENV=(CC=gcc-14 CXX=g++-14)
      fi

      BASE_ARGS+=("-DBUILD_STATIC=$STATIC")
      SOLVER_FLAGS+=("-DENABLE_Z3=ON" "-DENABLE_CVC5=On")

      if [[ "$ARCH" == "aarch64" ]]; then
        log "Detected ARM64 Linux"
        SOLVER_FLAGS+=(
          "-DENABLE_GOTO_CONTRACTOR=OFF"
          "-DENABLE_CVC5=Off"
        )
        BASE_ARGS+=("-DENABLE_BUNDLE_LIBC_32BIT=OFF")
        # c2goto stubs sol64 out on ARM64, where clang has no _BitInt > 128
        # (src/c2goto/CMakeLists.txt), so the frontend would build against an
        # empty model and every esbmc-solidity test would abort. Off here also
        # unregisters that suite in regression/CMakeLists.txt.
        BASE_ARGS+=("-DENABLE_SOLIDITY_FRONTEND=OFF")
      fi
      ;;

    Darwin)
      if [[ -z "$STATIC" ]]; then
        STATIC=OFF
      fi
      log "Configuring macOS build with llvm/clang ${CLANG_VERSION} (static=$STATIC)"

      BASE_ARGS+=(
        "-DBUILD_STATIC=$STATIC"
        "-DLLVM_DIR=/opt/homebrew/opt/llvm@$CLANG_VERSION"
        "-DClang_DIR=/opt/homebrew/opt/llvm@$CLANG_VERSION"
      )
      if [[ "$PORTABLE" == "ON" ]]; then
        BASE_ARGS+=("-DESBMC_CLANG_HEADERS_BUNDLED=On")
      fi

      SOLVER_FLAGS+=("-DENABLE_Z3=ON")
      # IBEX's bundled MathLib has an Apple silicon port but rejects Intel
      # macOS (ibex-team/ibex-lib#567), so only arm64 keeps the contractor.
      if [[ "$ARCH" != "arm64" ]]; then
        SOLVER_FLAGS+=("-DENABLE_GOTO_CONTRACTOR=OFF")
      fi
      ;;

    *)
      error "unsupported OS '$OS'"
      ;;
  esac

  PLATFORM_CONFIGURED=1
}

collect_ubuntu_packages() {
  prepare_platform_config

  UBUNTU_PACKAGES=(
    python-is-python3
    pkg-config
    csmith
    python3
    libbz2-dev
    liblzma-dev
    git
    unzip
    wget
    curl
    libcsmith-dev
    gperf
    cmake
    bison
    flex
    llvm
    linux-libc-dev
    libboost-date-time-dev
    libboost-program-options-dev
    libboost-iostreams-dev
    libboost-system-dev
    libboost-filesystem-dev
    libmpfr-dev
    ninja-build
    ccache
    python3-setuptools
    libncurses-dev
    python3-pip
    python3-toml
    default-jdk
    tar
    xz-utils
    z3
  )

  if [[ "$ARCH" != "aarch64" ]]; then
    UBUNTU_PACKAGES+=(g++-multilib)
  else
    # No multilib on aarch64, but plain g++ still has to be there: the tests
    # passing --no-abstracted-cpp-includes reach for the system <cctype>,
    # <cassert> and friends, which only libstdc++-dev provides.
    log "Skipping g++-multilib on aarch64; installing g++ for libstdc++ headers"
    UBUNTU_PACKAGES+=(g++)
  fi

  if [[ "${COMPILER_ENV[*]}" == *g++-14* ]]; then
    UBUNTU_PACKAGES+=(g++-14)
  fi

  if [[ "$LINKER" == mold || "$LINKER" == lld ]]; then
    UBUNTU_PACKAGES+=("$LINKER")
  fi

  if [[ "$COVERAGE" == "ON" ]]; then
    UBUNTU_PACKAGES+=(lcov)
  fi

  if [[ "$STATIC" == "OFF" ]]; then
    UBUNTU_PACKAGES+=(
      "llvm-$CLANG_VERSION-dev"
      "libclang-$CLANG_VERSION-dev"
      "libclang-cpp${CLANG_VERSION}-dev"
      # Ships /usr/lib/cmake/clang-N (ClangConfig.cmake); no -dev package has it.
      "clang-$CLANG_VERSION"
      libz3-dev
    )
  fi
}

collect_macos_formulae() {
  prepare_platform_config

  MACOS_FORMULAE=(
    cmake
    z3
    gmp
    mpfr
    csmith
    boost
    ninja
    ccache
    python@3.12
    automake
    bison
    flex
    "llvm@$CLANG_VERSION"
  )
}

set_linux_install_command_for_missing() {
  local missing=("$@")
  PACKAGE_INSTALL_CMD=(apt-get install -y "${missing[@]}")
  if [[ -n "$SUDO" ]]; then
    PACKAGE_INSTALL_CMD=("$SUDO" "${PACKAGE_INSTALL_CMD[@]}")
  fi
}

set_macos_install_command_for_missing() {
  local missing=("$@")
  PACKAGE_INSTALL_CMD=(brew install "${missing[@]}")
}

check_ubuntu_packages() {
  command -v apt-get >/dev/null 2>&1 || error "unsupported Linux distribution: apt-get not found"

  collect_ubuntu_packages

  local missing=()
  local pkg
  for pkg in "${UBUNTU_PACKAGES[@]}"; do
    if ! dpkg -s "$pkg" >/dev/null 2>&1; then
      missing+=("$pkg")
    fi
  done

  if [[ ${#missing[@]} -eq 0 ]]; then
    PACKAGE_INSTALL_CMD=()
    log "OK: Ubuntu packages required for build are installed"
    return 0
  fi

  set_linux_install_command_for_missing "${missing[@]}"
  echo "[!] Missing Ubuntu packages: ${missing[*]}"
  echo "[?] Install with: ${PACKAGE_INSTALL_CMD[*]}"
  return 1
}

check_macos_formulae() {
  command -v brew >/dev/null 2>&1 || error "Homebrew is required"

  collect_macos_formulae

  local missing=()
  local formula
  for formula in "${MACOS_FORMULAE[@]}"; do
    if ! brew list --versions "$formula" >/dev/null 2>&1; then
      missing+=("$formula")
    fi
  done

  if [[ ${#missing[@]} -eq 0 ]]; then
    PACKAGE_INSTALL_CMD=()
    log "OK: macOS brew formulae required for build are installed"
    return 0
  fi

  set_macos_install_command_for_missing "${missing[@]}"
  echo "[!] Missing brew formulae: ${missing[*]}"
  echo "[?] Install with: ${PACKAGE_INSTALL_CMD[*]}"
  return 1
}

check_system_dependencies() {
  case "$OS" in
    Linux)
      check_ubuntu_packages
      ;;
    Darwin)
      check_macos_formulae
      ;;
    *)
      error "unsupported OS '$OS'"
      ;;
  esac
}

install_system_dependencies() {
  if check_system_dependencies; then
    return
  fi

  [[ ${#PACKAGE_INSTALL_CMD[@]} -gt 0 ]] || error "no package installation command prepared"
  log "Installing missing system dependencies"
  "${PACKAGE_INSTALL_CMD[@]}"
}

install_gmp_linux() {
  if command -v pkg-config >/dev/null 2>&1; then
    local installed_version
    installed_version="$(pkg-config --modversion gmp 2>/dev/null || true)"
    if [[ "$installed_version" == "$GMP_VERSION" ]]; then
      log "GMP $GMP_VERSION already installed"
      return
    fi
  fi

  fetch_gmp_source

  log "Installing GMP $GMP_VERSION from source"
  local build_root
  build_root="$(mktemp -d)"
  (
    trap 'rm -rf -- "$build_root"' EXIT
    tar -xf "$GMP_ARCHIVE_PATH" -C "$build_root"
    cd "$build_root/gmp-$GMP_VERSION"
    ./configure --prefix=/usr/local --enable-cxx --enable-static
    make -j"$(nproc)"
    run_with_sudo make install
    run_with_sudo ldconfig || true
  )
}

install_python_deps_linux() {
  log "Installing Python dependencies"
  "$ROOT_DIR/scripts/ci/linux-runtime.sh" python
  # pip --user puts meson here, which root's PATH does not include.
  local user_base
  user_base="$(python3 -m site --user-base)"
  export PATH="$user_base/bin:$PATH"
  meson --version
}

install_python_deps_macos() {
  log "Installing Python dependencies"

  local py312
  local py312_bin
  py312="$(brew --prefix python@3.12)/bin/python3.12"
  py312_bin="$(brew --prefix python@3.12)/bin"

  export Python3_EXECUTABLE="$py312"

  # Ensure python3 points to python3.12 in brew's Python 3.12 bin directory.
  if [[ ! -f "$py312_bin/python3" ]]; then
    ln -sf python3.12 "$py312_bin/python3"
  fi

  export PATH="$py312_bin:$HOME/Library/Python/3.12/bin:$PATH"

  if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    pip install -r "$SCRIPT_DIR/python-requirements.txt"
  else
    "$py312" -m pip install --user --break-system-packages -r "$SCRIPT_DIR/python-requirements.txt"
  fi

  meson --version

  SOLVER_FLAGS+=("-DZ3_DIR=$(brew --prefix z3)")
  BASE_ARGS+=("-DPython3_EXECUTABLE=$Python3_EXECUTABLE")
}

run_fetch() {
  if [[ "$FETCH_DONE" -eq 1 ]]; then
    return
  fi

  case "$OS" in
    Linux)
      # 'apt-get update' is best-effort: CI runners ship third-party repos
      # (e.g. packages.microsoft.com azure-cli/prod) that ESBMC never needs but
      # that intermittently serve a malformed InRelease ("NOSPLIT"), making
      # apt-get exit 100 and abort the build under 'set -e'. The Ubuntu repos we
      # actually depend on still refresh; a genuinely missing package fails
      # loudly at 'apt-get install' below, so continuing here is safe.
      run_with_sudo apt-get update || log "warning: 'apt-get update' failed; continuing with cached indices"
      fetch_gmp_source
      ;;
    Darwin)
      # 'brew update' refreshes formula definitions but is best-effort: a
      # transient tap fetch failure ("Error: Failed to download") must not abort
      # the build under 'bash -e'. Subsequent 'brew install' resolves formulae
      # via the Homebrew API regardless, so a stale tap is harmless here.
      brew update || log "warning: 'brew update' failed; continuing"
      ;;
    *)
      error "unsupported OS '$OS'"
      ;;
  esac

  FETCH_DONE=1
}

run_check() {
  log "Checking dependency prerequisites"
  check_system_dependencies

  if [[ -f "$ROOT_DIR/build/CMakeCache.txt" ]]; then
    log "Configured build directory detected"
  else
    log "No configured build directory detected (expected before first install)"
  fi
}

install_rust_toolchain() {
  command -v rustup >/dev/null || error "-R ON needs rustup (https://rustup.rs)"
  rustup toolchain install "$RUST_TOOLCHAIN" --profile minimal \
    -c rustc-dev -c llvm-tools
  BASE_ARGS+=(
    "-DENABLE_RUST_FRONTEND=ON"
    "-DRUSTC=$(rustup which --toolchain "$RUST_TOOLCHAIN" rustc)"
  )
}

run_install_deps() {
  prepare_platform_config

  # Keep install independent from whether fetch was called explicitly.
  if [[ "$FETCH_DONE" -eq 0 ]]; then
    run_fetch
  fi

  install_system_dependencies

  case "$OS" in
    Linux)
      install_gmp_linux
      install_python_deps_linux
      export PKG_CONFIG_PATH="/usr/local/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
      export LD_LIBRARY_PATH="/usr/local/lib:${LD_LIBRARY_PATH:-}"
      export CMAKE_PREFIX_PATH="/usr/local:${CMAKE_PREFIX_PATH:-}"
      ;;
    Darwin)
      install_python_deps_macos
      ;;
    *)
      error "unsupported OS '$OS'"
      ;;
  esac

  if [[ "$RUST" == "ON" ]]; then
    install_rust_toolchain
  fi

  configure_project
}

run_build_esbmc() {
  check_configured_build
  cd build
  cmake --build .
  cd "$ROOT_DIR"
}

run_install_esbmc() {
  check_configured_build
  cd build
  cmake --install .
  cd "$ROOT_DIR"

  case "$OS" in
    Linux)
      log "No further steps needed for Ubuntu"
      ;;
    Darwin)
      if [[ "$PORTABLE" == "ON" ]]; then
        "$SCRIPT_DIR/ci/bundle_macos_libraries.sh" "$ROOT_DIR/release"
      fi
      ;;
    *)
      error "unsupported OS '$OS'"
      ;;
  esac
}

usage() {
  cat <<USAGE
$0 [-OPTS] [deps] [build] [install]

Options [defaults]:
  -h         display this help message
  -b BTYPE   set cmake build type to BTYPE [RelWithDebInfo]
  -s STYPE   enable sanitizer STYPE (asan/tsan/lsan/msan/ubsan, or the
             clang spellings address/thread/leak/memory/undefined; comma-
             separated for several) and compile with clang [disabled]
  -e ON|OFF  enable/disable -Werror [OFF]
  -r ON|OFF  enable/disable 'benchbringup' [OFF]
  -d         enable debug output for this script and c2goto
  -S ON|OFF  enable/disable static build [ON for Ubuntu, OFF for macOS]
  -c VERS    use packaged clang-VERS [default 18; >=18 required on all platforms]
  -C         build an SV-COMP version [disabled]
  -B ON|OFF  enable/disable esbmc bundled libc [ON]
  -x ON|OFF  enable/disable esbmc cheri [OFF]
  -k ON|OFF  enable/disable coverage instrumentation (GCC/Clang --coverage) [OFF]
  -R ON|OFF  enable/disable the Rust frontend; needs rustup [OFF]
  -P ON|OFF  bundle the Homebrew libraries and clang headers (macOS) [OFF]
  -l LINKER  auto, mold, lld, gold or default (see ESBMC_LINKER) [auto]

Commands:
  fetch-deps         fetch dependency metadata and source archives [internal]
  check-deps         check required system dependencies and print install command when missing [internal]
  install-deps       install dependencies and configure the build directory [internal]
  deps               run 'fetch-deps', 'install-deps' and 'check-deps' in sequence
  build              build ESBMC (does not install dependencies)
  install            install ESBMC from the configured build directory

Default behavior (when no command is given): deps build install

Needs to be executed from the top-level directory of ESBMC's source tree.
Supported environments are: Ubuntu-24.04 and macOS. Elsewhere, set CC and CXX.
USAGE
}

# Setup build flags (release, debug, sanitizer, ...)
while getopts "hb:s:e:r:R:P:dS:c:CB:x:k:l:" flag; do
  case "$flag" in
    h)
      usage
      exit 0
      ;;
    b)
      BASE_ARGS+=("-DCMAKE_BUILD_TYPE=${OPTARG}")
      ;;
    s)
      BASE_ARGS+=("-DENABLE_SANITIZERS=${OPTARG}")
      COMPILER_ENV=(CC=clang CXX=clang++)
      ;;
    e)
      require_on_off "-e" "$OPTARG"
      BASE_ARGS+=("-DENABLE_WERROR=${OPTARG}")
      ;;
    r)
      require_on_off "-r" "$OPTARG"
      BASE_ARGS+=("-DBENCHBRINGUP=${OPTARG}")
      ;;
    R)
      require_on_off "-R" "$OPTARG"
      RUST="$OPTARG"
      ;;
    P)
      require_on_off "-P" "$OPTARG"
      PORTABLE="$OPTARG"
      ;;
    d)
      set -x
      export ESBMC_OPTS='--verbosity 9'
      ;;
    S)
      require_on_off "-S" "$OPTARG"
      STATIC="$OPTARG"
      ;;
    c)
      CLANG_VERSION="$OPTARG"
      ;;
    C)
      # SV-COMP behaviour is now a runtime flag (--sv-comp, set by the
      # competition wrapper), so this only selects the competition solver set.
      SOLVER_FLAGS=(
        "-DENABLE_BOOLECTOR=On"
        "-DENABLE_YICES=On"
        "-DENABLE_CVC4=OFF"
        "-DENABLE_BITWUZLA=On"
        "-DENABLE_Z3=On"
        "-DENABLE_MATHSAT=ON"
        "-DENABLE_GOTO_CONTRACTOR=OFF"
        "-DACADEMIC_BUILD=ON"
      )
      ;;
    B)
      require_on_off "-B" "$OPTARG"
      BASE_ARGS+=("-DESBMC_BUNDLE_LIBC=$OPTARG")
      ;;
    l)
      LINKER="$OPTARG"
      BASE_ARGS+=("-DESBMC_LINKER=${OPTARG}")
      ;;
    k)
      require_on_off "-k" "$OPTARG"
      COVERAGE="$OPTARG"
      BASE_ARGS+=("-DENABLE_COVERAGE=${OPTARG}")
      BASE_ARGS+=("-DCORE_REGRESSION_ONLY=${OPTARG}")
      if [[ "$OPTARG" == "ON" ]]; then
        COMPILER_ENV=(CC=clang CXX=clang++)
      fi
      ;;
    x)
      require_on_off "-x" "$OPTARG"
      BASE_ARGS+=("-DESBMC_CHERI=$OPTARG")
      if [[ "$OPTARG" == "ON" ]]; then
        BASE_ARGS+=(
          "-DENABLE_SOLIDITY_FRONTEND=OFF"
          "-DENABLE_JIMPLE_FRONTEND=OFF"
          "-DENABLE_PYTHON_FRONTEND=OFF"
        )
        SOLVER_FLAGS=(
          "-DENABLE_BOOLECTOR=On"
          "-DENABLE_Z3=On"
        )
      fi
      ;;
    *)
      error "invalid option"
      ;;
  esac
done
shift $((OPTIND - 1))

validate_clang_version

ACTIONS=("$@")
if [[ ${#ACTIONS[@]} -eq 0 ]]; then
  ACTIONS=(deps build install)
fi

for action in "${ACTIONS[@]}"; do
  case "$action" in
    deps)
      run_fetch
      run_install_deps
      run_check
      ;;
    fetch-deps)
      run_fetch
      ;;
    check-deps)
      run_check
      ;;
    install-deps)
      run_install_deps
      ;;
    build)
      run_build_esbmc
      ;;
    install)
      run_install_esbmc
      ;;
    help)
      usage
      exit 0
      ;;
    *)
      log "unknown command: $action"
      usage
      exit 1
      ;;
  esac
done
