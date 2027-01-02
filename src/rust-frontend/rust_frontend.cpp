#include <rust-frontend/rust_frontend.h>
#include <util/base/boost_process.h>
#include <util/base/filesystem.h>
#include <util/config/config.h>
#include <util/message/message.h>
#include <rust-frontend/rust_mir.h>
#include <rust-frontend/rust_mir_file.h>
#include <boost/dll/runtime_symbol_info.hpp>
#include <boost/filesystem.hpp>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>

namespace
{
namespace fs = boost::filesystem;

std::string environment(const char *name)
{
  const char *value = std::getenv(name);
  return value ? value : "";
}

/// The root of the pinned toolchain: the one this ESBMC was built with or, on
/// another machine, the one that rustup installed. Empty if there is neither.
std::string find_sysroot()
{
  std::string rustup_home = environment("RUSTUP_HOME");
  if (rustup_home.empty())
    rustup_home = environment("HOME") + "/.rustup";
  const fs::path candidates[] = {
    ESBMC_RUST_SYSROOT,
    fs::path(rustup_home) / "toolchains" /
      ESBMC_RUST_TOOLCHAIN "-" ESBMC_RUST_HOST};
  for (const fs::path &root : candidates)
  {
    boost::system::error_code ec;
    if (fs::exists(root / "lib" / ESBMC_RUSTC_LIBRARY, ec))
      return root.string();
  }
  return {};
}

#ifdef __APPLE__
constexpr const char *library_path = "DYLD_LIBRARY_PATH";
#else
constexpr const char *library_path = "LD_LIBRARY_PATH";
#endif
} // namespace

bool rust_languaget::parse(const std::string &path)
{
  // Implying options come first: --ir-ieee sets int-encoding,
  // --forward-condition no-assertions, --inductive-step
  // no-unwinding-assertions.
  for (const char *flag :
       {"ir-ieee",
        "forward-condition",
        "inductive-step",
        "int-encoding",
        "no-assertions",
        // The lowering of `process::exit` has no leak check.
        "exit-memory-leak",
        "no-unwinding-assertions",
        "partial-loops",
        "k-induction-parallel",
        "validate-correctness-witness",
        "validate-violation-witness",
        "parse-only",
        "parse-tree-only",
        "parse-tree-too",
        "symbol-table-only",
        "symbol-table-too"})
    if (config.options.get_bool_option(flag))
    {
      log_error("Rust does not support option {}", flag);
      return true;
    }
  if (!config.options.get_option("depth").empty() || !config.main.empty())
  {
    log_error("Rust does not support --depth or --function");
    return true;
  }
  if (config.args.size() > 1)
  {
    log_error("Rust does not support mixed-language or multiple source inputs");
    return true;
  }
  if (!source.empty())
  {
    log_error("Rust requires exactly one .rs source");
    return true;
  }
  if (
    !config.options.get_option("unwindset").empty() ||
    !config.options.get_option("unwindsetname").empty() ||
    (!config.options.get_option("unwind").empty() &&
     !config.options.get_bool_option("incremental-bmc") &&
     !config.options.get_bool_option("k-induction")))
  {
    log_error("Rust does not support this unwind bound");
    return true;
  }
  try
  {
    source = std::filesystem::absolute(path).string();
    return false;
  }
  catch (const std::exception &e)
  {
    log_error("Rust frontend failed: {}", e.what());
  }
  return true;
}

bool rust_languaget::typecheck(contextt &context, const std::string &)
{
  try
  {
    const std::string sysroot = find_sysroot();
    if (sysroot.empty())
    {
      log_error(
        "Rust programs need the toolchain " ESBMC_RUST_TOOLCHAIN
        ". Install it with: rustup toolchain install " ESBMC_RUST_TOOLCHAIN
        " --profile minimal");
      return true;
    }
    const fs::path program =
      fs::canonical(boost::dll::program_location()).parent_path() /
      "esbmc-rust-driver";
    if (!fs::exists(program))
    {
      log_error("{} is missing from this ESBMC installation", program.string());
      return true;
    }
    // First, as another toolchain's libLLVM can have the same name.
    std::string libraries = sysroot + "/lib";
    if (
      const std::string inherited = environment(library_path);
      !inherited.empty())
      libraries += ":" + inherited;
    const auto dir = file_operations::create_tmp_dir("esbmc-rust-%%%%-%%%%");
    const std::string edition = config.options.get_option("rust-edition");
    // A group of its own, so that --timeout can kill the compiler.
    bp::group group;
    bp::child driver(
      program,
      sysroot,
      source,
      dir.path(),
      edition.empty() ? "2021" : edition,
      bp::env[library_path] = libraries,
      group);
    const long pgid = group.native_handle();
    file_operations::register_pgroup_for_cleanup(pgid);
    driver.wait();
    file_operations::unregister_pgroup(pgid);
    if (const int status = driver.exit_code())
    {
      log_error("Rust compilation failed (status {})", status);
      return true;
    }
    const auto contents =
      file_operations::filesystemt::get().read(dir.path() + "/mir");
    if (!contents)
    {
      log_error("The Rust driver wrote no output");
      return true;
    }
    const rust_mir_filet file(std::string(contents->view()));
    convert_rust_mir(file.mir, source, context);
    return false;
  }
  catch (const std::exception &e)
  {
    log_error("Rust frontend failed: {}", e.what());
  }
  catch (...)
  {
    log_error("Rust frontend conversion failed");
  }
  return true;
}

void rust_languaget::show_parse(std::ostream &out)
{
  out << "Rust parse tree is not available\n";
}

languaget *new_rust_language()
{
  return new rust_languaget;
}
