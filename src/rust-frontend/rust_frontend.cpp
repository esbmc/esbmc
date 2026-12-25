#include <rust-frontend/rust_frontend.h>
#include <util/base/boost_process.h>
#include <util/base/filesystem.h>
#include <util/config/config.h>
#include <util/message/message.h>
#include <rust-frontend/rust_mir.h>
#include <rust-frontend/rust_mir_file.h>
#include <exception>
#include <filesystem>
#include <string>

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
        "no-unwinding-assertions",
        "partial-loops",
        "k-induction-parallel",
        "validate-correctness-witness",
        "validate-violation-witness",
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
    const auto dir = file_operations::create_tmp_dir("esbmc-rust-%%%%-%%%%");
    const std::string output = dir.path() + "/mir";
    // A group of its own, so that --timeout can kill the compiler.
    bp::group group;
    bp::child driver(
      ESBMC_RUST_DRIVER, source, ESBMC_RUST_RUNTIME, output, group);
    const long pgid = group.native_handle();
    file_operations::register_pgroup_for_cleanup(pgid);
    driver.wait();
    file_operations::unregister_pgroup(pgid);
    if (const int status = driver.exit_code())
    {
      log_error("Rust compilation failed (status {})", status);
      return true;
    }
    const auto contents = file_operations::filesystemt::get().read(output);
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
