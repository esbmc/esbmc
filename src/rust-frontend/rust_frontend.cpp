#include <rust-frontend/rust_frontend.h>
#include <util/config/config.h>
#include <util/message/message.h>
#include <rust-frontend/rust_mir.h>
#include <exception>
#include <filesystem>
#include <stdexcept>

namespace
{
struct callback_statet
{
  contextt &context;
  const std::string &source;
  std::exception_ptr error;
  bool called = false;
};

void lower_mir(void *user, const rust_mirt *mir) noexcept
{
  auto &state = *static_cast<callback_statet *>(user);
  try
  {
    if (state.called || !mir)
      throw std::runtime_error("invalid Rust MIR callback");
    state.called = true;
    convert_rust_mir(*mir, state.source, state.context);
  }
  catch (...)
  {
    state.error = std::current_exception();
  }
}
} // namespace

bool rust_languaget::parse(const std::string &path)
{
  for (const char *flag :
       {"int-encoding",
        "ir-ieee",
        "no-assertions",
        "no-unwinding-assertions",
        "partial-loops",
        "forward-condition",
        "inductive-step",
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
  catch (const std::string &e)
  {
    log_error("Rust frontend failed: {}", e);
  }
  catch (const char *e)
  {
    log_error("Rust frontend failed: {}", e);
  }
  catch (int)
  {
    log_error("Rust frontend conversion failed");
  }
  return true;
}

bool rust_languaget::typecheck(contextt &context, const std::string &)
{
  try
  {
    callback_statet state{context, source, nullptr, false};
    const int result =
      esbmc_rust_compile(source.c_str(), ESBMC_RUST_RUNTIME, lower_mir, &state);
    if (state.error)
      std::rethrow_exception(state.error);
    if (result != 0 || !state.called)
    {
      log_error("Rust compilation failed (status {})", result);
      return true;
    }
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
