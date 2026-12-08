#include <esbmc/esbmc_parseoptions.h>
#ifdef ENABLE_LLM
#  include <esbmc/llm_invariant_synthesis.h>
#endif

#include <transition-system/ts_btor2.h>
#include <transition-system/ts_engines.h>
#include <transition-system/ts_extraction.h>
#include <transition-system/ts_pdr.h>
#include <transition-system/ts_slice.h>
#include <util/base/time_stopping.h>
#include <util/message/message.h>

#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>

/// Exit codes as for ts_enginet::bmc; -1 when PDR is inconclusive, with the
/// reason in \p unknown_reason.
static int run_pdr(
  const transition_systemt &ts,
  const namespacet &ns,
  optionst &options,
  uint64_t max_k,
  std::string &unknown_reason,
  ts_pdrt::oraclet oracle,
  unsigned oracle_calls)
{
  ts_pdrt pdr(ts, ns, options);
  if (oracle)
    pdr.set_oracle(std::move(oracle), oracle_calls);
  unsigned depth = 0;
  switch (pdr.run(max_k, depth))
  {
  case ts_pdrt::resultt::safe:
    log_success(
      "\nSolution found by PDR (invariant checked)\nVERIFICATION SUCCESSFUL");
    return 0;
  case ts_pdrt::resultt::unsafe:
  {
    log_status("PDR found a violation at step {}; replaying with BMC", depth);
    ts_enginet replay(ts, ns, options);
    const int rc = replay.bmc(depth, false, true);
    if (rc != 0)
      return rc;
    log_error("BMC did not reproduce the PDR counterexample");
    log_fail("\nVERIFICATION UNKNOWN");
    return 0;
  }
  case ts_pdrt::resultt::unknown:
    break;
  }
  unknown_reason = pdr.reason;
  return -1;
}

/// Exit codes as for ts_enginet::bmc.
static int run_fresh_solver(
  const transition_systemt &ts,
  const namespacet &ns,
  optionst &options,
  uint64_t max_k)
{
  if (!ts.prefix_bad.empty())
  {
    ts_enginet prefix(ts, ns, options, false);
    const smt_resultt res = prefix.solve_prefix();
    if (res == smt_resultt::P_SATISFIABLE)
    {
      log_fail("\nVERIFICATION FAILED");
      return 1;
    }
    if (res != smt_resultt::P_UNSATISFIABLE)
    {
      log_error("Solver error before the loop");
      return 6;
    }
  }
  if (ts.bad.empty())
  {
    log_success("\nVERIFICATION SUCCESSFUL");
    return 0;
  }
  for (uint64_t k = 0; k <= max_k; k++)
  {
    fine_timet start = current_time();
    ts_enginet fresh(ts, ns, options, false);
    smt_resultt res = fresh.solve_bound(k);
    log_status(
      "TS BMC step {} (fresh solver): {} ({}s)",
      k,
      res == smt_resultt::P_SATISFIABLE     ? "violated"
      : res == smt_resultt::P_UNSATISFIABLE ? "safe"
                                            : "unknown",
      time2string(current_time() - start));
    if (res == smt_resultt::P_SATISFIABLE)
    {
      log_fail("\nVERIFICATION FAILED");
      return 1;
    }
    if (res != smt_resultt::P_UNSATISFIABLE)
      return 6;
  }
  log_fail("\nVERIFICATION UNKNOWN");
  return 0;
}

/// Returns the reason the export failed, or an empty string.
static std::string
export_btor2(const transition_systemt &ts, const std::string &path)
{
  std::ostringstream btor2;
  try
  {
    write_btor2(ts, btor2);
  }
  catch (const std::runtime_error &e)
  {
    return e.what();
  }
  std::ofstream file(path);
  if (!(file << btor2.str()))
    return "cannot write " + path;
  log_status("BTOR2 written to {}", path);
  return "";
}

bool esbmc_parseoptionst::ts_strategy_requested() const
{
  return cmdline.isset("ts-check") || cmdline.isset("ts-btor2") ||
         cmdline.isset("ts-bmc") || cmdline.isset("ts-pdr");
}

int esbmc_parseoptionst::do_ts_fallback(
  optionst &options,
  goto_functionst &goto_functions,
  const std::string &reason)
{
  if (cmdline.getval("ts-fallback") == std::string("bidirectional"))
  {
    log_status("{}; falling back to bidirectional k-induction", reason);
    options.set_option("bidirectional", true);
    config.options.set_option("bidirectional", true);
    options.set_option(
      "disable-inductive-step", ts_fallback_inductive_step_unsound);
    return do_bmc_strategy(options, ts_fallback_program);
  }
  log_status("{}; falling back to BMC", reason);
  options.set_option("disable-inductive-step", true);
  return do_bmc_strategy(options, goto_functions);
}

int esbmc_parseoptionst::do_ts_strategy(
  optionst &options,
  goto_functionst &goto_functions)
{
  transition_systemt ts;
  fine_timet start = current_time();
  const bool extracted =
    extract_transition_system(goto_functions, context, options, ts);

  if (!extracted)
  {
    if (cmdline.isset("ts-check"))
      log_result("TS-CHECK rejected");
    const bool falls_back =
      cmdline.getval("ts-fallback") != std::string("none");
    if (falls_back)
      return do_ts_fallback(options, goto_functions, "Not a transition system");
    if (!cmdline.isset("ts-check"))
      log_status("Not a transition system");
    log_result("VERIFICATION UNKNOWN");
    return 0;
  }
  if (!cmdline.isset("ts-no-live-filter"))
    slice_transition_system(ts);

  const std::string extract_s = time2string(current_time() - start);
  log_status("Transition system extracted in {}s", extract_s);

  if (cmdline.isset("ts-dump"))
  {
    std::ostringstream oss;
    ts.dump(oss, namespacet(context));
    log_result("{}", oss.str());
  }

  if (cmdline.isset("ts-btor2"))
  {
    const std::string error = export_btor2(ts, cmdline.getval("ts-btor2"));
    if (!error.empty())
    {
      log_error("BTOR2 export: {}", error);
      if (!cmdline.isset("ts-check"))
        return 6;
      log_result("TS-CHECK rejected: BTOR2 export: {}", error);
    }
    if (!error.empty() || !cmdline.isset("ts-check"))
    {
      log_result("VERIFICATION UNKNOWN");
      return 0;
    }
  }

  if (cmdline.isset("ts-check"))
  {
    log_result(
      "TS-CHECK accepted states={} inputs={} defs={} bad={} prefix_bad={} "
      "extract_s={}",
      ts.states.size(),
      ts.inputs.size(),
      ts.body_defs.size(),
      ts.bad.size(),
      ts.prefix_bad.size(),
      extract_s);
    log_result("VERIFICATION UNKNOWN");
    return 0;
  }

  const uint64_t max_k = cmdline.isset("unlimited-k-steps")
                           ? std::numeric_limits<uint64_t>::max()
                           : strtoul(cmdline.getval("max-k-step"), nullptr, 10);

  namespacet ns(context);

  if (cmdline.isset("ts-pdr"))
  {
    std::string reason;
    ts_pdrt::oraclet oracle;
#ifdef ENABLE_LLM
    std::shared_ptr<llm::clientt> client;
    if (cmdline.isset("llm-pdr-cti"))
    {
      client = llm_cli_client(cmdline);
      oracle = [client, &ns, this](
                 const std::map<std::string, expr2tc> &scope,
                 const std::string &cti,
                 const std::string &feedback) {
        return llm_propose_cti_lemmas(
          *client, llm_pdr_program, scope, cti, feedback, ns);
      };
    }
#endif
    const int rc = run_pdr(
      ts,
      ns,
      options,
      max_k,
      reason,
      std::move(oracle),
      unsigned(atoi(cmdline.getval("llm-max-rounds"))));
    if (rc >= 0)
      return rc;
    if (cmdline.getval("ts-fallback") != std::string("none"))
      return do_ts_fallback(options, goto_functions, "PDR: " + reason);
    log_status("PDR: {}", reason);
    log_fail("\nVERIFICATION UNKNOWN");
    return 0;
  }

  if (cmdline.isset("ts-fresh-solver"))
    return run_fresh_solver(ts, ns, options, max_k);

  ts_enginet engine(ts, ns, options);
  return engine.bmc(max_k, cmdline.isset("ts-push-pop"));
}
