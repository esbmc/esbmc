#include <ac_config.h>

#include <esbmc/bmc.h>
#include <esbmc/esbmc_parseoptions.h>
#include <goto-symex/engine/goto_symex.h>
#include <goto-symex/trace/goto_trace.h>
#include <goto-symex/trace/sarif.h>
#include <util/base/cwe_mapping.h>
#include <solvers/smt/smt_result.h>
#include <solvers/smtlib/smtlib_conv.h>
#include <solvers/solve.h>
#include <algorithm>
#include <cctype>
#include <charconv>
#include <clang-c-frontend/clang_c_language.h>
#include <util/config/config.h>
#include <util/base/filesystem.h>
#include <csignal>
#include <cstdlib>
#include <limits>
#include <set>
#include <sstream>
#include <util/arith/ieee_float.h>
#include <util/expr/expr_util.h>
#include <iostream>
#include <fstream>
#include <goto-programs/add_race_assertions.h>
#include <goto-programs/static_race_check.h>
#include <goto-programs/abstract-interpretation/static_reachability.h>
#include <goto-programs/add_restrict_assertions.h>
#include <goto-programs/goto_atomicity_check.h>
#include <goto-programs/goto_check.h>
#include <goto-programs/goto_convert_functions.h>
#include <goto-programs/goto_inline.h>
#include <goto-programs/goto_k_induction.h>
#include <transition-system/ts_flatten.h>
#include <goto-programs/scalarize_structs.h>
#include <goto-programs/goto_termination.h>
#include <esbmc/ranking_synthesis.h>
#include <esbmc/non_termination.h>
#ifdef ENABLE_LLM
#  include <esbmc/llm_invariant_synthesis.h>
#endif
#include <goto-programs/goto_loop_simplify.h>
#include <goto-programs/goto_array_loop_summary.h>
#include <goto-programs/goto_ensures_loop_summary.h>
#include <goto-programs/goto_invariant_synthesis.h>
#include <goto-programs/goto_loop_invariant.h>
#include <goto-programs/abstract-interpretation/interval_analysis.h>
#include <goto-programs/abstract-interpretation/gcse.h>
#include <goto-programs/loop_numbers.h>
#include <goto-programs/goto_binary_reader.h>
#include <goto-programs/read_cbmc_goto_object.h>
#include <goto-programs/write_goto_binary.h>
#include <goto-programs/remove_no_op.h>
#include <goto-programs/remove_unreachable.h>
#include <goto-programs/remove_library_assertions.h>
#include <goto-programs/remove_exceptions.h>
#include <goto-programs/python_exception_reachability.h>
#include <goto-programs/lower_longjmp.h>
#include <goto-programs/set_claims.h>
#include <goto-programs/show_claims.h>
#include <goto-programs/loop_unroll.h>
#include <goto-programs/goto_check_uninit_vars.h>
#include <goto-programs/goto_check_unchecked_return.h>
#include <goto-programs/dead_store_analysis.h>
#include <goto-programs/mark_decl_as_non_det.h>
#include <goto-programs/assign_params_as_non_det.h>
#include <goto2c/goto2c.h>
#include <util/irep/irep.h>
#include <langapi/languages.h>
#include <langapi/mode.h>
#include <memory>
#include <pointer-analysis/goto_program_dereference.h>
#include <pointer-analysis/show_value_sets.h>
#include <pointer-analysis/andersen.h>
#include <util/symtab/symbol.h>
#include <util/base/time_stopping.h>
#include <goto-programs/goto_cfg.h>
#include <langapi/language_util.h>
#include <goto-programs/contracts/contracts.h>

#ifndef _WIN32
#  include <sys/wait.h>
#  include <fcntl.h>
#  ifdef __GLIBC__
#    include <execinfo.h>
#  endif
#endif

#ifdef ENABLE_GOTO_CONTRACTOR
#  include <goto-programs/goto_contractor.h>
#endif

/* Rewrite the initialiser __ESBMC_main performs for a model-tuning global.
 * Rewriting the initialiser rather than the symbol leaves any later assignment
 * (fesetround(), say) free to change the value again. Returns false when the
 * program does not carry the global, which happens when nothing pulled the
 * model in. */
static bool set_model_global(
  goto_functionst &goto_functions,
  const irep_idt &name,
  const BigInt &value)
{
  goto_functionst::function_mapt::iterator main =
    goto_functions.function_map.find("__ESBMC_main");
  if (main == goto_functions.function_map.end())
    return false;

  for (auto &i : main->second.body.instructions)
  {
    if (!i.is_assign())
      continue;
    const code_assign2t &assign = to_code_assign2t(i.code);
    if (
      !is_symbol2t(assign.target) || to_symbol2t(assign.target).thename != name)
      continue;
    i.code = code_assign2tc(
      assign.target, constant_int2tc(assign.source->type, value));
    return true;
  }
  return false;
}

/* --fp-taylor-terms tunes how far the exp/log/pow models expand their Taylor
 * series (esbmc/esbmc#2865); see src/c2goto/library/libm/exp.c. */
static bool
apply_taylor_terms(goto_functionst &goto_functions, const cmdlinet &cmdline)
{
  if (!cmdline.isset("fp-taylor-terms"))
    return false;

  const int terms = atoi(cmdline.getval("fp-taylor-terms"));
  if (terms < 2 || terms > 12)
  {
    log_error("--fp-taylor-terms must be between 2 and 12; got {}", terms);
    return true;
  }

  if (!set_model_global(
        goto_functions, "c:@__ESBMC_fp_taylor_terms", BigInt(terms)))
    log_warning(
      "--fp-taylor-terms has no effect: this program calls no Taylor-series "
      "model");
  return false;
}

/* The --round-to-* flags select the IEEE 754 rounding mode (esbmc/esbmc#2763).
 * Floating-point operations read it from __ESBMC_rounding_mode, a global whose
 * zero-initialiser __ESBMC_main performs. */
static bool
apply_rounding_mode(goto_functionst &goto_functions, const cmdlinet &cmdline)
{
  static const struct
  {
    const char *flag;
    ieee_floatt::rounding_modet mode;
  } modes[] = {
    {"round-to-nearest", ieee_floatt::ROUND_TO_EVEN},
    {"round-to-even", ieee_floatt::ROUND_TO_EVEN},
    {"round-to-plus-inf", ieee_floatt::ROUND_TO_PLUS_INF},
    {"round-to-minus-inf", ieee_floatt::ROUND_TO_MINUS_INF},
    {"round-to-zero", ieee_floatt::ROUND_TO_ZERO}};

  const char *selected_flag = nullptr;
  ieee_floatt::rounding_modet selected = ieee_floatt::ROUND_TO_EVEN;
  for (const auto &m : modes)
  {
    if (!cmdline.isset(m.flag))
      continue;
    if (selected_flag && selected != m.mode)
    {
      log_error("--{} and --{} are mutually exclusive", selected_flag, m.flag);
      return true;
    }
    selected_flag = m.flag;
    selected = m.mode;
  }

  if (!selected_flag)
    return false;

  if (!set_model_global(
        goto_functions, "c:@__ESBMC_rounding_mode", BigInt(selected)))
    log_warning(
      "--{} has no effect: this program performs no floating-point rounding",
      selected_flag);
  return false;
}

static void apply_gcse(
  goto_functionst &goto_functions,
  contextt &context,
  const cmdlinet &cmdline)
{
  // The available-expressions analysis is sequential: another thread may
  // write between two reads it treats as equal (#8007).
  if (spawns_threads(goto_functions))
  {
    log_warning("--gcse is ignored: the program may create threads");
    return;
  }

  auto andersen = std::make_shared<andersent>();
  log_status("Computing points-to analysis (Andersen)");
  (*andersen)(goto_functions);
  std::shared_ptr<value_setst> points_to = andersen;

  if (cmdline.isset("no-library"))
    log_warning("Using CSE with --no-library might cause huge slowdowns!");

  goto_cse cse(context, points_to);
  cse.run(goto_functions);
}

// This method performs various analyses and transformations
// on the given GOTO program. They involve all the techniques that we class
// as "static analyses" - performed on the given GOTO program before it is
// symbolically executed. Examples of such techniques include:
//
//  - interval analysis,
//  - removal of unreachable code,
//  - preprocessing the program for k-induction,
//  - applying GOTO contractors,
//  - ...
//
// \param options - various options used by the processing methods,
// \param goto_functions - reference to the GOTO program to be processed.
// TS extraction reads the havoc as the loop-head state, so it needs every loop
// entered; its fallback runs no inductive step (#10201).
static contextt *loop_entry_flags(bool ts_strategy, contextt &context)
{
  return ts_strategy ? nullptr : &context;
}

// Exceptions whose escape is not reported as a failed property.
static std::set<irep_idt> unreported_exceptions(const optionst &options)
{
  if (options.get_bool_option("python-ignore-assertions"))
    return {"AssertionError"};
  return {};
}

// The uninitialised-variable check would read the summary lambda's unwritten
// elements, C has no lambda for --goto2c to print, and loop invariants are
// about the loop the summary removes. A generated test replays the nondet
// calls the trace records, and the summary removes the ones inside the loop
// (#10821).
static void summarize_loops_by_ensures(
  const cmdlinet &cmdline,
  goto_functionst &goto_functions,
  contextt &context)
{
  if (cmdline.isset("summarize-loops-by-ensures"))
    goto_ensures_loop_summary(goto_functions, context);
}

static bool array_loop_summary_disabled(const cmdlinet &cmdline)
{
  for (const char *opt :
       {"no-summarize-array-loops",
        "uninitialised-vars-check",
        "goto2c",
        "loop-invariant",
        "loop-invariant-check",
        "generate-testcase",
        "generate-ctest-testcase",
        "generate-pytest-testcase"})
    if (cmdline.isset(opt))
      return true;
  return false;
}

/// With --static-race-check, prints the check's answer and exits: 0 when it
/// proves no data race, 2 when it cannot decide.
static void answer_static_race_check(
  const cmdlinet &cmdline,
  const goto_functionst &goto_functions,
  const contextt &context)
{
  if (!cmdline.isset("static-race-check"))
    return;
  static_race_resultt result;
  if (
    cmdline.isset("function") &&
    std::string(cmdline.getval("function")) != "main")
    result.reason = "the entry function is not main";
  else
    result = static_race_check(goto_functions, namespacet(context));
  if (result.race_free)
    log_status("Static race check: no data race");
  else
    log_status("Static race check: unknown, {}", result.reason);
  exit(result.race_free ? 0 : 2);
}

/// With --static-reachability-check, prints the check's answer and exits: 0
/// when it proves every claim, 2 when it cannot decide.
static void answer_static_reachability_check(
  const cmdlinet &cmdline,
  optionst &options,
  const goto_functionst &goto_functions,
  const namespacet &ns)
{
  if (!cmdline.isset("static-reachability-check"))
    return;
  // These add claims or writes that the check does not see.
  static const char *const uncovered[] = {
    "memory-leak-check",
    "printf-check",
    "restrict-check",
    "deadlock-check",
    "data-races-check",
    "data-races-check-only",
    "lock-order-check",
    "termination",
    "havoc-undefined-functions"};
  const auto option = std::find_if(
    std::begin(uncovered), std::end(uncovered), [&](const char *name) {
      return cmdline.isset(name);
    });
  static_reachability_resultt result;
  if (!options.get_bool_option("no-pointer-check"))
    result.reason = "the pointer checks need --no-pointer-check";
  else if (option != std::end(uncovered))
    result.reason = fmt::format("--{} is not covered", *option);
  else if (
    atol(options.get_option("stack-limit").c_str()) > 0 ||
    atol(options.get_option("total-stack-limit").c_str()) > 0)
    result.reason = "a stack limit is not covered";
  else
    result = static_reachability_check(goto_functions, ns, options);
  if (result.unreachable)
  {
    write_correctness_witnesses(options, ns, goto_tracet());
    log_status("Static reachability check: no claim can fail");
  }
  else
    log_status("Static reachability check: unknown, {}", result.reason);
  exit(result.unreachable ? 0 : 2);
}

/// --partial-order checks races on its events after symex instead.
static bool adds_race_assertions(const cmdlinet &cmdline)
{
  return !cmdline.isset("partial-order") &&
         (cmdline.isset("data-races-check") ||
          cmdline.isset("data-races-check-only"));
}

static void configure_branch_instrumentation(
  const cmdlinet &cmdline,
  goto_coveraget &coverage)
{
  if (cmdline.isset("function"))
    coverage.set_target(cmdline.getval("function"));
  if (cmdline.isset("coverage-covered-set"))
    coverage.covered_set_path = cmdline.getval("coverage-covered-set");
  coverage.cov_assume_asserts = cmdline.isset("cov-assume-asserts");
}

static bool has_unsupported_fp_format(const type2tc &t, const std::string &s)
{
  if (is_floatbv_type(t))
    return !solver_supports_fp_format(
      s, to_floatbv_type(t).exponent, to_floatbv_type(t).fraction);
  if (is_array_or_vector_type(t))
    return has_unsupported_fp_format(array_or_vector_subtype(t), s);
  if (!is_structure_type(t))
    return false;
  const std::vector<type2tc> &members =
    is_struct_type(t) ? to_struct_type(t).members : to_union_type(t).members;
  for (const type2tc &m : members)
    if (has_unsupported_fp_format(m, s))
      return true;
  return false;
}

/* x87 long double under --32 is a 96-bit float that Bitwuzla's native FP
 * theory cannot represent (it aborts on the sort). If reachable code uses
 * such a format, encode floating point as bit-vectors instead (#8097). */
static void use_fp2bv_for_unsupported_formats(
  optionst &options,
  const goto_functionst &goto_functions)
{
  if (options.get_bool_option("fp2bv") || options.get_bool_option("fixedbv"))
    return;
  const std::string solver = effective_solver_name(options);
  bool found = false;
  std::function<void(const expr2tc &)> visit = [&](const expr2tc &e) {
    if (found || is_nil_expr(e))
      return;
    found = has_unsupported_fp_format(e->type, solver);
    e->foreach_operand(visit);
  };
  for (const irep_idt &id : reachable_functions(goto_functions))
  {
    auto it = goto_functions.function_map.find(id);
    if (it == goto_functions.function_map.end())
      continue;
    for (const auto &instr : it->second.body.instructions)
    {
      visit(instr.code);
      visit(instr.guard);
    }
    if (found)
      break;
  }
  if (!found)
    return;
  log_status(
    "The program uses a floating-point format {} does not support "
    "natively; encoding floating-point as bit-vectors",
    solver);
  options.set_option("fp2bv", true);
}

// The early answer skips symex and the verdict path, so it must not run when an
// option adds claims in symex or asks for output from them (#10252).
static bool early_answer_allowed(
  const optionst &options,
  const cmdlinet &cmdline,
  bool checks_past_violation)
{
  static const char *const bypassed[] = {
    "termination",
    "enable-unreachability-intrinsic",
    "memory-leak-check",
    "ltl",
    "witness-output",
    "witness-output-graphml",
    "witness-output-yaml",
    "proof-cache",
    "smt-formula-only",
    "smt-formula-too",
    "smt-model",
    "show-vcc",
    "symex-ssa-trace",
    "ssa-trace",
    "ssa-symbol-table",
    "show-symex-value-sets",
    "program-too",
    "check-vacuity",
    "memstats",
    "cov-report-json",
    "ts-bmc",
    "ts-pdr",
    "abort-on-recursion",
    "check-guard-subsumption",
    "deadlock-check",
    "printf-check"};
  // The stack limits default to -1, so their values say whether they are on.
  return !python_checked_exceptions(options).empty() &&
         !checks_past_violation && !options.get_bool_option("termination") &&
         atol(options.get_option("stack-limit").c_str()) <= 0 &&
         atol(options.get_option("total-stack-limit").c_str()) <= 0 &&
         std::none_of(std::begin(bypassed), std::end(bypassed), [&](auto name) {
           return cmdline.isset(name);
         });
}

static void record_early_answer(
  optionst &options,
  const cmdlinet &cmdline,
  const goto_functionst &goto_functions,
  const contextt &context,
  bool checks_past_violation)
{
  if (early_answer_allowed(options, cmdline, checks_past_violation))
    options.set_option(
      "python-no-checked-exception",
      no_reachable_property(
        goto_functions,
        context,
        options.get_bool_option("no-unwinding-assertions")));
}

static bool
should_check_after_violation(const optionst &options, bool is_coverage)
{
  return options.get_bool_option("multi-property") || is_coverage ||
         options.get_bool_option("validate-violation-witness");
}

// Under --termination, goto_termination does its own havoc, so
// goto_k_induction must not also run (#6031). Witness validation forces the
// k-induction option, so under --incremental-bmc the strategy runs an
// inductive step that needs the havoc too (#10640).
static bool needs_k_induction_havoc(
  const cmdlinet &cmdline,
  const optionst &options,
  bool ts_strategy)
{
  if (options.get_bool_option("termination"))
    return false;
  return cmdline.isset("inductive-step") || cmdline.isset("k-induction") ||
         cmdline.isset("k-induction-parallel") || ts_strategy ||
         (cmdline.isset("validate-correctness-witness") &&
          options.get_bool_option("incremental-bmc"));
}

// The Python modules a program imports, which coverage measures alongside
// the entry file (#11176). Bundled models live under the VFS root.
static std::set<std::string>
imported_python_modules(const goto_functionst &goto_functions)
{
  std::set<std::string> modules;
  forall_goto_functions (f_it, goto_functions)
    forall_goto_program_instructions (it, f_it->second.body)
    {
      const std::string file = it->location.file().as_string();
      if (
        file.size() > 3 && file.compare(file.size() - 3, 3, ".py") == 0 &&
        !has_prefix(file, file_operations::ESBMC_VFS_ROOT))
        modules.insert(file);
    }
  return modules;
}

bool esbmc_parseoptionst::process_goto_program(
  optionst &options,
  goto_functionst &goto_functions)
{
  try
  {
    namespacet ns(context);

    if (
      apply_rounding_mode(goto_functions, cmdline) ||
      apply_taylor_terms(goto_functions, cmdline))
      return true;

    use_fp2bv_for_unsupported_formats(options, goto_functions);

    is_coverage = cmdline.isset("assertion-coverage") ||
                  cmdline.isset("assertion-coverage-claims") ||
                  cmdline.isset("condition-coverage") ||
                  cmdline.isset("condition-coverage-claims") ||
                  cmdline.isset("condition-coverage-rm") ||
                  cmdline.isset("condition-coverage-claims-rm") ||
                  cmdline.isset("branch-coverage") ||
                  cmdline.isset("branch-coverage-claims") ||
                  cmdline.isset("branch-function-coverage") ||
                  cmdline.isset("branch-function-coverage-claims") ||
                  cmdline.isset("k-path-coverage") ||
                  cmdline.isset("k-path-coverage-claims") ||
                  cmdline.isset("dead-code-check");

    // Single source of truth for "this run measures coverage", read back by
    // bmc.cpp. --dead-code-check borrows the same instrumentation but keeps a
    // verdict and reports CWE-561 advisories, so it is deliberately excluded:
    // the coverage reporting rules must not apply to it (issue #6387).
    options.set_option(
      "coverage-measurement", is_coverage && !cmdline.isset("dead-code-check"));

    // Claims after a violation are still checked, so no pass may treat a
    // failed assertion as the end of its path (#7900).
    // Witness validation filters non-target claims during symbolic execution.
    const bool checks_past_violation =
      should_check_after_violation(options, is_coverage);

    // For coverage mode, treat extra input files (cmdline.args[1:]) as include
    // files so that the coverage location_pool covers all input sources.
    if (is_coverage && cmdline.args.size() > 1)
      for (size_t i = 1; i < cmdline.args.size(); i++)
        config.ansi_c.include_files.push_back(cmdline.args[i]);
    if (is_coverage && config.language.lid == language_idt::PYTHON)
      for (const std::string &module : imported_python_modules(goto_functions))
        config.ansi_c.include_files.push_back(module);

    // For Solidity coverage mode: neutralize the multi-transaction harness
    // loop. The _ESBMC_Main_* functions contain a while(nondet_bool()) loop
    // that calls user functions repeatedly. This causes massive symex overhead
    // in coverage mode where we only need each function executed once. Convert
    // backward GOTOs (loop back-edges) in _ESBMC_Main* functions to SKIPs so
    // the loop body executes exactly once.
    if (is_coverage)
    {
      bool is_sol = cmdline.isset("sol");
      if (!is_sol)
        for (const auto &arg : cmdline.args)
          if (arg.size() >= 4 && arg.substr(arg.size() - 4) == ".sol")
          {
            is_sol = true;
            break;
          }
      if (is_sol)
      {
        Forall_goto_functions (f_it, goto_functions)
        {
          std::string fname = f_it->first.as_string();
          if (fname.find("_ESBMC_Main") == std::string::npos)
            continue;
          Forall_goto_program_instructions (it, f_it->second.body)
          {
            if (it->is_backwards_goto())
              it->make_skip();
          }
        }
        goto_functions.update();
      }
    }

    // Expand --no-standard-checks before goto_check (also expanded before
    // goto_convert in parse_goto_program; re-expanding here is idempotent
    // and covers the read_goto_binary path).
    if (
      cmdline.isset("no-standard-checks") ||
      options.get_bool_option("no-standard-checks"))
    {
      options.set_option("no-pointer-check", true);
      options.set_option("no-div-by-zero-check", true);
      options.set_option("no-pointer-relation-check", true);
      options.set_option("no-unlimited-scanf-check", true);
      options.set_option("no-vla-size-check", true);
      options.set_option("no-align-check", true);
      options.set_option("no-bounds-check", true);
    }

    // Must precede inlining: goto_inlinet relabels a hidden function's
    // instructions with the call site, after which the models' assertions
    // can no longer be told apart from the user's (discussion #6382).
    if (options.get_bool_option("no-library-assertions"))
      remove_library_assertions(goto_functions);

    // Start by removing all no-op instructions and unreachable code
    if (!(cmdline.isset("no-remove-no-op")))
      remove_no_op(goto_functions);

    // We should skip this 'remove-unreachable' removal in goto-cov and
    // multi-property
    // - multi-property wants to find all the bugs in the src code
    // - assertion-coverage wants to find out unreached codes (asserts)
    // - however, the optimization below will remove codes during the Goto stage
    if (
      !(cmdline.isset("no-remove-unreachable") || checks_past_violation) ||
      cmdline.isset("condition-coverage-rm") ||
      cmdline.isset("condition-coverage-claims-rm"))
      remove_unreachable(goto_functions, checks_past_violation);

    // Ahead of the syntactic summary below, which it generalises to bodies
    // that call functions or write through a pointer.
    summarize_loops_by_ensures(cmdline, goto_functions, context);

    // Before --goto-unwind unrolls the loops, interval analysis and
    // k-induction see them, and goto_check instruments the iteration the
    // summary keeps. Coverage is about the loop the summary removes.
    if (
      !is_coverage && !array_loop_summary_disabled(cmdline) &&
      goto_array_loop_summary(
        goto_functions,
        context,
        options,
        cmdline.isset("summarize-array-loops")))
      options.set_option("array-loops-summarised", true);

    // Apply all the initialized algorithms
    for (auto &algorithm : goto_preprocess_algorithms)
    {
      if (cmdline.isset("function"))
        algorithm->setTarget(cmdline.getval("function"));
      algorithm->run(goto_functions);
    }

    // Surface dead-store advisories (CWE-563) collected by the pass above.
    // Advisory only: note-level, and it never changes the verification verdict.
    if (!dead_store_advisories.empty())
      for (const auto &adv : dead_store_advisories)
        log_status(
          "{}:{}: {}\n  CWE: {}",
          adv.file,
          adv.line,
          adv.comment,
          format_cwe_list(cwe_for(adv.comment)));

    lower_longjmp(goto_functions, context);

    // Lower throw/catch to symbolic guarded control flow (#5075). Run before
    // inlining so per-call-site exception propagation is still explicit. This
    // is now the only exception path: a program the pass cannot lower is
    // reported as an error rather than silently miscompiled (the legacy
    // imperative path in symex was removed once the lowered subset covered it).
    remove_exceptions(
      goto_functions,
      context,
      ns,
      unreported_exceptions(options),
      python_checked_exceptions(options));

    scalarize_structs(goto_functions, context, options);

    // do partial inlining
    if (!cmdline.isset("no-inlining"))
    {
      if (cmdline.isset("full-inlining"))
        goto_inline(goto_functions, options, ns);
      else
        goto_partial_inline(goto_functions, options, ns);
    }

    if (cmdline.isset("gcse"))
      apply_gcse(goto_functions, context, cmdline);

    // The ranges it infers hold for one thread only: another thread may write
    // between two reads (#12004).
    if (cmdline.isset("interval-analysis") && spawns_threads(goto_functions))
    {
      log_warning(
        "--interval-analysis is ignored: the program may create threads");
      cmdline.vm.erase("interval-analysis");
    }

    bool is_k_induction =
      needs_k_induction_havoc(cmdline, options, ts_strategy_requested());

    const bool ts_fallback_wanted =
      ts_strategy_requested() &&
      cmdline.getval("ts-fallback") == std::string("bidirectional");

    // Before interval analysis and the havoc, which then see one loop.
    if (ts_strategy_requested())
    {
      flatten_loops(goto_functions, context);
      if (cmdline.isset("llm-invariants"))
        seed_ts_with_llm_invariants(goto_functions, options);
#ifdef ENABLE_LLM
      if (cmdline.isset("llm-pdr-cti"))
        llm_pdr_program = llm_render_program(goto_functions, ns);
#endif
    }

    // --termination reuses k-induction's havoc machinery via
    // goto_termination, so the post-havoc invariant injection applies
    // to it too. Treat termination like k-induction for the purpose
    // of interval-analysis pipeline gating.
    bool wants_kind_pipeline =
      is_k_induction || options.get_bool_option("termination");

    if (cmdline.isset("interval-analysis") || cmdline.isset("goto-contractor"))
    {
      // Plain interval analysis without k-induction-style havoc: run
      // with LOOP_MODE so each loop gets a before-back-edge
      // ASSUME(bounds) and an after-loop ASSUME(bounds). The default
      // GUARD_INSTRUCTIONS_LOCAL emits bounds at every assume/assert/
      // goto, which is more uniform but loses the per-loop framing.
      //
      // With k-induction (or termination), stay on
      // GUARD_INSTRUCTIONS_LOCAL: instructions matching k-induction's
      // later transformations rely on the per-instruction bounds being
      // available everywhere, and the post-k-induction pass below adds
      // the at-loop-head bounds that tighten the inductive hypothesis.
      const auto mode =
        wants_kind_pipeline
          ? INTERVAL_INSTRUMENTATION_MODE::GUARD_INSTRUCTIONS_LOCAL
          : INTERVAL_INSTRUMENTATION_MODE::LOOP_MODE;
      interval_analysis(
        goto_functions, ns, options, checks_past_violation, mode);
    }

    if (cmdline.isset("validate-correctness-witness"))
    {
      log_status("Enable correctness witness validation 2.0");
      remove_no_op(goto_functions);
      goto_loop_invariant_combined(goto_functions, context);
    }

    // goto_k_induction returns true, and logs why, when the inductive step
    // would be unsound: e.g. a loop writes through a pointer to storage its
    // havoc cannot name (#5224). Disable the step then so its UNSAT is not
    // reported as proof; base case and forward condition run.
    auto disable_is_if_unsound = [&](bool unsound) {
      if (unsound)
        options.set_option("disable-inductive-step", true);
    };

    if (cmdline.isset("loop-invariant"))
    {
      // Combined mode: Branch 1 (invariant inductivity check) +
      // ASSUME(INV) injected at end of loop body + k-induction (Branch 2).
      remove_no_op(goto_functions);
      goto_loop_invariant_combined(goto_functions, context);
      disable_is_if_unsound(
        goto_k_induction(goto_functions, &context, checks_past_violation));
    }
    else
    {
      // --k-induction and --loop-invariant-check are independent and may
      // both be specified.  remove_no_op only needs to run once.
      if (is_k_induction || wants_loop_invariants())
        remove_no_op(goto_functions);

      if (is_k_induction)
      {
        reachable_state_invariants =
          assume_reachable_loop_states(goto_functions, ns, 10000);
        if (ts_fallback_wanted)
        {
          ts_fallback_program = goto_functions;
          ts_fallback_inductive_step_unsound = goto_k_induction(
            ts_fallback_program, &context, checks_past_violation);
        }
        disable_is_if_unsound(goto_k_induction(
          goto_functions,
          loop_entry_flags(ts_strategy_requested(), context),
          checks_past_violation));
      }

      if (wants_loop_invariants())
        apply_loop_invariants(goto_functions, context, options, is_k_induction);
    }

    // --termination: reduce non-termination to a reachability safety
    // property by inserting per-loop assert(false) markers and
    // applying the k-induction havoc to every loop. Runs BEFORE
    // instrument_loop_bounds_after_kind so the post-havoc invariant
    // injection sees the transformed IR.
    //
    // Gated on options.get_bool_option, not cmdline.isset: when both
    // --k-induction and --termination are passed, k-induction wins
    // (line ~487 sets options.termination = false). cmdline.isset
    // would still see the original CLI value, incorrectly firing
    // goto_termination on k-induction-only runs.
    if (options.get_bool_option("termination"))
    {
      // Recurrent-set non-termination check (Gupta et al., POPL 2008).
      // Looks for `while(1)`-shaped loops with a constant-equality
      // recurrent set R such that R is reachable from init, closed
      // under some input choice, and disjoint from any exit path. If
      // found, the program is non-terminating and we record it so the
      // verdict loop can report FAILED without unwinding. Never
      // returns TV_TRUE; only TV_FALSE (proved non-terminating) or
      // TV_UNKNOWN.
      locationt loop;
      bool non_term_proved = try_prove_non_termination_by_recurrent_set(
                               goto_functions, options, ns, loop)
                               .is_false();
      options.set_option("termination-non-termination-proved", non_term_proved);
      // The witness is written after the havoc transform rewrites the loop.
      if (non_term_proved)
        non_termination_loop = loop;

      // Ranking-function termination check, on the CLEAN (un-havoced)
      // goto program. If it proves every loop terminates, record it so
      // the verdict loop can report SUCCESSFUL without the marker/FC/IS
      // machinery. Never returns TV_FALSE, so it can only upgrade an
      // UNKNOWN to a proof, never produce a wrong verdict.
      bool ranking_proved = try_prove_termination_by_ranking(
                              goto_functions,
                              options,
                              ns,
                              terminating_loops,
                              ranking_transition_invariants)
                              .is_true();
      options.set_option("termination-ranking-proved", ranking_proved);

      // A copy taken before the havoc, which runs the loops as written.
      if (
        !ranking_proved && !non_term_proved && !spawns_threads(goto_functions))
      {
        recurrent_state_program = goto_functions;
        recurrent_state_loops =
          goto_recurrent_state(recurrent_state_program, context);
      }

      // Only run the marker/havoc transform when the ranking check did
      // NOT settle it — otherwise the verdict loop short-circuits on the
      // ranking flag and the havoc'd markers would just be dead work.
      if (!ranking_proved)
        goto_termination(goto_functions, context, options);
    }

    if (
      cmdline.isset("goto-contractor") ||
      cmdline.isset("goto-contractor-condition"))
    {
#ifdef ENABLE_GOTO_CONTRACTOR
      goto_contractor(goto_functions, ns, options);
#else
      log_error(
        "Current build does not support contractors. If ibex is installed, add "
        "to your build process "
        "-DENABLE_GOTO_CONTRACTOR=ON -DIBEX_DIR=path-to-ibex");
      abort();
#endif
    }

    goto_check(ns, options, goto_functions);

    // Pass B (post-k-induction loop bounds): when interval analysis ran
    // earlier and k-induction (or --termination's equivalent havoc) has
    // now finished inserting its nondet havoc before each loop head,
    // recompute bounds with k-induction's preamble instructions treated
    // as transparent, then insert an ASSUME(bounds) right before each
    // loop's exit-test. The ASSUME is marked inductive_step_instruction
    // = true so only the inductive step sees it; base case and forward
    // condition skip it. This is the place where interval analysis
    // actually strengthens the inductive hypothesis. It follows goto_check
    // so that --interval-analysis-assume-asserts sees the overflow claims.
    if (
      (cmdline.isset("interval-analysis") ||
       cmdline.isset("goto-contractor")) &&
      wants_kind_pipeline)
    {
      instrument_loop_bounds_after_kind(
        goto_functions, ns, options, checks_past_violation);
    }

    // Eliminate goto-level no-op loops (empty body, dead modified vars).
    // Runs AFTER goto_check so that any check assertions inserted into a
    // loop body (overflow, div-by-zero, bounds, ...) make body_is_safe
    // refuse the erasure — preserving checks that would otherwise be
    // silently dropped. Skipped under --termination / --unwinding-
    // assertions because loop presence is observable in those modes.
    goto_loop_simplify(goto_functions, options);

    if (options.get_bool_option("atomicity-check"))
      goto_atomicity_check(
        goto_functions, ns, context, options.get_bool_option("partial-order"));

    // Process function contracts if enabled
    bool has_enforce = cmdline.isset("enforce-contract");
    bool has_replace = cmdline.isset("replace-call-with-contract");
    bool has_enforce_all = cmdline.isset("enforce-all-contracts");
    bool has_replace_all = cmdline.isset("replace-all-contracts");
    if (has_enforce || has_replace || has_enforce_all || has_replace_all)
    {
      if (
        process_function_contracts(
          goto_functions,
          has_replace,
          has_enforce,
          has_enforce_all,
          has_replace_all))
        return true;
    }

    // add re-evaluations of monitored properties
    add_property_monitors(goto_functions, ns);

    // Once again, remove all unreachable and no-op code that could have been
    // introduced by the above algorithms.
    //
    // Skip these cleanups under --termination: goto_termination inserts
    // per-loop ASSERT(false) markers preceded by GOTO orig_target. The
    // GOTO is structurally a "GOTO to next instruction" no-op so
    // remove_no_op would erase it, and ASSERT(false) is treated as
    // having no fall-through successor by get_successors, so
    // remove_unreachable would then strip every original instruction
    // that was only reachable via the marker. Both transformations
    // corrupt the termination CFG. The marker block is intentionally
    // small and ignoring it costs nothing.
    const bool skip_cleanup_for_termination =
      options.get_bool_option("termination");
    if (!(cmdline.isset("no-remove-no-op") || skip_cleanup_for_termination))
      remove_no_op(goto_functions);

    if (!(cmdline.isset("no-remove-unreachable") || checks_past_violation ||
          skip_cleanup_for_termination))
      remove_unreachable(goto_functions, false);

    goto_functions.update();

    if (ts_fallback_wanted)
    {
      goto_check(ns, options, ts_fallback_program);
      if (!cmdline.isset("no-remove-no-op"))
        remove_no_op(ts_fallback_program);
      if (!(cmdline.isset("no-remove-unreachable") || checks_past_violation))
        remove_unreachable(ts_fallback_program, false);
      ts_fallback_program.update();
    }

    answer_static_race_check(cmdline, goto_functions, context);
    answer_static_reachability_check(cmdline, options, goto_functions, ns);

    if (adds_race_assertions(cmdline))
    {
      log_status("Adding Data Race Checks");
      options.set_option("data-races-check", true);
      options.set_option("no-por", true);
      add_race_assertions(context, goto_functions);
    }

    if (cmdline.isset("restrict-check"))
    {
      log_status("Adding Restrict Aliasing Checks");
      add_restrict_assertions(context, goto_functions);
    }

    if (cmdline.isset("restrict-assume"))
    {
      log_status("Assuming Restrict Parameters Do Not Alias");
      add_restrict_assumptions(
        context, goto_functions, config.main.empty() ? "main" : config.main);
    }

    //! goto-cov will also mutate the asserts added by esbmc (e.g. goto-check)
    if (
      cmdline.isset("assertion-coverage") ||
      cmdline.isset("assertion-coverage-claims"))
    {
      // for multi-property
      options.set_option("base-case", true);
      options.set_option("multi-property", true);
      options.set_option("keep-verified-claims", false);
      options.set_option("no-pointer-check", true);

      // enable '--no-unwinding-assertions' if '--unwind' is enabled
      if (cmdline.isset("unwind"))
        options.set_option("no-unwinding-assertions", true);

      std::string filename = cmdline.args[0];
      goto_coveraget tmp(ns, goto_functions, filename);
      // for function mode
      if (cmdline.isset("function"))
        tmp.set_target(cmdline.getval("function"));
      tmp.assertion_coverage();
    }

    if (
      cmdline.isset("condition-coverage") ||
      cmdline.isset("condition-coverage-claims") ||
      cmdline.isset("condition-coverage-rm") ||
      cmdline.isset("condition-coverage-claims-rm"))
    {
      // for multi-property
      options.set_option("base-case", true);
      options.set_option("multi-property", true);
      options.set_option("keep-verified-claims", false);
      // prevent adding property checking assertions during SymEx
      options.set_option("no-pointer-check", true);
      // unreachable conditions should be also considered as short-circuited

      // enable '--no-unwinding-assertions' if '--unwind' is enabled
      if (cmdline.isset("unwind"))
        options.set_option("no-unwinding-assertions", true);

      // for re-do remove-sideeffects
      options.set_option("goto-instrumented", false);

      //?:
      // if we do not want expressions like 'if(2 || 3)' get simplified to
      // 'if(1||1)' we need to enable the options below:
      //    options.set_option("no-simplify", true);
      //    options.set_option("no-propagation", true);
      // however, this will affect the performance, thus they are not enabled by
      // default

      std::string filename = cmdline.args[0];
      goto_coveraget tmp(ns, goto_functions, filename);
      // for function mode
      if (cmdline.isset("function"))
        tmp.set_target(cmdline.getval("function"));

      // if we do not want to count the guard in the assertions
      if (cmdline.isset("no-cov-asserts"))
      {
        if (cmdline.isset("cov-assume-asserts"))
          tmp.replace_all_asserts_to_assume();
        else
          tmp.replace_all_asserts_to_guard(gen_true_expr());
      }
      tmp.cov_assume_asserts = cmdline.isset("cov-assume-asserts");
      tmp.condition_coverage();

      // redo conversion to remove_sideeffect
      // Due to that we deliberately skip some of the sideeffects removal
      // process when generating the Goto program. This is to keep the
      // condition/guards format and avoid introducing auxiliary variables,
      // which will affect the coverage calculation.
      goto_coverage_rm temp(context, options, goto_functions);
      temp.remove_sideeffect();
    }

    // --dead-code-check reuses the branch-coverage instrumentation: each
    // conditional branch gets `assert(guard)` and `assert(!guard)` reachability
    // probes, and an unviolated probe means the *opposite* direction is dead.
    // report_dead_code() reports those as CWE-561 note-level advisories without
    // flipping the verdict (see bmc.cpp).
    if (
      cmdline.isset("branch-coverage") ||
      cmdline.isset("branch-coverage-claims") ||
      cmdline.isset("dead-code-check"))
    {
      // for multi-property
      options.set_option("base-case", true);
      options.set_option("multi-property", true);
      options.set_option("keep-verified-claims", false);
      options.set_option("no-pointer-check", true);

      // enable '--no-unwinding-assertions' if '--unwind' is enabled
      if (cmdline.isset("unwind"))
        options.set_option("no-unwinding-assertions", true);

      std::string filename = cmdline.args[0];
      goto_coveraget tmp(ns, goto_functions, filename);
      configure_branch_instrumentation(cmdline, tmp);
      tmp.branch_coverage();
    }
    if (
      cmdline.isset("branch-function-coverage") ||
      cmdline.isset("branch-function-coverage-claims"))
    {
      // for multi-property
      options.set_option("base-case", true);
      options.set_option("multi-property", true);
      options.set_option("keep-verified-claims", false);
      options.set_option("no-pointer-check", true);

      // enable '--no-unwinding-assertions' if '--unwind' is enabled
      if (cmdline.isset("unwind"))
        options.set_option("no-unwinding-assertions", true);

      std::string filename = cmdline.args[0];
      goto_coveraget tmp(ns, goto_functions, filename);
      tmp.cov_assume_asserts = cmdline.isset("cov-assume-asserts");
      tmp.branch_function_coverage();
    }

    if (
      cmdline.isset("k-path-coverage") ||
      cmdline.isset("k-path-coverage-claims"))
    {
      // Hard cap on the prefix depth. Goal count per branch grows as
      // 2^(N-1), and (N-1) >= 64 would overflow size_t in `1 << pdepth`.
      // 30 leaves 2^29 goals/branch — already far above any reasonable
      // --k-path-max-goals — and gives a comfortable safety margin from
      // the size_t shift limit. Defense-in-depth: also enforced inside
      // goto_coveraget::k_path_coverage().
      static constexpr int K_PATH_N_MAX = 30;

      options.set_option("base-case", true);
      options.set_option("multi-property", true);
      options.set_option("keep-verified-claims", false);
      options.set_option("no-pointer-check", true);
      // Separate boolean enable flag in the option_map. Required because
      // `optionst::get_bool_option(name)` is `atoi(value)`, so storing the
      // CLI int value of `--k-path-coverage` (which is `0` for the no-arg
      // case under boost's implicit_value, or any user-supplied integer)
      // would silently mis-report the feature as disabled in bmc.cpp.
      options.set_option("k-path-coverage-enabled", true);

      if (cmdline.isset("unwind"))
        options.set_option("no-unwinding-assertions", true);

      std::string filename = cmdline.args[0];
      goto_coveraget tmp(ns, goto_functions, filename);
      if (cmdline.isset("function"))
        tmp.set_target(cmdline.getval("function"));
      tmp.cov_assume_asserts = cmdline.isset("cov-assume-asserts");

      // Resolve N: explicit --k-path-coverage=N > --unwind > fallback 4.
      // The CLI option uses implicit_value(INT_MIN), so `--k-path-coverage`
      // without `=N` parses as INT_MIN (the "no value" sentinel) and falls
      // through to --unwind / 4. Any other non-positive value (incl.
      // explicit `=0` or `=-1`) is rejected — silently falling through
      // would defeat the user's intent.
      const int K_PATH_N_SENTINEL = std::numeric_limits<int>::min();
      int n_arg = K_PATH_N_SENTINEL;
      if (cmdline.isset("k-path-coverage"))
        n_arg = atoi(cmdline.getval("k-path-coverage"));
      if (n_arg > 0)
      {
        if (n_arg > K_PATH_N_MAX)
        {
          log_error(
            "--k-path-coverage=N requires 1 <= N <= {} (got {})",
            K_PATH_N_MAX,
            n_arg);
          return true;
        }
        tmp.k_path_n = static_cast<size_t>(n_arg);
      }
      else if (n_arg != K_PATH_N_SENTINEL)
      {
        // Explicit non-positive value — reject rather than silently
        // falling back.
        log_error(
          "--k-path-coverage=N requires 1 <= N <= {} (got {})",
          K_PATH_N_MAX,
          n_arg);
        return true;
      }
      else if (cmdline.isset("unwind"))
      {
        int u = atoi(cmdline.getval("unwind"));
        if (u <= 0 || u > K_PATH_N_MAX)
        {
          log_error(
            "--k-path-coverage cannot derive N from --unwind={} (must be "
            "in 1..{}); pass --k-path-coverage=N explicitly",
            u,
            K_PATH_N_MAX);
          return true;
        }
        tmp.k_path_n = static_cast<size_t>(u);
      }
      else
      {
        tmp.k_path_n = 4;
        log_status(
          "--k-path-coverage: no N or --unwind specified; defaulting to "
          "N=4");
      }

      auto read_positive = [&](const char *flag, size_t &dst) -> bool {
        if (!cmdline.isset(flag))
          return true;
        int v = atoi(cmdline.getval(flag));
        if (v <= 0)
        {
          log_error("--{} requires a positive integer (got {})", flag, v);
          return false;
        }
        dst = static_cast<size_t>(v);
        return true;
      };
      if (!read_positive("k-path-witness-depth", tmp.k_path_witness_depth))
        return true;
      if (!read_positive("k-path-max-goals", tmp.k_path_max_goals))
        return true;

      tmp.k_path_coverage();
    }

    if (cmdline.isset("negating-property"))
    {
      std::string tgt_fname = cmdline.getval("negating-property");
      std::string filename = cmdline.args[0];
      goto_coveraget tmp(ns, goto_functions, filename);
      tmp.negating_asserts(tgt_fname);
    }

    record_early_answer(
      options, cmdline, goto_functions, context, checks_past_violation);
  }

  catch (const char *e)
  {
    log_error("{}", e);
    return true;
  }

  catch (const std::string &e)
  {
    log_error("{}", e);
    return true;
  }

  catch (std::bad_alloc &)
  {
    log_error("Out of memory");
    return true;
  }

  return false;
}

/// Loop-head assumes in place of the markers llm_synthesise_loop_invariants
/// attached, which a TS strategy cannot discharge. Only conjuncts its check
/// proved are kept, so the assumes are facts about every visit to the head.
void esbmc_parseoptionst::seed_ts_with_llm_invariants(
  [[maybe_unused]] goto_functionst &goto_functions,
  [[maybe_unused]] const optionst &options)
{
#ifdef ENABLE_LLM
  remove_no_op(goto_functions);
  llm_synthesise_loop_invariants(
    goto_functions,
    context,
    options,
    *llm_cli_client(cmdline),
    atoi(cmdline.getval("llm-max-rounds")),
    cmdline.isset("loop-frame-rule"),
    true);

  // A user's marker is unproven, so only synthesis markers become assumes.
  const auto proven = [](const goto_programt::instructiont &i) {
    return i.is_loop_invariant() &&
           i.invariant_owner ==
             goto_programt::instructiont::invariant_ownert::synthesis;
  };
  Forall_goto_functions (f, goto_functions)
  {
    auto &body = f->second.body;
    for (auto it = body.instructions.begin(); it != body.instructions.end();)
    {
      if (!proven(*it))
      {
        ++it;
        continue;
      }
      // The markers precede the head, which the back edge targets.
      std::vector<expr2tc> kept;
      const locationt location = it->location;
      while (it != body.instructions.end() && proven(*it))
      {
        for (const expr2tc &e : it->get_loop_invariants())
          kept.push_back(e);
        it = body.instructions.erase(it);
      }
      for (const expr2tc &e : kept)
      {
        goto_programt::instructiont assumption;
        assumption.make_assumption(e);
        assumption.location = location;
        assumption.function = f->first;
        body.insert_swap(it, assumption);
      }
    }
  }
  goto_functions.update();
#endif
}

/// Whether the run needs the loop-invariant machinery.
/// --synthesise-loop-invariants supplies the invariants that
/// --loop-invariant-check discharges, so it implies that mode.
bool esbmc_parseoptionst::wants_loop_invariants() const
{
  return cmdline.isset("loop-invariant-check") ||
         cmdline.isset("synthesise-loop-invariants");
}

/// Synthesise the invariants when asked, then run the schema that discharges
/// them.
void esbmc_parseoptionst::apply_loop_invariants(
  goto_functionst &goto_functions,
  contextt &context,
  const optionst &options,
  bool k_induction_ran)
{
  const bool use_frame_rule = cmdline.isset("loop-frame-rule");
  const bool llm = cmdline.isset("llm-invariants");
  if (llm && k_induction_ran)
    log_warning(
      "--llm-invariants added no invariant: the k-induction "
      "transform has already rewritten the loop heads. Drop the k-induction "
      "phase to use it");
#ifdef ENABLE_LLM
  else if (llm)
  {
    llm_synthesise_loop_invariants(
      goto_functions,
      context,
      options,
      *llm_cli_client(cmdline),
      atoi(cmdline.getval("llm-max-rounds")),
      use_frame_rule);
  }
#endif
  else if (cmdline.isset("synthesise-loop-invariants"))
    // Read from `options`, the same object goto_check consults
    // (goto_check.cpp:34,36). Deciding the same question from `cmdline`
    // instead happens to agree today only because nothing calls
    // set_option on these two, which is a property of the current code
    // rather than an enforced one.
    goto_synthesise_loop_invariants(
      goto_functions,
      overflow_checkst{
        options.get_bool_option("overflow-check"),
        options.get_bool_option("unsigned-overflow-check")},
      k_induction_ran);

  goto_loop_invariant(goto_functions, context, use_frame_rule);
}
