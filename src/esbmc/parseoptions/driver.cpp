#include <ac_config.h>

#ifndef _WIN32
extern "C"
{
#  include <fcntl.h>
#  include <unistd.h>

#  ifdef HAVE_SENDFILE_ESBMC
#    include <sys/sendfile.h>
#  endif

#  include <sys/resource.h>
#  include <sys/time.h>
#  include <sys/types.h>
}
#endif

#include <esbmc/bmc.h>
#include <esbmc/esbmc_parseoptions.h>
#include <goto-symex/engine/goto_symex.h>
#include <goto-symex/trace/goto_trace.h>
#include <goto-symex/trace/sarif.h>
#include <util/base/cwe_mapping.h>
#include <solvers/smt/smt_result.h>
#include <solvers/smtlib/smtlib_conv.h>
#include <solvers/solve.h>
#include <irep2/simplification_check.h>
#include <solvers/smt/simplification_equivalence.h>
#include <algorithm>
#include <cctype>
#include <charconv>
#include <clang-c-frontend/clang_c_language.h>
#include <util/config/config.h>
#include <util/base/filesystem.h>
#include <util/base/prefix.h>
#include <csignal>
#include <cstdlib>
#include <limits>
#include <util/expr/expr_util.h>
#include <iostream>
#include <fstream>
#include <goto-programs/add_race_assertions.h>
#include <goto-programs/add_restrict_assertions.h>
#include <goto-programs/goto_atomicity_check.h>
#include <goto-programs/goto_check.h>
#include <goto-programs/partial_order_scope.h>
#include <goto-programs/spin_loop_reduction.h>
#include <goto-programs/goto_convert_functions.h>
#include <goto-programs/goto_inline.h>
#include <goto-programs/goto_k_induction.h>
#include <goto-programs/goto_termination.h>
#include <esbmc/ranking_synthesis.h>
#include <esbmc/non_termination.h>
#include <goto-programs/goto_loop_simplify.h>
#include <goto-programs/goto_loop_invariant.h>
#include <goto-programs/abstract-interpretation/interval_analysis.h>
#include <goto-programs/abstract-interpretation/gcse.h>
#include <goto-programs/loop_numbers.h>
#include <goto-programs/goto_binary_reader.h>
#include <goto-programs/read_cbmc_goto_object.h>
#include <goto-programs/write_goto_binary.h>
#include <goto-programs/remove_no_op.h>
#include <goto-programs/remove_unreachable.h>
#include <goto-programs/remove_exceptions.h>
#include <goto-programs/set_claims.h>
#include <goto-programs/show_claims.h>
#include <goto-programs/loop_unroll.h>
#include <goto-programs/goto_check_uninit_vars.h>
#include <goto-programs/goto_check_unchecked_return.h>
#include <goto-programs/goto_check_excessive_alloc.h>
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
#include <pointer-analysis/value_set_analysis.h>
#include <util/symtab/symbol.h>
#include <util/base/time_stopping.h>
#include <goto-programs/goto_cfg.h>
#include <langapi/language_util.h>
#include <goto-programs/contracts/contracts.h>
#include <util/ssa/proof_cache.h>

#ifndef _WIN32
#  include <sys/wait.h>
#  ifdef __GLIBC__
#    include <execinfo.h>
#  endif
#endif

#ifdef ENABLE_GOTO_CONTRACTOR
#  include <goto-programs/goto_contractor.h>
#endif

// ANSI color/style escape sequences for terminal output
#define CLR_BOLD_CYAN "\033[1;36m"
#define CLR_BOLD "\033[1m"
#define CLR_RESET "\033[0m"

/// The forked k-induction processes each keep their own property table, and
/// the one that concludes the run reports its base-case bound as PASSED
/// (#7968). The other flags listed turn
/// --multi-property on. The TS strategies never run under this driver, yet
/// they drop the loop-entry flags its inductive step needs (#10154).
/// --statistics would print once per forked process.
/// --termination runs the sequential driver instead.
static bool k_induction_parallel_conflicts(const cmdlinet &cmdline)
{
  if (!cmdline.isset("k-induction-parallel") || cmdline.isset("termination"))
    return false;

  for (const char *incompatible :
       {"multi-property",
        "all-witnesses",
        "parallel-solving",
        "ts-bmc",
        "ts-pdr",
        "ts-check",
        "ts-btor2",
        "statistics"})
    if (cmdline.isset(incompatible))
    {
      log_error(
        "--k-induction-parallel cannot be combined with --{}", incompatible);
      return true;
    }
  return false;
}

static bool ts_strategy_conflicts(const cmdlinet &cmdline)
{
  // The TS strategies turn k-induction back on, so goto_termination's
  // inductive-step-only assumes would reach the engines as invariants; PDR
  // trusts those and would prove a non-terminating loop terminates.
  for (const char *ts : {"ts-bmc", "ts-pdr", "ts-check", "ts-btor2"})
    if (cmdline.isset(ts) && cmdline.isset("termination"))
    {
      log_error("--{} cannot be combined with --termination", ts);
      return true;
    }

  const std::string fallback = cmdline.getval("ts-fallback");
  if (fallback != "none" && fallback != "bmc" && fallback != "bidirectional")
  {
    log_error(
      "--ts-fallback must be none, bmc or bidirectional; got '{}'", fallback);
    return true;
  }
  // --ts-check and --ts-btor2 stop before any engine runs.
  for (const char *stops : {"ts-check", "ts-btor2"})
    if (fallback != "none" && cmdline.isset(stops))
    {
      log_error(
        "--ts-fallback {} cannot be combined with --{}", fallback, stops);
      return true;
    }

  // The bidirectional fallback runs on a copy taken before these passes add
  // their claims or rewrites, so it would report SUCCESSFUL without them.
  if (fallback == "bidirectional")
    for (const char *late :
         {"atomicity-check",
          "enforce-contract",
          "replace-call-with-contract",
          "enforce-all-contracts",
          "replace-all-contracts",
          "data-races-check",
          "data-races-check-only",
          "restrict-check",
          "restrict-assume",
          "ltl",
          "assertion-coverage",
          "assertion-coverage-claims",
          "condition-coverage",
          "condition-coverage-claims",
          "condition-coverage-rm",
          "condition-coverage-claims-rm"})
      if (cmdline.isset(late))
      {
        log_error(
          "--ts-fallback bidirectional cannot be combined with --{}", late);
        return true;
      }

  // --ts-pdr runs instead of the BMC engine, which these flags configure.
  for (const char *bmc : {"ts-bmc", "ts-fresh-solver", "ts-push-pop"})
    if (cmdline.isset("ts-pdr") && cmdline.isset(bmc))
    {
      log_error("--ts-pdr cannot be combined with --{}", bmc);
      return true;
    }

  // The strategies read the equation without the solver that symex built.
  for (const char *ts : {"ts-bmc", "ts-pdr", "ts-check", "ts-btor2"})
    for (const char *probe :
         {"smt-symex-guard", "smt-symex-assert", "smt-symex-assume"})
      if (cmdline.isset(ts) && cmdline.isset(probe))
      {
        log_error("--{} cannot be combined with --{}", ts, probe);
        return true;
      }
  return false;
}

/// --smt-during-symex builds one solver during symex, and the equation it
/// leaves refers to that solver's terms, so the --parallel-solving jobs would
/// all share it unsynchronised (issue #10103). The other flags imply it.
static bool parallel_solving_conflicts(const cmdlinet &cmdline)
{
  if (!cmdline.isset("parallel-solving"))
    return false;

  for (const char *incompatible :
       {"smt-during-symex",
        "smt-thread-guard",
        "smt-symex-guard",
        "smt-symex-assert",
        "smt-symex-assume"})
    if (cmdline.isset(incompatible))
    {
      log_error(
        "--parallel-solving cannot be combined with --{}", incompatible);
      return true;
    }
  return false;
}

/// --partial-order runs each thread once and lets the solver order the shared
/// accesses (#10990), so the interleaving explorers, the strategies with an
/// inductive step and the checks that need a scheduler are out of its scope.
/// --k-induction and --k-induction-parallel are accepted: a spawn disables
/// their inductive step, as in the default mode, and the base case and forward
/// condition remain.
/// --slice-assumes would drop the
/// memory model's constraints, which come first in the equation: the slicer's
/// one reverse pass keeps an assumption only if a later step already reads one
/// of its symbols.
static bool partial_order_conflicts(const cmdlinet &cmdline)
{
  if (!cmdline.isset("partial-order"))
    return false;

  for (const char *incompatible :
       {"incremental-context-bound",
        "state-hashing",
        "termination",
        "ltl",
        "interactive-ileaves",
        "interval-symex-assert",
        "slice-assumes"})
    if (cmdline.isset(incompatible))
    {
      log_error("--partial-order cannot be combined with --{}", incompatible);
      return true;
    }

  // The leak check reads the globals' and valid bits' values after every
  // thread has run, which only executions that end have.
  if (cmdline.isset("memory-leak-check"))
    for (const char *incompatible :
         {"no-reachable-memory-leak", "deadlock-check"})
      if (cmdline.isset(incompatible))
      {
        log_error(
          "--partial-order --memory-leak-check cannot be combined with --{}",
          incompatible);
        return true;
      }
  return false;
}

/// A spin loop that never exits halts its thread under --partial-order, which
/// the race and deadlock checks would miss: the race claims of the iterations
/// it drops, and the wait itself.
static bool spin_loop_reduction_conflicts(const cmdlinet &cmdline)
{
  if (!cmdline.isset("spin-loop-reduction"))
    return false;
  if (!cmdline.isset("partial-order"))
  {
    log_error("--spin-loop-reduction needs --partial-order");
    return true;
  }
  for (const char *incompatible :
       {"data-races-check", "data-races-check-only", "deadlock-check"})
    if (cmdline.isset(incompatible))
    {
      log_error(
        "--spin-loop-reduction cannot be combined with --{}", incompatible);
      return true;
    }
  return false;
}

/// --rounds bounds the turns --partial-order's threads take, and
/// --infer-rounds takes a bound every execution fits in. Their memory model
/// has no race or deadlock claims yet.
static bool rounds_conflicts(const cmdlinet &cmdline)
{
  const bool given = cmdline.isset("rounds");
  if (!given && !cmdline.isset("infer-rounds"))
    return false;
  const char *flag = given ? "rounds" : "infer-rounds";

  if (!cmdline.isset("partial-order"))
  {
    log_error("--{} needs --partial-order", flag);
    return true;
  }
  if (given && cmdline.isset("infer-rounds"))
  {
    log_error("--rounds cannot be combined with --infer-rounds");
    return true;
  }
  if (given && atoi(cmdline.getval("rounds")) < 1)
  {
    log_error("--rounds needs at least one round");
    return true;
  }
  for (const char *incompatible :
       {"data-races-check", "data-races-check-only", "deadlock-check"})
    if (cmdline.isset(incompatible))
    {
      log_error("--{} cannot be combined with --{}", flag, incompatible);
      return true;
    }
  return false;
}

static bool concurrency_mode_conflicts(const cmdlinet &cmdline)
{
  return partial_order_conflicts(cmdline) || rounds_conflicts(cmdline) ||
         spin_loop_reduction_conflicts(cmdline);
}

/// --llm-invariants runs the --synthesise-loop-invariants pipeline with a
/// model as the synthesiser, so it sets that flag and inherits every
/// implication and conflict check made on it. Under a TS strategy the
/// invariants seed the transition system instead, so the flag stays unset.
static bool select_loop_synthesiser(cmdlinet &cmdline, bool ts_strategy)
{
  if (cmdline.isset("llm-pdr-cti") && !cmdline.isset("ts-pdr"))
  {
    log_error("--llm-pdr-cti needs --ts-pdr");
    return true;
  }
  const char *const llm_flag =
    cmdline.isset("llm-invariants") ? "llm-invariants" : "llm-pdr-cti";
  if (!cmdline.isset(llm_flag))
  {
    if (cmdline.isset("llm-command"))
    {
      log_error("--llm-command needs --llm-invariants or --llm-pdr-cti");
      return true;
    }
    return false;
  }
#ifndef ENABLE_LLM
  log_error("--{} needs a build with -DENABLE_LLM=On", llm_flag);
  return true;
#endif
  if (
    !cmdline.isset("llm-command") ||
    std::string(cmdline.getval("llm-command")).find_first_not_of(' ') ==
      std::string::npos)
  {
    log_error("--{} needs --llm-command", llm_flag);
    return true;
  }
  for (const char *count : {"llm-timeout", "llm-max-rounds"})
    if (atoi(cmdline.getval(count)) < 1)
    {
      log_error("--{} must be at least 1", count);
      return true;
    }
  if (!ts_strategy && cmdline.isset("llm-invariants"))
    cmdline.set("synthesise-loop-invariants", std::string(), {""});
  return false;
}

/// The flag combinations that cannot produce a sound report, rejected
/// before any work is done. Kept out of doit() so every combination check
/// reads in one place.
static bool incompatible_flags(const cmdlinet &cmdline)
{
  // --dead-code-check is a standalone base-case advisory analysis: it reuses
  // the branch-coverage instrumentation and forces a SUCCESSFUL verdict. The
  // k-induction / incremental strategies and early-stopping fail-fast drive
  // paths it neither exercises nor can report soundly (a stopped fail-fast
  // run leaves unsolved probes that would be misreported as dead), so reject
  // those combinations up front (issue #4495).
  if (cmdline.isset("dead-code-check"))
    for (const char *incompatible :
         {"k-induction",
          "k-induction-parallel",
          "incremental-bmc",
          "falsification",
          "termination",
          "loop-invariant",
          "multi-fail-fast",
          // Standalone phase-only modes: the dead-code report is only emitted
          // on the base-case pass (bmc.cpp `bs && !fc && !is`), so a run under
          // --forward-condition / --inductive-step would exit SUCCESSFUL
          // without ever printing the [Dead code] findings.
          "forward-condition",
          "inductive-step",
          // Claim filtering marks every unselected assertion SKIP but leaves it
          // in goto_coveraget::all_claims, so its probe never solves and the
          // reporter would flag live branches as dead. SMT-formula emission
          // (P_SMTLIB) likewise leaves every probe unsolved. --no-assertions
          // drops the probes outright: goto_coveraget::insert_assert marks them
          // user_provided(true), which is just what symex_assert discards, so
          // every branch would be reported dead. All produce spurious CWE-561
          // findings, so reject them (issue #4495 / #5934).
          "claim",
          "smt-formula-only",
          "smt-formula-too",
          "no-assertions",
          // Other coverage modes reuse the same goto_coveraget::all_claims and
          // multi_property_check routing: assertion coverage diverts solved
          // probes into reached_mul_claims (leaving reached_claims empty), and
          // the branch-function / k-path passes overwrite all_claims after the
          // dead-code instrumentation runs. Either way the reporter would mark
          // live branches as dead, so reject them (issue #4495).
          "assertion-coverage",
          "assertion-coverage-claims",
          "condition-coverage",
          "condition-coverage-claims",
          "condition-coverage-rm",
          "condition-coverage-claims-rm",
          "branch-function-coverage",
          "branch-function-coverage-claims",
          "k-path-coverage",
          "k-path-coverage-claims",
          // Safety checks injected during symex (after the coverage
          // instrumentation) surface as genuine SAT claims that are not in
          // all_claims. The advisory forces a SUCCESSFUL verdict, so such a
          // real violation would be silently masked; reject these so a leak /
          // deadlock / race is never hidden behind a dead-code run (issue
          // #4495). Both race spellings must be listed: process_goto_program
          // treats --data-races-check-only as a request to add race assertions
          // too.
          "memory-leak-check",
          "deadlock-check",
          "data-races-check",
          "data-races-check-only"})
      if (cmdline.isset(incompatible))
      {
        log_error(
          "--dead-code-check cannot be combined with --{}", incompatible);
        return true;
      }

  // Combined mode owns the whole pipeline: process_goto_program routes
  // --loop-invariant into goto_loop_invariant_combined, which never reaches
  // the synthesis pass, so the flag would be a silent no-op. Combined mode
  // also ASSUMEs the invariant at the end of the body, and assuming a guess
  // is exactly what synthesis must never do (a wrong candidate has to fail a
  // claim, not license one). Reject rather than wire the two together.
  if (
    cmdline.isset("synthesise-loop-invariants") &&
    cmdline.isset("loop-invariant"))
  {
    log_error(
      "--synthesise-loop-invariants cannot be combined with --loop-invariant; "
      "use --loop-invariant-check, which it implies");
    return true;
  }

  // --termination havocs every loop head k-induction-style (goto_termination),
  // and the standalone schema has already rewritten those heads: goto_loop_
  // invariant uses insert_swap, which leaves the establishment ASSERT in the
  // head's slot. Composing the two is meaningless -- a loop the schema has cut
  // no longer has the iteration behaviour --termination asks about.
  //
  // Combined mode is exempt, and so is --validate-correctness-witness, which
  // routes to it: goto_loop_invariant_combined splices its verification branch
  // *before* the head with destructive_insert, so the head is still the guard
  // GOTO when goto_termination reaches it. Measured on an unbounded loop with
  // a witness-injected loop invariant, where the ranking check does not
  // short-circuit: the run completes.
  for (const char *mode :
       {"synthesise-loop-invariants", "loop-invariant-check"})
    if (cmdline.isset(mode) && cmdline.isset("termination"))
    {
      log_error("--{} cannot be combined with --termination", mode);
      return true;
    }

  if (ts_strategy_conflicts(cmdline))
    return true;

  if (k_induction_parallel_conflicts(cmdline))
    return true;

  if (parallel_solving_conflicts(cmdline))
    return true;

  if (concurrency_mode_conflicts(cmdline))
    return true;

  // --incremental-context-bound owns the outer verification loop, re-running
  // do_bmc per context bound; the unwinding strategies each drive an outer
  // loop of their own, so only one driver can own the run (issue #6480).
  if (cmdline.isset("incremental-context-bound"))
    for (const char *incompatible :
         {"termination",
          "incremental-bmc",
          "falsification",
          "k-induction",
          "k-induction-parallel",
          "loop-invariant",
          "ts-bmc",
          "ts-pdr",
          "ts-check",
          "ts-btor2"})
      if (cmdline.isset(incompatible))
      {
        log_error(
          "--incremental-context-bound cannot be combined with --{}",
          incompatible);
        return true;
      }

  return false;
}

/// The proof cache is wired into the per-claim solve alone, and both its flags
/// are inert without it. Refused rather than accepted, because a run that
/// reuses nothing is indistinguishable from one whose cache is working. The
/// flags are judged on their own terms, so --skip-bmc and the print-and-stop
/// modes are refused too rather than accepting a combination that could never
/// have worked. Called after the GOTO program is built because only by then is
/// the option set final: --multi-property is implied by several flags, the
/// coverage ones not until process_goto_program.
static bool proof_cache_flags_usable(const optionst &options)
{
  const std::string dir = options.get_option("proof-cache");

  if (options.get_bool_option("proof-cache-verify") && dir.empty())
  {
    log_error(
      "--proof-cache-verify has no cache to check without "
      "--proof-cache <dir>");
    return false;
  }

  if (dir.empty())
    return true;

  const std::string why = proof_cache_inactive_reason(options);
  if (!why.empty())
  {
    report_proof_cache_inactive(why);
    return true;
  }

  if (!options.get_bool_option("multi-property"))
  {
    log_error(
      "--proof-cache reuses claims one at a time and needs "
      "--multi-property");
    return false;
  }

  return true;
}

// --should-panic needs each panic's own verdict, so it reports the class apart
// and every check on --report-property-class applies to it.
void esbmc_parseoptionst::imply_should_panic_report()
{
  if (!cmdline.isset("should-panic"))
    return;
  std::list<std::string> classes;
  if (cmdline.isset("report-property-class"))
    classes = cmdline.get_values("report-property-class");
  if (std::find(classes.begin(), classes.end(), "panic") == classes.end())
    classes.emplace_back("panic");
  cmdline.set(
    "report-property-class",
    std::vector<std::string>(classes.begin(), classes.end()),
    classes);
}

// A Kani harness verifies by k-induction unless the run asks for something
// else: a strategy or a bound, a report, coverage, dead-code or print-only
// mode, or witness validation. The flags go on the command line, so the options
// they imply and the checks that refuse them apply as usual. Unlimited k steps
// keep a bug deeper than --max-k-step from ending UNKNOWN where plain BMC would
// find it. Each claim is solved on its own and the run ends at the first
// violation: on verify-rust-std's slice::iter harnesses that takes 1.4 times
// less solver time than one formula over all claims. A harness whose binary
// carries a loop contract instead cuts each such loop at its invariant; k steps
// stay bounded there, because a claim past a too-weak invariant stays UNKNOWN
// at every k.
void esbmc_parseoptionst::default_kani_strategy()
{
  static const char *const chosen[] = {
    "unwind",
    "unwindset",
    "k-induction",
    "k-induction-parallel",
    "incremental-bmc",
    "falsification",
    "termination",
    "base-case",
    "forward-condition",
    "inductive-step",
    "loop-invariant",
    "synthesise-loop-invariants",
    "llm-invariants",
    "incremental-context-bound",
    "multi-property",
    "report-property-class",
    "assertion-coverage",
    "assertion-coverage-claims",
    "condition-coverage",
    "condition-coverage-claims",
    "condition-coverage-rm",
    "condition-coverage-claims-rm",
    "branch-coverage",
    "branch-coverage-claims",
    "branch-function-coverage",
    "branch-function-coverage-claims",
    "k-path-coverage",
    "k-path-coverage-claims",
    "dead-code-check",
    "parse-tree-only",
    "symbol-table-only",
    "goto-functions-only",
    "program-only",
    "show-claims",
    "smt-formula-only",
    "smt-formula-too",
    "validate-correctness-witness",
    "validate-violation-witness"};
  for (const char *flag : chosen)
    if (cmdline.isset(flag))
      return;
  if (ts_strategy_requested() || !has_kani_binary_input())
    return;
  if (has_loop_invariant_binary_input())
  {
    log_status("Kani goto-binary: verifying loop contracts by incremental BMC");
    cmdline.set("loop-invariant-check", std::string(), {""});
    cmdline.set("incremental-bmc", std::string(), {""});
  }
  else
  {
    log_status("Kani goto-binary: verifying by k-induction");
    cmdline.set("k-induction", std::string(), {""});
    cmdline.set("multi-property", std::string(), {""});
    cmdline.set("multi-stop-at-violation", std::string(), {""});
    if (cmdline.vm["max-k-step"].defaulted())
      cmdline.set("unlimited-k-steps", std::string(), {""});
    if (cmdline.vm["max-inductive-step"].defaulted())
      cmdline.set("max-inductive-step", 3, {"3"});
  }
}

// This is the main entry point of ESBMC. Here ESBMC performs initialisation
// of the algorithms that will be run over the GOTO program at later stages
//
//  1) Parse CMD                            (see "get_command_line_options")
//  2) Create and preprocess a GOTO program (see "get_goto_functions")
//  3) Set user-specified claims            (see "set_claims")
//  4) Perform Bounded Model Checking
//    - Run a particular verification strategy if specified
//      in CMD (see "do_bmc_strategy"), or
//    - Perform a single run of Bounded Model Checking and rely
//      on the simplifier to determine the sufficient verification bound
//      (see "do_bmc")
bool esbmc_parseoptionst::prepare_partial_order(
  optionst &options,
  goto_functionst &goto_functions)
{
  // --data-races-check-only narrows the interleavings the scheduler explores;
  // --partial-order explores none, so it runs the plain race check.
  if (options.get_bool_option("data-races-check-only"))
    options.set_option("data-races-check", true);
  // The solver would answer questions asked during symex before the memory
  // model rewrites the guards of the steps already encoded (#11196).
  if (options.get_bool_option("smt-during-symex"))
  {
    log_error(
      "--partial-order cannot be combined with --smt-during-symex, which "
      "--smt-thread-guard and the --smt-symex-* flags turn on");
    return true;
  }
  if (!partial_order_in_scope(
        goto_functions,
        namespacet(context),
        options.get_bool_option("deadlock-check")))
    return true;
  if (options.get_bool_option("spin-loop-reduction"))
    log_status(
      "--spin-loop-reduction replaced {} loops",
      reduce_spin_loops(goto_functions, context));
  // Symex runs threads one after another, so the online interval domain
  // would hand one thread's writes to the next thread's loop guards.
  options.set_option("no-interval-symex-guard", true);
  return false;
}

int esbmc_parseoptionst::do_partial_order(
  optionst &options,
  goto_functionst &goto_functions)
{
  if (prepare_partial_order(options, goto_functions))
    return 1;
  if (
    options.get_bool_option("incremental-bmc") ||
    options.get_bool_option("falsification") ||
    options.get_bool_option("k-induction"))
    return do_bmc_strategy(options, goto_functions);
  bmct bmc(goto_functions, options, context);
  return do_bmc(bmc);
}

bool esbmc_parseoptionst::strategy_requested() const
{
  return cmdline.isset("termination") || cmdline.isset("incremental-bmc") ||
         cmdline.isset("falsification") || cmdline.isset("k-induction") ||
         cmdline.isset("k-induction-parallel") ||
         cmdline.isset("loop-invariant") || ts_strategy_requested();
}

int esbmc_parseoptionst::run_chosen_strategy(
  optionst &options,
  goto_functionst &goto_functions)
{
  const bool strategy =
    strategy_requested() ||
    // --sv-comp switches a program that starts a thread to incremental BMC.
    options.get_bool_option("incremental-bmc");

  // Only a single BMC run keeps a reported check out of its verdict (#10875).
  if (
    cmdline.isset("report-property-class") &&
    (strategy || cmdline.isset("incremental-context-bound")))
  {
    log_error(
      "{} needs a single BMC run, not a verification strategy",
      cmdline.isset("should-panic") ? "--should-panic"
                                    : "--report-property-class");
    return 1;
  }

  if (options.get_bool_option("partial-order"))
    return do_partial_order(options, goto_functions);

  if (cmdline.isset("incremental-context-bound"))
    return do_context_bound_deepening(options, goto_functions);

  if (ts_strategy_requested())
    return do_ts_strategy(options, goto_functions);

  if (strategy)
    return do_bmc_strategy(options, goto_functions);

  // No strategy chosen: rely on the simplifier and the flags set through CMD.
  bmct bmc(goto_functions, options, context);
  return do_bmc(bmc);
}

// --skip-bmc leaves silently; an early answer (#10252) prints its verdict.
static bool answered_without_bmc(const optionst &options)
{
  if (options.get_bool_option("skip-bmc"))
    return true;
  const bool early = options.get_bool_option("python-no-checked-exception");
  if (early)
    log_success("\nVERIFICATION SUCCESSFUL");
  return early;
}

// A --goto2lean run that fails anywhere must not leave an earlier proof file.
static void
remove_stale_lean_output(const cmdlinet &cmdline, const optionst &options)
{
  if (cmdline.isset("goto2lean") && !options.get_option("output").empty())
    std::remove(options.get_option("output").c_str());
}

// Reopen stderr rather than open a new stream, so that what clang and LLVM
// write to stderr (diagnostics, -v under --verbosity) reaches the file too.
static bool redirect_output(const cmdlinet &cmdline)
{
  if (!cmdline.isset("file-output"))
    return true;
  const char *path = cmdline.getval("file-output");
  if (!freopen(path, "w+", stderr))
  {
    messaget::state.out = stdout;
    log_error("Cannot open {}", path);
    return false;
  }
  messaget::state.out = stderr;
  // freopen makes stderr fully buffered; clang writes to the descriptor
  // directly, so keep our lines in order with its.
  messaget::state.set_flushln();
  return true;
}

/// --check-false-alarms runs the whole Python program on the inputs of the one
/// counterexample a run ends at. Most of the options listed turn
/// --multi-property on, which reports its violations as it goes.
static bool check_false_alarms_conflicts(const cmdlinet &cmdline)
{
  if (!cmdline.isset("check-false-alarms"))
    return false;
  if (cmdline.args.empty() || !has_suffix(cmdline.args.front(), ".py"))
  {
    log_error("--check-false-alarms needs a Python program");
    return true;
  }
  for (const char *incompatible :
       {"function",
        "multi-property",
        "all-witnesses",
        "parallel-solving",
        "report-property-class",
        "should-panic",
        "synthesise-loop-invariants",
        "llm-invariants",
        "assertion-coverage",
        "assertion-coverage-claims",
        "condition-coverage",
        "condition-coverage-claims",
        "condition-coverage-rm",
        "condition-coverage-claims-rm",
        "branch-coverage",
        "branch-coverage-claims",
        "branch-function-coverage",
        "branch-function-coverage-claims",
        "k-path-coverage",
        "k-path-coverage-claims",
        "dead-code-check",
        "k-induction-parallel",
        "termination",
        "incremental-context-bound",
        "ts-bmc",
        "ts-pdr",
        "ts-check",
        "ts-btor2"})
    if (cmdline.isset(incompatible))
    {
      log_error(
        "--check-false-alarms cannot be combined with --{}", incompatible);
      return true;
    }
  return false;
}

static bool rejected_flags(cmdlinet &cmdline, bool ts_strategy)
{
  return select_loop_synthesiser(cmdline, ts_strategy) ||
         check_false_alarms_conflicts(cmdline) || incompatible_flags(cmdline);
}

// The Rust frontend assumes each allocation's result is not NULL; taking the
// failure branch of malloc and realloc only adds dead paths whose loops symex
// unwinds.
static void default_rust_allocation(const cmdlinet &cmdline, optionst &options)
{
  if (!std::any_of(cmdline.args.begin(), cmdline.args.end(), [](const auto &a) {
        return has_suffix(a, ".rs");
      }))
    return;
  options.set_option("force-malloc-success", true);
  options.set_option("force-realloc-success", true);
}

// Print the version to stdout, which --preprocess needs for the program.
static void print_banner(const cmdlinet &cmdline)
{
  FILE *output_stream = messaget::state.out;
  if (!cmdline.isset("preprocess"))
    messaget::state.out = stdout;
  log_status(
    "ESBMC version {} {}-bit {} {}",
    ESBMC_VERSION,
    sizeof(void *) * 8,
    config.this_architecture(),
    config.this_operating_system());
  messaget::state.out = output_stream;
}

int esbmc_parseoptionst::doit()
{
  if (!redirect_output(cmdline))
    return 1;

  print_banner(cmdline);

  if (cmdline.isset("version"))
    return 0;

  // Unwinding of transition systems
  if (cmdline.isset("module") || cmdline.isset("gen-interface"))
  {
    log_error("This version has no support for hardware modules.");
    return 1;
  }

  imply_should_panic_report();
  default_kani_strategy();
  if (rejected_flags(cmdline, ts_strategy_requested()))
    return 1;

  if (cmdline.isset("preprocess"))
    return preprocessing();

  // Initialize goto_functions algorithms
  {
    // Loop unrolling
    if (cmdline.isset("goto-unwind") && !cmdline.isset("unwind"))
    {
      size_t unroll_limit = cmdline.isset("unlimited-goto-unwind") ? -1 : 1000;
      goto_preprocess_algorithms.push_back(
        std::make_unique<bounded_loop_unroller>(unroll_limit));
    }

    // Unroll intrinsic support
    goto_preprocess_algorithms.emplace_back(
      std::make_unique<apply_intrinsic_unroller>());

    // Uninitialised-variable check (CWE-457) must run before
    // mark_decl_as_non_det, which would otherwise overwrite every
    // uninitialised DECL with a nondet ASSIGN and erase the property.
    if (cmdline.isset("uninitialised-vars-check"))
      goto_preprocess_algorithms.emplace_back(
        std::make_unique<goto_check_uninit_vars>(
          context, cmdline.isset("conv-assert-to-assume")));

    // Unchecked-return-value check (CWE-252). Runs as a preprocessing
    // algorithm so the inserted ASSERTs participate in the same path-
    // condition pruning as the rest of the goto-program.
    if (cmdline.isset("unchecked-return-value-check"))
      goto_preprocess_algorithms.emplace_back(
        std::make_unique<goto_check_unchecked_return>(context));

    // Excessive-allocation-size check (CWE-789). The bound K is the byte
    // limit above which an allocation size is flagged; a bare flag uses the
    // implicit 1 MiB default (see options.cpp).
    if (cmdline.isset("excessive-alloc-check"))
    {
      // boost's value<int> already validated this as an int at parse time (as
      // --unwind / --k-path-coverage do), so atoi only reads it back and never
      // sees the non-numeric input that would make it silently yield 0.
      int k = atoi(cmdline.getval("excessive-alloc-check"));
      if (k <= 0)
      {
        log_error("--excessive-alloc-check=K requires K >= 1 (got {})", k);
        return 1;
      }
      goto_preprocess_algorithms.emplace_back(
        std::make_unique<goto_check_excessive_alloc>(context, BigInt(k)));
    }

    // Dead-store advisory (CWE-563). Must also run before mark_decl_as_non_det,
    // which rewrites uninitialised DECLs into `DECL; ASSIGN x = nondet` — that
    // synthetic store would otherwise be reported as a spurious dead store.
    if (cmdline.isset("dead-store-check"))
      goto_preprocess_algorithms.emplace_back(
        std::make_unique<goto_check_dead_store>(
          context, dead_store_advisories));

    // Explicitly marking all declared variables as "nondet"
    goto_preprocess_algorithms.emplace_back(
      std::make_unique<mark_decl_as_non_det>(context));

    if (cmdline.isset("function") && cmdline.isset("assign-param-nondet"))
    {
      // assign parameters to "nondet"
      goto_preprocess_algorithms.emplace_back(
        std::make_unique<assign_params_as_non_det>(context));
    }
  }

  // Run this before the main flow. This method performs its own
  // parsing and preprocessing.
  // This is an old implementation of parallel k-induction algorithm.
  // Eventually we will modify it and implement parallel version for all
  // available strategies. Just run it first before everything else
  // for now.
  //
  // The parallel driver has no termination interpretation, so --termination
  // takes priority: fall through to the sequential strategy instead (#6031).
  // --report-property-class falls through to be refused before any fork.
  const bool fork_parallel = cmdline.isset("k-induction-parallel") &&
                             !cmdline.isset("termination") &&
                             !cmdline.isset("report-property-class");
  if (fork_parallel)
    return doit_k_induction_parallel();

  // Parse ESBMC options (CMD + set internal options)
  optionst options;
  get_command_line_options(options);
  remove_stale_lean_output(cmdline, options);

  default_rust_allocation(cmdline, options);

  // for solidity: detect .sol files in positional args or via --sol
  {
    bool is_solidity = cmdline.isset("sol");
    if (!is_solidity)
    {
      for (const auto &arg : cmdline.args)
      {
        if (arg.size() >= 4 && arg.substr(arg.size() - 4) == ".sol")
        {
          is_solidity = true;
          break;
        }
      }
    }
    if (is_solidity)
    {
      options.set_option(
        "no-align-check", true); // no need to check alignment in solidity
      options.set_option("no-unlimited-scanf-check", true);
      options.set_option(
        "force-malloc-success", true); // for calloc in the 'newexpression'

      // Auto-select the best SMT backend for Solidity when the user did not
      // explicitly ask for one. Z3 is significantly slower than modern QF_BV
      // engines on the 256-bit bit-vector arithmetic pervasive in Solidity
      // (uint256, mappings, etc.), so prefer Bitwuzla / CVC5 / Boolector.
      //
      // Exception: k-induction and incremental-bmc issue many incremental
      // queries where Z3 has historically been more robust than CVC5; keep
      // the default (Z3) there so existing regression tests do not regress.
      const bool incremental_mode =
        cmdline.isset("k-induction") || cmdline.isset("k-induction-parallel") ||
        cmdline.isset("incremental-bmc") || cmdline.isset("falsification");
      const bool user_picked_solver =
        cmdline.isset("z3") || cmdline.isset("cvc5") ||
        cmdline.isset("bitwuzla") || cmdline.isset("boolector") ||
        cmdline.isset("yices") || cmdline.isset("mathsat") ||
        cmdline.isset("cvc4") || cmdline.isset("smtlib") ||
        cmdline.isset("neurosym") || cmdline.isset("default-solver");
      if (!user_picked_solver && !incremental_mode)
      {
        const char *preferred[] = {"bitwuzla", "cvc5", "boolector", "z3"};
        const char *chosen = nullptr;
        for (const char *name : preferred)
        {
          if (solver_built_in(name))
          {
            chosen = name;
            break;
          }
        }
        if (chosen)
        {
          options.set_option("default-solver", chosen);
          log_status(
            "Solidity: auto-selecting '{}' as SMT backend (Z3 is much "
            "slower on 256-bit bit-vector arithmetic). Override with "
            "--z3 / --cvc5 / --bitwuzla / --boolector or --default-solver.",
            chosen);
        }
      }
    }
  }

  // Installed before the GOTO program is built so the check also covers the
  // simplification the frontend and the GOTO passes perform. Inert unless
  // the build enabled ENABLE_SIMPLIFIER_EQUIVALENCE_CHECK.
  install_simplification_equivalence_check(namespacet(context), options);
  // Reports and uninstalls on the way out, whichever of doit()'s exits is
  // taken. Uninstalling here rather than at the end of GOTO construction left
  // symex -- where the rewrites that decide a verdict actually happen --
  // unchecked, and the count describing only the frontend (esbmc/esbmc#7260).
  const simplification_check_scopet simplification_check_scope;

  // Create and preprocess a GOTO program
  if (get_goto_program(options, goto_functions))
    return get_goto_program_status;

  // Output claims about this program
  // (Fedor: should be moved to the output method perhaps)
  if (cmdline.isset("show-claims"))
  {
    const namespacet ns(context);
    show_claims(ns, goto_functions);
    return 0;
  }

  // Set user-specified claims
  // (Fedor: should be moved to the preprocessing method perhaps)
  if (set_claims(goto_functions))
    return 7;

  if (!proof_cache_flags_usable(options))
    return 1;

  // Leave without doing any Bounded Model Checking
  if (answered_without_bmc(options))
    return 0;

  // A violation found under a bounded schedule space is genuine whichever
  // strategy owns the run, so this precedes the dispatch rather than joins it.
  const int prepass = falsify_with_bounded_schedules(options, goto_functions);
  if (prepass >= 0)
    return prepass;

  const int res = run_chosen_strategy(options, goto_functions);

  // Dead-code analysis is advisory: its probes are SAT for every live branch,
  // which do_bmc maps to a non-zero (FAILED) exit code. The findings are
  // reported separately, so remap that to 0 — but only for a completed
  // analysis. A solver error (P_ERROR) or an SMTLIB-only emission (P_SMTLIB)
  // is not a finished advisory run, so propagate it rather than masking a
  // crashed/incomplete analysis as success (issue #4495).
  //
  // Checked before the coverage branch below: `is_coverage` also covers
  // --dead-code-check, which borrows the instrumentation but reports
  // advisories and a verdict rather than a [Coverage] block.
  if (options.get_bool_option("dead-code-check"))
  {
    if (res == P_ERROR || res == P_SMTLIB)
      return res;
    return 0;
  }

  // A coverage run has no verdict, so it has no failure exit code either: its
  // result is the [Coverage] block closed by the completeness line. Printed
  // here, once, so it lands after the last block (k-induction prints one per
  // phase).
  if (is_coverage)
  {
    report_coverage_completeness();
    return 0;
  }
  return res;
}

bool esbmc_parseoptionst::resolve_color_option() const
{
  const char *raw = cmdline.getval("color");
  std::string val = (raw && *raw) ? raw : "auto";
  if (val != "auto" && val != "always" && val != "never")
  {
    log_error(
      "Invalid value for --color: '{}'. Must be auto, always, or never.", val);
    exit(1);
  }
  return ENABLE_COLOR(val);
}

// Colorize --flag references found in description text with bold formatting.
// Matches "--" followed by one or more alphanumeric/hyphen characters,
// stopping at delimiters like '.', ',', ' ', ')', '\'', '"', or end of string.
static std::string colorize_flag_refs(const std::string &text)
{
  std::string result;
  size_t i = 0;
  while (i < text.size())
  {
    if (
      i + 2 < text.size() && text[i] == '-' && text[i + 1] == '-' &&
      (std::isalnum((unsigned char)text[i + 2]) || text[i + 2] == '-'))
    {
      size_t start = i;
      i += 2;
      while (i < text.size() &&
             (std::isalnum((unsigned char)text[i]) || text[i] == '-'))
        i++;
      result += CLR_BOLD;
      result += text.substr(start, i - start);
      result += CLR_RESET;
    }
    else
    {
      result += text[i];
      i++;
    }
  }
  return result;
}

// This prints the ESBMC version and a list of CMD options
// available in ESBMC.
void esbmc_parseoptionst::help()
{
  // Redirect everything here to stdout
  FILE *outstream = messaget::state.out;
  messaget::state.out = stdout;

  bool use_color = resolve_color_option();

  // Print the "* * *     ESBMC x.y.z     * * *"
  auto const esbmc_string = fmt::format(" ESBMC {} ", ESBMC_VERSION);
  auto const title_start = std::string("* * * ");
  auto const title_end = std::string(" * * *");
  // Clamp at 0 so an over-long version string can't underflow the
  // unsigned padding width.
  auto const inner = std::max<ptrdiff_t>(
    0,
    80 - static_cast<ptrdiff_t>(
           title_start.length() + title_end.length() + esbmc_string.length()));
  auto const left_pad = std::string(inner / 2, '=');
  auto const right_pad = std::string(inner - (inner / 2), '=');
  log_status(
    "\n{}{}{}{}{}", title_start, left_pad, esbmc_string, right_pad, title_end);

  std::ostringstream oss;
  oss << cmdline.cmdline_options;

  if (!use_color)
  {
    log_status("{}", oss.str());
    return;
  }

  // Colorize: group headers in bold cyan, option names in bold,
  // and --flag references in descriptions in bold
  std::istringstream iss(oss.str());
  std::string line;
  while (std::getline(iss, line))
  {
    if (!line.empty() && line[0] != ' ' && line.back() == ':')
      // Group header (e.g. "Printing options:")
      fmt::print(messaget::state.out, CLR_BOLD_CYAN "{}" CLR_RESET "\n", line);
    else if (
      line.size() >= 3 && line[0] == ' ' && line[1] == ' ' && line[2] == '-')
    {
      // Option line: colorize the flag portion (up to the description)
      auto desc_pos = line.find("  ", 4);
      if (desc_pos != std::string::npos)
        fmt::print(
          messaget::state.out,
          CLR_BOLD "{}" CLR_RESET "{}\n",
          line.substr(0, desc_pos),
          colorize_flag_refs(line.substr(desc_pos)));
      else
        fmt::print(messaget::state.out, CLR_BOLD "{}" CLR_RESET "\n", line);
    }
    else
      fmt::print(messaget::state.out, "{}\n", colorize_flag_refs(line));
  }

  // Restore everything back to original output stream.
  messaget::state.out = outstream;
}
