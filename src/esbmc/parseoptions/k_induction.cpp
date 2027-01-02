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
#include <cctype>
#include <charconv>
#include <chrono>
#include <clang-c-frontend/clang_c_language.h>
#include <util/config/config.h>
#include <util/base/filesystem.h>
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
#include <goto-programs/goto_convert_functions.h>
#include <goto-programs/goto_inline.h>
#include <goto-programs/goto_k_induction.h>
#include <goto-programs/goto_termination.h>
#include <esbmc/ranking_synthesis.h>
#include <esbmc/non_termination.h>
#include <goto-programs/goto_loop_simplify.h>
#include <goto-programs/goto_loop_invariant.h>
#include <goto-programs/abstract-interpretation/interval_analysis.h>
#include <goto-programs/abstract-interpretation/interval_bound_checks.h>
#include <goto-programs/lockstep_candidates.h>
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

#ifndef _WIN32
#  include <sys/wait.h>
#  ifdef __GLIBC__
#    include <execinfo.h>
#  endif
#endif

#ifdef ENABLE_GOTO_CONTRACTOR
#  include <goto-programs/goto_contractor.h>
#endif

enum PROCESS_TYPE
{
  BASE_CASE = 0,
  FORWARD_CONDITION = 1,
  INDUCTIVE_STEP = 2,
  NUM_CHILD_PROCESSES = 3,
  PARENT = NUM_CHILD_PROCESSES
};

struct resultt
{
  // Both members are read/written through whole-struct pipe I/O below and
  // consumed at a_result.type / a_result.k; cppcheck sees them as unused
  // only in the _WIN32 configuration, where the parallel k-induction body
  // is compiled out.
  // cppcheck-suppress unusedStructMember
  PROCESS_TYPE type;
  // cppcheck-suppress unusedStructMember
  uint64_t k;
  /// The largest k at which the base case was refuted; 0 from other children.
  // cppcheck-suppress unusedStructMember
  uint64_t refuted_k = 0;
};

#ifndef _WIN32
/** Tell the parent this child reached no answer. \p k is 0 if the child ended
 *  without one. For a failed run it is max_k_step, the sentinel the parent
 *  initialises solution[] with and tests for a crashed child, so that the run
 *  is not read as a completed one. */
static void report_no_answer(int pipe_fd, resultt &r, uint64_t k)
{
  r.k = k;
  auto const len = write(pipe_fd, &r, sizeof(r));
  assert(len == sizeof(r) && "short write");
  (void)len; // ndebug
}

/** Whether a base-case run found a bug. Records \p k in \p r if the run refuted
 *  the base case. A run that the solver did not decide (#8044), that checked no
 *  LTL property (#14765), or that only refutes the loop-invariant abstraction
 *  (#7516), does neither. */
static bool
base_case_found_bug(smt_resultt res, const bmct &bmc, uint64_t k, resultt &r)
{
  if (bmc.violates_only_the_abstraction())
    return false;
  if (res == P_UNSATISFIABLE && !bmc.ltl_uninstrumented)
    r.refuted_k = k;
  return res == P_SATISFIABLE;
}
#endif

/// Returns -1 when the child process can start its steps, otherwise the exit
/// code it ends with.
int esbmc_parseoptionst::build_k_induction_child_program(optionst &options)
{
  get_command_line_options(options);

  if (get_goto_program(options, goto_functions))
    return get_goto_program_status;

  if (cmdline.isset("show-claims"))
  {
    const namespacet ns(context);
    show_claims(ns, goto_functions);
    return 0;
  }

  if (set_claims(goto_functions))
    return 7;

  if (
    options.get_bool_option("partial-order") &&
    prepare_partial_order(options, goto_functions))
    return 1;
  return -1;
}

// The base case catches up to a k another process reached, which a k that
// skips values could jump past, so the processes keep the plain increment
// (#13445).
#ifndef _WIN32
static void require_plain_k_step(const cmdlinet &cmdline)
{
  if (strtol(cmdline.getval("k-step-factor"), nullptr, 10) == 1)
    return;
  log_error("--k-step-factor is not supported with --k-induction-parallel");
  exit(1);
}
#endif

// This is the parallel version of k-induction algorithm.
// This is an old implementation and should be revisited sometime in the
// future.
int esbmc_parseoptionst::doit_k_induction_parallel()
{
#ifdef _WIN32
  log_error("Windows does not support parallel kind");
  abort();
#else
  require_plain_k_step(cmdline);

  // Pipes for communication between processes
  int forward_pipe[2];
  int backward_pipe[2];

  // Process type
  PROCESS_TYPE process_type = PARENT;

  if (pipe(forward_pipe))
  {
    log_status("\nPipe Creation Failed, giving up.");
    _exit(1);
  }

  if (pipe(backward_pipe))
  {
    log_status("\nPipe Creation Failed, giving up.");
    _exit(1);
  }

  /* Set file descriptor non-blocking */
  fcntl(
    backward_pipe[0], F_SETFL, fcntl(backward_pipe[0], F_GETFL) | O_NONBLOCK);

  pid_t children_pid[3];
  short num_p = 0;

  // We need to fork 3 times: one for each step
  for (unsigned p = 0; p < 3; ++p)
  {
    pid_t pid = fork();

    if (pid == -1)
    {
      log_status("\nFork Failed, giving up.");
      _exit(1);
    }

    // Child process
    if (!pid)
    {
      process_type = PROCESS_TYPE(p);
      break;
    }
    // Parent process

    children_pid[p] = pid;
    ++num_p;
  }

  if (process_type == PARENT && num_p != 3)
  {
    log_error("Child processes were not created successfully.");
    abort();
  }

  optionst options;

  if (process_type != PARENT)
  {
    const int status = build_k_induction_child_program(options);
    if (status >= 0)
      return status;
  }

  // Get max number of iterations
  uint64_t max_k_step = cmdline.isset("unlimited-k-steps")
                          ? std::numeric_limits<uint64_t>::max()
                          : strtoul(cmdline.getval("max-k-step"), nullptr, 10);

  // Get the increment
  uint64_t k_step_inc = strtoul(cmdline.getval("k-step"), nullptr, 10);

  // Get the start of the base-case, default 1
  uint64_t k_step_base = strtoul(cmdline.getval("base-k-step"), nullptr, 10);
  if (k_step_base >= max_k_step)
  {
    log_error(
      "--base-k-step ({}) must be smaller than --max-k-step ({}).",
      k_step_base,
      max_k_step);
    return 1;
  }

  // All processes were created successfully
  switch (process_type)
  {
  case PARENT:
  {
    // Communication to child processes
    // backward_pipe[0] stays open: the base case may have exited before the
    // parent writes to it, and a write without a reader raises SIGPIPE.
    close(forward_pipe[1]);

    struct resultt a_result;
    // Whose result was read. A child can exit with its result still in the
    // pipe, so its exit status does not count as one (#14570).
    bool finished[NUM_CHILD_PROCESSES] = {};
    bool reaped[NUM_CHILD_PROCESSES] = {};
    bool intentionally_killed[NUM_CHILD_PROCESSES] = {};
    const char *process_name[NUM_CHILD_PROCESSES] = {
      "base case", "forward condition", "inductive step"};
    uint64_t solution[NUM_CHILD_PROCESSES] = {
      max_k_step, max_k_step, max_k_step};
    uint64_t refuted_k = 0;
    const auto solved = [&](PROCESS_TYPE p) {
      return finished[p] && solution[p] != 0 && solution[p] != max_k_step;
    };
    // A proof at k needs a base case without a bug up to k.
    const auto proved = [&](PROCESS_TYPE p) {
      return solved(p) && finished[BASE_CASE] && refuted_k >= solution[p];
    };

    // Keep reading until we find an answer
    while (
      !(finished[BASE_CASE] && finished[FORWARD_CONDITION] &&
        finished[INDUCTIVE_STEP]))
    {
      // Bounded read: destination is a single resultt on the stack and
      // the read length is its exact sizeof. Short reads (EOF, error,
      // EAGAIN) are checked explicitly below.
      int read_size = read( // Flawfinder: ignore
        forward_pipe[0],
        &a_result,
        sizeof(resultt));
      // The pipe is drained: every child exited, or one was terminated.
      const bool drained =
        read_size == 0 || (read_size == -1 && errno == EAGAIN);
      if (!drained && read_size != sizeof(resultt))
      {
        // Invalid size read.
        log_error("Short read communicating with kinduction children");
        log_error("Size {}, expected {}", read_size, sizeof(resultt));
        abort();
      }

      // Check if any child process has terminated
      bool reaped_any = false;
      for (int i = 0; i < NUM_CHILD_PROCESSES; i++)
      {
        if (reaped[i])
          continue;

        int status;
        // End of file means that every child has exited, so this cannot block.
        pid_t result =
          waitpid(children_pid[i], &status, read_size == 0 ? 0 : WNOHANG);
        if (result <= 0)
          continue;

        reaped[i] = reaped_any = true;
        if (!intentionally_killed[i] && WIFSIGNALED(status))
        {
          log_warning(
            "{} process was terminated by signal {:d}.",
            process_name[i],
            WTERMSIG(status));
          // Read the results already sent, but wait for no more.
          fcntl(
            forward_pipe[0],
            F_SETFL,
            fcntl(forward_pipe[0], F_GETFL) | O_NONBLOCK);
        }
      }

      if (drained)
      {
        // A child reaped just now may have sent its result after the read.
        if (reaped_any)
          continue;
        break;
      }

      switch (a_result.type)
      {
      case BASE_CASE:
      case FORWARD_CONDITION:
      case INDUCTIVE_STEP:
        finished[a_result.type] = true;
        solution[a_result.type] = a_result.k;
        if (a_result.type == BASE_CASE)
          refuted_k = a_result.refuted_k;
        break;

      default:
        log_error("Message from unrecognized k-induction child process");
        abort();
      }

      // If either the base case found a bug or the forward condition
      // finds a solution, present the result
      if (solved(BASE_CASE))
        break;

      // If the either the forward condition or inductive step finds a
      // solution, first check if base case couldn't find a bug in that code,
      // if there is no bug, inductive step can present the result
      if (solved(FORWARD_CONDITION))
      {
        // If base case finished, then we can present the result
        if (finished[BASE_CASE])
          break;

        // Otherwise, kill the inductive step process
        intentionally_killed[INDUCTIVE_STEP] = true;
        kill(children_pid[INDUCTIVE_STEP], SIGKILL);

        // And ask base case for a solution

        // Struct to keep the result
        struct resultt r = {process_type, 0};

        r.k = solution[FORWARD_CONDITION];

        // Write result
        auto const len = write(backward_pipe[1], &r, sizeof(r));
        assert(len == sizeof(r) && "short write");
        (void)len; // ndebug
      }

      else if (solved(INDUCTIVE_STEP))
      {
        // If base case finished, then we can present the result
        if (finished[BASE_CASE])
          break;

        // Otherwise, kill the forward condition process
        intentionally_killed[FORWARD_CONDITION] = true;
        kill(children_pid[FORWARD_CONDITION], SIGKILL);

        // And ask base case for a solution

        // Struct to keep the result
        struct resultt r = {process_type, 0};

        r.k = solution[INDUCTIVE_STEP];

        // Write result
        auto const len = write(backward_pipe[1], &r, sizeof(r));
        assert(len == sizeof(r) && "short write");
        (void)len; // ndebug
      }
    }

    for (int i : children_pid)
      kill(i, SIGKILL);

    // Check if a solution was found by the base case
    if (solved(BASE_CASE))
    {
      log_result(
        "\nBug found by the base case (k = {})\nVERIFICATION FAILED",
        solution[BASE_CASE]);
      return true;
    }

    // Check if a solution was found by the forward condition
    if (proved(FORWARD_CONDITION))
    {
      log_success(
        "\nSolution found by the forward condition; "
        "all states are reachable (k = {:d})\n"
        "VERIFICATION SUCCESSFUL",
        solution[FORWARD_CONDITION]);
      return false;
    }

    // Check if a solution was found by the inductive step
    if (proved(INDUCTIVE_STEP))
    {
      log_success(
        "\nSolution found by the inductive step "
        "(k = {:d})\n"
        "VERIFICATION SUCCESSFUL",
        solution[INDUCTIVE_STEP]);
      return false;
    }

    // Couldn't find a bug or a proof for the current depth
    log_fail("\nVERIFICATION UNKNOWN");
    return false;
  }

  case BASE_CASE:
  {
    // Set that we are running base case
    options.set_option("base-case", true);
    options.set_option("forward-condition", false);
    options.set_option("inductive-step", false);

    options.set_option("no-unwinding-assertions", true);
    options.set_option("partial-loops", false);

    // Start communication to the parent process
    close(forward_pipe[0]);
    close(backward_pipe[1]);

    // Struct to keep the result
    struct resultt r = {process_type, 0};

    // Run bmc and only send results in two occasions:
    // 1. A bug was found, we send the step where it was found
    // 2. It couldn't find a bug
    // The other processes start one k later, so with --k-step above 1 they can
    // prove a k past the last step here that is within max_k_step. Go on until
    // the checked k covers max_k_step, and with it every such proof (#13378).
    uint64_t checked_k = 0;
    for (uint64_t k_step = k_step_base; checked_k < max_k_step;
         checked_k = k_step, k_step += k_step_inc)
    {
      bmct bmc(goto_functions, options, context);
      bmc.options.set_option("unwind", integer2string(k_step));

      log_progress("Checking base case, k = {:d}\n", k_step);

      // If an exception was thrown, we should abort the process
      smt_resultt res = P_ERROR;
      try
      {
        res = static_cast<smt_resultt>(do_bmc(bmc));
      }
      catch (...)
      {
        report_no_answer(forward_pipe[1], r, 0);
        return false;
      }

      // Send information to parent if no bug was found
      if (base_case_found_bug(res, bmc, k_step, r))
      {
        r.k = k_step;

        // Write result
        auto const len = write(forward_pipe[1], &r, sizeof(r));
        assert(len == sizeof(r) && "short write");
        (void)len; // ndebug

        log_status("Base case process finished (bug found).\n");
        return true;
      }

      // Check if the parent process is asking questions

      // Bounded read: destination is a single resultt on the stack and
      // the read length is its exact sizeof. Short reads (EOF, error,
      // EAGAIN) are checked explicitly below.
      struct resultt a_result;
      int read_size = read( // Flawfinder: ignore
        backward_pipe[0],
        &a_result,
        sizeof(resultt));
      if (read_size != sizeof(resultt))
      {
        if (read_size == 0)
        {
          // Client hung up; continue on, but don't interpret the result.
          continue;
        }
        if (read_size == -1 && errno == EAGAIN)
        {
          // No data available yet
          continue;
        }
        else
        {
          // Invalid size read.
          log_error("Short read communicating with kinduction parent");
          log_error("Size {}, expected {}", read_size, sizeof(resultt));

          abort();
        }
      }

      // We only receive messages from the parent
      assert(a_result.type == PARENT);

      // The base case only needs to cover the k of the proof
      max_k_step = a_result.k;
    }

    report_no_answer(forward_pipe[1], r, 0);
    log_status(
      "Base case process finished ({}).\n",
      r.refuted_k >= max_k_step ? "no bug found" : "no answer");
    return false;
  }

  case FORWARD_CONDITION:
  {
    // Set that we are running forward condition
    options.set_option("base-case", false);
    options.set_option("forward-condition", true);
    options.set_option("inductive-step", false);

    options.set_option("no-unwinding-assertions", false);
    options.set_option("partial-loops", false);
    options.set_option("no-assertions", true);

    // Start communication to the parent process
    close(forward_pipe[0]);
    close(backward_pipe[1]);

    // Struct to keep the result
    struct resultt r = {process_type, 0};

    // Run bmc and only send results in two occasions:
    // 1. A proof was found, we send the step where it was found
    // 2. It couldn't find a proof
    for (uint64_t k_step = k_step_base + 1; k_step <= max_k_step;
         k_step += k_step_inc)
    {
      bmct bmc(goto_functions, options, context);
      bmc.options.set_option("unwind", integer2string(k_step));

      log_status("Checking forward condition, k = {:d}", k_step);

      // If an exception was thrown, we should abort the process
      smt_resultt res = P_ERROR;
      try
      {
        res = static_cast<smt_resultt>(do_bmc(bmc));
      }
      catch (...)
      {
        /* break would fall through to the "no answer" report below, which the
         * parent reads as a completed run. */
        report_no_answer(forward_pipe[1], r, max_k_step);
        return false;
      }

      if (options.get_bool_option("disable-forward-condition"))
        break;

      // Send information to parent if no bug was found. A run that checked no
      // LTL property finds none either (#14765).
      if (res == P_UNSATISFIABLE && bmc.proves_the_program())
      {
        r.k = k_step;

        // Write result
        auto const len = write(forward_pipe[1], &r, sizeof(r));
        assert(len == sizeof(r) && "short write");
        (void)len; // ndebug

        log_status("Forward condition process finished (safety proven).");
        return false;
      }
    }

    // Send information to parent that it couldn't prove the code
    report_no_answer(forward_pipe[1], r, 0);

    log_status("Forward condition process finished (safety not proven).");
    return true;
  }

  case INDUCTIVE_STEP:
  {
    // Set that we are running inductive step
    options.set_option("base-case", false);
    options.set_option("forward-condition", false);
    options.set_option("inductive-step", true);

    options.set_option("no-unwinding-assertions", true);
    options.set_option("partial-loops", true);

    // Start communication to the parent process
    close(forward_pipe[0]);
    close(backward_pipe[1]);

    // Struct to keep the result
    struct resultt r = {process_type, 0};

    // Run bmc and only send results in two occasions:
    // 1. A proof was found, we send the step where it was found
    // 2. It couldn't find a proof
    // A step disabled before it starts is not run, as its property table would
    // list claims as passed.
    for (uint64_t k_step = k_step_base + 1;
         k_step <= max_k_step &&
         !options.get_bool_option("disable-inductive-step");
         k_step += k_step_inc)
    {
      bmct bmc(goto_functions, options, context);

      bmc.options.set_option("unwind", integer2string(k_step));

      log_status("Checking inductive step, k = {:d}", k_step);
      record_base_case_cut_loops(options, goto_functions, k_step);

      // If an exception was thrown, we should abort the process
      smt_resultt res = P_ERROR;
      try
      {
        res = static_cast<smt_resultt>(do_bmc(bmc));
      }
      catch (...)
      {
        /* break would fall through to the "no answer" report below, which the
         * parent reads as a completed run. */
        report_no_answer(forward_pipe[1], r, max_k_step);
        return false;
      }

      if (options.get_bool_option("disable-inductive-step"))
        break;

      // Send information to parent if no bug was found. A run that checked no
      // LTL property finds none either (#14765).
      if (res == P_UNSATISFIABLE && bmc.proves_the_program())
      {
        r.k = k_step;

        // Write result
        auto const len = write(forward_pipe[1], &r, sizeof(r));
        assert(len == sizeof(r) && "short write");
        (void)len; // ndebug

        log_status("Inductive process finished (safety proven).");
        return false;
      }
    }

    // Send information to parent that it couldn't prove the code
    report_no_answer(forward_pipe[1], r, 0);

    log_status("Inductive process finished (safety not proven).");
    return true;
  }

  default:
    assert(0 && "Unknown process type.");
  }

#endif

  return 0;
}

// This checks whether "there is a set of inputs that reaches and violates
// an assertion when all the loops in the verified program are unwound up to
// the given bound k".
//
// \param options - options for controlling the symbolic execution
// \param goto_function - GOTO program under investigation
// \param k_step - depth to which all loops in the program are unrolled
// \return
//    TV_TRUE if such assertion violation (i.e., a bug) is found,
//    TV_FALSE if all reachable assertions hold for all input values
// in "goto_functions" with all its loops unrolled up to "k_step",
//    TV_UNKNOWN - otherwise.
tvt esbmc_parseoptionst::is_base_case_violated(
  optionst &options,
  goto_functionst &goto_functions,
  const uint64_t &k_step)
{
  options.set_option("base-case", true);
  options.set_option("forward-condition", false);
  options.set_option("inductive-step", false);
  options.set_option("no-unwinding-assertions", true);
  options.set_option("partial-loops", false);
  options.set_option("unwind", integer2string(k_step));
  options.set_option("kind-base-cut-loops", "");
  options.set_option("kind-base-cut-loops-running", "");
  options.set_option("base-case-inside-loop", false);
  options.set_option("base-case-weak-invariant", false);

  bmct bmc(goto_functions, options, context);

  log_progress("Checking base case, k = {:d}", k_step);
  switch (do_bmc(bmc))
  {
  case P_UNSATISFIABLE:
    // Lets the inductive step at this k, or the diagnostic pass, use the claims
    // as its hypothesis (see goto-symex/engine/inductive_claims.cpp).
    options.set_option(
      "kind-base-cut-loops",
      integer2string(k_step) + ":" +
        options.get_option("kind-base-cut-loops-running"));
    // start_bmc maps a counterexample against the invariant abstraction to
    // UNSAT for the exit code; it does not refute the base case.
    if (bmc.violates_only_the_abstraction())
    {
      options.set_option("base-case-weak-invariant", true);
      break;
    }
    return tvt(tvt::TV_FALSE);

  case P_ERROR:
    // A larger k only needs more memory, so no later base case can finish.
    if (bmc.ran_out_of_memory)
      options.set_option("base-case-out-of-memory", true);
    break;

  case P_SMTLIB:
    break;

  case P_SATISFIABLE:
    log_result("\nBug found (k = {:d})", k_step);
    return tvt(tvt::TV_TRUE);

  default:
    log_result("Unknown BMC result");
    abort();
  }

  return tvt(tvt::TV_UNKNOWN);
}

/// Publishes, for the inductive step at @p k_step, the loops the base case at
/// that k cuts, from a symex of it alone (see inductive_claims.cpp).
void esbmc_parseoptionst::record_base_case_cut_loops(
  optionst &options,
  goto_functionst &goto_functions,
  uint64_t k_step)
{
  optionst base = options;
  base.set_option("base-case", true);
  base.set_option("inductive-step", false);
  base.set_option("partial-loops", false);
  base.set_option("unwind", integer2string(k_step));
  base.set_option("kind-base-cut-loops-running", "");
  base.set_option("multi-property", false);
  base.set_option("smt-during-symex", false);
  // The equation below is not a runtime_encoded_equationt, which these probes
  // dereference (#12458, #13210).
  for (const char *probe :
       {"smt-symex-guard",
        "smt-symex-assert",
        "smt-symex-assume",
        "smt-thread-guard"})
    base.set_option(probe, false);

  const namespacet ns(context);
  reachability_treet art(
    goto_functions,
    ns,
    base,
    std::make_shared<symex_target_equationt>(ns),
    context);
  art.setup_for_new_explore();
  try
  {
    art.get_next_formula();
  }
  catch (...)
  {
    // Without the record no claim becomes a hypothesis.
    return;
  }
  options.set_option(
    "kind-base-cut-loops",
    integer2string(k_step) + ":" +
      base.get_option("kind-base-cut-loops-running"));
}

// This checks whether "there is a set of inputs for which one of the loop
// conditions is still satisfied after it has been executed
// (i.e., unrolled) at least k times".
//
// \param options - options for controlling the symbolic execution
// \param goto_function - GOTO program under investigation
// \param k_step - depth to which all loops in the program are unrolled
// \return
//    TV_TRUE if there is a set of input values for which at least
// one of the loops in the program can be executed more than "k_step" times.
//    TV_FALSE if all reachable loops have at most "k_step" iterations
// for all input values in "goto_functions".
//    TV_UNKNOWN - otherwise.
tvt esbmc_parseoptionst::does_forward_condition_hold(
  optionst &options,
  goto_functionst &goto_functions,
  const uint64_t &k_step)
{
  if (options.get_bool_option("disable-forward-condition"))
    return tvt(tvt::TV_UNKNOWN);

  options.set_option("base-case", false);
  options.set_option("forward-condition", true);
  options.set_option("inductive-step", false);
  options.set_option("no-unwinding-assertions", false);
  options.set_option("partial-loops", false);

  // We have to disable assertions in the forward condition but
  // restore the previous value after it
  bool no_assertions = options.get_bool_option("no-assertions");

  // Turn assertions off
  options.set_option("no-assertions", true);
  options.set_option("unwind", integer2string(k_step));

  bmct bmc(goto_functions, options, context);

  log_progress("Checking forward condition, k = {:d}", k_step);
  auto res = do_bmc(bmc);

  // Restore the no assertion flag, before checking the other steps
  options.set_option("no-assertions", no_assertions);

  switch (res)
  {
  case P_SATISFIABLE:
    return tvt(tvt::TV_TRUE);

  case P_SMTLIB:
  case P_ERROR:
    break;

  case P_UNSATISFIABLE:
    log_result(
      "\nSolution found by the forward condition; "
      "all states are reachable (k = {:d})",
      k_step);
    return tvt(tvt::TV_FALSE);

  default:
    log_fail("Unknown BMC result");
    abort();
  }

  return tvt(tvt::TV_UNKNOWN);
}

/// Whether the inductive step may first run with nonlinear operations
/// abstracted. Only its proof is used, so a mode that reads more than a proof
/// from the step stays exact: the violations found for each property, a
/// counterexample, the formula itself, or non-termination (#13763).
static bool may_abstract_nonlinear(const optionst &options)
{
  if (!options.get_bool_option("abstract-nonlinear-step"))
    return false;
  for (const char *exact :
       {"termination",
        "multi-property",
        "bidirectional",
        "show-cex",
        "check-vacuity",
        "smt-formula-only",
        "smt-formula-too"})
    if (options.get_bool_option(exact))
      return false;
  return true;
}

// This tries to prove the inductive step: "assuming nondeterministic
// inputs for every loop, and assuming that all assertions hold for
// the first k iterations of every loop, all assertions will also hold
// when all loops in the program are unrolled to k+1."
// ("Loop inputs" are the variables whose values change inside the loop.)
//
// \param options - options for controlling the symbolic execution
// \param goto_function - GOTO program under investigation
// \param k_step - depth to which all loops in the program are unrolled
// \return -
//    TV_TRUE if there is a set of values for which all assertions in
// all loops hold for the first "k" iterations but not one of the assertions in
// one of the loops is violated during the "k+1" iterations.
//    TV_FALSE if the the inductive step holds.
//    TV_UNKNOWN - otherwise.
tvt esbmc_parseoptionst::is_inductive_step_violated(
  optionst &options,
  goto_functionst &goto_functions,
  const uint64_t &k_step)
{
  // A larger k may still violate a claim a weak loop invariant left unknown, so
  // the step must not end the search. The diagnostic pass may prove the others.
  if (
    options.get_bool_option("disable-inductive-step") ||
    options.get_bool_option("base-case-weak-invariant"))
    return tvt(tvt::TV_UNKNOWN);

  if (strtoul(cmdline.getval("max-inductive-step"), nullptr, 10) < k_step)
    return tvt(tvt::TV_UNKNOWN);

  options.set_option("base-case", false);
  options.set_option("forward-condition", false);
  options.set_option("inductive-step", true);
  options.set_option("no-unwinding-assertions", true);
  options.set_option("partial-loops", true);
  options.set_option("unwind", integer2string(k_step));

  auto run = [&](bool abstract_nonlinear) {
    options.set_option("abstract-nonlinear", abstract_nonlinear);
    bmct bmc(goto_functions, options, context);
    bmc.loop_invariants = reachable_state_invariants;
    const smt_resultt res = static_cast<smt_resultt>(do_bmc(bmc));
    options.set_option("abstract-nonlinear", false);
    return std::make_pair(res, bmc.abstracted_division.load());
  };

  log_progress("Checking inductive step, k = {:d}", k_step);
  auto [res, abstracted_division] = run(may_abstract_nonlinear(options));

  // A failed abstract step proves nothing. Retry it only if a division was
  // abstracted: exact products can keep the solver busy until the timeout.
  if (
    abstracted_division && res != P_UNSATISFIABLE &&
    !options.get_bool_option("disable-inductive-step"))
  {
    log_progress(
      "Checking inductive step with exact nonlinear arithmetic, k = {:d}",
      k_step);
    res = run(false).first;
  }

  // Symex may flip `disable-inductive-step` mid-run when it encounters
  // a construct the IS cannot soundly handle (recursion, threads,
  // function-pointer calls). In that case the BMC result is the
  // outcome of an incomplete IS encoding — its UNSAT does not prove
  // safety. Discard the result and report UNKNOWN.
  if (options.get_bool_option("disable-inductive-step"))
    return tvt(tvt::TV_UNKNOWN);

  switch (res)
  {
  case P_SATISFIABLE:
    return tvt(tvt::TV_TRUE);

  case P_SMTLIB:
  case P_ERROR:
    break;

  case P_UNSATISFIABLE:
    log_result(
      "\nSolution found by the inductive step "
      "(k = {:d})",
      k_step);
    return tvt(tvt::TV_FALSE);

  default:
    log_fail("Unknown BMC result\n");
    abort();
  }

  return tvt(tvt::TV_UNKNOWN);
}

/// @p options for an auxiliary run: it writes no output file, builds one trace,
/// from which bmct::violated_claim is read, and raises no claim that a pass or
/// symex adds.
static optionst quiet_run(const optionst &options)
{
  optionst run = options;
  for (const char *unwanted :
       {"memory-leak-check",
        "data-races-check",
        "deadlock-check",
        "overflow-check",
        "printf-check",
        "struct-fields-check",
        "volatile-check",
        "unknown-method-args-check",
        "generate-testcase",
        "generate-json-report",
        // violated_claim is only set where one trace is built.
        "multi-property",
        "parallel-solving",
        "result-only"})
    run.set_option(unwanted, false);
  for (const char *output :
       {"witness-output-yaml",
        "witness-output-graphml",
        "sarif-output",
        "cex-output"})
    run.set_option(output, "");
  return run;
}

/// With \p option, prints how many of the bounds with \p comment are in
/// \p proved.
static void report_bounds(
  const optionst &options,
  const char *option,
  const char *what,
  const std::string &comment,
  const interval_bound_checkst &checks,
  const std::set<std::size_t> &proved)
{
  if (!options.get_bool_option(option))
    return;
  std::size_t kept = 0, dropped = 0;
  for (std::size_t n = 0; n < checks.bounds.size(); n++)
    if (checks.bounds[n]->location.comment().as_string() == comment)
      ++(proved.contains(n) ? kept : dropped);
  log_status("{}: {} proved, {} dropped", what, kept, dropped);
}

/// Runs the inductive step of the program check_interval_bounds built, and
/// drops from both programs the bound whose check fails, until none does
/// (#13765). A run without an answer proves nothing, so it drops them all.
/// With --lockstep-invariants it first adds the candidates, so that none is
/// assumed unchecked.
void esbmc_parseoptionst::drop_unproved_interval_bounds(
  const optionst &options,
  goto_functionst &goto_functions)
{
  const bool lockstep = options.get_bool_option("lockstep-invariants");
  // With the inductive step disabled nothing assumes the bounds.
  if (
    (!lockstep && !options.get_bool_option("check-interval-bounds")) ||
    options.get_bool_option("disable-inductive-step"))
    return;

  optionst run = quiet_run(options);
  if (lockstep)
    add_lockstep_candidates(goto_functions, context);
  interval_bound_checkst checks =
    check_interval_bounds(goto_functions, context);
  std::set<std::size_t> open;
  for (std::size_t n = 0; n < checks.bounds.size(); n++)
    open.insert(n);
  const auto drop = [&](std::size_t n) {
    log_debug(
      "interval-analysis",
      "dropping unproved bound {} at {}",
      from_expr(namespacet(context), "", checks.bounds[n]->guard),
      checks.bounds[n]->location);
    checks.drop(n);
    open.erase(n);
  };

  // Dropped, not assumed: a bound may not rest on an unproved claim.
  run.set_option("no-pointer-check", true);
  run.set_option("no-bounds-check", true);
  run.set_option("no-div-by-zero-check", true);
  run.set_option("no-interval-symex-guard", true);
  run.set_option("interval-symex-assert", false);
  run.set_option("bidirectional", false);
  run.set_option("show-cex", true);
  run.set_option("base-case", false);
  run.set_option("forward-condition", false);
  run.set_option("inductive-step", true);
  run.set_option("no-unwinding-assertions", true);
  run.set_option("partial-loops", true);
  // Each head is visited after the havoc and once more; a bound the user set
  // for one loop could stop before the second visit.
  run.set_option("unwind", "2");
  run.set_option("unwindset", "");
  run.set_option("unwindsetname", "");
  run.set_option("kind-base-cut-loops", "");
  // These would drop checks and leave the run nothing to refute.
  run.set_option("depth", "0");
  run.set_option("ltl", false);
  run.set_option("no-assertions", false);
  run.set_option("conv-assert-to-assume", false);

  // The base case, which may find a bug, comes later.
  const auto deadline =
    std::chrono::steady_clock::now() + std::chrono::seconds(10);
  const std::string prefix = interval_bound_comment + " ";
  while (!open.empty())
  {
    if (lockstep)
    {
      const auto left = std::chrono::ceil<std::chrono::milliseconds>(
        deadline - std::chrono::steady_clock::now());
      run.set_option(
        "solver-time-limit", std::to_string(std::max<long>(left.count(), 1)));
    }
    // Quiet, as the verdict is not the program's, and running out of time is no
    // error.
    const VerbosityLevel verbosity = messaget::state.verbosity;
    messaget::state.verbosity = std::min(
      verbosity, lockstep ? VerbosityLevel::None : VerbosityLevel::Error);
    bmct bmc(checks.program, run, context);
    const int result = do_bmc(bmc);
    messaget::state.verbosity = verbosity;

    if (
      result == P_UNSATISFIABLE &&
      !run.get_bool_option("disable-inductive-step"))
      break;
    const std::string &claim = bmc.violated_claim;
    if (result == P_SATISFIABLE && claim.starts_with(prefix))
      if (
        const std::size_t n = std::stoul(claim.substr(prefix.size()));
        open.contains(n))
      {
        drop(n);
        continue;
      }
    const std::set<std::size_t> unproved = open;
    for (const std::size_t n : unproved)
      drop(n);
  }
  goto_functionst::property_verdicts.clear();
  goto_functionst::reported_verdicts.clear();
  report_bounds(
    options,
    "check-interval-bounds",
    "Interval bounds",
    interval_bound_comment,
    checks,
    open);
  report_bounds(
    options,
    "lockstep-invariants",
    "Lockstep invariants",
    lockstep_comment,
    checks,
    open);
}

// A base case of the program goto_recurrent_state instrumented: a failed check
// is a loop state that comes back at its head, so the loop can run forever.
// Returns that loop.
std::optional<locationt> esbmc_parseoptionst::find_recurrent_state(
  const optionst &options,
  uint64_t k_step)
{
  // Witness validation must confirm the witness's own cycle, not any.
  if (
    recurrent_state_loops.empty() ||
    options.get_bool_option("validate-violation-witness"))
    return {};

  // Symex assumes its dereference checks rather than dropping them, as a path
  // past an invalid access crashes instead of looping. A run that fails
  // another claim it still raises shows no recurrent state. The
  // non-termination report writes the witness and the other outputs.
  optionst run = quiet_run(options);
  run.set_option("no-pointer-check", false);
  run.set_option("no-bounds-check", false);
  run.set_option("conv-assert-to-assume", true);
  run.set_option("base-case", true);
  run.set_option("forward-condition", false);
  run.set_option("inductive-step", false);
  run.set_option("no-unwinding-assertions", true);
  run.set_option("partial-loops", false);
  run.set_option("unwind", integer2string(k_step));

  // Quiet, as the wrapper reads any "VERIFICATION FAILED" in the output as
  // the verdict, and a failure this check rejects is none.
  auto fails = [&] {
    log_progress("Checking for a recurrent state, k = {:d}", k_step);
    const VerbosityLevel verbosity = messaget::state.verbosity;
    messaget::state.verbosity = std::min(verbosity, VerbosityLevel::Error);
    bmct bmc(recurrent_state_program, run, context);
    const bool failed = do_bmc(bmc) == P_SATISFIABLE;
    messaget::state.verbosity = verbosity;
    return failed && bmc.violated_claim == "recurrent state";
  };
  if (!fails())
    return {};
  if (recurrent_state_loops.size() == 1)
    return recurrent_state_loops.front().entry;

  // Name the loop: the one whose check fails on its own.
  std::vector<expr2tc> guards;
  guards.reserve(recurrent_state_loops.size());
  for (const recurrent_state_loopt &loop : recurrent_state_loops)
    guards.push_back(loop.check->guard);
  std::optional<locationt> found;
  for (size_t i = 0; !found && i < guards.size(); i++)
  {
    for (size_t j = 0; j < guards.size(); j++)
      recurrent_state_loops[j].check->guard =
        i == j ? guards[j] : gen_true_expr();
    if (fails())
      found = recurrent_state_loops[i].entry;
  }
  for (size_t j = 0; j < guards.size(); j++)
    recurrent_state_loops[j].check->guard = guards[j];
  return found;
}

// When k-induction exhausts all k-steps without a definitive result, run one
// final per-VCC inductive-step check at the last k that --max-inductive-step
// allows to identify which specific properties could not be resolved, without
// impacting the main k-induction loop.
//
// Each claim is proved with the others as induction hypotheses, so a proof
// counts only if they are proved too. The check is repeated without the claims
// it could not prove until it proves every claim it assumes.
void esbmc_parseoptionst::diagnose_unknown_properties(
  optionst &options,
  goto_functionst &goto_functions,
  const uint64_t last_k_step)
{
  // Only the multi-property k-induction path leaves per-claim outcomes
  // undecided at the last k; every other strategy has already concluded.
  if (
    !options.get_bool_option("multi-property") ||
    !options.get_bool_option("k-induction"))
    return;

  if (options.get_bool_option("disable-inductive-step"))
    return;

  // As in the main loop, --max-inductive-step caps the inductive step, and it
  // does not run at k = 1.
  const uint64_t k_step = std::min<uint64_t>(
    last_k_step, strtoul(cmdline.getval("max-inductive-step"), nullptr, 10));
  if (k_step <= 1)
    return;

  const bool saved_base_case = options.get_bool_option("base-case");
  const bool saved_forward_condition =
    options.get_bool_option("forward-condition");
  const bool saved_inductive_step = options.get_bool_option("inductive-step");
  const bool saved_no_unwinding =
    options.get_bool_option("no-unwinding-assertions");
  const bool saved_partial_loops = options.get_bool_option("partial-loops");
  const std::string saved_unwind = options.get_option("unwind");

  options.set_option("base-case", false);
  options.set_option("forward-condition", false);
  options.set_option("inductive-step", true);
  options.set_option("no-unwinding-assertions", true);
  options.set_option("partial-loops", true);
  options.set_option("unwind", integer2string(k_step));
  // The record of the last base case is for its own k only.
  if (k_step != last_k_step)
    record_base_case_cut_loops(options, goto_functions, k_step);
  options.set_option("diagnose-unknown-properties", true);

  log_progress(
    "\nDiagnosing unresolved properties (inductive step, k = {:d}):", k_step);

  // Without the one table for all k steps, each pass clears what the previous
  // one recorded.
  const bool one_table = options.get_bool_option("k-step-property-table");
  auto &verdicts = goto_functionst::property_verdicts;
  const auto unproved_count = [&verdicts] {
    return verdicts.unproved_count() +
           goto_functionst::reported_verdicts.unproved_count();
  };
  const bool undecided_before = verdicts.is_incomplete();
  std::size_t unproved_before;
  do
  {
    unproved_before = unproved_count();
    bmct bmc(goto_functions, options, context);
    do_bmc(bmc);
  } while (one_table && !verdicts.is_incomplete() &&
           unproved_count() != unproved_before);

  if (undecided_before)
    verdicts.note_incomplete();
  if (one_table)
    verdicts.promote_unchecked_to_passed();

  options.set_option("base-case", saved_base_case);
  options.set_option("forward-condition", saved_forward_condition);
  options.set_option("inductive-step", saved_inductive_step);
  options.set_option("no-unwinding-assertions", saved_no_unwinding);
  options.set_option("partial-loops", saved_partial_loops);
  options.set_option("unwind", saved_unwind);
  options.set_option("diagnose-unknown-properties", false);
}
