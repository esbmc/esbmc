#ifndef CPROVER_ESBMC_PARSEOPTIONS_H
#define CPROVER_ESBMC_PARSEOPTIONS_H

#include <esbmc/bmc.h>
#include <goto-programs/goto_convert_functions.h>
#include <langapi/language_ui.h>
#include <util/config/cmdline.h>
#include <util/config/options.h>
#include <util/config/parseoptions.h>
#include <goto-programs/goto_functions_algorithm.h>
#include <goto-programs/goto_recurrent_state.h>
#include <util/base/threeval.h>
#include <memory>
#include <optional>
#include <string_view>

// Macro to determine if color output should be enabled
#ifdef _WIN32
#  include <io.h>
#  define ENABLE_COLOR(val)                                                    \
    ((val) == "always" || ((val) == "auto" && _isatty(_fileno(stderr))))
#else
#  include <unistd.h>
#  define ENABLE_COLOR(val)                                                    \
    ((val) == "always" || ((val) == "auto" && isatty(fileno(stderr))))
#endif

extern const struct group_opt_templ all_cmd_options[];

class esbmc_parseoptionst : public parseoptions_baset, public language_uit
{
public:
  int doit() override;
  void help() override;
  const char *fatal_signal_advice() const override
  {
    return "Re-run with --segfault-handler for a backtrace.\n";
  }

  esbmc_parseoptionst(int argc, const char **argv)
    : parseoptions_baset(all_cmd_options, argc, argv)
  {
  }

  ~esbmc_parseoptionst() override
  {
    close_file(out);
  }

protected:
  virtual void get_command_line_options(optionst &options);
  virtual int do_bmc(bmct &bmc);

  virtual bool
  get_goto_program(optionst &options, goto_functionst &goto_functions);

  virtual bool
  create_goto_program(optionst &options, goto_functionst &goto_functions);

  virtual bool
  parse_goto_program(optionst &options, goto_functionst &goto_functions);

  virtual bool
  process_goto_program(optionst &options, goto_functionst &goto_functions);

  void configure_sv_comp_threads(
    optionst &options,
    const goto_functionst &goto_functions);

  /// Whether the run needs the loop-invariant machinery.
  bool wants_loop_invariants() const;

  /// --llm-invariants under a TS strategy: assume the proven invariants at
  /// the loop heads, before the k-induction transform.
  void seed_ts_with_llm_invariants(
    goto_functionst &goto_functions,
    const optionst &options);

  /// Synthesise the invariants when asked, then run the schema over them.
  void apply_loop_invariants(
    goto_functionst &goto_functions,
    contextt &context,
    const optionst &options,
    bool k_induction_ran);

  virtual bool
  output_goto_program(optionst &options, goto_functionst &goto_functions);

  /// \brief Process function contracts if enabled
  /// \param goto_functions GOTO functions
  /// \param has_replace Whether to replace calls with contracts
  /// \param has_enforce Whether to enforce contracts
  /// \param has_enforce_all Whether to enforce contracts for all annotated
  /// functions
  /// \param has_replace_all Whether to replace calls for all annotated
  /// functions
  /// \return True on a usage error, e.g. a named function that nothing acted on
  bool process_function_contracts(
    goto_functionst &goto_functions,
    bool has_replace,
    bool has_enforce,
    bool has_enforce_all,
    bool has_replace_all);

  int do_bmc_strategy(optionst &options, goto_functionst &goto_functions);

  std::optional<goto_programt::const_targett>
  reach_divergent_loop(const optionst &options, uint64_t k_step);

  int do_ts_strategy(optionst &options, goto_functionst &goto_functions);
  int do_ts_fallback(
    optionst &options,
    goto_functionst &goto_functions,
    const std::string &reason);
  bool ts_strategy_requested() const;
  /// Whether the command line selects a strategy rather than a single BMC run.
  bool strategy_requested() const;

  int do_context_bound_deepening(
    optionst &options,
    goto_functionst &goto_functions);

  int falsify_with_bounded_schedules(
    optionst &options,
    goto_functionst &goto_functions);

  bool
  prepare_partial_order(optionst &options, goto_functionst &goto_functions);
  int do_partial_order(optionst &options, goto_functionst &goto_functions);
  int run_chosen_strategy(optionst &options, goto_functionst &goto_functions);

  int doit_k_induction_parallel();
  int build_k_induction_child_program(optionst &options);

  void drop_unproved_interval_bounds(
    const optionst &options,
    goto_functionst &goto_functions);

  tvt is_base_case_violated(
    optionst &options,
    goto_functionst &goto_functions,
    const uint64_t &k_step);

  void record_base_case_cut_loops(
    optionst &options,
    goto_functionst &goto_functions,
    uint64_t k_step);

  tvt does_forward_condition_hold(
    optionst &options,
    goto_functionst &goto_functions,
    const uint64_t &k_step);

  tvt is_inductive_step_violated(
    optionst &options,
    goto_functionst &goto_functions,
    const uint64_t &k_step);

  std::optional<locationt>
  find_recurrent_state(const optionst &options, uint64_t k_step);

  void diagnose_unknown_properties(
    optionst &options,
    goto_functionst &goto_functions,
    uint64_t last_k_step);

  bool read_goto_binary(goto_functionst &goto_functions);

  /// True if any --binary input is a CBMC goto-binary (magic 0x7f 'G' 'B' 'F').
  bool has_cbmc_binary_input();
  bool has_kani_binary_input();
  bool has_loop_invariant_binary_input();
  void imply_should_panic_report();
  void default_kani_strategy();

  /// Synthesises ESBMC's "additions" (the __ESBMC_main entry wrapper and the
  /// CPROVER-intrinsic bodies) by compiling a boilerplate translation unit
  /// through the C frontend into the given symbol table / goto functions, so a
  /// CBMC goto-binary verifies without manually linking a library.goto.
  /// Returns true on error.
  bool synthesize_cprover_additions(
    optionst &options,
    goto_functionst &goto_functions);

  bool set_claims(goto_functionst &goto_functions);

  uint64_t read_time_spec(std::string_view str);
  uint64_t read_mem_spec(std::string_view str);

  bool preprocessing();

  void add_property_monitors(goto_functionst &goto_functions, namespacet &ns);
  expr2tc calculate_a_property_monitor(
    const std::string &prefix,
    std::set<std::string> &used_syms) const;
  void add_monitor_exprs(
    goto_programt::targett insn,
    goto_programt::instructionst &insn_list,
    const std::map<std::string, std::pair<std::set<std::string>, expr2tc>>
      &monitors);

  void print_ileave_points(namespacet &ns, goto_functionst &goto_functions);

  FILE *out = stderr;

  std::vector<std::unique_ptr<goto_functions_algorithm>>
    goto_preprocess_algorithms;

  // Dead-store advisories (CWE-563) collected by --dead-store-check during
  // goto preprocessing; surfaced textually and (via bmct) in SARIF.
  std::vector<dead_store_advisoryt> dead_store_advisories;

  // Head of the loop the recurrent-set check proved non-terminating; the
  // non-termination witness names it.
  std::optional<locationt> non_termination_loop;

  // Heads of the loops the ranking check proved terminating; the
  // non-termination witness does not name them.
  std::vector<locationt> terminating_loops;

  // Witness transition invariants (loop head, C expression) from a
  // ranking-function termination proof.
  std::vector<std::pair<locationt, std::string>> ranking_transition_invariants;
  /// The reachable-state invariants assume_reachable_loop_states inserted.
  std::vector<std::pair<locationt, std::string>> reachable_state_invariants;

  /// --termination: the program with recurrent-state checks, and its loops.
  goto_functionst recurrent_state_program;
  std::vector<recurrent_state_loopt> recurrent_state_loops;

  /// --ts-fallback bidirectional: the program k-induction ran on with
  /// loop-entry flags, which the transition-system path drops (#10201).
  goto_functionst ts_fallback_program;
  /// --llm-pdr-cti: the flattened program, as the model is shown it.
  std::string llm_pdr_program;
  bool ts_fallback_inductive_step_unsound = false;

  // coverage mode
  bool is_coverage;

  // --termination: the program with its divergent loop heads marked, or null
  // when it has none (see make_divergence_program).
  std::unique_ptr<goto_functionst> divergence_program;

  /// Exit status when get_goto_program stops early: 6 after an error, 0 once
  /// an output-only option such as --goto2c or --output-goto did its job.
  int get_goto_program_status = 6;

private:
  bool resolve_color_option() const;
  void close_file(FILE *f)
  {
    if (f != stdout && f != stderr)
    {
      fclose(f);
    }
  }

public:
  goto_functionst goto_functions;
};

#endif
