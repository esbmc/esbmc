#ifndef CPROVER_CBMC_BMC_H
#define CPROVER_CBMC_BMC_H

#include <goto-programs/dead_store_advisory.h>
#include <goto-programs/goto_coverage.h>
#include <goto-programs/property_verdict.h>
#include <goto-symex/equation/slice.h>
#include <goto-symex/scheduler/reachability_tree.h>
#include <goto-symex/equation/symex_target_equation.h>
#include <goto-symex/witness/witnesses.h>
#include <goto-symex/testgen/pytest.h>
#include <goto-symex/testgen/ctest.h>
#include <goto-symex/trace/sarif.h>
#include <langapi/language_ui.h>
#include <list>
#include <map>
#include <mutex>
#include <set>
#include <solvers/smt/smt_result.h>
#include <solvers/solve.h>
#include <util/config/options.h>
#include <goto-symex/equation/ssa_step_algorithm.h>
#include <util/config/cmdline.h>
#include <atomic>

class bmct
{
public:
  /// Loop invariants (loop head, C expression) for a correctness witness.
  std::vector<std::pair<locationt, std::string>> loop_invariants;

  bmct(goto_functionst &funcs, optionst &opts, contextt &_context);

  optionst &options;

  // Dead-store advisories (CWE-563) computed during goto preprocessing. Set by
  // the driver before verification; surfaced in SARIF as note-level results
  // on both the success and failure paths.
  std::vector<dead_store_advisoryt> dead_store_advisories;
  // True once a SARIF document carrying the advisories has been written — from
  // a trace path, or from the --dead-code-check advisory that folds them into
  // its own document — so start_bmc() does not write a second one. There is a
  // single SARIF output path, so a second write would truncate the first.
  bool dead_store_sarif_written = false;
  // Violations of every claim a --multi-property run solved, written to SARIF
  // as one document by start_bmc().
  std::vector<sarif_violation_t> sarif_violation_list;
  std::mutex sarif_violation_mutex;
  enum ltl_res
  {
    ltl_res_good,
    ltl_res_succeeding,
    ltl_res_failing,
    ltl_res_bad
  };
  size_t ltl_results_seen[4];

  /* ltl_run_thread returns an ltl_res, or one of these sentinels. A formula
   * with no prefix assertion, or whose monitor preconditions are violated,
   * carries no usable prefix verdict: neither ⊤ nor any lower outcome may be
   * claimed from it (#6547). */
  static constexpr int ltl_res_uninstrumented = -3;

  // Set when an LTL run produced no four-valued verdict; consulted by
  // report_result to report UNKNOWN rather than the ⊤ that an absent or
  // truncated monitor used to produce.
  std::atomic<bool> ltl_uninstrumented{false};

  BigInt interleaving_number;
  BigInt interleaving_failed;

  /// The comment of the claim the last counterexample violated.
  std::string violated_claim;

  /// Whether a formula was solved with a quotient or a remainder abstracted
  /// (#13763).
  mutable std::atomic<bool> abstracted_division{false};

  /// Whether the run stopped on std::bad_alloc.
  bool ran_out_of_memory = false;

  /** Mirrors reachability_treet::cs_bound_pruned; valid after start_bmc(). */
  bool cs_bound_pruned = false;

  virtual smt_resultt start_bmc();
  virtual smt_resultt run(std::shared_ptr<symex_target_equationt> &eq);
  virtual ~bmct();

  /// Whether every violation found refutes only the --loop-invariant-check
  /// abstraction, so the run neither refutes nor proves the program (#7480).
  bool violates_only_the_abstraction() const;

  /// Whether this phase's UNSAT may be reported as a proof of the program: no
  /// claim discharged vacuously, the LTL monitor instrumented, and, under a
  /// k-step strategy, every row of the run's table Passed.
  bool proves_the_program() const;

protected:
  const contextt &context;
  namespacet ns;
  const goto_functionst &program;

  /// The solver all interleavings share under --smt-during-symex, or null.
  /// Symex encodes into it, so it must outlive symex.
  std::shared_ptr<smt_convt> symex_solver;
  /// The solver that answered last for the current interleaving.
  std::shared_ptr<smt_convt> runtime_solver;
  std::unique_ptr<reachability_treet> symex;
  pytest_generator pytest_gen; // For Python pytest test case generation
  ctest_generator ctest_gen;   // For C/C++ CTest test case generation
  mutable std::atomic<bool> keep_alive_running;
  mutable std::atomic<int> keep_alive_interval;

  virtual smt_resultt
  run_decision_procedure(smt_convt &smt_conv, symex_target_equationt &eq) const;

  // Re-encode `local_eq` in vacuity mode against a fresh solver and check
  // whether the path to each kept claim is reachable. UNSAT means the
  // discharge was vacuous: the path assumptions alone are unsatisfiable.
  smt_resultt check_vacuity(symex_target_equationt &local_eq) const;

  /// Whether some feasible execution avoids violating the kept claim.
  smt_resultt check_claim_unsatisfiable(const symex_target_equationt &eq) const;

  /// A model violating a claim of \p eq from the state each invariant-havoc'd
  /// loop is entered in, or null when there is none (#11027).
  std::unique_ptr<smt_convt>
  solve_from_loop_entry(symex_target_equationt &eq) const;

  /// Whether the invariant leaves one claim no way to be avoided (#10642).
  bool invariant_refutes(const symex_target_equationt &eq, size_t claim_index);

  /// What the vacuity probes found for one execution of a claim. An
  /// interleaving may be an infeasible schedule, so an execution is vacuous
  /// only if no interleaving reached it (#11330).
  struct vacuity_probet
  {
    std::string claim;
    property_locationt loc;
    bool warn = false;
    bool vacuous = false;
    bool reached = false;
  };
  /// Keyed by claim key and SSA_stept::instance.
  std::map<std::pair<std::string, irep_idt>, vacuity_probet> vacuity_probes;

  /// Claims that a model of this phase violates in some interleaving, which
  /// therefore no other interleaving makes vacuous.
  std::set<std::string> violated_claims;
  /// Claims symex emitted on a live path in some equation of the run, probed
  /// or not: each overrules the claim's dead-path copies.
  std::set<std::string> live_claims;
  void note_live_claims(const symex_target_equationt &eq);
  /// A copy symex kept on a dead path: unreachable by construction.
  bool is_dead_copy(const claim_slicer &claim) const;
  std::mutex vacuity_mutex;

  /// Probes the discharged claim kept in \p eq; returns whether it is vacuous.
  /// Safe to call from multi_property_check's parallel job threads.
  bool probe_vacuity(
    symex_target_equationt &eq,
    const claim_slicer &claim,
    bool warn);

  /// Probes each of the \p claims of \p eq, which one formula discharged.
  void probe_discharged_claims(const symex_target_equationt &eq, size_t claims);

  /// Notes that the path to \p claim is feasible if \p result is satisfiable;
  /// returns whether the claim is vacuous.
  bool note_vacuity(const claim_slicer &claim, smt_resultt result, bool warn);

  /// Reports the claims with an execution no interleaving reached.
  void report_vacuous_claims();

  // Set by report_vacuous_claims(); consulted by report_result to map the
  // final verdict from SUCCESSFUL to UNKNOWN.
  bool vacuity_detected = false;

  // Set when a violated claim was only violated downstream of a
  // --loop-invariant-check havoc; consulted by report_result to map a verdict
  // with no concrete violation from FAILED to UNKNOWN (issue #7480). Atomic
  // because multi_property_check writes from parallel job threads.
  std::atomic<bool> weak_invariant_detected{false};

  // Set when this phase found a violation of the program itself that no
  // earlier k step had settled.
  std::atomic<bool> program_refuted{false};

  virtual void show_program(const symex_target_equationt &eq);
  virtual void report_success();
  virtual void report_failure();
  /// Emit the verdict for a satisfiable run: FAILED, or UNKNOWN when every
  /// violated claim was abstraction-derived (issue #7480).
  void report_violation();

  /// Set when the run printed UNKNOWN over a satisfiable result, so start_bmc
  /// can return the exit code the verdict earns without misreporting what the
  /// solver answered.
  bool verdict_is_unknown = false;
  virtual void report_unknown();
  virtual void keep_alive_function() const;

  virtual void
  error_trace(smt_convt &smt_conv, const symex_target_equationt &eq);

  virtual void successful_trace(const symex_target_equationt &eq);

  virtual void show_vcc(const symex_target_equationt &eq);

  virtual void show_vcc(std::ostream &out, const symex_target_equationt &eq);

  virtual void report_trace(smt_resultt &res, const symex_target_equationt &eq);

  virtual void report_result(smt_resultt &res);

  virtual void
  bidirectional_search(smt_convt &smt_conv, const symex_target_equationt &eq);

  smt_resultt run_thread(std::shared_ptr<symex_target_equationt> &eq);

  /* Not const: the solver that satisfied a prefix assertion is kept in
   * runtime_solver so the verdict can be backed by a counterexample. */
  int ltl_run_thread(symex_target_equationt &equation);

  /// \param truncated_loops how many loops exploration cut off at the
  ///   unwinding bound, carried in from the symex result.
  smt_resultt multi_property_check(
    const symex_target_equationt &eq,
    size_t remaining_claims,
    smt_convt &runtime_solver,
    unsigned int truncated_loops);

  std::vector<std::unique_ptr<ssa_step_algorithm>> algorithms;

  void generate_smt_from_equation(
    smt_convt &smt_conv,
    symex_target_equationt &eq) const;

  // for multi-property
  void clear_verified_claims_in_ssa(
    symex_target_equationt &local_eq,
    const claim_slicer &claim,
    const bool &is_goto_cov);
  void clear_verified_claims_in_goto(
    const claim_slicer &claim,
    const bool &is_goto_cov);

  /// Reason why witness enumeration stopped, used in the report footer.
  enum class enumeration_stop_reasont
  {
    Unsat,    // re-solve returned UNSAT — witness set is exhaustive
    CapHit,   // --max-witnesses limit reached
    NoInputs, // first witness had no nondet inputs to block
    Error,    // re-solve returned an error / unknown
    Disabled, // --all-witnesses not set; single witness reported
  };

  /// One enumerated witness for a failing property.
  struct witness_recordt
  {
    size_t ce_index;                                   // global ce_counter slot
    std::vector<collected_nondet_value> nondet_inputs; // input tuple
    goto_tracet trace;                                 // goto-level trace
  };

  /// Multi-witness textual reporter. Machine-readable artifacts (cex,
  /// testcase, html, json, graphml, yaml) are emitted by the caller while
  /// each witness's solver model is still live; this function only handles
  /// the human-readable counterexample output.
  /// \param reachability_trace render as evidence that the location is
  ///   reachable, not as a property violation (coverage runs; issue #6387).
  virtual void report_multi_property_trace(
    const smt_resultt &res,
    const std::vector<witness_recordt> &witnesses,
    enumeration_stop_reasont stop_reason,
    const std::string &msg,
    bool reachability_trace = false);

  void report_coverage_verbose(
    const claim_slicer &claim,
    const std::string &claim_sig,
    const bool &is_assert_cov,
    const bool &is_cond_cov,
    const bool &is_branch_cov,
    const bool &is_branch_func_cov,
    const bool &is_k_path_cov,
    const std::unordered_set<std::string> &reached_claims,
    const std::unordered_multiset<std::string> &reached_mul_claims);

private:
  /// Report each of the program's properties once, with the verdict that
  /// dominates across every thread interleaving explored, followed by a
  /// summary. A phase that decided nothing and does not conclude the run stays
  /// silent, leaving the report to the phase that does.
  void report_property_verdicts(smt_resultt res) const;

  /// Kani's #[kani::should_panic] verdict (kani-driver
  /// verification_outcome_from_properties): the harness holds when a panic is
  /// reachable and no other assertion fails.
  smt_resultt should_panic_result(smt_resultt res) const;

  /// Render the verdict table as coverage goals rather than properties.
  void report_coverage_goal_verdicts(
    const std::map<std::string, property_resultt> &verdicts) const;

  /// Enter every assertion in \p eq into the verdict table as NotChecked, so
  /// the report covers the whole program rather than only those properties
  /// some phase happened to reach a verdict on (discussion #7023).
  void seed_property_verdicts(const symex_target_equationt &eq) const;
  /// Records each assertion of the program that no step of \p eq raised: a
  /// reported check always, any other under --report-unreached-claims.
  void seed_unreached_claims(const symex_target_equationt &eq) const;

  /// Whether a satisfiable answer settles a claim. One that refutes only the
  /// loop-invariant abstraction leaves it open, for the first time or again.
  enum class sat_answert
  {
    settles,
    leaves_open,
    still_open
  };

  /// Record the verdict a satisfiable answer earns for one claim: Failed, or
  /// Unknown when the model witnesses only the invariant abstraction rather
  /// than a reachable state (issue #7480). When only a model from the loop's
  /// entry state refutes the program, \p smt_conv is set to its solver, then
  /// owned by \p entry_solver (#11027). A claim \p already_violated keeps that
  /// verdict.
  sat_answert record_satisfiable_claim(
    const claim_slicer &claim,
    const property_locationt &loc,
    bool already_violated,
    symex_target_equationt &local_eq,
    smt_convt *&smt_conv,
    std::unique_ptr<smt_convt> &entry_solver);

  /// Record a verdict for every assertion in \p eq that \p smt_conv's model
  /// falsifies, so the report names them even when the counterexample itself
  /// is suppressed. Failed, or Unknown for a claim the model reaches only past
  /// a loop-invariant havoc, whose witness is the abstraction rather than a
  /// reachable state (issue #7480). Call only where a SAT result can witness a
  /// real violation at all: an inductive-step or forward-condition model
  /// cannot. A model from solve_from_loop_entry witnesses only real ones.
  void record_violated_properties(
    smt_convt &smt_conv,
    const symex_target_equationt &eq,
    bool from_loop_entry = false);

  /// A model that refutes only the loop-invariant abstraction can hide a real
  /// violation of another claim. After a satisfiable \p result, set its claims
  /// aside and solve again until a model refutes the program or none is left;
  /// runtime_solver then holds the last satisfying model, and \p eq the
  /// equation that it solves.
  void solve_past_the_abstraction(
    smt_resultt result,
    std::shared_ptr<symex_target_equationt> &eq);
  void set_aside_abstraction_violations(symex_target_equationt &eq);

  /// Print goto_functionst::reported_verdicts in a section of their own.
  void report_reported_properties() const;
  // Writes the SARIF document start_bmc() owes when no trace path wrote one.
  void write_pending_sarif();
  // Adds a --multi-property witness's violations to the SARIF document.
  void record_sarif_violations(const goto_tracet &trace, bool is_goto_cov);

  /// Whether the run left paths unexplored: it stopped before deciding every
  /// claim, cut a loop at its bound, or failed or never decided an unwinding
  /// assertion.
  bool search_stopped_short() const;

  /// Source files whose assertions come from ESBMC's own operational models,
  /// so the report can sort them after the user's code. Empty for Python,
  /// where a hidden body does not imply a model (remove_library_assertions).
  std::set<std::string> library_files;

  /// Whether this phase concludes the run, i.e. report_result() will print a
  /// VERIFICATION verdict for \p res rather than deepen the search. The
  /// property report describes the whole run, so an iterative strategy must
  /// not emit one table per k.
  bool reports_final_verdict(smt_resultt res) const;

  /// Set when exploration cut a loop or recursion short at the unwinding bound
  /// while unwinding assertions were disabled, so the paths past the bound were
  /// assumed away rather than checked. Read by report_success(), which is
  /// otherwise the only place a user learns the run proved anything.
  bool saw_bounded_loop_truncation = false;

  /// Whether a run that did not stop here would explore more: another schedule,
  /// or what a bound cut, where the strategy goes on to a larger bound.
  bool has_more_to_explore() const;

  bool proves_loop_invariants() const;

  /// Whether \p res establishes that *every* property holds, as opposed to a
  /// merely bounded round such as a k-induction base case. Must agree with the
  /// path through report_result() that reaches report_success().
  bool all_properties_proved(smt_resultt res) const;

  static constexpr size_t default_barren_interleaving_budget = 100;

  /// How many consecutive thread interleavings may reach a verdict on nothing
  /// new before exploration stops after a violation
  /// (--multi-property-interleavings). Aborts on a non-positive value.
  size_t barren_interleaving_budget() const;

  /// Whether the run explores later interleavings after a violated one: for
  /// other properties, or because this one refuted only the loop-invariant
  /// abstraction and a later one may refute the program (#14735).
  bool goes_on_past_violation() const;

  /// When the run goes on past a failing interleaving, a later one replaces the
  /// solver, so the first one's solver and equation are kept for its trace.
  std::shared_ptr<smt_convt> failed_solver;
  std::shared_ptr<symex_target_equationt> failed_eq;
  void keep_failed_interleaving(
    std::shared_ptr<symex_target_equationt> &eq,
    smt_resultt result);
  void restore_failed_interleaving(
    std::shared_ptr<symex_target_equationt> &eq,
    smt_resultt last_result);
  /// The SMT probes share one solver between all interleavings, so there the
  /// model of a failing interleaving is gone once a later one is solved.
  bool failed_model_lost = false;

  /// Solver time and name accumulated across every interleaving of the run.
  /// Atomic because multi_property_check writes from parallel job threads.
  struct SolverStats
  {
    std::atomic<double> total_time_ms = 0.0;
    std::string name;
    std::once_flag name_flag;
  };

  SolverStats solver_stats;

  /// Counterexample file numbering. Run-scoped, not per-interleaving: two
  /// interleavings of one run share a phase and k, so a per-interleaving
  /// counter would make them overwrite each other's artifacts.
  std::atomic<size_t> ce_counter{0};

  /// Set when the run stopped before reaching a verdict on every property --
  /// exploration cut short after a violation, or claims skipped by
  /// --multi-fail-fast. The summary counts only what was checked, so without
  /// this the report would read as a complete account of the program.
  /// Atomic because multi_property_check sets it from parallel job threads.
  std::atomic<bool> report_incomplete{false};
};

/// Print the property table a k-step strategy accumulated across its phases,
/// once, where the strategy concludes without a phase of its own having
/// reported (the k steps ran out). Rows the run never decided print as
/// UNKNOWN: every base case checked them, none settled them. A no-op on a run
/// that keeps a table per phase.
void report_k_step_property_table(
  const optionst &options,
  const goto_functionst &goto_functions,
  const namespacet &ns);

void report_coverage(
  const optionst &options,
  std::unordered_set<std::string> &reached_claims,
  const std::unordered_multiset<std::string> &reached_mul_claims,
  pytest_generator &pytest_gen,
  ctest_generator &ctest_gen,
  const std::string &partial_reason = "");

/// Record why a coverage measurement is not exhaustive; the reason is listed
/// under the closing COVERAGE ANALYSIS INCOMPLETE line.
void note_cov_incomplete(const std::string &reason);

/// Closing line of a coverage run: whether every goal was actually decided,
/// and if not, why. Printed by the driver once, after the last [Coverage]
/// block (k-induction prints one per phase).
void report_coverage_completeness();

#endif
