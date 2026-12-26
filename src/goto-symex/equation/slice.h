#ifndef CPROVER_GOTO_SYMEX_SLICE_H
#define CPROVER_GOTO_SYMEX_SLICE_H

#include <goto-symex/equation/symex_target_equation.h>
#include <util/base/time_stopping.h>
#include <goto-programs/property_verdict.h>
#include <goto-symex/equation/ssa_step_algorithm.h>
#include <util/config/options.h>
#include <boost/range/adaptor/reversed.hpp>
#include <langapi/language_util.h>

/* Base interface */
class slicer : public ssa_step_algorithm
{
public:
  slicer() : ssa_step_algorithm(true)
  {
  }
  BigInt ignored() const override
  {
    return sliced;
  }

protected:
  /// tracks how many steps were sliced
  BigInt sliced = 0;
};

/**
 * Naive slicer: slice every step after the last assertion.
 * The number of ignored steps is reported via ignored().
 */
class simple_slice : public slicer
{
public:
  simple_slice() = default;
  bool run(symex_target_equationt::SSA_stepst &) override;
};

/**
 * Claim slicer: remove every other claim of the formula
 * with the exception of the one to keep.
 */
class claim_slicer : public slicer
{
public:
  explicit claim_slicer(
    const size_t claim_to_keep,
    bool show_slice_info,
    bool is_goto_cov,
    namespacet &ns)
    : claim_to_keep(claim_to_keep),
      show_slice_info(show_slice_info),
      is_goto_cov(is_goto_cov),
      ns(ns)
  {
    if (!claim_to_keep)
    {
      log_error("All the claims start from 1 (use --show-claims)");
      abort();
    }
  };
  bool run(symex_target_equationt::SSA_stepst &) override;
  bool run(std::vector<symex_target_equationt::sliced_stept> &);
  size_t claim_to_keep;
  std::string claim_msg;
  std::string claim_loc;
  std::string claim_cstr;
  /// The kept claim's key in the verdict table and skip set, and its row.
  /// Coverage goals keep claim_cstr, which their reports print.
  std::string claim_key;
  /// The instruction the kept claim was raised at.
  const goto_programt::instructiont *claim_instruction = nullptr;
  /// Which execution of it, under --check-vacuity.
  irep_idt claim_instance;
  property_locationt claim_ploc;
  std::string claim_property;
  /// The kept claim's description and source position, for the property
  /// report.
  std::string claim_comment;
  locationt claim_location;
  /// Whether a --loop-invariant-check havoc step precedes the kept claim on
  /// this trace, so the claim is checked against the invariant's
  /// over-approximation rather than the program (issue #7480).
  bool claim_after_invariant_havoc = false;
  bool show_slice_info;
  bool is_goto_cov;
  namespacet ns;

private:
  template <class Steps>
  bool run_on(Steps &steps);
};

/**
 * @brief Class for the symex-slicer, this slicer is to be executed
 * on SSA formula in order to remove every symbol that does not depends
 * on it
 *
 * It works by constructing a symbol dependency list by transversing
 * the SSA formula in reverse order. If any assume, assignment, or renumber
 * step does not belong into this dependency, then it will be ignored.
 */
class symex_slicet : public slicer
{
public:
  explicit symex_slicet(const optionst &options)
    : slice_assumes(options.get_bool_option("slice-assumes")),
      // A YAML witness names every nondet call's result, and a validator
      // binds each to the next call at its location. A forward-condition or
      // inductive-step model reports no violation, so neither needs them.
      slice_nondet(
        options.get_bool_option("forward-condition") ||
        options.get_bool_option("inductive-step") ||
        (!options.get_bool_option("generate-testcase") &&
         !options.get_bool_option("generate-ctest-testcase") &&
         options.get_option("witness-output-yaml").empty())),
      hide_unconstrained_prints(options.get_bool_option("field-sensitive-ssa")),
      keep_dead_stores(options.get_bool_option("smt-during-symex"))
  {
  }

  /**
   * Iterate over all steps of the \eq in REVERSE order,
   * getting symbol dependencies. Assignment and renumber steps whose lhs
   * is untracked are ignored; assume steps additionally require
   * --slice-assumes.
   *
   * @param eq symex formula to be sliced
   */
  bool run(symex_target_equationt::SSA_stepst &eq) override;
  bool run(std::vector<symex_target_equationt::sliced_stept> &eq);

  /**
   * Holds the symbols the current equation depends on.
   */
  std::unordered_set<std::string> depends;

  /// Whether a step kept so far reads an object's address, or any step makes a
  /// pointer from an integer. Either brings in the memory layout, which depends
  /// on __ESBMC_alloc.
  bool address_read = false;

  /// BLACK set (two-color DFS in collect_dependencies): nodes already fully
  /// collected into #depends. Persists across steps so the shared guard
  /// and-chain prefix is walked once overall (Θ(N²) -> O(N)). Collection is
  /// purely monotone (depends.insert only), so the memo is unconditional.
  std::unordered_set<const expr2t *> collected_cache;

  /// Per-array-version read map: versioned array-symbol name -> set of constant
  /// indices that are actually read. Propagation through a kept store inserts
  /// the live-out set minus the overwritten index, preserving any direct reads
  /// already recorded for the source version. A store to an index NOT present
  /// here is provably dead and may be elided. Populated by #scan_array_uses,
  /// consulted by
  /// #slice_assignment to drop dead array stores.
  std::unordered_map<std::string, std::unordered_set<size_t>> index_reads;

  /// Array versions whose element reads cannot be reasoned about per-index
  /// (whole-array use, symbolic index, array-as-value, …). INSERT-ONLY. A
  /// disqualified array never has any of its stores dropped.
  std::unordered_set<std::string> array_disqualified;

  /// BLACK set for the #scan_array_uses two-color DFS — independent of
  /// #collected_cache. Sound for the same reason:
  /// index_reads/array_disqualified are insert-only, so re-skipping an
  /// already-scanned subtree adds nothing.
  std::unordered_set<const expr2t *> scanned_cache;

  /// Memo for #reads_sliced: node -> whether its subtree reads a sliced value.
  std::unordered_map<const expr2t *, bool> sliced_reads;

  /// Left-hand sides of the assignment steps the reverse pass ignored, filled
  /// only when #hide_unconstrained_prints is set.
  std::unordered_set<std::string> sliced_definitions;

  static expr2tc get_nondet_symbol(const expr2tc &expr);
  /// The `nondet$` symbols of \p expr, in member order. Unlike
  /// get_nondet_symbol it descends into struct and union literals: constant
  /// propagation folds `s WITH [f := nondet]` on a known object into one,
  /// holding one nondet symbol per written member.
  static std::vector<expr2tc> get_nondet_symbols(const expr2tc &expr);

protected:
  /// whether assumes should be sliced
  const bool slice_assumes;
  /// Whether we should slice nondet symbols
  const bool slice_nondet;
  /// Whether a kept step whose printed rhs reads a sliced definition is hidden
  const bool hide_unconstrained_prints;
  /// Whether to keep dead stores: the --smt-during-symex solver already holds
  /// them as symex wrote them, and `a2 == a1` would contradict that (#13301)
  const bool keep_dead_stores;

  /**
   * Collect every symbol of \expr into #depends (mutating "reverse-taint"
   * accumulation). Walked with an explicit, memoised worklist — see the
   * implementation for the two-color DFS that keeps this O(N) and stack-safe
   * over deep guard and-chains.
   *
   * @param expr expression whose symbols are added to #depends
   */
  void collect_dependencies(const expr2tc &expr);

  /**
   * Record the array-element reads in \expr into #index_reads, and disqualify
   * (#array_disqualified) any array version used in a way that defeats
   * per-index reasoning. Run on the guard/cond/rhs of every RETAINED step so
   * that, by the time a store is examined in reverse order, every downstream
   * read of that array version has already been recorded.
   *
   * Walked with the same explicit two-color worklist as #collect_dependencies
   * but with its own memo (#scanned_cache); both outputs are insert-only, so
   * skipping an already-scanned subtree is sound and keeps the scan O(N).
   *
   * @param expr expression whose array reads are recorded
   */
  void scan_array_uses(const expr2tc &expr);

  /**
   * Read-only: does \expr reference a tracked dependency (a symbol in #depends
   * or a no_slice symbol)? Used only on shallow exprs (an SSA lhs symbol, or an
   * assume cond), never the deep guard, so it stays recursive and is NOT
   * memoised — #depends mutates across steps, so a node-memo would be unsound.
   *
   * @param expr expression to test
   * @return true if \expr touches the tracked dependency set
   */
  bool depends_on_tracked(const expr2tc &expr);

  /**
   * Does \expr read a value the slicer removed: a symbol outside the final
   * #depends, or an array element whose store was dropped as dead? Only
   * meaningful after the reverse pass. Memoised in #sliced_reads and walked
   * with an explicit worklist, since it runs on the deep guard and-chains.
   *
   * @param expr expression to test
   * @return true if \expr reads a sliced value
   */
  bool reads_sliced(const expr2tc &expr);

  /**
   * A split struct's whole write prints on its last field's step. When the
   * reverse pass removes that step, move the print to the latest kept field
   * step of the same write and keep what it reads, as the unsplit object's
   * step would be kept with its right-hand side (#7521).
   *
   * @param step the step the reverse pass just visited
   * @param pending the removed printing step awaiting a kept sibling, or null
   * @return the printing step still awaiting a kept sibling, or null
   */
  template <class Step>
  Step *carry_split_print(Step &step, Step *pending);

  /// Does \expr read a symbol in #sliced_definitions? A symbol with no
  /// defining step is as free in the sliced formula as in the full one.
  bool reads_sliced_definition(const expr2tc &expr) const;

  /**
   * Asserts are never sliced: collect the step's guard/cond symbols into
   * #depends and record their array reads.
   *
   * @param SSA_step an assert step
   */
  template <class Step>
  void slice_assert(Step &SSA_step);

  /**
   * Remove unneeded assumes from the formula
   *
   * Check if the Assume cond symbol is in the #depends, if
   * it is not then mark the \SSA_Step as ignored.
   *
   * If the assume cond is in the #depends, then add its guards
   * and cond into the #depends
   *
   * Note 1: All the conditions operands are going to be added
   * into the #depends. This makes that the condition itself as
   * a "reverse taint"
   *
   * TODO: What happens if the ASSUME would result in false?
   *
   * @param SSA_step an assume step
   */
  template <class Step>
  void slice_assume(Step &SSA_step);

  /**
   * Remove unneeded assignments from the formula
   *
   * Check if the LHS symbol is in the #depends, if
   * it is not then mark the \SSA_Step as ignored.
   *
   * If the LHS is tracked, collect the guard and rhs symbols into #depends
   * (with dead array-store elision — see the implementation).
   *
   * @param SSA_step an assignment step
   */
  template <class Step>
  void slice_assignment(Step &SSA_step);

  /**
   * Remove unneeded renumbers from the formula
   *
   * Check if the LHS symbol is in the #depends, if
   * it is not then mark the \SSA_Step as ignored.
   * Renumber steps never contribute dependencies.
   *
   * @param SSA_step a renumber step
   */
  template <class Step>
  void slice_renumber(Step &SSA_step);

  /**
   * Keep what a --partial-order event depends on. Any read may observe a
   * write, but the memory-model constraints that say which one come first in
   * the equation, after this backwards walk has passed the write.
   *
   * @param SSA_step an event step
   */
  template <class Step>
  void slice_event(Step &SSA_step);

  template <class Step>
  void slice_step(Step &step);

  template <class Steps>
  bool run_on(Steps &eq);
};

#endif
