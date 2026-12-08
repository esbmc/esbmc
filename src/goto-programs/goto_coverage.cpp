#include <goto-programs/goto_coverage.h>
#include <goto-programs/goto_functions.h>
#include <goto-programs/goto_inline.h>
#include <util/arith/arith_tools.h>
#include <goto-programs/k_path_spanning.h>
#include <goto-programs/remove_no_op.h>
#include <irep2/irep2_utils.h>
#include <util/base/filesystem.h>
#include <util/base/i2string.h>
#include <util/base/prefix.h>
#include <util/config/options.h>
#include <util/irep/std_types.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <vector>

namespace
{
/// True when the guard is constant once folded, so the instruction is not a
/// branch at all: `if (1)` lowers to `IF !1 THEN GOTO`, and instrumenting both
/// directions of that leaves one probe unsatisfiable by construction, which
/// --dead-code-check reports as CWE-561 (#7267).
bool guard_folds_to_constant(const expr2tc &guard)
{
  expr2tc simplified = guard->simplify();
  const expr2tc &folded = is_nil_expr(simplified) ? guard : simplified;
  return is_true(folded) || is_false(folded);
}
} // namespace

size_t goto_coveraget::total_assert = 0;
size_t goto_coveraget::total_assert_ins = 0;
std::set<std::pair<std::string, std::string>> goto_coveraget::total_cond;
size_t goto_coveraget::total_branch = 0;
size_t goto_coveraget::total_func_branch = 0;
size_t goto_coveraget::total_kpath = 0;
size_t goto_coveraget::total_kpath_spanning = 0;
std::set<std::pair<std::string, std::string>>
  goto_coveraget::k_path_spanning_redundant;
std::set<std::pair<std::string, std::string>> goto_coveraget::all_claims;
std::map<std::pair<std::string, std::string>, std::string>
  goto_coveraget::claim_negation;
std::set<std::pair<std::string, std::string>> goto_coveraget::covered_set;
std::string goto_coveraget::covered_set_outpath;
std::atomic<bool> goto_coveraget::branch_cov_active{false};
std::atomic<size_t> goto_coveraget::total_branch_atomic{0};
std::atomic<bool> goto_coveraget::covered_set_mode{false};
std::atomic<size_t> goto_coveraget::live_reached{0};
std::atomic<size_t> goto_coveraget::covered_run{0};
std::atomic<size_t> goto_coveraget::live_decided{0};
std::atomic<size_t> goto_coveraget::claims_total_atomic{0};

void goto_coveraget::write_covered_set_atomic()
{
  if (covered_set_outpath.empty())
    return;
  nlohmann::json out;
  out["version"] = 1;
  out["covered"] = nlohmann::json::array();
  for (const auto &[cond, loc] : covered_set)
    out["covered"].push_back({{"cond", cond}, {"loc", loc}});
  const std::string tmp = covered_set_outpath + ".tmp";
  {
    std::ofstream f(tmp);
    if (!f)
    {
      log_warning("coverage-covered-set: cannot write {}", tmp);
      return;
    }
    f << out.dump(2) << "\n";
  }
  // Atomic publish: a kill between the two writes leaves the previous
  // valid file intact (never a truncated/corrupt covered-set).
  if (std::rename(tmp.c_str(), covered_set_outpath.c_str()) != 0)
    log_warning(
      "coverage-covered-set: atomic rename to {} failed", covered_set_outpath);
}

std::string goto_coveraget::get_filename_from_path(std::string path)
{
  if (path.find_last_of('/') != std::string::npos)
    return path.substr(path.find_last_of('/') + 1);

  return path;
}

/*
  replace the old_condition of all assertions
  to the new condition(guard)
*/
void goto_coveraget::replace_all_asserts_to_guard(
  const expr2tc &guard,
  bool is_instrumentation)
{
  std::unordered_set<std::string> location_pool = {};
  location_pool.insert(get_filename_from_path(filename));
  for (auto const &inc : config.ansi_c.include_files)
    location_pool.insert(get_filename_from_path(inc));

  Forall_goto_functions (f_it, goto_functions)
    if (f_it->second.body_available && f_it->first != "__ESBMC_main")
    {
      goto_programt &goto_program = f_it->second.body;
      if (filter(f_it->first, goto_program))
        continue;

      Forall_goto_program_instructions (it, goto_program)
      {
        std::string cur_filename =
          get_filename_from_path(it->location.file().as_string());
        if (location_pool.count(cur_filename) == 0)
          continue;

        if (it->is_assert())
          replace_assert_to_guard(guard, it, is_instrumentation);
      }
    }
}

/*
  replace the old_condition of a specific assertion
  to the new condition(guard)
*/
void goto_coveraget::replace_assert_to_guard(
  const expr2tc &guard,
  goto_programt::instructiont::targett &it,
  bool is_instrumentation)
{
  const expr2tc old_guard = it->guard;
  it->guard = guard;
  if (is_instrumentation)
    it->location.property("instrumented assertion");
  else
    it->location.property("replaced assertion");
  // Keep an existing comment (e.g. the "msg" of __ESBMC_assert(cond, "msg"),
  // or the modeled "assertion ..." text of C library asserts) as the claim
  // identifier; asserts lowered without a comment get the stringified guard.
  if (it->location.comment().empty())
    it->location.comment(from_expr(ns, "", old_guard));
  it->location.user_provided(true);
}

/*
  convert assert(cond) to assume(cond)
  preserving the original condition as a path constraint
*/
void goto_coveraget::replace_assert_to_assume(
  goto_programt::instructiont::targett &it)
{
  const expr2tc guard = it->guard;
  it->make_assumption(guard);
  it->location.property("replaced assertion");
  it->location.user_provided(true);
}

/*
  convert all assertions to assumptions
*/
void goto_coveraget::replace_all_asserts_to_assume()
{
  std::unordered_set<std::string> location_pool = {};
  location_pool.insert(get_filename_from_path(filename));
  for (auto const &inc : config.ansi_c.include_files)
    location_pool.insert(get_filename_from_path(inc));

  Forall_goto_functions (f_it, goto_functions)
    if (f_it->second.body_available && f_it->first != "__ESBMC_main")
    {
      goto_programt &goto_program = f_it->second.body;
      if (filter(f_it->first, goto_program))
        continue;

      Forall_goto_program_instructions (it, goto_program)
      {
        std::string cur_filename =
          get_filename_from_path(it->location.file().as_string());
        if (location_pool.count(cur_filename) == 0)
          continue;

        if (it->is_assert())
          replace_assert_to_assume(it);
      }
    }
}

/*
Algo:
- convert all assertions to false and enable multi-property
*/
void goto_coveraget::assertion_coverage()
{
  replace_all_asserts_to_guard(gen_false_expr(), true);
  total_assert = get_total_instrument();
  total_assert_ins = get_total_assert_instance();
  all_claims = get_total_cond_assert();
}

/*
Branch coverage applies to any control structure that can alter the flow of
execution, including:
- if-else
- switch-case
- Loops (for, while, do-while)
- try-catch-finally (not in c)
- Early exits (return, break, continue)
The goal of branch coverage is to ensure that all possible execution paths in
the program are tested.

The CBMC extends it to the entry of the function. So we will do the same.


Algo:
  1. convert assertions to true
  2. add false assertion add the beginning of the function and the branch()
*/
void goto_coveraget::branch_function_coverage()
{
  log_progress("Adding false assertions...");
  total_func_branch = 0;

  std::unordered_set<std::string> location_pool = {};
  // cmdline.arg[0]
  location_pool.insert(get_filename_from_path(filename));
  for (auto const &inc : config.ansi_c.include_files)
    location_pool.insert(get_filename_from_path(inc));

  std::unordered_set<int> catch_tgt_list;
  Forall_goto_functions (f_it, goto_functions)
    if (f_it->second.body_available && f_it->first != "__ESBMC_main")
    {
      goto_programt &goto_program = f_it->second.body;
      if (filter(f_it->first, goto_program))
        continue;

      auto in_verifying_files = [&](const goto_programt::instructiont &ins) {
        return location_pool.count(
                 get_filename_from_path(ins.location.file().as_string())) != 0;
      };

      // Add a false assert at the first instruction belonging to one of the
      // files under verification, to check if the function is entered.
      auto entry = std::find_if(
        goto_program.instructions.begin(),
        goto_program.instructions.end(),
        in_verifying_files);
      if (entry != goto_program.instructions.end())
        insert_assert(
          goto_program,
          entry,
          gen_false_expr(),
          "function entry: " + id2string(f_it->first));

      Forall_goto_program_instructions (it, goto_program)
      {
        if (!in_verifying_files(*it))
          continue;

        if (it->location.property().as_string() == "skipped")
          // this stands for the auxiliary condition/branch we added.
          continue;

        // convert assertions to true (or assume)
        if (
          it->is_assert() &&
          it->location.property().as_string() != "replaced assertion" &&
          it->location.property().as_string() != "instrumented assertion")
        {
          if (cov_assume_asserts)
            replace_assert_to_assume(it);
          else
            replace_assert_to_guard(gen_true_expr(), it, false);
        }

        // e.g. IF !(a > 1) THEN GOTO 3
        else if (it->is_goto() && !is_true(it->guard))
        {
          if (it->is_target())
            target_num = it->target_number;
          // assert(!(a > 1));
          // assert(a > 1);
          insert_assert(goto_program, it, it->guard);
          insert_assert(goto_program, it, gen_not_expr(it->guard));
        }
      }
    }

  // fix for branch coverage with kind/incr
  // It seems in kind/incr, the goto_functions used during the BMC is simplified
  // and incomplete
  total_func_branch = get_total_instrument();
  all_claims = get_total_cond_assert();

  // avoid Assertion `call_stack.back().goto_state_map.size() == 0' failed
  goto_functions.update();
}

// Walk an ASSIGN rhs / RETURN operand for short-circuit operators that
// the frontend did NOT lower to control flow. goto_sideeffects.cpp:160
// rewrites `||`/`&&` into an if-then-else GOTO chain ONLY when an
// operand has a side effect; with side-effect-free operands the `or`/
// `and` stays a flat boolean expression in one instruction and carries
// no GOTO guard, so the `it->is_goto()` arm below never sees it
// (ESBMC: "No branch detected" where solc instruments the operator as
// a 2-arm decision). For each such operator, emit the same 2-arm
// decision the GOTO arm produces, keyed on the short-circuit operand
// (side_1 — the operand that decides whether the rest is evaluated),
// recursing both sides to reach nested operators.
// Max folded short-circuit/ternary operands treated as decisions at ONE site.
// Phase 1 (runtime snapshots into tr/cnt) and Phase 2 (offline enumeration of
// the 2^K combinations) MUST apply this identically: if Phase 1 snapshots K
// operands that Phase 2 does not enumerate, the emitted path carries a depth
// that is short by K, so `cnt != depth` holds on EVERY real execution and the
// path becomes permanently uncoverable — and is then reported as PASSED, i.e.
// a false proof of unreachability. 2^12 = 4096 combinations per site is already
// far beyond any real Solidity expression; sites above it are left out of the
// decision set entirely (and reported) rather than half-instrumented.
static constexpr size_t SC_DECISION_MAX = 12;

static void collect_short_circuit_decisions(
  const expr2tc &e,
  const std::function<void(const expr2tc &)> &emit)
{
  if (is_nil_expr(e))
    return;
  if (is_or2t(e))
    emit(to_or2t(e).side_1);
  else if (is_and2t(e))
    emit(to_and2t(e).side_1);
  else if (is_if2t(e))
    // Solidity ternary `cond ? a : b`: lowered to a flat if2t SELECT
    // when both arms are side-effect-free.  solc-coverage instruments
    // the ternary's `cond` as a 2-arm decision; mirror that by emitting
    // the cond expression as a probe keyed on the same location.
    emit(to_if2t(e).cond);
  for (size_t i = 0; i < e->get_num_sub_exprs(); ++i)
  {
    const expr2tc *sub = e->get_sub_expr(i);
    if (sub != nullptr)
      collect_short_circuit_decisions(*sub, emit);
  }
}

bool goto_coveraget::edge_reaches_error_revert(
  goto_programt::const_targett it,
  goto_programt::const_targett end) const
{
  // Bounded straight-line walk. Stop at anything that changes control flow or
  // merges another edge in; only an unbroken run of straight-line instructions
  // that reaches an error call proves THIS edge reverts.
  for (size_t steps = 0; it != end && steps < 256; ++it, ++steps)
  {
    // A downstream join (some other edge targets this instruction) means we can
    // no longer attribute a later terminator to this edge alone.
    if (steps > 0 && it->is_target())
      return false;
    // Control-flow / terminating instructions break the straight-line run.
    if (
      it->is_goto() || it->is_return() || it->is_end_function() ||
      it->is_throw() || it->is_catch())
      return false;
    // A lowered `revert CustomError(...)` is a call to a `#sol_error` function.
    if (it->is_function_call() && is_code_function_call2t(it->code))
    {
      const expr2tc &fn = to_code_function_call2t(it->code).function;
      if (is_symbol2t(fn))
      {
        const symbolt *s = ns.lookup(to_symbol2t(fn).thename);
        if (s && !s->get_type().get("#sol_error").as_string().empty())
          return true;
      }
      // A non-error call is straight-line; keep walking.
    }
    // ASSIGN / DECL / DEAD / SKIP / LOCATION / OTHER / ATOMIC / ASSUME are
    // straight-line: keep walking.
  }
  return false;
}

void goto_coveraget::load_covered_set()
{
  // Cross-run covered-set (Item 2): load the persisted edge keys. A
  // missing/unreadable/empty file is treated as "nothing covered yet"
  // (first run). The path is still recorded so the run-end report
  // (bmc.cpp) merge-writes the accumulated set back.
  if (!covered_set_path.empty())
  {
    covered_set_outpath = covered_set_path;
    std::ifstream in(covered_set_path);
    if (in)
    {
      try
      {
        nlohmann::json j;
        in >> j;
        for (const auto &e : j.value("covered", nlohmann::json::array()))
          covered_set.emplace(
            e.at("cond").get<std::string>(), e.at("loc").get<std::string>());
      }
      catch (const std::exception &ex)
      {
        log_warning(
          "coverage-covered-set: ignoring unparseable {} ({})",
          covered_set_path,
          ex.what());
        covered_set.clear();
      }
    }
  }
}

void goto_coveraget::instrument_decision(
  goto_programt &goto_program,
  goto_programt::targett &it,
  const expr2tc &cond,
  bool cond_reverts,
  bool neg_reverts)
{
  // Per-contract scoping (--contract C, Solidity): only instrument
  // decisions lexically declared inside contract C. The frontend
  // stamps each statement location with "sol_decl_contract" (its
  // declaring ContractDefinition, invariant across inheritance
  // merge-by-copy). Skipping the assert pair for C-foreign
  // decisions auto-scopes BOTH the denominator
  // (get_total_cond_assert counts instrumented asserts only) and
  // the numerator (reached_claims can only hit instrumented
  // asserts), so the percentage stays correct by construction.
  if (
    !scope_contract.empty() &&
    it->location.get("sol_decl_contract").as_string() != scope_contract)
    return;

  // Item 5-d: dependency exclusion. Drop the decision BEFORE the
  // all_claims.insert below, so an excluded contract's decisions
  // leave BOTH the denominator (static universe) and the
  // numerator (no assert => reached_claims can never hit it) —
  // exactly the "OZ in no denominator, no numerator" property.
  // Default mode never reaches here for foreign code (scope
  // filter above already skipped it), so this is a no-op there.
  if (
    !exclude_contracts.empty() &&
    exclude_contracts.count(it->location.get("sol_decl_contract").as_string()))
    return;

  // Edge keys (guard_str, location.as_string()) — exactly the
  // identity get_total_cond_assert() and the numerator
  // (bmc.cpp claim_sig) use, so universe / denominator /
  // numerator stay key-aligned. as_string() excludes custom
  // irep fields, so inheritance/modifier copies fold to one.
  const expr2tc neg = gen_not_expr(cond);
  const std::string loc = it->location.as_string();
  const std::pair<std::string, std::string> k_g(from_expr(ns, "", cond), loc);
  const std::pair<std::string, std::string> k_ng(from_expr(ns, "", neg), loc);

  // Static universe (Item 2c): every in-scope edge counts in
  // the denominator regardless of the covered-set skip below,
  // so skipping can never inflate coverage.
  all_claims.insert(k_g);
  all_claims.insert(k_ng);
  // The direction --dead-code-check reports dead when a probe is
  // never violated, as get_total_cond_assert() records it.
  claim_negation[k_g] = from_expr(ns, "", neg);
  claim_negation[k_ng] = from_expr(ns, "", gen_not_expr(neg));

  // Item 2b: an edge already witnessed P_SATISFIABLE in a prior
  // run (covered_set) is not re-instrumented — fewer SMT
  // obligations on re-runs. Sound: an instrumented assert is a
  // property obligation, not a path constraint, so omitting it
  // removes one observation only and perturbs no other branch;
  // the cross-run cover is monotone-∃ (a real witness stays
  // valid). Only true P_SATISFIABLE is ever written back.
  if (!covered_set.count(k_g))
  {
    insert_assert(goto_program, it, cond);
    if (cond_reverts)
      std::prev(it)->location.set("sol_revert_edge", true);
  }
  if (!covered_set.count(k_ng))
  {
    insert_assert(goto_program, it, neg);
    if (neg_reverts)
      std::prev(it)->location.set("sol_revert_edge", true);
  }
}

void goto_coveraget::instrument_branch_instruction(
  goto_programt &goto_program,
  goto_programt::targett &it)
{
  auto emit_decision = [&](
                         const expr2tc &cond,
                         bool cond_reverts = false,
                         bool neg_reverts = false) {
    instrument_decision(goto_program, it, cond, cond_reverts, neg_reverts);
  };

  // convert assertions to true (or assume)
  if (
    it->is_assert() &&
    it->location.property().as_string() != "replaced assertion" &&
    it->location.property().as_string() != "instrumented assertion")
  {
    if (cov_assume_asserts)
      replace_assert_to_assume(it);
    else
      replace_assert_to_guard(gen_true_expr(), it, false);
  }

  // e.g. IF !(a > 1) THEN GOTO 3
  else if (
    it->is_goto() && !is_true(it->guard) && !guard_folds_to_constant(it->guard))
  {
    if (it->is_target())
      target_num = it->target_number;
    // Revert fidelity: classify which edge reverts BEFORE instrumenting
    // (target/fall-through still point at the original successors). A
    // probe assert(P) fails when P is false, so assert(it->guard) covers
    // the FALL-THROUGH edge and assert(!it->guard) the GOTO-taken edge.
    const bool taken_reverts = edge_reaches_error_revert(
      it->get_target(), goto_program.instructions.end());
    const bool fall_reverts =
      edge_reaches_error_revert(std::next(it), goto_program.instructions.end());
    // Only tag when exactly one edge reverts (both/neither -> no tag).
    emit_decision(
      it->guard,
      /*cond_reverts=*/fall_reverts && !taken_reverts,
      /*neg_reverts=*/taken_reverts && !fall_reverts);
  }

  // Pure short-circuit ||/&& folded into an ASSIGN rhs / RETURN
  // operand (no GOTO — see collect_short_circuit_decisions above).
  // solc instruments every such operator as a 2-arm decision;
  // without this ESBMC reports "No branch detected" for e.g.
  // `return a == 0 || b == 1;`.
  else if (it->is_assign())
    collect_short_circuit_decisions(
      to_code_assign2t(it->code).source, emit_decision);

  else if (it->is_return())
    collect_short_circuit_decisions(
      to_code_return2t(it->code).operand, emit_decision);
}

void goto_coveraget::branch_coverage()
{
  log_progress("Adding false assertions...");
  total_branch = 0;
  // all_claims is the no-skip static universe, rebuilt every call
  // (Item 2c). covered_set/outpath start clean unless a path is given.
  all_claims.clear();
  claim_negation.clear();
  covered_set.clear();
  covered_set_outpath.clear();

  load_covered_set();

  std::unordered_set<std::string> location_pool = {};
  // cmdline.arg[0]
  location_pool.insert(get_filename_from_path(filename));
  for (auto const &inc : config.ansi_c.include_files)
    location_pool.insert(get_filename_from_path(inc));

  std::unordered_set<int> catch_tgt_list;
  Forall_goto_functions (f_it, goto_functions)
    if (f_it->second.body_available && f_it->first != "__ESBMC_main")
    {
      goto_programt &goto_program = f_it->second.body;
      if (filter(f_it->first, goto_program))
        continue;

      Forall_goto_program_instructions (it, goto_program)
      {
        std::string cur_filename =
          get_filename_from_path(it->location.file().as_string());
        // skip if it's not the verifying files
        // probably a library
        if (location_pool.count(cur_filename) == 0)
          continue;

        if (it->location.property().as_string() == "skipped")
          // this stands for the auxiliary condition/branch we added.
          continue;

        // The inductive step's havoc block is not program logic.
        if (it->inductive_step_instruction)
          continue;

        instrument_branch_instruction(goto_program, it);
      }
    }

  // Denominator = the no-skip static universe built in the loop above:
  // every in-scope decision edge keyed by (condition,
  // location.as_string()) in a std::set, so inheritance/modifier
  // physical copies fold to one source identity and override/sibling
  // decisions stay distinct (different source line). This decouples the
  // denominator from what was actually instrumented (Item 2c): when the
  // covered-set skip omits an assert, all_claims is unaffected, so
  // coverage % can never be spuriously inflated. The numerator
  // (reached_claims, matched against all_claims) uses the same key.
  // When no covered-set is given this is identical to the previous
  // get_total_cond_assert() result (same keys, same dedup), so the
  // no-path path is behaviour-preserving. Other coverage modes
  // (assertion/k-path/branch-function) keep get_total_cond_assert() /
  // get_total_instrument() by design.
  total_branch = static_cast<size_t>(all_claims.size());
  // Signal-safe snapshot for the timeout/term handlers ("data even on
  // UNKNOWN"). Set here, at instrumentation time, before any solve can
  // be killed. covered_set_outpath is set during option parsing (well
  // before this), so covered_set_mode is final here.
  total_branch_atomic.store(total_branch, std::memory_order_relaxed);
  covered_set_mode.store(
    !covered_set_outpath.empty(), std::memory_order_relaxed);
  live_reached.store(0, std::memory_order_relaxed);
  covered_run.store(0, std::memory_order_relaxed);
  branch_cov_active.store(true, std::memory_order_relaxed);

  // avoid Assertion `call_stack.back().goto_state_map.size() == 0' failed
  goto_functions.update();
}

// Post-simplification depth of an expression tree, capped early once the
// caller's threshold is exceeded. Used to gate emission of the structural
// witness (issue #4325).
static size_t expr_depth(const expr2tc &e, size_t cap)
{
  if (is_nil_expr(e))
    return 0;
  size_t n = e->get_num_sub_exprs();
  if (n == 0)
    return 1;
  size_t d = 0;
  for (size_t i = 0; i < n; ++i)
  {
    const expr2tc *sub = e->get_sub_expr(i);
    if (sub == nullptr)
      continue;
    d = std::max(d, expr_depth(*sub, cap));
    if (d > cap)
      return d + 1;
  }
  return 1 + d;
}

// True when the conjunction of `atoms` ((guard, polarity) pairs) is
// unsatisfiable because some scalar variable is pinned to an empty integer
// range — e.g. `x==1 && x==2` or `x<0 && x>10`. This catches mutually
// exclusive comparisons on one variable, which the same-atom check (a guard
// and its negation) and simplify() both miss.
//
// Sound by construction: an atom only counts when it is exactly
// `var <rel> int-const` (after peeling negations and normalising operand
// order), and bounds are tracked over unbounded integers, so the admissible
// set is over-approximated and a satisfiable conjunction is never reported
// unsat. Like the same-atom check it treats a guard as a stable value across
// the prefix window, so a variable reassigned between two branches is not
// specially handled here.
static bool
kpath_atoms_comparison_unsat(const std::vector<std::pair<expr2tc, bool>> &atoms)
{
  enum relt
  {
    R_EQ,
    R_NE,
    R_LT,
    R_GT,
    R_LE,
    R_GE
  };

  // Normalise `g` to (symbol-name, rel, constant), folding Boolean
  // negations into `pol`. Returns false unless `g` is a comparison between
  // a scalar symbol and an integer constant (either operand order).
  auto normalise =
    [](expr2tc g, bool pol, irep_idt &var, relt &rel, BigInt &c) -> bool {
    while (is_not2t(g))
    {
      pol = !pol;
      g = to_not2t(g).value;
    }

    relt base;
    expr2tc s1, s2;
    if (is_equality2t(g))
    {
      base = R_EQ;
      s1 = to_equality2t(g).side_1;
      s2 = to_equality2t(g).side_2;
    }
    else if (is_notequal2t(g))
    {
      base = R_NE;
      s1 = to_notequal2t(g).side_1;
      s2 = to_notequal2t(g).side_2;
    }
    else if (is_lessthan2t(g))
    {
      base = R_LT;
      s1 = to_lessthan2t(g).side_1;
      s2 = to_lessthan2t(g).side_2;
    }
    else if (is_greaterthan2t(g))
    {
      base = R_GT;
      s1 = to_greaterthan2t(g).side_1;
      s2 = to_greaterthan2t(g).side_2;
    }
    else if (is_lessthanequal2t(g))
    {
      base = R_LE;
      s1 = to_lessthanequal2t(g).side_1;
      s2 = to_lessthanequal2t(g).side_2;
    }
    else if (is_greaterthanequal2t(g))
    {
      base = R_GE;
      s1 = to_greaterthanequal2t(g).side_1;
      s2 = to_greaterthanequal2t(g).side_2;
    }
    else
      return false;

    // Require one symbol and one integer-constant operand; put the symbol
    // on the left, mirroring the relation if the operands were swapped.
    bool swapped = false;
    if (is_constant_int2t(s1) && is_symbol2t(s2))
    {
      std::swap(s1, s2);
      swapped = true;
    }
    else if (!(is_symbol2t(s1) && is_constant_int2t(s2)))
      return false;

    var = to_symbol2t(s1).get_symbol_name();
    c = to_constant_int2t(s2).value;

    // Swapping operands mirrors the relation (c < x  <=>  x > c).
    if (swapped)
    {
      switch (base)
      {
      case R_LT:
        base = R_GT;
        break;
      case R_GT:
        base = R_LT;
        break;
      case R_LE:
        base = R_GE;
        break;
      case R_GE:
        base = R_LE;
        break;
      default:
        // EQ / NE are symmetric
        break;
      }
    }

    // Negative polarity takes the complement relation.
    if (!pol)
    {
      switch (base)
      {
      case R_EQ:
        base = R_NE;
        break;
      case R_NE:
        base = R_EQ;
        break;
      case R_LT:
        base = R_GE;
        break;
      case R_GE:
        base = R_LT;
        break;
      case R_GT:
        base = R_LE;
        break;
      case R_LE:
        base = R_GT;
        break;
      }
    }

    rel = base;
    return true;
  };

  struct boundst
  {
    bool has_lo = false, has_hi = false;
    BigInt lo, hi;
    std::set<BigInt> excluded;
  };
  std::map<irep_idt, boundst> vars;

  auto raise_lo = [](boundst &b, const BigInt &v) {
    if (!b.has_lo || v > b.lo)
    {
      b.lo = v;
      b.has_lo = true;
    }
  };
  auto lower_hi = [](boundst &b, const BigInt &v) {
    if (!b.has_hi || v < b.hi)
    {
      b.hi = v;
      b.has_hi = true;
    }
  };

  for (const auto &[g, pol] : atoms)
  {
    irep_idt var;
    relt rel;
    BigInt c;
    if (!normalise(g, pol, var, rel, c))
      continue;

    boundst &b = vars[var];
    switch (rel)
    {
    case R_EQ:
      raise_lo(b, c);
      lower_hi(b, c);
      break;
    case R_NE:
      b.excluded.insert(c);
      break;
    case R_LT:
      lower_hi(b, c - 1);
      break;
    case R_LE:
      lower_hi(b, c);
      break;
    case R_GT:
      raise_lo(b, c + 1);
      break;
    case R_GE:
      raise_lo(b, c);
      break;
    }
  }

  for (const auto &[name, b] : vars)
  {
    (void)name;
    if (b.has_lo && b.has_hi)
    {
      if (b.lo > b.hi)
        // empty integer range, e.g. x<0 && x>10
        return true;
      // Single admissible point that is also excluded, e.g. x==1 && x!=1.
      if (b.lo == b.hi && b.excluded.count(b.lo))
        return true;
    }
  }
  return false;
}

/*
k-path coverage (Phase 1 — see GitHub issue #4325).

For each branching `IF g GOTO L`, emit one coverage goal per combination of
the last (n-1) prior branch directions × the two outcomes of the current
branch. Each goal is `assert(!witness)` where `witness = d_1 ∧ … ∧ d_k`
with each d_i either a prior branch guard or its negation; multi_property
marks a goal as reached when the assertion is falsifiable, i.e. when the
corresponding path is feasible. This mirrors the existing branch_coverage
inversion convention.

Bounded by the textual order of branches within a function (cheap and
deterministic). Joins make this an *over-approximation* of true path
coverage — some witnesses may be infeasible and stay uncovered, which is
correct under the spanning-set scoring proposed in #4325.

Goal count per branch: 2^min(prefix_size+1, n). Capped per function by
`k_path_max_goals`; on overflow the instrumentation aborts with an
actionable error rather than silently truncating (decision locked in #4325).
*/
void goto_coveraget::k_path_coverage()
{
  log_progress("Adding k-path coverage assertions (n={})...", k_path_n);
  total_kpath = 0;
  total_kpath_spanning = 0;
  k_path_spanning_redundant.clear();
  k_path_spanning_sett spanning;

  // Defense-in-depth: parseoptions rejects N==0 and N>30 at the CLI, but
  // re-check here in case the method is invoked via another code path.
  // 30 keeps `1 << pdepth` well below the size_t shift limit and below
  // any reasonable goal cap.
  static constexpr size_t K_PATH_N_MAX = 30;
  if (k_path_n == 0 || k_path_n > K_PATH_N_MAX)
  {
    log_error(
      "--k-path-coverage requires 1 <= N <= {} (got {})",
      K_PATH_N_MAX,
      k_path_n);
    abort();
  }

  std::unordered_set<std::string> location_pool = {};
  location_pool.insert(get_filename_from_path(filename));
  for (auto const &inc : config.ansi_c.include_files)
    location_pool.insert(get_filename_from_path(inc));

  Forall_goto_functions (f_it, goto_functions)
  {
    if (!f_it->second.body_available || f_it->first == "__ESBMC_main")
      continue;

    goto_programt &goto_program = f_it->second.body;
    if (filter(f_it->first, goto_program))
      continue;

    // Sliding window of the last (n-1) prior branch guards in textual order.
    // Reset per function: each function is its own k-path scope (#4325).
    std::deque<expr2tc> prefix;
    size_t function_goals = 0;

    Forall_goto_program_instructions (it, goto_program)
    {
      std::string cur_filename =
        get_filename_from_path(it->location.file().as_string());
      if (location_pool.count(cur_filename) == 0)
        continue;

      if (it->location.property().as_string() == "skipped")
        continue;

      // Mirror branch_coverage: neutralise existing assertions so they don't
      // confuse multi_property_check.
      if (
        it->is_assert() &&
        it->location.property().as_string() != "replaced assertion" &&
        it->location.property().as_string() != "instrumented assertion")
      {
        if (cov_assume_asserts)
          replace_assert_to_assume(it);
        else
          replace_assert_to_guard(gen_true_expr(), it, false);
        continue;
      }

      // Conditional forward branch. Backward unconditional gotos (loop
      // back-edges) carry guard=true and are skipped here; iteration
      // semantics are picked up later by ESBMC's --unwind unrolling.
      if (it->is_goto() && !is_true(it->guard))
      {
        if (it->is_target())
          target_num = it->target_number;

        const expr2tc current_guard = it->guard;
        // pdepth is bounded by k_path_n - 1 <= K_PATH_N_MAX - 1 = 29
        // (enforced above), so the shift below cannot overflow. Assert as
        // a tripwire — silent overflow would be unsound.
        const size_t pdepth = std::min(prefix.size(), k_path_n - 1);
        assert(pdepth < 30 && "pdepth bounded by parseoptions cap");
        const size_t pcombos = size_t(1) << pdepth;
        const size_t branch_goals = 2 * pcombos;

        if (
          branch_goals > k_path_max_goals ||
          function_goals > k_path_max_goals - branch_goals)
        {
          log_error(
            "k-path coverage: per-function goal count would exceed "
            "--k-path-max-goals={} in '{}'. Lower --k-path-coverage=N "
            "(currently {}) or raise --k-path-max-goals.",
            k_path_max_goals,
            id2string(f_it->first),
            k_path_n);
          abort();
        }

        // The deque is trimmed to ≤ (n-1) entries at the bottom of every
        // branch iteration, so its current contents are exactly the active
        // prefix.
        std::vector<expr2tc> active(prefix.begin(), prefix.end());

        for (size_t mask = 0; mask < pcombos; ++mask)
        {
          // Build the prefix witness for this direction mask, while
          // tracking (stored-guard, polarity) pairs so we can drop mask
          // combinations that are unsat by construction.
          //
          // ESBMC's `simplify` recognises 2-term `p ∧ ¬p` but does not
          // fold chained forms like `p ∧ q ∧ ¬p` to FALSE — it would
          // instrument a tautological `assert(¬(p ∧ q ∧ ¬p))` that can
          // never be falsified, permanently inflating the denominator.
          // Catching this at construction time is sound (we only drop
          // witnesses we can prove unsat by syntactic structure) and
          // preserves the single-term behaviour of the simplifier.
          //
          // Phase-1 limitation: this only catches *syntactic* same-atom
          // contradictions (same stored guard with opposing polarities).
          // Semantically contradictory pairs across different stored
          // expressions — e.g. `(x == 1) ∧ (x == 2)` from successive
          // switch-case branches — require comparison-domain reasoning,
          // handled per-goal below by kpath_atoms_comparison_unsat.
          expr2tc pwit;
          std::vector<std::pair<expr2tc, bool>> atoms;
          atoms.reserve(pdepth);
          bool contradictory = false;
          for (size_t i = 0; i < pdepth; ++i)
          {
            const bool pol = (mask & (size_t(1) << i)) != 0;
            for (const auto &[h, p] : atoms)
            {
              if (h == active[i] && p != pol)
              {
                contradictory = true;
                break;
              }
            }
            if (contradictory)
              break;
            atoms.emplace_back(active[i], pol);
            expr2tc d = pol ? active[i] : gen_not_expr(active[i]);
            pwit = is_nil_expr(pwit) ? d : gen_and_expr(pwit, d);
          }
          if (contradictory)
            continue;

          // Emit one goal per current direction. Skip the direction if
          // it would contradict an atom already in the prefix.
          const expr2tc current_neg = gen_not_expr(current_guard);
          for (size_t cd = 0; cd < 2; ++cd)
          {
            const bool cdir_pol = (cd == 0);
            bool cdir_conflict = false;
            for (const auto &[h, p] : atoms)
            {
              if (h == current_guard && p != cdir_pol)
              {
                cdir_conflict = true;
                break;
              }
            }
            if (cdir_conflict)
              continue;

            const expr2tc &cdir = cdir_pol ? current_guard : current_neg;
            expr2tc full = is_nil_expr(pwit) ? cdir : gen_and_expr(pwit, cdir);
            simplify(full);

            if (is_false(full))
              continue;
            if (is_true(full))
              continue;

            if (expr_depth(full, k_path_witness_depth) > k_path_witness_depth)
            {
              // Phase 1: drop witnesses past the depth cap. The hashed
              // ghost-flag fallback for deep prefixes is Phase 2 (#4325).
              continue;
            }

            // Drop goals whose conjunction pins a variable to an empty
            // integer range (e.g. x==1 && x==2). simplify() does not do this
            // cross-term reasoning, so otherwise the tautological
            // assert(!witness) can never be falsified and permanently
            // inflates the spanning denominator. Built after the cheaper
            // checks above so goals they skip don't pay for the vector.
            std::vector<std::pair<expr2tc, bool>> goal_atoms = atoms;
            goal_atoms.emplace_back(current_guard, cdir_pol);
            if (kpath_atoms_comparison_unsat(goal_atoms))
              continue;

            expr2tc neg_full = gen_not_expr(full);
            simplify(neg_full);

            std::string idf = from_expr(ns, "", full);
            insert_assert(goto_program, it, neg_full, idf);

            // Record the goal's full atom multiset (prefix + current
            // direction) so the spanning-set analysis can drop subsumed
            // emissions from the coverage denominator.
            spanning.add_goal(
              std::move(goal_atoms), idf, it->location.as_string());

            ++function_goals;
          }
        }

        prefix.push_back(current_guard);
        if (prefix.size() > k_path_n - 1)
          prefix.pop_front();
      }
    }
  }

  total_kpath = get_total_instrument();
  all_claims = get_total_cond_assert();

  // Soundness invariant: each insert_assert call above paired with
  // exactly one spanning.add_goal call, so the number of goals tracked
  // in the spanning analysis must equal the number of instrumented
  // assertions counted in the goto programs. A divergence means the
  // emission path diverged from the spanning bookkeeping (e.g. a future
  // edit added an insert_assert without the matching add_goal, or vice
  // versa) and the spanning-set denominator would be silently wrong.
  // ESBMC is a verifier — we abort rather than report an unsound
  // coverage percentage.
  if (spanning.total() != static_cast<size_t>(total_kpath))
  {
    log_error(
      "k-path coverage: internal invariant violated — spanning.total()={} "
      "but get_total_instrument()={}. Each instrumented assertion must "
      "have a matching spanning.add_goal entry. Aborting rather than "
      "report an unsound coverage percentage.",
      spanning.total(),
      total_kpath);
    abort();
  }

  // Compute the spanning-set after every goal has been collected. The
  // resulting size is the Phase-2 denominator; redundant_claims feeds the
  // JSON `feasibility` field.
  //
  // Secondary invariant: the simplifier never collapses two semantically
  // distinct witnesses to the same idf string, so spanning_size_ is
  // bounded above by all_claims.size() + |redundant|, which is what
  // allows the bmc.cpp coverage cap to make sense. Any future change
  // that reuses an idf across distinct witnesses or alters from_expr()
  // formatting must preserve this 1:1 mapping or the percentage will
  // silently deflate.
  spanning.finalize();
  total_kpath_spanning = spanning.spanning_size();
  for (const auto &claim : all_claims)
    if (spanning.is_redundant(claim.first, claim.second))
      k_path_spanning_redundant.insert(claim);

  goto_functions.update();
}
void goto_coveraget::insert_assert(
  goto_programt &goto_program,
  goto_programt::targett &it,
  const expr2tc &guard)
{
  insert_assert(goto_program, it, guard, from_expr(ns, "", guard));
}

/*
  convert
    1: DECL x   <--- it
    ASSIGN X 1
  to
    1: ASSERT(guard);
    DECL x      <--- it
    ASSIGN X 1
*/
void goto_coveraget::insert_assert(
  goto_programt &goto_program,
  goto_programt::targett &it,
  const expr2tc &guard,
  const std::string &idf)
{
  goto_programt::instructiont instruction;
  instruction.make_assertion(guard);
  instruction.location = it->location;
  instruction.function = it->function;
  instruction.location.property("instrumented assertion");
  instruction.location.comment(idf);
  instruction.location.user_provided(true);
  goto_program.insert_swap(it++, instruction);
  it--;
}

int goto_coveraget::get_total_instrument() const
{
  int total_instrument = 0;
  forall_goto_functions (f_it, goto_functions)
    if (f_it->second.body_available && f_it->first != "__ESBMC_main")
    {
      const goto_programt &goto_program = f_it->second.body;
      if (filter(f_it->first, goto_program))
        continue;

      forall_goto_program_instructions (it, goto_program)
      {
        if (
          it->is_assert() &&
          it->location.property().as_string() == "instrumented assertion" &&
          it->location.user_provided() == true)
        {
          total_instrument++;
        }
      }
    }
  return total_instrument;
}

// Count the total assertion instances in goto level via goto-unwind api
// run the algorithm on the copy of the original goto program
int goto_coveraget::get_total_assert_instance() const
{
  // 1. execute goto unwind
  bounded_loop_unroller unwind_loops;
  unwind_loops.run(goto_functions);
  // 2. calculate the number of assertion instance
  return get_total_instrument();
}

std::set<std::pair<std::string, std::string>>
goto_coveraget::get_total_cond_assert() const
{
  std::set<std::pair<std::string, std::string>> total_cond_assert = {};
  // Rebuilt in lockstep with the returned claim set: every call site assigns
  // it to all_claims, which report_dead_code indexes this map by.
  claim_negation.clear();
  forall_goto_functions (f_it, goto_functions)
  {
    if (f_it->second.body_available && f_it->first != "__ESBMC_main")
    {
      const goto_programt &goto_program = f_it->second.body;
      if (filter(f_it->first, goto_program))
        continue;

      forall_goto_program_instructions (it, goto_program)
      {
        if (
          it->is_assert() &&
          it->location.property().as_string() == "instrumented assertion" &&
          it->location.user_provided() == true)
        {
          std::pair<std::string, std::string> claim_pair = std::make_pair(
            it->location.comment().as_string(), it->location.as_string());
          total_cond_assert.insert(claim_pair);
          claim_negation[claim_pair] = from_expr(ns, "", dead_guard(it->guard));
        }
      }
    }
  }
  return total_cond_assert;
}

/*
  Condition Coverage: fault injection
  1. find condition statements, this includes the converted for_loop/while
  2. insert assertion instances before that statement.
  e.g.
    if (a >1)
  =>
    assert(!(a>1))
    assert(a>1)
    if(a>1)
  then run multi-property
*/
void goto_coveraget::condition_coverage()
{
  // we need to skip the conditions within the built-in library
  // while keeping the file manually included by user
  // this filter, however, is unsound.. E.g. if the src filename is the same as
  // the builtin library name
  total_cond = {{}};

  std::unordered_set<std::string> location_pool = {};
  // cmdline.arg[0]
  location_pool.insert(get_filename_from_path(filename));
  for (auto const &inc : config.ansi_c.include_files)
    location_pool.insert(get_filename_from_path(inc));

  Forall_goto_functions (f_it, goto_functions)
    if (f_it->second.body_available && f_it->first != "__ESBMC_main")
    {
      goto_programt &goto_program = f_it->second.body;
      if (filter(f_it->first, goto_program))
        continue;

      Forall_goto_program_instructions (it, goto_program)
      {
        std::string cur_filename =
          get_filename_from_path(it->location.file().as_string());
        if (location_pool.count(cur_filename) == 0)
          continue;

        if (it->location.property().as_string() == "skipped")
          // this stands for the auxiliary condition/branch we added.
          continue;

        /*
          Places that could contains condition
          1. GOTO:          if (x == 1);
          2. ASSIGN:        int x = y && z;
          3. ASSERT
          4. ASSUME
          5. FUNCTION_CALL  test((signed int)(x != y));
          6. RETURN         return x && y;
          7. Other          1?2?3:4
          The issue is that, the side-effects have been removed
          thus the condition might have been split or modified.

          For assert, assume and goto, we know it contains GUARD
          For others, we need to convert the code back to expr and
          check there operands.
        */

        // Skip ASSUME instructions: __VERIFIER_assume / __ESBMC_assume
        // express path constraints, not program logic, so their guards
        // must not contribute to condition-coverage claims (issue #4291).
        if (it->is_assume())
          continue;

        // The inductive step's havoc block is not program logic.
        if (it->inductive_step_instruction)
          continue;

        // Skip the uncaught-exception and exception-specification checks that
        // remove_exceptions synthesizes: they are ESBMC's properties, not the
        // program's conditions, and a library model that may throw would add
        // them to every caller (#9418).
        if (it->is_assert() && it->location.property() == "exception")
          continue;

        // e.g. assert(a == 1);
        if (
          it->is_assert() &&
          it->location.property().as_string() != "replaced assertion")
        {
          if (!is_nil_expr(it->guard))
          {
            expr2tc guard = handle_single_guard(it->guard, true);
            gen_cond_cov_assert(guard, expr2tc(), goto_program, it);
            // after adding the instrumentation, we neutralize the original
            // assert
            if (cov_assume_asserts)
              replace_assert_to_assume(it);
            else
              replace_assert_to_guard(gen_true_expr(), it, false);
          }
        }

        // e.g. IF !(a > 1) THEN GOTO 3
        else if (it->is_goto() && !is_true(it->guard))
        {
          // e.g.
          //    GOTO 2;
          //    2: IF(...);
          if (it->is_target())
            target_num = it->target_number;

          // preprocessing: if(true) ==> if(true == true)
          expr2tc guard = handle_single_guard(it->guard, true);
          gen_cond_cov_assert(guard, expr2tc(), goto_program, it);
        }

        // e.g. bool x = (a>b);
        else if (it->is_assign())
        {
          const expr2tc &rhs = to_code_assign2t(it->code).source;
          if (!is_nil_expr(rhs))
            handle_operands_guard(rhs, goto_program, it);
        }

        // a>b;
        else if (it->is_other())
        {
          if (is_code_expression2t(it->code))
          {
            const expr2tc &other = to_code_expression2t(it->code).operand;
            if (!is_nil_expr(other))
              handle_operands_guard(other, goto_program, it);
          }
        }

        // e.g. RETURN a>b;
        else if (it->is_return())
        {
          const expr2tc &ret = to_code_return2t(it->code).operand;
          if (!is_nil_expr(ret))
            handle_operands_guard(ret, goto_program, it);
        }

        // e.g. func(a>b);
        else if (it->is_function_call())
        {
          for (const expr2tc &op : to_code_function_call2t(it->code).operands)
            if (!is_nil_expr(op))
              handle_operands_guard(op, goto_program, it);
        }

        // reset target number
        target_num = -1;
      }
    }

  total_cond = get_total_cond_assert();
  all_claims = total_cond;

  // recalculate line number/ target number
  goto_functions.update();
}

/*
  algo:
  if(b==0 && c > 90)
  => assert(b==0)
  => assert(!(b==0));
  => assert(!(b==0 && c>90))
  => assert(!(b==0 && !(c>90)))

  if(b==0 || c > 90)
  => assert(b==0)
  => assert((b==0));
  => assert(!(!b==0 && c>90))
  => assert(!(!(b==0) && !(c>90)))
*/
/// Recurse into all sub-expressions of @p ptr, calling
/// gen_cond_cov_assert on each.
void goto_coveraget::gen_cond_cov_assert(
  const expr2tc &ptr,
  const expr2tc &pre_cond,
  goto_programt &goto_program,
  goto_programt::instructiont::targett &it)
{
  if (is_nil_expr(ptr))
    return;
  const std::size_t n = ptr->get_num_sub_exprs();
  if (n == 0)
    return; // atom

  auto recurse_all = [&]() {
    for (std::size_t i = 0; i < n; ++i)
      gen_cond_cov_assert(*ptr->get_sub_expr(i), pre_cond, goto_program, it);
  };

  if (n == 1)
  {
    // (a!=0)++, !a, -a, (_Bool)(int)a
    recurse_all();
  }
  else if (n == 2)
  {
    if (is_comparison_expr(ptr))
    {
      recurse_all();
      add_cond_cov_assert(ptr, pre_cond, goto_program, it);
    }
    else if (is_and2t(ptr))
    {
      const expr2tc &lhs = *ptr->get_sub_expr(0);
      const expr2tc &rhs = *ptr->get_sub_expr(1);
      gen_cond_cov_assert(lhs, pre_cond, goto_program, it);

      // update pre-condition: pre_cond && lhs
      expr2tc new_pre =
        is_nil_expr(pre_cond) ? lhs : gen_and_expr(pre_cond, lhs);
      gen_cond_cov_assert(rhs, new_pre, goto_program, it);
    }
    else if (is_or2t(ptr))
    {
      const expr2tc &lhs = *ptr->get_sub_expr(0);
      const expr2tc &rhs = *ptr->get_sub_expr(1);
      gen_cond_cov_assert(lhs, pre_cond, goto_program, it);

      // update pre-condition: !(pre_cond && lhs)
      expr2tc new_pre =
        is_nil_expr(pre_cond) ? lhs : gen_and_expr(pre_cond, lhs);
      new_pre = gen_not_expr(new_pre);
      gen_cond_cov_assert(rhs, new_pre, goto_program, it);
    }
    else
    {
      // a+=b; a>>(b!=0);
      recurse_all();
    }
  }
  else if (n == 3)
  {
    // ternary if
    const expr2tc &cond = *ptr->get_sub_expr(0);
    const expr2tc &t_val = *ptr->get_sub_expr(1);
    const expr2tc &f_val = *ptr->get_sub_expr(2);

    gen_cond_cov_assert(cond, pre_cond, goto_program, it);

    // update pre-condition: pre_cond && cond
    expr2tc pre_cond_1 =
      is_nil_expr(pre_cond) ? cond : gen_and_expr(pre_cond, cond);
    gen_cond_cov_assert(t_val, pre_cond_1, goto_program, it);

    // update pre-condition: pre_cond && !cond
    expr2tc not_cond = gen_not_expr(cond);
    expr2tc pre_cond_2 =
      is_nil_expr(pre_cond) ? not_cond : gen_and_expr(pre_cond, not_cond);
    gen_cond_cov_assert(f_val, pre_cond_2, goto_program, it);
  }
  else
  {
    log_error("unexpected operand size");
    abort();
  }
}

void goto_coveraget::add_cond_cov_assert(
  const expr2tc &expr,
  const expr2tc &pre_cond,
  goto_programt &goto_program,
  goto_programt::instructiont::targett &it)
{
  expr2tc cond = is_nil_expr(pre_cond) ? expr : gen_and_expr(pre_cond, expr);

  // e.g. assert(!(a==1));  // a==1
  // the idf is used as the claim_msg
  // note that it's different from the actual guard.
  std::string idf = from_expr(ns, "", expr);
  expr2tc guard = gen_not_expr(cond);
  insert_assert(goto_program, it, guard, idf);

  // reversal
  expr2tc not_expr = gen_not_expr(expr);
  cond = is_nil_expr(pre_cond) ? not_expr : gen_and_expr(pre_cond, not_expr);
  idf = from_expr(ns, "", not_expr);
  guard = gen_not_expr(cond);
  insert_assert(goto_program, it, guard, idf);
}

expr2tc goto_coveraget::gen_not_eq_expr(const expr2tc &lhs, const expr2tc &rhs)
{
  expr2tc _lhs = (lhs->type == rhs->type) ? lhs : typecast2tc(rhs->type, lhs);
  return notequal2tc(_lhs, rhs);
}

expr2tc goto_coveraget::gen_and_expr(const expr2tc &lhs, const expr2tc &rhs)
{
  type2tc bt = get_bool_type();
  expr2tc _lhs = is_bool_type(lhs->type) ? lhs : typecast2tc(bt, lhs);
  expr2tc _rhs = is_bool_type(rhs->type) ? rhs : typecast2tc(bt, rhs);
  return and2tc(_lhs, _rhs);
}

// The direction a probe `assert(guard)` that is never violated proves dead.
// A k-path probe's guard is a simplified negation, `!a || !b` for the goal
// `a && b`, which a bare not2t would print as `!(!a || !b)` (#7302).
expr2tc goto_coveraget::dead_guard(const expr2tc &guard) const
{
  if (is_not2t(guard))
    return to_not2t(guard).value;
  expr2tc dead = not2tc(guard);
  simplify(dead);
  return dead;
}

expr2tc goto_coveraget::gen_not_expr(const expr2tc &guard) const
{
  if (is_not2t(guard))
    return to_not2t(guard).value;
  return not2tc(guard);
}

/*
  This function convert single guard to a non_equal_to_false expression
  e.g. if(true) ==> if(true!=false)
  rule:
  1. No-op: Do nothing. This means it's a symbol or constant
  2. Binary OP: for boolean expreession, e.g. a>b, a==b, do nothing
  3. Binary OP: for and/or expresson, add on both side, if possible. Do not add
  if it's already a binary boolean expression in 2. e.g. if(x==1 && a++) =>
  if(x==1 && a++ !=0)
  4. Others: for any other expresison, including unary, binary and teranry,
  traverse its op with handle_single_guard recursivly. convert it to not equal
  in the top level only. e.g. if((bool)a+b+c) => if((bool)(a+b+c)!=0) typecast
  <--- add not equal here
    - +
      - a
      - +
        - b
        - c
  e.g. if(a) => if(a!=0); if(true) => if(true != 0); if(a?b:c:d) =>
  if((a?b:c:d)!=0) if(a==b) => if(a==b); if(a&&b) => if(a != 0 && b!=0 )
*/
/// Recursively maps each operand of @p expr through handle_single_guard
/// (with the supplied @p sub_top_level), in place. Foreach_operand detaches
/// the irep_container before mutating, so this is safe even when @p expr
/// shares storage with its caller.
static void replace_operands(
  expr2tc &expr,
  bool sub_top_level,
  const std::function<expr2tc(const expr2tc &, bool)> &recurse)
{
  expr->Foreach_operand([&](expr2tc &op) { op = recurse(op, sub_top_level); });
}

expr2tc goto_coveraget::handle_single_guard(
  const expr2tc &expr,
  bool top_level /* = true */)
{
  if (is_nil_expr(expr))
    return expr;
  const std::size_t n = expr->get_num_sub_exprs();
  auto recurse = [this](const expr2tc &e, bool tl) {
    return handle_single_guard(e, tl);
  };

  // --- Rule 1: Atomic expressions ---
  // If the expression has no operands (a symbol or constant),
  // then if it's Boolean and we're at the outer guard, wrap it with
  // "!= false".
  if (n == 0)
  {
    if (top_level && is_bool_type(expr->type))
      return gen_not_eq_expr(expr, gen_false_expr());
    return expr;
  }

  // --- Special-case for "not" nodes ---
  // For a "not" operator, process its operand with top_level = true so that
  // even nested atomic expressions (like x in !(!(x))) get wrapped.
  if (is_not2t(expr))
  {
    expr2tc result = expr;
    replace_operands(result, /*sub_top_level=*/true, recurse);
    return result;
  }

  // --- Special-case for typecasts to bool ---
  // If we have (bool)(X) and X is not already a recognized guard
  // (comparison or logical AND/OR), unwrap the typecast and wrap X.
  if (is_typecast2t(expr) && is_bool_type(expr->type))
  {
    expr2tc inner = handle_single_guard(to_typecast2t(expr).from, top_level);
    if (!(is_comparison_expr(inner) || is_and2t(inner) || is_or2t(inner)))
      return gen_not_eq_expr(inner, gen_false_expr());
    return inner;
  }

  // --- Process Binary Operators (exactly 2 operands) ---
  if (n == 2)
  {
    expr2tc result = expr;
    if (is_and2t(expr) || is_or2t(expr))
    {
      // Process each operand as an independent guard (top_level = true).
      replace_operands(result, /*sub_top_level=*/true, recurse);
      return result;
    }
    if (is_comparison_expr(expr))
    {
      replace_operands(result, /*sub_top_level=*/false, recurse);
      return result;
    }
    // Other binary operators (e.g. arithmetic '+').
    replace_operands(result, /*sub_top_level=*/false, recurse);
    if (top_level)
      return gen_not_eq_expr(result, gen_false_expr());
    return result;
  }

  // --- Process Non-Binary Operators (Unary, Ternary, etc.) ---
  expr2tc result = expr;
  replace_operands(result, /*sub_top_level=*/false, recurse);

  // For any other expression producing a Boolean value, if at the outer
  // guard (top_level true) and its kind is not among our no-wrap set, then
  // wrap it with "!= false". This catches cases like member accesses.
  if (
    top_level && is_bool_type(result->type) && !is_and2t(result) &&
    !is_or2t(result) && !is_not2t(result) && !is_comparison_expr(result))
    return gen_not_eq_expr(result, gen_false_expr());
  return result;
}

/*
  add condition instrumentation for OTHER, ASSIGN, FUNCTION_CALL..
  whose operands might contain conditions
  we handle guards for each boolean sub-operand.
*/
void goto_coveraget::handle_operands_guard(
  const expr2tc &expr,
  goto_programt &goto_program,
  goto_programt::instructiont::targett &it)
{
  if (is_nil_expr(expr))
    return;
  const std::size_t n = expr->get_num_sub_exprs();
  if (n == 0)
    return;

  expr2tc pre_cond; // nil

  if (n == 1)
  {
    // e.g. RETURN ++(x&&y);
    handle_operands_guard(*expr->get_sub_expr(0), goto_program, it);
  }
  else if (n == 2)
  {
    expr2tc target = expr;
    if (is_and2t(expr) || is_or2t(expr))
    {
      // we do not need to add a !=false at top level
      // e.g. return x?1:0 != return (x?1:0)!=false
      target->Foreach_operand(
        [this](expr2tc &op) { op = handle_single_guard(op, false); });
    }
    gen_cond_cov_assert(target, pre_cond, goto_program, it);
  }
  else
  {
    // this could only be ternary boolean
    expr2tc rewrapped = handle_single_guard(expr, false);
    gen_cond_cov_assert(rewrapped, pre_cond, goto_program, it);
  }
}

// set the target function from "--function"
void goto_coveraget::set_target(const std::string &_tgt)
{
  target_function = _tgt;
}

// check if it's the target function
bool goto_coveraget::is_target_func(
  const irep_idt &f,
  const std::string &tgt_name) const
{
  const symbolt *sym = ns.lookup(f);
  if (sym == nullptr)
  {
    log_error("Cannot find target function");
    abort();
  }

  exprt symbol = symbol_expr(*ns.lookup(f));
  std::string sym_name = symbol.name().as_string();
  if (sym_name == tgt_name)
    return true;

  // For Solidity: modifier expansion renames functions from "func" to
  // "func_modifierName". Support prefix matching so that --function func
  // matches func_modifierName.
  if (
    config.language.lid == language_idt::SOLIDITY &&
    sym_name.size() > tgt_name.size() &&
    sym_name.substr(0, tgt_name.size()) == tgt_name &&
    sym_name[tgt_name.size()] == '_')
    return true;

  return false;
}

// Parse the --negating-property spec "[contract:]function[:line]".
//   1 token  -> function
//   2 tokens -> last all-digits: function:line ; else contract:function
//   3 tokens -> contract:function:line
// A malformed spec (>3 tokens or empty function) degrades to treating the
// whole string as the function name (backward compatible). `line` stays
// empty when no line is given; it is kept as a string so it can be compared
// directly against the instruction location, with no integer parsing.
static void parse_negate_spec(
  const std::string &spec,
  std::string &contract,
  std::string &fname,
  std::string &line)
{
  contract.clear();
  line.clear();

  auto all_digits = [](const std::string &s) {
    return !s.empty() && s.find_first_not_of("0123456789") == std::string::npos;
  };

  std::vector<std::string> tok;
  size_t start = 0;
  for (size_t pos = spec.find(':'); pos != std::string::npos;
       pos = spec.find(':', start))
  {
    tok.push_back(spec.substr(start, pos - start));
    start = pos + 1;
  }
  tok.push_back(spec.substr(start));

  if (tok.size() == 1)
    fname = tok[0];
  else if (tok.size() == 2)
  {
    if (all_digits(tok[1]))
    {
      fname = tok[0];
      line = tok[1];
    }
    else
    {
      contract = tok[0];
      fname = tok[1];
    }
  }
  else if (tok.size() == 3)
  {
    contract = tok[0];
    fname = tok[1];
    if (all_digits(tok[2]))
      line = tok[2];
  }
  else
  {
    log_warning(
      "--negating-property: malformed spec '{}', treating it as a plain "
      "function name",
      spec);
    fname = spec;
  }

  if (fname.empty())
  {
    log_warning(
      "--negating-property: empty function name in spec '{}', treating it as "
      "a plain function name",
      spec);
    contract.clear();
    line.clear();
    fname = spec;
  }
}

// Extract the contract name from a Solidity mangled id of the form
// "sol:@C@<Contract>@F@...". Returns "" for non-contract / non-Solidity ids.
static std::string contract_of(const std::string &mangled_id)
{
  const std::string c_tag = "@C@";
  const std::string f_tag = "@F@";
  size_t cpos = mangled_id.find(c_tag);
  if (cpos == std::string::npos)
    return "";
  cpos += c_tag.size();
  size_t fpos = mangled_id.find(f_tag, cpos);
  if (fpos == std::string::npos || fpos <= cpos)
    return "";
  return mangled_id.substr(cpos, fpos - cpos);
}

// negate the condition inside the assertion
// The idea is that, if the claim is verified safe, and its negated claim is
// also verified safe, then we say this claim is unreachable
void goto_coveraget::negating_asserts(const std::string &tgt_spec)
{
  std::string contract, fname, target_line;
  parse_negate_spec(tgt_spec, contract, fname, target_line);

  std::string old = target_function;
  target_function = fname;

  std::unordered_set<std::string> location_pool = {};
  location_pool.insert(get_filename_from_path(filename));
  for (auto const &inc : config.ansi_c.include_files)
    location_pool.insert(get_filename_from_path(inc));

  // First pass: collect candidate asserts in functions matching the
  // function-name filter (and the optional case-sensitive contract filter),
  // restricted to the user source files.
  std::vector<goto_programt::instructiont::targett> candidates;
  Forall_goto_functions (f_it, goto_functions)
    if (f_it->second.body_available && f_it->first != "__ESBMC_main")
    {
      goto_programt &goto_program = f_it->second.body;
      if (filter(f_it->first, goto_program))
        continue;
      if (!contract.empty() && contract_of(f_it->first.as_string()) != contract)
        continue;

      Forall_goto_program_instructions (it, goto_program)
      {
        std::string cur_filename =
          get_filename_from_path(it->location.file().as_string());
        if (location_pool.count(cur_filename) == 0)
          continue;

        if (it->is_assert())
          candidates.push_back(it);
      }
    }

  // Select the asserts to negate. When a line is given, keep only those on
  // that source line; if none match, silently fall back to whole-function
  // negation (all candidates).
  std::vector<goto_programt::instructiont::targett> matched;
  if (!target_line.empty())
  {
    std::copy_if(
      candidates.begin(),
      candidates.end(),
      std::back_inserter(matched),
      [&target_line](const auto &it) {
        return it->location.get_line().as_string() == target_line;
      });
    if (matched.empty())
    {
      log_debug(
        "coverage",
        "--negating-property: no assert at line {} in '{}', falling back to "
        "whole-function negation",
        target_line,
        fname);
      matched = candidates;
    }
  }
  else
    matched = candidates;

  for (auto &it : matched)
    replace_assert_to_guard(gen_not_expr(it->guard), it, false);

  target_function = old;
}

// A Python function named after a user source file, not after a bundled
// model under the VFS root.
static bool is_user_python_function(const irep_idt &func_name)
{
  const std::string prefix = "py:";
  return has_prefix(func_name, prefix) &&
         !has_prefix(func_name, prefix + file_operations::ESBMC_VFS_ROOT);
}

// return true if this function is skipped
bool goto_coveraget::filter(
  const irep_idt &func_name,
  const goto_programt &goto_program) const
{
  // "--function" mode
  if (target_function != "" && !is_target_func(func_name, target_function))
    return true;

  // Skip the function that is labelled with "__ESBMC_HIDE"
  // Extended to support Python in addition to Solidity
  if (!goto_program.hide)
    return false;
  if (config.language.lid == language_idt::SOLIDITY)
    return true;
  // A function of an imported user module is hidden like a model, but the
  // program's own code is measured (#11176).
  return config.language.lid == language_idt::PYTHON &&
         !is_user_python_function(func_name);
}