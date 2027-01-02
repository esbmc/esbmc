
/*
 * Loop invariant instrumentation pass.
 *
 * Converts __ESBMC_loop_invariant(I) annotations into a three-part inductive
 * invariant check following the standard k-induction schema:
 *
 *   1. Base case    -- ASSERT I before the loop; verifies I holds on entry.
 *
 *   2. Havoc + Assume -- Loop-modified variables are set to nondet values,
 *                        then I is ASSUMEd, modelling an arbitrary iteration.
 *
 *   3. Inductive step -- After one loop body iteration, ASSERT I to verify
 *                        the body preserves the invariant.  ASSUME(false) then
 *                        terminates this symbolic execution path.
 *
 * Function calls inside the invariant (e.g., in_range(x)) require the
 * DECL/FUNCTION_CALL pair to be re-evaluated after the havoc step so that the
 * return value reflects the new nondet values.  extract_and_remove_side_effects
 * moves these instructions into a side_effects block that is re-inserted before
 * each ASSERT/ASSUME.  The Clang frontend avoids losing guard conditions in
 * A && f(x) && B by special-casing __ESBMC_loop_invariant in goto_sideeffects
 * (flatten and, remove_sideeffects per conjunct, rebuild and), so the stored
 * invariant is always the full expression and no short-circuit recovery is
 * needed here.
 *
 * When --loop-frame-rule is enabled, the havoc step is enhanced with:
 *   Snapshot -> Havoc -> FrameRule(Assume unchanged == snapshot) -> Assume
 * invariants This preserves the relationship between modified and unmodified
 * variables.
 */

#include <goto-programs/goto_loop_invariant.h>
#include <goto-programs/frame_enforcer.h>
#include <goto-programs/remove_no_op.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <util/base/i2string.h>
#include <langapi/language_util.h>
#include <util/irep/std_expr.h>
#include <util/config/options.h>
#include <irep2/irep2_utils.h>
#include <util/irep/migrate.h>
#include <algorithm>
#include <functional>
#include <climits>
#include <map>
#include <optional>
#include <unordered_set>

// ---------------------------------------------------------------------------
// Shared helper: extract the loop invariant near a loop head
// ---------------------------------------------------------------------------

/// The base case and inductive step of one invariant carry the same number,
/// so checked_loop_invariants pairs them without reading their guards.
static const irep_idt invariant_claim_key = "#invariant_claim";

/// Reserves @p n consecutive claim numbers and returns the first.
static unsigned reserve_invariant_claims(size_t n)
{
  static unsigned next = 0;
  const unsigned first = next;
  next += n;
  return first;
}

namespace loop_invariant
{
bool is_inert_scan_instruction(goto_programt::const_targett t)
{
  // OTHER also carries `free`, `delete`, `printf` and `asm`, whose effects a
  // caller cannot ignore; a code_expression2t is only an evaluation
  // (symex_other.cpp). glibc spells assert(e) with a leading
  // `(void) sizeof ((e) ? 1 : 0)`, which lands here.
  if (t->type == OTHER)
    return !is_nil_expr(t->code) && is_code_expression2t(t->code);

  return t->is_skip() || t->is_location() || t->is_decl() || t->type == DEAD ||
         t->is_assume();
}
} // namespace loop_invariant

/// True for a name the frontend generated rather than the user: ESBMC spells
/// those with a '$' (e.g. return_value$___ESBMC_forall$N).
static bool is_generated_name(const irep_idt &name)
{
  return id2string(name).contains('$');
}

/// Returns true if the instruction is a compiler-generated DECL, ASSIGN, or
/// FUNCTION_CALL.  These may legitimately appear between consecutive
/// __ESBMC_loop_invariant() calls.  FUNCTION_CALL instructions arise when
/// remove_function_call emits a DECL + FUNCTION_CALL pair for helper functions
/// called inside an invariant.
static bool is_compiler_temp(goto_programt::const_targett t)
{
  if (t->is_decl() && is_code_decl2t(t->code))
    return is_generated_name(to_code_decl2t(t->code).value);

  if (t->is_assign() && is_code_assign2t(t->code))
  {
    const expr2tc &target = to_code_assign2t(t->code).target;
    return is_symbol2t(target) &&
           is_generated_name(to_symbol2t(target).thename);
  }

  if (t->is_function_call() && is_code_function_call2t(t->code))
  {
    const expr2tc &ret = to_code_function_call2t(t->code).ret;
    return !is_nil_expr(ret) && is_symbol2t(ret) &&
           is_generated_name(to_symbol2t(ret).thename);
  }

  return false;
}

/// Whether a tool, not the user, emitted this invariant, which it places
/// immediately before its own loop head.
static bool is_tool_placed_invariant(const goto_programt::instructiont &i)
{
  return i.invariant_owner !=
         goto_programt::instructiont::invariant_ownert::user;
}

/// Hands \p collect each further LOOP_INVARIANT of the loop whose first one
/// \p it is. These arise when the user writes multiple separate
/// __ESBMC_loop_invariant() calls (issue #3936). The only instructions that
/// may appear between consecutive same-loop invariants are compiler-generated
/// temporaries; any real instruction means we have crossed into a different
/// context (e.g. outer-loop body), so we stop immediately. The walk ends at the
/// first other instruction, so it is not bounded by kMaxInvariantSearchBack:
/// the temporaries of a branching invariant (#11033) alone can exceed it.
template <class Collect>
static void collect_same_loop_invariants(
  goto_programt::targett it,
  goto_programt::targett begin,
  Collect &&collect)
{
  std::set<const goto_programt::instructiont *> scanned{&*it};
  while (it != begin)
  {
    --it;
    scanned.insert(&*it);
    if (it->is_loop_invariant())
    {
      collect(*it);
      continue;
    }
    if (is_compiler_temp(it))
      continue;
    // `f() || g()` in an invariant lowers to a branch that stays inside the
    // temporaries it computes (#11033).
    if (
      it->is_goto() && !it->targets.empty() &&
      scanned.contains(&*it->targets.front()))
      continue;
    break; // real instruction — stop clustering
  }
}

/// Whether a jump to \p target reaches \p head over nothing but k-induction's
/// instrumentation of the loops there (#11081).
static bool lands_on_head(
  goto_programt::const_targett target,
  goto_programt::const_targett head,
  const goto_programt::instructionst &body)
{
  while (target != head)
    if (head == body.begin() || !(--head)->inductive_step_instruction)
      return false;
  return true;
}

/// Where the backward search for \p loop's invariant ends: the nearest head
/// of another loop of \p loops before it, or else the start of \p body. What
/// precedes that head annotates the other loop (#13950). A head that only
/// k-induction's instrumentation separates from \p loop's is shared (#11085).
static goto_programt::targett invariant_search_begin(
  goto_programt &body,
  const std::list<loopst> &loops,
  const loopst &loop)
{
  const goto_programt::targett head = loop.get_original_loop_head();
  goto_programt::targett it = head;
  while (it != body.instructions.begin())
  {
    --it;
    if (
      std::any_of(
        loops.begin(),
        loops.end(),
        [&it](const loopst &other) {
          return other.get_original_loop_head() == it;
        }) &&
      !lands_on_head(it, head, body.instructions))
      break;
  }
  return it;
}

/// Walk backwards from @p loop_head (up to kMaxInvariantSearchBack steps) and
/// return the invariant expression(s) for the nearest LOOP_INVARIANT found.
/// Multiple conjuncts are folded into a single and2tc.  Returns an empty
/// vector when no annotated LOOP_INVARIANT is in range. Adds each
/// LOOP_INVARIANT taken to \p used, if given.
static std::vector<expr2tc> extract_invariants_near(
  goto_programt::targett loop_head,
  goto_programt::targett begin,
  std::unordered_set<const goto_programt::instructiont *> *used = nullptr)
{
  std::vector<expr2tc> invariants;

  if (loop_head == begin)
    return invariants;

  goto_programt::targett it = loop_head;
  size_t dist = 0;

  // Fold a LOOP_INVARIANT instruction's expression list into `invariants`.
  // Multiple sub-expressions are combined with &&.
  auto collect = [&](const goto_programt::instructiont &instr) {
    const std::list<expr2tc> lst = instr.get_loop_invariants();
    if (lst.empty())
      return;
    if (used)
      used->insert(&instr);
    auto jt = lst.begin();
    expr2tc combined = *jt;
    for (++jt; jt != lst.end(); ++jt)
      combined = and2tc(combined, *jt);
    invariants.push_back(combined);
  };

  // Phase 1: skip non-invariant instructions (including for-init assignments)
  // until we find the closest LOOP_INVARIANT for this loop.
  // Whether the walk has stepped over an instruction that does real work. A
  // synthesised marker is only ever emitted immediately before its own loop
  // head, so crossing one means this marker belongs to a *different* loop and
  // the proximity window has run past that loop's end. Without this check an
  // affine loop followed by an unrecognised one had the first loop's invariant
  // applied to the second, which was then havoc'd and cut under an invariant
  // saying nothing about its variables -- a spurious failure on a correct
  // program (regression/esbmc/synth_loop_invariant_adjacent).
  bool crossed_real_instruction = false;

  while (it != begin && dist < goto_loop_invariantt::kMaxInvariantSearchBack)
  {
    --it;
    // k-induction instruments this loop ahead of its head (#11081).
    if (it->inductive_step_instruction)
      continue;
    ++dist;

    if (!it->is_loop_invariant())
    {
      if (
        !loop_invariant::is_inert_scan_instruction(it) && !is_compiler_temp(it))
        crossed_real_instruction = true;
      continue;
    }

    const std::list<expr2tc> &inv_list = it->get_loop_invariants();
    if (inv_list.empty())
      continue;

    // A user-written invariant keeps the historical proximity-only behaviour:
    // the frontend may legitimately place it further from the head, and #3936
    // depends on that latitude.
    if (is_tool_placed_invariant(*it) && crossed_real_instruction)
    {
      // Say so rather than drop it silently: the rule leans on the marker
      // sitting immediately before its own head, so if a future pass ever
      // inserts real work there, invariants would start disappearing with no
      // signal at all.
      log_debug(
        "loop-invariant",
        "ignoring a loop invariant that belongs to another loop");
      return invariants;
    }

    collect(*it);
    // Phase 2: the loop's further invariants.
    collect_same_loop_invariants(it, begin, collect);
    break; // done: found the invariant group for this loop
  }

  return invariants;
}

void goto_loop_invariant(
  goto_functionst &goto_functions,
  contextt &context,
  bool use_frame_rule)
{
  Forall_goto_functions (it, goto_functions)
    if (it->second.body_available)
      goto_loop_invariantt(
        it->first, goto_functions, it->second, context, use_frame_rule);

  goto_functions.update();
}

/// __ESBMC_old in an invariant denotes the value on entry to the loop, but
/// symex lowers old_snapshot to the address of its operand, so each copy of the
/// side effects re-read after the havoc or the body sees the current state and
/// `x == __ESBMC_old(x)` holds trivially (issue #7121). Copy each operand once
/// into \p captures, to run ahead of the base case, and point every
/// old_snapshot in \p side_effects at its copy.
static void capture_old_values(
  contextt &context,
  goto_programt &side_effects,
  goto_programt &captures)
{
  static unsigned counter = 0;

  for (auto &instr : side_effects.instructions)
  {
    if (!instr.is_assign())
      continue;
    const code_assign2t &assign = to_code_assign2t(instr.code);
    if (
      !is_sideeffect2t(assign.source) ||
      to_sideeffect2t(assign.source).kind !=
        sideeffect2t::allockind::old_snapshot)
      continue;

    const expr2tc target = assign.target;
    const expr2tc value = to_sideeffect2t(assign.source).operand;

    symbolt symbol;
    symbol.name = "__ESBMC_loop_old_" + std::to_string(counter++);
    symbol.id = symbol.name;
    set_symbol_type(symbol, value->type);
    symbol.lvalue = true;
    const irep_idt id = context.move_symbol_to_context(symbol)->id;
    const expr2tc copy = symbol2tc(value->type, id);

    goto_programt::targett decl = captures.add_instruction(DECL);
    decl->code = code_decl2tc(value->type, id);
    decl->location = instr.location;
    goto_programt::targett init = captures.add_instruction(ASSIGN);
    init->code = code_assign2tc(copy, value);
    init->location = instr.location;

    instr.code = code_assign2tc(
      target, typecast2tc(target->type, address_of2tc(value->type, copy)));
  }
}

/// Warns about each loop invariant the user wrote in \p body that no loop of
/// \p loops takes, such as one inside the loop body: it would otherwise be
/// dropped silently, leaving the loop to the unwinder (#8090).
static void
warn_unattached_invariants(goto_programt &body, const std::list<loopst> &loops)
{
  std::unordered_set<const goto_programt::instructiont *> used;
  for (const loopst &loop : loops)
    extract_invariants_near(
      loop.get_original_loop_head(),
      invariant_search_begin(body, loops, loop),
      &used);
  for (const goto_programt::instructiont &instr : body.instructions)
    if (
      instr.is_loop_invariant() && !is_tool_placed_invariant(instr) &&
      !instr.get_loop_invariants().empty() && !used.contains(&instr))
      log_warning(
        "loop invariant at {} not used: it is not written immediately before "
        "a loop",
        instr.location.as_string());
}

void goto_loop_invariantt::goto_loop_invariant()
{
  warn_unattached_invariants(goto_function.body, function_loops);
  for (auto &function_loop : function_loops)
  {
    // If the loop modifies no variables the havoc step is empty and the
    // inductive check is trivially true.  We still process the loop so that
    // the base-case ASSERT is emitted (it can still catch a wrong invariant).
    // TODO: consider whether an empty modified-vars set warrants a warning.
    if (!absorbed_back_edges.contains(&*function_loop.get_original_loop_exit()))
      convert_loop_with_invariant(function_loop);
  }
}

/// The LOOP_INVARIANT at most kMaxInvariantSearchBack instructions before
/// \p loop_head, not counting k-induction's instrumentation of the loop
/// (#11081), or the instruction where the search stopped.
static goto_programt::targett find_loop_invariant_before(
  goto_programt &body,
  goto_programt::targett loop_head)
{
  goto_programt::targett it = loop_head;
  size_t back_dist = 0;
  while (it != body.instructions.begin() &&
         back_dist < goto_loop_invariantt::kMaxInvariantSearchBack)
  {
    --it;
    if (it->inductive_step_instruction)
      continue;
    ++back_dist;
    if (it->is_loop_invariant())
      break;
  }
  return it;
}

/// Whether a jump from outside \p loop lands inside it past its head. The base
/// case and the havoc sit at the head, so under --loop-invariant-check such an
/// entry runs one concrete iteration to the back edge, where the inductive step
/// cuts it; under --loop-invariant, Branch 2 assumes at the next head an
/// invariant nothing established (#11200). k-induction meets the same shape in
/// collect_entry_jumps.
static bool entered_past_head(const goto_programt &body, const loopst &loop)
{
  const goto_programt::const_targett head = loop.get_original_loop_head();
  std::unordered_set<const goto_programt::instructiont *> in_loop;
  for (goto_programt::const_targett it = head; it != body.instructions.end();
       ++it)
  {
    in_loop.insert(&*it);
    if (it == loop.get_original_loop_exit())
      break;
  }
  // A jump to code that never comes back to the head, such as a return block
  // laid out in the span, runs no iteration.
  std::optional<std::unordered_set<const goto_programt::instructiont *>>
    reaches_head;
  for (const auto &instr : body.instructions)
    if (instr.is_goto() && !in_loop.contains(&instr))
      for (const auto &target : instr.targets)
        if (target != head && in_loop.contains(&*target))
        {
          if (!reaches_head)
            reaches_head = instructions_reaching(body, head);
          if (reaches_head->contains(&*target))
            return true;
        }
  return false;
}

/// The invariants the combined mode can use at \p loop_head: none when a jump
/// from outside enters the loop past its head.
static std::vector<expr2tc> combined_invariants(
  goto_programt &body,
  const std::list<loopst> &loops,
  const loopst &loop)
{
  const goto_programt::targett loop_head = loop.get_original_loop_head();
  std::vector<expr2tc> invariants = extract_invariants_near(
    loop_head, invariant_search_begin(body, loops, loop));
  if (!invariants.empty() && entered_past_head(body, loop))
  {
    log_warning(
      "loop invariant at {} not used: a jump from outside the loop enters it "
      "past its head",
      loop_head->location.as_string());
    invariants.clear();
  }
  if (
    config.options.get_bool_option("loop-invariant") &&
    std::any_of(invariants.begin(), invariants.end(), has_quantifier))
    log_warning(
      "loop invariant at {} has a quantifier: --loop-invariant still unwinds "
      "the loop and may not terminate; check it with --loop-invariant-check, "
      "which cuts the loop",
      loop_head->location.as_string());
  return invariants;
}

/// Leave a loop to the unwinder once its base case is in place. The base case
/// fills the head's slot, \p base_case, so the loop's own jumps to the head
/// would re-run it, and its __ESBMC_old captures, on every iteration; send them
/// to the head's own instruction, now \p moved_head, instead.
static void leave_to_unwinder(
  goto_programt::targett base_case,
  goto_programt::targett moved_head,
  goto_programt::targett exit)
{
  for (goto_programt::targett it = moved_head;; ++it)
  {
    if (it->is_goto())
      for (goto_programt::targett &target : it->targets)
        if (target == base_case)
          target = moved_head;
    if (it == exit)
      return;
  }
}

/// goto-cc gives a loop at the start of a do-while body the do-while's head, so
/// a back edge from that inner loop must re-establish a CBMC contract on the
/// head too (#11085).
static std::vector<goto_programt::targett>
inner_back_edges_to_head(goto_programt &body, const loopst &loop)
{
  const goto_programt::targett head = loop.get_original_loop_head();
  std::vector<goto_programt::targett> edges;
  if (
    find_loop_invariant_before(body, head)->invariant_owner !=
    goto_programt::instructiont::invariant_ownert::cbmc_contract)
    return edges;
  for (auto it = std::next(head); it != loop.get_original_loop_exit(); ++it)
    if (
      it->is_backwards_goto() &&
      lands_on_head(it->targets.front(), head, body.instructions))
      edges.push_back(it);
  return edges;
}

/// Under --loop-write-check, a call to __ESBMC_loop_region_begin or _end, which
/// symex reads to bound the abstract iteration of loop \p id.
static void add_region_marker(
  goto_programt &dest,
  const char *name,
  unsigned id,
  const locationt &loc)
{
  if (!config.options.get_bool_option("loop-write-check"))
    return;
  goto_programt::targett t = dest.add_instruction(FUNCTION_CALL);
  t->code = code_function_call2tc(
    expr2tc(),
    symbol2tc(
      code_type2tc(
        std::vector<type2tc>{int_type2()},
        get_empty_type(),
        std::vector<irep_idt>{"id"},
        false),
      name),
    std::vector<expr2tc>{constant_int2tc(int_type2(), BigInt(id))});
  t->location = loc;
}

/// Whether an iteration of \p loop runs code, its own or a callee's, that
/// \p does, or calls through a function pointer, which may do anything.
static bool iteration_may(
  const goto_functionst &functions,
  const goto_programt &body,
  const loopst &loop,
  const std::function<bool(const expr2tc &)> &does)
{
  std::unordered_set<irep_idt, irep_id_hash> visited;
  std::vector<irep_idt> work;
  const auto runs = [&](const goto_programt::instructiont &instr) {
    if (instr.is_function_call())
    {
      const expr2tc &callee = to_code_function_call2t(instr.code).function;
      if (!is_symbol2t(callee))
        return true;
      work.push_back(to_symbol2t(callee).thename);
    }
    return does(instr.code);
  };
  for (const auto *instr : loop_members(
         body, loop.get_original_loop_head(), loop.get_original_loop_exit()))
    if (runs(*instr))
      return true;
  while (!work.empty())
  {
    const irep_idt callee = work.back();
    work.pop_back();
    const auto found = functions.function_map.find(callee);
    if (found == functions.function_map.end() || !visited.insert(callee).second)
      continue;
    const auto &instructions = found->second.body.instructions;
    if (std::any_of(instructions.begin(), instructions.end(), runs))
      return true;
  }
  return false;
}

/// Whether \p code changes state of ESBMC's own that outlives an iteration and
/// that no havoc covers, as check_var_name rejects its name: the functions
/// passed to atexit, or which uninitialised byte the Rust frontend follows.
static bool changes_hidden_state(const expr2tc &code)
{
  if (is_nil_expr(code) || !is_code_assign2t(code))
    return false;
  const expr2tc &target = to_code_assign2t(code).target;
  if (!is_symbol2t(target))
    return false;
  const std::string name = to_symbol2t(target).thename.as_string();
  return name.ends_with("@__ESBMC_atexit_count") ||
         name.ends_with("@__ESBMC_rust_tracked_object");
}

/// What earlier iterations of \p loop, in \p function, may do that is not in a
/// variable the havoc covers, or null.
static const char *untracked_change(
  const goto_functionst &functions,
  const goto_programt &body,
  const loopst &loop,
  const irep_idt &function)
{
  // goto_loopst does not collect what a call back into \p function writes.
  if (iteration_may(functions, body, loop, [&function](const expr2tc &code) {
        if (is_nil_expr(code) || !is_code_function_call2t(code))
          return false;
        const expr2tc &callee = to_code_function_call2t(code).function;
        return is_symbol2t(callee) && to_symbol2t(callee).thename == function;
      }))
    return "the loop calls its own function";
  if (iteration_may(functions, body, loop, frees))
    return "the loop may free memory";
  if (iteration_may(functions, body, loop, changes_hidden_state))
    return "the loop may register an exit handler or copy uninitialised memory";
  if (
    config.options.get_bool_option("memory-leak-check") &&
    iteration_may(functions, body, loop, [](const expr2tc &code) {
      return allocates(code, true);
    }))
    return "the loop allocates memory, which may leak";
  return nullptr;
}

static const char *const uncovered_write =
  "the loop writes through a pointer the havoc cannot cover";

static const char *const lost_write =
  "the havoc may lose what a pointer points to, which needs pointer checks";

void goto_loop_invariantt::convert_loop_with_invariant(loopst &loop)
{
  // Get current loop head and loop exit
  goto_programt::targett loop_head = loop.get_original_loop_head();

  // Extract loop invariants from LOOP_INVARIANT instructions
  std::vector<expr2tc> invariants = extract_loop_invariants(loop);

  if (invariants.empty())
    return;
  first_claim = reserve_invariant_claims(invariants.size());
  region_id = next_region_id++;

  std::vector<goto_programt::targett> back_edges =
    inner_back_edges_to_head(goto_function.body, loop);
  for (const goto_programt::targett back_edge : back_edges)
    absorbed_back_edges.insert(&*back_edge);
  back_edges.push_back(loop.get_original_loop_exit());

  log_status(
    "Processing {} loop invariant{}",
    invariants.size(),
    invariants.size() == 1 ? "" : "s");

  // Extract loop assigns targets (for frame rule)
  std::vector<expr2tc> loop_assigns = extract_loop_assigns(loop);
  active_variant = find_loop_invariant_before(
                     goto_function.body, loop.get_original_loop_head())
                     ->get_loop_decreases();

  // Extract invariant-related DECL/FUNCTION_CALLs and re-insert before each
  // ASSERT/ASSUME.
  goto_programt side_effects;
  extract_and_remove_side_effects(loop_head, loop, invariants, side_effects);
  goto_programt old_captures;
  capture_old_values(context, side_effects, old_captures);

  // insert_assert_before_loop swaps the base case into the loop-head slot and
  // moves the head's own instruction to a fresh node behind it, so the
  // `loop_head` iterator no longer denotes the loop head afterwards. Anchor the
  // instruction that follows it, which no insertion before the head can move.
  goto_programt::targett after_head = std::next(loop_head);
  const bool past_head_entry = entered_past_head(goto_function.body, loop);
  const char *uncovered =
    untracked_change(goto_functions, goto_function.body, loop, function_name);

  // 1. Insert ASSERT invariant before loop (base case)
  insert_assert_before_loop(loop_head, invariants, old_captures, side_effects);

  // A write through a dereference has no named symbol for the havoc to cover,
  // so resolve the pointer to the objects it may reference and havoc those
  // instead. Where that abstains -- an unresolvable pointer, an unknown or heap
  // pointee, one too wide to havoc, a callee reached through a function
  // pointer -- the loop would be symex'd from its concrete pre-loop state, the
  // invariant discharged against one concrete iteration and the claims after
  // the loop dropped unsolved (issue #7478). Leave the loop for the unwinder
  // rather than report a proof we did not make. The base case above is checked
  // against the concrete pre-loop state and needs no havoc, so it still stands.
  // A loop whose clause was lifted havocs what the clause names, and the
  // containment check holds its writes to that.
  const bool declared =
    writes_checked && config.options.get_bool_option("loop-declared-assigns") &&
    !loop_assigns.empty();
  std::optional<std::vector<expr2tc>> targets{std::in_place};
  if (!declared)
    targets = written_targets(loop);
  if (!targets)
    uncovered = uncovered_write;
  else if (loses_writes(loop, targets))
    uncovered = lost_write;
  else if (past_head_entry)
    uncovered =
      "a jump from outside the loop enters it past its head, "
      "bypassing the havoc";
  if (uncovered)
  {
    log_warning(
      "loop invariant at {} not checked beyond its base case: {}",
      loop.get_original_loop_head()->location.as_string(),
      uncovered);
    leave_to_unwinder(
      loop_head, std::prev(after_head), loop.get_original_loop_exit());
    return;
  }

  // 2. Insert HAVOC and ASSUME at the loop head, ahead of the guard
  const goto_programt::targett head = std::prev(after_head);
  goto_programt havoc;
  add_region_marker(
    havoc, "c:@F@__ESBMC_loop_region_begin", region_id, head->location);
  insert_havoc_and_assume_before_condition(
    havoc,
    head,
    loop,
    invariants,
    loop_assigns,
    side_effects,
    declared ? nullptr : &*targets);
  snapshot_variant(havoc, head->location);
  goto_function.body.insert_swap(head, havoc);

  // 3. Insert inductive step verification and loop termination
  for (const goto_programt::targett back_edge : back_edges)
    insert_inductive_step_and_termination(
      loop, back_edge, invariants, side_effects);

  // Cleanup: free the frame enforcer after both steps are done.
  delete active_frame_enforcer;
  active_frame_enforcer = nullptr;
  active_loop_assigns.clear();
}

std::vector<expr2tc>
goto_loop_invariantt::extract_loop_invariants(const loopst &loop)
{
  return extract_invariants_near(
    loop.get_original_loop_head(),
    invariant_search_begin(goto_function.body, function_loops, loop));
}

std::vector<expr2tc>
goto_loop_invariantt::extract_loop_assigns(const loopst &loop)
{
  // Empty when the search stops short of a LOOP_INVARIANT, the only
  // instruction that carries contract data.
  const std::list<expr2tc> targets =
    find_loop_invariant_before(
      goto_function.body, loop.get_original_loop_head())
      ->get_loop_assigns_targets();
  return {targets.begin(), targets.end()};
}

/// Return true if \p expr is a trivial RHS (constant 0/1, constant bool, or
/// NONDET). We skip collecting such assignments when tracing back from the
/// invariant so that we only pull in the "real" definition (e.g. from a
/// function call) and not the fallback or initialiser.
static bool is_trivial_rhs(const expr2tc &expr)
{
  if (!expr)
    return true;
  if (is_constant_int2t(expr))
  {
    const auto &v = to_constant_int2t(expr).value;
    return v == 0 || v == 1;
  }
  if (is_constant_bool2t(expr))
    return true;
  if (
    is_sideeffect2t(expr) &&
    to_sideeffect2t(expr).kind == sideeffect2t::allockind::nondet)
    return true;
  return false;
}

/// True if \p full_or_short matches \p decl_id: either exact match, or
/// (when \p allow_suffix) \p full_or_short ends with "::" + decl_id.
static bool symbol_name_matches(
  const irep_idt &full_or_short,
  const irep_idt &decl_id,
  bool allow_suffix)
{
  const std::string s = id2string(full_or_short);
  const std::string d = id2string(decl_id);
  if (s == d)
    return true;
  if (!allow_suffix)
    return false;
  if (s.size() < d.size() + 2)
    return false;
  const std::size_t suffix_pos = s.size() - d.size();
  return s[suffix_pos - 2] == ':' && s[suffix_pos - 1] == ':' &&
         s.compare(suffix_pos, d.size(), d) == 0;
}

/// Local helper: collect all symbol names reachable from an expression tree.
static void
collect_symbols_local(const expr2tc &expr, std::set<irep_idt> &symbols)
{
  if (!expr)
    return;

  if (is_symbol2t(expr))
  {
    symbols.insert(to_symbol2t(expr).get_symbol_name());
    return;
  }

  for (size_t i = 0; i < expr->get_num_sub_exprs(); ++i)
  {
    const expr2tc *sub = expr->get_sub_expr(i);
    if (sub && *sub)
      collect_symbols_local(*sub, symbols);
  }
}

/// Collect the results of other calls that \p call reads: its arguments and,
/// for a call through a pointer, its callee.
/// Conditional temporaries (`tmp$N`) are left out: their definition spans
/// branches, which stay in front of the loop (#10997).
static void collect_nested_call_results(
  const code_function_call2t &call,
  std::set<irep_idt> &symbols)
{
  std::set<irep_idt> read;
  collect_symbols_local(call.function, read);
  for (const expr2tc &arg : call.operands)
    collect_symbols_local(arg, read);
  for (const irep_idt &id : read)
    if (id2string(id).contains("::$tmp::return_value$"))
      symbols.insert(id);
}

/// Append a copy of \p src to \p dest, keeping jumps inside it pointing at
/// their copied targets.
static void append_side_effects(goto_programt &dest, const goto_programt &src)
{
  std::map<goto_programt::const_targett, goto_programt::targett> copies;
  for (auto it = src.instructions.begin(); it != src.instructions.end(); ++it)
  {
    dest.instructions.push_back(*it);
    copies[it] = std::prev(dest.instructions.end());
  }
  for (auto &[from, to] : copies)
    for (auto &target : to->targets)
      if (auto found = copies.find(target); found != copies.end())
        target = found->second;
}

/// True when evaluating \p expr reads through an array index or a pointer
/// dereference, so the property checks it carries depend on other conjuncts.
static bool reads_indexed_memory(const expr2tc &expr)
{
  if (!expr)
    return false;
  if (is_index2t(expr) || is_dereference2t(expr))
    return true;
  for (size_t i = 0; i < expr->get_num_sub_exprs(); ++i)
  {
    const expr2tc *sub = expr->get_sub_expr(i);
    if (sub && reads_indexed_memory(*sub))
      return true;
  }
  return false;
}

/// True when \p jump can land strictly after \p first and no later than
/// \p last.
static bool jumps_past(
  const goto_programt::instructiont &jump,
  goto_programt::targett first,
  goto_programt::targett last)
{
  for (auto it = first; it != last;)
  {
    ++it;
    if (
      std::find(jump.targets.begin(), jump.targets.end(), it) !=
      jump.targets.end())
      return true;
  }
  return false;
}

/// Drop from \p collected, whose last entry comes first in the program, what a
/// jump at or before \p search can skip. Such code is conditional (#10997);
/// re-running it unconditionally would clobber its temporary. The result of a
/// guarded_effects_marker block is only read under its guard, so that may stay.
static void drop_conditional_effects(
  const goto_programt &body,
  goto_programt::targett search,
  goto_programt::targett last,
  std::vector<goto_programt::targett> &collected)
{
  while (!collected.empty())
  {
    if (
      search->is_goto() &&
      search->location.comment() != guarded_effects_marker &&
      jumps_past(*search, collected.back(), last))
      collected.pop_back();
    else if (search == body.instructions.begin())
      return;
    else
      --search;
  }
}

/// Shared implementation used by both the legacy loop-invariant pass and the
/// combined loop-invariant + k-induction pass.  See the declaration of
/// goto_loop_invariantt::extract_and_remove_side_effects for a high-level
/// description; this helper just takes an explicit goto_function parameter so
/// it can be reused from both passes.
static void extract_and_remove_side_effects_impl(
  goto_functiont &goto_function,
  goto_programt::targett loop_head,
  const loopst &loop,
  const std::vector<expr2tc> &invariants,
  goto_programt &side_effects_out)
{
  // Collect symbol names referenced in the invariants.
  std::set<irep_idt> inv_symbols;
  for (const auto &inv : invariants)
    collect_symbols_local(inv, inv_symbols);

  if (inv_symbols.empty())
    return;

  // Names of variables modified in the loop: do not move their DECLs (they
  // are user variables like i, sum, y; moving them would break base case).
  std::set<irep_idt> modified_in_loop;
  for (const auto &e : loop.get_modified_loop_vars())
    if (is_symbol2t(e))
      modified_in_loop.insert(to_symbol2t(e).get_symbol_name());

  auto decl_modified_in_loop = [&modified_in_loop](const irep_idt &decl_val) {
    for (const auto &sym : modified_in_loop)
      if (symbol_name_matches(sym, decl_val, true))
        return true;
    return false;
  };

  goto_programt::targett loop_inv_it =
    find_loop_invariant_before(goto_function.body, loop_head);
  if (!loop_inv_it->is_loop_invariant())
    return;

  // Walk backwards from LOOP_INVARIANT: collect instructions that define
  // temporaries used in the invariant. dep_symbols = symbols the invariant
  // (or already-collected definitions) depend on. Also trace through ASSIGNs
  // so when the invariant uses a compiler temporary (e.g. tmp$2) assigned from
  // a function-call result, we collect that ASSIGN and the FUNCTION_CALL/DECL
  // (fixes issue #3711: function call in the middle of invariant body).
  // Collect DECL only when the symbol is in dep_symbols and not modified in
  // the loop (so we do not move DECLs for user variables like i, sum).
  std::vector<goto_programt::targett> to_remove;
  std::map<goto_programt::const_targett, goto_programt::targett> block_ends;
  std::set<irep_idt> dep_symbols = inv_symbols;
  std::set<irep_idt> fc_return_syms;

  goto_programt::targett search = loop_inv_it;
  while (search != goto_function.body.instructions.begin())
  {
    --search;

    if (search->is_assign() && is_code_assign2t(search->code))
    {
      const code_assign2t &assign = to_code_assign2t(search->code);
      if (!is_symbol2t(assign.target))
        break;
      irep_idt lhs_sym = to_symbol2t(assign.target).get_symbol_name();
      if (!dep_symbols.contains(lhs_sym))
        break;
      if (!is_generated_name(lhs_sym))
        break;
      if (is_trivial_rhs(assign.source))
        continue;
      to_remove.push_back(search);
      collect_symbols_local(assign.source, dep_symbols);
      continue;
    }

    if (search->is_function_call())
    {
      if (!is_code_function_call2t(search->code))
        break;
      const code_function_call2t &fc = to_code_function_call2t(search->code);
      if (!is_nil_expr(fc.ret) && is_symbol2t(fc.ret))
      {
        irep_idt sym = to_symbol2t(fc.ret).get_symbol_name();
        if (dep_symbols.contains(sym))
        {
          fc_return_syms.insert(sym);
          to_remove.push_back(search);
          collect_nested_call_results(fc, dep_symbols);
          continue;
        }
      }
      break;
    }

    if (search->is_decl())
    {
      if (!is_code_decl2t(search->code))
        break;
      const code_decl2t &decl = to_code_decl2t(search->code);
      if (decl_modified_in_loop(decl.value))
      {
        continue;
      }
      const bool allow_suffix = is_generated_name(decl.value);
      bool is_fc_ret = false;
      bool is_extra_dep = false;
      for (const auto &sym : fc_return_syms)
        if (symbol_name_matches(sym, decl.value, allow_suffix))
        {
          is_fc_ret = true;
          break;
        }
      if (!is_fc_ret)
        for (const auto &sym : dep_symbols)
          if (
            !inv_symbols.contains(sym) &&
            symbol_name_matches(sym, decl.value, allow_suffix))
          {
            is_extra_dep = true;
            break;
          }
      if (is_fc_ret || is_extra_dep)
      {
        to_remove.push_back(search);
        continue;
      }
      if (inv_symbols.contains(decl.value) && !allow_suffix)
        break;
      continue;
    }

    if (search->is_goto())
    {
      if (to_remove.empty())
        continue;
      // The branch that runs an operand's side effects only when it is
      // evaluated (#12290) moves whole, so the callee's checks keep its guard.
      if (
        search->location.comment() == guarded_effects_marker &&
        search->targets.size() == 1)
      {
        std::set<goto_programt::const_targett> block;
        for (auto it = search; it != search->targets.front(); ++it)
          block.insert(it);
        while (!to_remove.empty() && block.contains(to_remove.back()))
          to_remove.pop_back();
        block_ends[std::prev(search->targets.front())] = search;
        for (auto it = search->targets.front(); it != search;)
          to_remove.push_back(--it);
        collect_symbols_local(search->guard, dep_symbols);
        continue;
      }
      break;
    }

    // Consecutive __ESBMC_loop_invariant() calls for the same loop lower to
    // several adjacent LOOP_INVARIANT instructions (issue #3936), separated
    // only by the DECL/ASSIGN that compute each invariant's temporaries. Skip
    // past an earlier LOOP_INVARIANT so we keep collecting the side effects of
    // *every* invariant in the cluster, not just the nearest one; otherwise a
    // quantifier invariant that is not the last in the cluster is never
    // re-evaluated after havoc and its stale pre-loop value is assumed.
    if (search->is_loop_invariant())
      continue;

    break;
  }

  drop_conditional_effects(goto_function.body, search, loop_inv_it, to_remove);
  if (to_remove.empty())
    return;

  std::map<goto_programt::const_targett, goto_programt::targett> moved;
  for (auto rit = to_remove.rbegin(); rit != to_remove.rend(); ++rit)
  {
    side_effects_out.instructions.push_back(**rit);
    moved[*rit] = std::prev(side_effects_out.instructions.end());
    if (auto end = block_ends.find(*rit); end != block_ends.end())
    {
      // The jump's target is the instruction after the block, which stays.
      goto_programt::targett skip = side_effects_out.add_instruction(SKIP);
      moved[end->second]->targets = {skip};
    }
    /* Erasing dangles any goto that targets this instruction -- a preceding
     * loop's exit can land on one of the invariant's temporaries, and
     * compute_target_numbers then aborts on the unnumbered target. Leaving a
     * skip keeps every incoming target valid; only DECL/ASSIGN/FUNCTION_CALL
     * reach here, so nothing that carries targets of its own is cleared. */
    (*rit)->make_skip();
  }
  for (auto &[from, copy] : moved)
    for (auto &target : copy->targets)
      if (auto found = moved.find(target); found != moved.end())
        target = found->second;
}

void goto_loop_invariantt::extract_and_remove_side_effects(
  goto_programt::targett loop_head,
  const loopst &loop,
  const std::vector<expr2tc> &invariants,
  goto_programt &side_effects_out)
{
  extract_and_remove_side_effects_impl(
    goto_function, loop_head, loop, invariants, side_effects_out);
}

void goto_loop_invariantt::insert_assert_before_loop(
  goto_programt::targett &loop_head,
  const std::vector<expr2tc> &invariants,
  const goto_programt &old_captures,
  const goto_programt &side_effects)
{
  goto_programt dest;

  for (const auto &instr : old_captures.instructions)
    dest.instructions.push_back(instr);
  append_side_effects(dest, side_effects);

  for (size_t i = 0; i < invariants.size(); ++i)
  {
    goto_programt::targett t = dest.add_instruction(ASSERT);
    t->guard = invariants[i];
    t->location = loop_head->location;
    t->location.comment("loop invariant base case");
    t->location.property("invariant-base-case");
    t->location.set(invariant_claim_key, first_claim + i);
  }

  // Insert before the loop head
  goto_function.body.insert_swap(loop_head, dest);
}

/// The type of `*ptr` when the havoc can cover it, nil otherwise: a pointee
/// with no static width (a VLA, an infinite array, an unresolved type) has no
/// nondet value to build, and a large aggregate costs more to encode than the
/// loop it replaces -- the 1024-element `poly` of quantified_array_invariant
/// goes from under a second to minutes (issue #7502).
type2tc goto_loop_invariantt::havoc_pointee_type(
  const expr2tc &ptr,
  const namespacet &ns)
{
  if (!is_pointer_type(ptr->type))
    return type2tc();

  const type2tc pointee = ns.follow(to_pointer_type(ptr->type).subtype);
  if (is_empty_type(pointee) || is_code_type(pointee))
    return type2tc();

  try
  {
    if (pointee->get_width() > kMaxHavocPointeeBits)
      return type2tc();
  }
  catch (const array_type2t::array_size_excp &)
  {
    return type2tc();
  }
  return pointee;
}

/// Calls \p f with each target that the instructions from \p first to \p last
/// assign and the value, the call itself for its result.
static void for_each_definition(
  goto_programt::const_targett first,
  goto_programt::const_targett last,
  const std::function<void(const expr2tc &, const expr2tc &)> &f)
{
  for (goto_programt::const_targett it = first;; ++it)
  {
    // The havoc of a nested loop stands for what that loop assigns.
    if (it->is_assign() && !it->loop_invariant_havoc)
      f(to_code_assign2t(it->code).target, to_code_assign2t(it->code).source);
    else if (it->is_function_call())
      f(to_code_function_call2t(it->code).ret, it->code);
    if (it == last)
      return;
  }
}

/// Finds what the pointers a loop writes through may point to in any iteration,
/// as pointers whose value at the loop head is right for the havoc there. The
/// value of a pointer the loop reassigns is not: the pointer may not be set yet
/// or point to something else (#12549, #13310), so what the loop assigns to it
/// stands in for it. The result of a call stands for what the callee returns,
/// with the arguments of this call for its parameters (#14162).
class written_targetst
{
public:
  written_targetst(
    const goto_functionst &functions,
    const goto_functiont &function,
    const loopst &loop,
    const loopst::loop_varst &callee_modified,
    const pointer_storest &callee_stores)
    : functions(functions),
      body(function.body),
      loop(loop),
      members(loop_members(
        function.body,
        loop.get_original_loop_head(),
        loop.get_original_loop_exit())),
      callee_modified(callee_modified),
      pointer_stores(callee_stores),
      unaliased(local_names(function))
  {
    std::unordered_set<irep_idt, irep_id_hash> taken;
    for (const auto &instr : body.instructions)
    {
      get_address_taken(instr.code, taken);
      get_address_taken(instr.guard, taken);
    }
    for (const irep_idt &name : taken)
      unaliased.erase(name);
    for_each_definition(
      loop.get_original_loop_head(),
      loop.get_original_loop_exit(),
      [this](const expr2tc &target, const expr2tc &) {
        pointer_stores.add(target, unaliased);
      });
  }

  /// Adds what \p value may point to; false when the loop may change it in a
  /// way this cannot follow.
  bool add(const expr2tc &value)
  {
    if (is_nil_expr(value))
      return false;
    if (is_typecast2t(value))
      return add_cast(to_typecast2t(value));
    // A nondeterministic pointer, as a declaration starts with, reaches
    // nothing.
    if (
      is_constant_int2t(value) ||
      (is_sideeffect2t(value) &&
       to_sideeffect2t(value).kind == sideeffect2t::allockind::nondet))
      return true;
    if (!is_pointer_type(value->type))
      return false;
    if (is_if2t(value))
      return add(to_if2t(value).true_value) && add(to_if2t(value).false_value);
    if (is_add2t(value))
    {
      const add2t &sum = to_add2t(value);
      return add(is_pointer_type(sum.side_1->type) ? sum.side_1 : sum.side_2);
    }
    if (is_sub2t(value))
      return add(to_sub2t(value).side_1);
    if (is_address_of2t(value))
      return add_address(value);
    if (is_symbol2t(value))
      return add_variable(value);
    return is_stable(value) && record(value);
  }

  const std::vector<expr2tc> &targets() const
  {
    return found;
  }

private:
  using namest = std::unordered_set<irep_idt, irep_id_hash>;

  /// A call whose result is traced.
  struct callt
  {
    const goto_functiont &callee;
    const std::vector<expr2tc> &arguments;
    /// The call in which the arguments are evaluated; null for the loop.
    const callt *caller;
    /// The callee's own variables, and what it takes the address of.
    namest locals, taken;
  };

  const goto_functionst &functions;
  const goto_programt &body;
  const loopst &loop;
  const std::unordered_set<const goto_programt::instructiont *> members;
  const loopst::loop_varst &callee_modified;
  /// The pointers outside `unaliased` that an iteration may change.
  pointer_storest pointer_stores;
  /// The function's variables that only its own instructions name.
  std::unordered_set<irep_idt, irep_id_hash> unaliased;
  namest visited;
  std::vector<expr2tc> found;
  /// The call that is being traced, null in the loop itself.
  const callt *call = nullptr;

  bool in_callee(const irep_idt &name) const
  {
    return call && call->locals.contains(name);
  }

  /// Whether each iteration has its own \p name, which is not live at the head.
  bool declared_in_loop(const irep_idt &name) const
  {
    return std::any_of(members.begin(), members.end(), [&](const auto *instr) {
      return instr->is_decl() && to_code_decl2t(instr->code).value == name;
    });
  }

  bool record(const expr2tc &pointer)
  {
    if (std::find(found.begin(), found.end(), pointer) == found.end())
      found.push_back(pointer);
    return true;
  }

  bool add_address(const expr2tc &value)
  {
    const expr2tc object = whole_object(to_address_of2t(value).ptr_obj);
    if (is_dereference2t(object))
      return add(to_dereference2t(object).value);
    if (!is_symbol2t(object))
      return record(value);
    if (in_callee(to_symbol2t(object).thename))
      return false;
    // The havoc covers the whole object, and an index in the address may
    // have no value at the head yet, which a bounds check would report.
    return declared_in_loop(to_symbol2t(object).thename) ||
           record(
             typecast2tc(value->type, address_of2tc(object->type, object)));
  }

  /// A `void *` has no pointee to size the havoc by, so what it points to keeps
  /// the type of the cast.
  bool add_cast(const typecast2t &cast)
  {
    const size_t before = found.size();
    if (!add(cast.from))
      return false;
    if (is_pointer_type(cast.type))
      for (size_t i = before; i < found.size(); ++i)
        if (is_empty_type(to_pointer_type(found[i]->type).subtype))
          found[i] = typecast2tc(cast.type, found[i]);
    return true;
  }

  /// Adds what the instructions from \p first to \p last assign to \p name.
  bool add_assigned(
    const irep_idt &name,
    goto_programt::const_targett first,
    goto_programt::const_targett last)
  {
    bool followed = true;
    for_each_definition(
      first, last, [&](const expr2tc &target, const expr2tc &value) {
        if (is_nil_expr(target))
          return;
        const expr2tc object = whole_object(target);
        if (is_symbol2t(object) && to_symbol2t(object).thename == name)
          followed = followed && (is_code_function_call2t(value)
                                    ? add_result(to_code_function_call2t(value))
                                    : add(value));
      });
    return followed;
  }

  /// Adds what \p name, a variable of the callee, may hold: the argument, for a
  /// parameter, and what the callee assigns to it.
  bool add_callee_variable(const irep_idt &name)
  {
    const callt &current = *call;
    if (current.taken.contains(name))
      return false;
    const std::vector<irep_idt> &params =
      to_code_type(current.callee.type).argument_names;
    const size_t i =
      std::find(params.begin(), params.end(), name) - params.begin();
    if (i < params.size())
    {
      call = current.caller;
      const bool followed =
        i < current.arguments.size() && add(current.arguments[i]);
      call = &current;
      if (!followed)
        return false;
    }
    const auto &instructions = current.callee.body.instructions;
    return add_assigned(
      name, instructions.begin(), std::prev(instructions.end()));
  }

  /// Adds what \p code, a call, may return.
  bool add_result(const code_function_call2t &code)
  {
    if (!is_symbol2t(code.function))
      return false;
    const auto f =
      functions.function_map.find(to_symbol2t(code.function).thename);
    if (
      f == functions.function_map.end() || !f->second.body_available ||
      f->second.body.instructions.empty() || &f->second.body == &body)
      return false;
    for (const callt *outer = call; outer; outer = outer->caller)
      if (&outer->callee == &f->second)
        return false;

    callt result{f->second, code.operands, call, local_names(f->second), {}};
    for (const auto &instr : f->second.body.instructions)
    {
      get_address_taken(instr.code, result.taken);
      get_address_taken(instr.guard, result.taken);
    }
    // Another call of this function has other arguments, also one whose result
    // is an argument here.
    const namest outer_visited = visited;
    for (const irep_idt &name : result.locals)
      visited.erase(name);
    call = &result;
    const auto &instructions = f->second.body.instructions;
    const bool followed =
      std::all_of(instructions.begin(), instructions.end(), [&](const auto &i) {
        return !i.is_return() || add(to_code_return2t(i.code).operand);
      });
    call = result.caller;
    for (const irep_idt &name : result.locals)
      if (outer_visited.contains(name))
        visited.insert(name);
      else
        visited.erase(name);
    return followed;
  }

  bool add_variable(const expr2tc &pointer)
  {
    const irep_idt &name = to_symbol2t(pointer).thename;
    if (name == "NULL" || !visited.insert(name).second)
      return true;
    if (in_callee(name))
      return add_callee_variable(name);
    if (
      callee_modified.contains(pointer) ||
      (pointer_stores.reached && !unaliased.contains(name)))
      return false;
    return add_assigned(
             name,
             loop.get_original_loop_head(),
             loop.get_original_loop_exit()) &&
           (!head_value_used(name) || record(pointer));
  }

  /// Whether a pointer loaded from memory is the same in every iteration, and
  /// can be loaded at the loop head.
  bool is_stable(const expr2tc &load) const
  {
    // An allocation gives each iteration an object of its own.
    bool changes = contains_sideeffect(load) || pointer_stores.named ||
                   pointer_stores.reached;
    for_each_subexpr(load, [&](const expr2tc &e) {
      changes |= is_symbol2t(e) && (loop.get_modified_loop_vars().contains(e) ||
                                    in_callee(to_symbol2t(e).thename));
    });
    return !changes;
  }

  /// Whether an iteration may use the value \p name has at the loop head:
  /// always, unless every path from the head assigns this local first.
  bool head_value_used(const irep_idt &name) const
  {
    if (!unaliased.contains(name))
      return true;
    std::unordered_set<const goto_programt::instructiont *> seen;
    std::vector<goto_programt::const_targett> work{
      loop.get_original_loop_head()};
    while (!work.empty())
    {
      const goto_programt::const_targett it = work.back();
      work.pop_back();
      if (!members.contains(&*it) || !seen.insert(&*it).second)
        continue;
      std::vector<irep_idt> reads;
      irep_idt assigned;
      reads_and_assigns(*it, reads, assigned);
      if (std::find(reads.begin(), reads.end(), name) != reads.end())
        return true;
      if (assigned == name)
        continue;
      goto_programt::const_targetst next;
      body.get_successors(it, next);
      work.insert(work.end(), next.begin(), next.end());
    }
    return false;
  }
};

std::optional<std::vector<expr2tc>>
goto_loop_invariantt::written_targets(const loopst &loop)
{
  if (!loop.writes_through_pointer())
    return std::vector<expr2tc>{};
  if (loop.pointer_array_write_unresolvable())
    return std::nullopt;
  const auto &written = loop.get_pointer_array_write_ptrs();
  std::vector<expr2tc> targets(written.begin(), written.end());
  if (!writes_checked)
  {
    function_summaryt callees;
    for (goto_programt::const_targett it = loop.get_original_loop_head();
         it != loop.get_original_loop_exit();
         ++it)
    {
      if (!it->is_function_call() || it->loop_invariant_havoc)
        continue;
      const expr2tc &callee = to_code_function_call2t(it->code).function;
      std::vector<irep_idt> in_progress{function_name};
      // A recursive call's writes are not all in its summary.
      if (
        !is_symbol2t(callee) || to_symbol2t(callee).thename == function_name ||
        !compute_function_summary(
          to_symbol2t(callee).thename, in_progress, callees))
        return std::nullopt;
    }
    written_targetst found(
      goto_functions,
      goto_function,
      loop,
      callees.modified,
      callees.pointer_stores);
    for (const expr2tc &ptr : written)
      if (!found.add(ptr))
        return std::nullopt;
    targets = found.targets();
  }
  const namespacet ns(context);
  for (const expr2tc &target : targets)
    if (is_nil_type(havoc_pointee_type(target, ns)))
      return std::nullopt;
  return targets;
}

/// Whether an integer in \p type is wide enough for an address.
static bool holds_address_as_integer(const type2tc &type)
{
  if (is_bv_type(type))
    return type->get_width() >= config.ansi_c.pointer_width();
  if (is_array_type(type) || is_vector_type(type))
    return holds_address_as_integer(array_or_vector_subtype(type));
  if (!is_struct_type(type) && !is_union_type(type))
    return false;
  const std::vector<type2tc> members = struct_union_members(type);
  return std::ranges::any_of(members, holds_address_as_integer);
}

/// Whether \p e may turn an integer into a pointer: by a cast, or through
/// memory, by a cast of the integer's address or in a union.
static bool makes_pointer_from_integer(const expr2tc &e, const namespacet &ns)
{
  const type2tc type = ns.follow(e->type);
  if (is_union_type(type))
    return holds_pointer(type) && holds_address_as_integer(type);
  if (!is_typecast2t(e) || !is_pointer_type(type))
    return false;
  const expr2tc &from = to_typecast2t(e).from;
  if (!is_pointer_type(from))
    return is_bv_type(from) && !is_constant_int2t(from);
  return holds_address_as_integer(
           ns.follow(to_pointer_type(from->type).subtype)) &&
         !is_bv_type(to_pointer_type(type).subtype);
}

/// Whether the program makes a pointer from an integer it computes.
static bool makes_pointers_from_integers(
  const goto_functionst &functions,
  const namespacet &ns)
{
  bool found = false;
  const auto check = [&](const expr2tc &e) {
    found = found || makes_pointer_from_integer(e, ns);
  };
  for (const auto &[name, function] : functions.function_map)
    for (const auto &instr : function.body.instructions)
    {
      for_each_subexpr(instr.code, check);
      for_each_subexpr(instr.guard, check);
      if (found)
        return true;
    }
  return false;
}

bool goto_loop_invariantt::holds_target(const type2tc &type) const
{
  if (holds_pointer(type))
    return true;
  if (!holds_address_as_integer(type))
    return false;
  if (!integers_become_pointers)
    integers_become_pointers =
      makes_pointers_from_integers(goto_functions, namespacet(context));
  return *integers_become_pointers;
}

bool goto_loop_invariantt::loses_writes(
  const loopst &loop,
  const std::optional<std::vector<expr2tc>> &targets) const
{
  if (pointers_checked)
    return false;

  std::unordered_set<irep_idt, irep_id_hash> declared;
  for (auto it = loop.get_original_loop_head();
       it != loop.get_original_loop_exit();
       ++it)
    if (it->is_decl())
      declared.insert(to_code_decl2t(it->code).value);

  const namespacet ns(context);
  const auto &vars = loop.get_modified_loop_vars();
  return std::any_of(
           vars.begin(),
           vars.end(),
           [&](const expr2tc &var) {
             return holds_target(ns.follow(var->type)) &&
                    !(is_symbol2t(var) &&
                      declared.contains(to_symbol2t(var).thename));
           }) ||
         std::any_of(targets->begin(), targets->end(), [&](const expr2tc &ptr) {
           return holds_target(havoc_pointee_type(ptr, ns));
         });
}

/// Symex answers a havoc by name, but goto_loopst resolves every call through
/// function_map when a loop still to come calls this function.
void goto_loop_invariantt::declare_havoc(const expr2tc &function)
{
  goto_functions.function_map[to_symbol2t(function).thename].type =
    function->type;
}

/// Storage a loop writes through a pointer has no named symbol, so havoc every
/// object the pointer may reach, which symex resolves against its own value
/// set. Without this the pointee keeps its pre-loop value across the abstract
/// iteration and a claim about it after the loop is decided on state the loop
/// overwrote (issue #7478). The whole object, not `*ptr`: at the head the
/// pointer's index is stale, and earlier iterations wrote other elements.
void goto_loop_invariantt::havoc_pointees(
  const std::vector<expr2tc> *targets,
  const std::vector<expr2tc> &loop_assigns,
  const locationt &loc,
  goto_programt &dest)
{
  if (!targets)
  {
    havoc_declared(loop_assigns, loc, dest);
    return;
  }
  const expr2tc havoc_object = havoc_object_function();
  const type2tc void_ptr = pointer_type2tc(get_empty_type());
  for (const expr2tc &ptr : *targets)
  {
    declare_havoc(havoc_object);
    goto_programt::targett t = dest.add_instruction(FUNCTION_CALL);
    t->code = code_function_call2tc(
      expr2tc(),
      havoc_object,
      std::vector<expr2tc>{typecast2tc(void_ptr, ptr)});
    t->location = loc;
    t->location.comment("loop invariant havoc");
    t->loop_invariant_havoc = true;
  }
}

/// Havocs what a loop contract's assigns clause names: a range as the object
/// its pointer reaches, which --loop-write-check holds the body's writes to
/// (whole objects, as the havoc is), anything else as the lvalue it is.
void goto_loop_invariantt::havoc_declared(
  const std::vector<expr2tc> &targets,
  const locationt &loc,
  goto_programt &dest)
{
  const expr2tc havoc_object = symbol2tc(
    code_type2tc(
      std::vector<type2tc>{pointer_type2tc(get_empty_type())},
      get_empty_type(),
      std::vector<irep_idt>{"ptr"},
      false),
    "c:@F@__ESBMC_havoc_object_unchecked");
  for (const expr2tc &target : targets)
  {
    goto_programt::targett t;
    if (is_sideeffect2t(target))
    {
      declare_havoc(havoc_object);
      t = dest.add_instruction(FUNCTION_CALL);
      t->code = code_function_call2tc(
        expr2tc(),
        havoc_object,
        std::vector<expr2tc>{typecast2tc(
          pointer_type2tc(get_empty_type()),
          to_sideeffect2t(target).arguments.front())});
    }
    else
    {
      t = dest.add_instruction(ASSIGN);
      t->code = code_assign2tc(target, gen_nondet(target->type));
    }
    t->location = loc;
    t->location.comment("loop invariant havoc");
    t->loop_invariant_havoc = true;
  }
}

/// Pointers into the objects \p pointer can reach in any iteration, valid at
/// the loop head, as far as plain assignments in the loop show. Empty when the
/// loop declares \p pointer or gives it no other target, or too many: each one
/// costs a case in every pointer that can take it.
static std::vector<expr2tc>
reachable_at_head(const loopst &loop, const expr2tc &pointer)
{
  constexpr size_t max_targets = 16;
  auto declared = [&loop](const expr2tc &symbol) {
    return std::any_of(
      loop.get_original_loop_head(),
      loop.get_original_loop_exit(),
      [&](const goto_programt::instructiont &instr) {
        return instr.is_decl() &&
               to_code_decl2t(instr.code).value == to_symbol2t(symbol).thename;
      });
  };
  if (declared(pointer))
    return {};

  std::vector<expr2tc> targets;
  std::vector<expr2tc> variables{pointer};
  auto insert = [](std::vector<expr2tc> &into, const expr2tc &value) {
    if (std::find(into.begin(), into.end(), value) == into.end())
      into.push_back(value);
  };
  std::function<void(const expr2tc &)> add = [&](const expr2tc &value) {
    switch (value->expr_id)
    {
    case expr2t::if_id:
      add(to_if2t(value).true_value);
      add(to_if2t(value).false_value);
      break;
    case expr2t::typecast_id:
      add(to_typecast2t(value).from);
      break;
    case expr2t::symbol_id:
      if (is_pointer_type(value))
        insert(variables, value);
      break;
    case expr2t::address_of_id:
    {
      // The address itself may use an index only valid where it is taken.
      const expr2tc object = whole_object(to_address_of2t(value).ptr_obj);
      if (is_symbol2t(object) && !declared(object))
        insert(targets, address_of2tc(object->type, object));
      break;
    }
    default:
      break;
    }
  };

  for (size_t i = 0; i < variables.size() && i <= max_targets; ++i)
  {
    const expr2tc variable = variables[i];
    if (!declared(variable))
      targets.push_back(variable);
    for_each_definition(
      loop.get_original_loop_head(),
      loop.get_original_loop_exit(),
      [&](const expr2tc &target, const expr2tc &value) {
        if (target == variable && !is_nil_expr(value))
          add(value);
      });
  }
  if (
    targets.size() == 1 ||
    std::max(targets.size(), variables.size()) > max_targets)
    targets.clear();
  return targets;
}

/// \p pointer itself, written as an offset into the object of one of
/// \p targets, where it is in one. The offset is \p pointer's own: symex takes
/// the offset of a target it tracks for that of every pointer into the object,
/// so one that names a fixed address would misplace the others.
static expr2tc
through_targets(const expr2tc &pointer, const std::vector<expr2tc> &targets)
{
  const type2tc bytes = pointer_type2tc(get_uint8_type());
  const type2tc offset_type = get_int_type(config.ansi_c.address_width);
  auto offset = [&](const expr2tc &e) {
    return pointer_offset2tc(offset_type, e);
  };
  expr2tc result = pointer;
  for (const expr2tc &target : targets)
    result = if2tc(
      pointer->type,
      same_object2tc(pointer, target),
      typecast2tc(
        pointer->type,
        add2tc(
          bytes,
          typecast2tc(bytes, target),
          sub2tc(offset_type, offset(pointer), offset(target)))),
      result);
  return result;
}

/// The havoc leaves a pointer with no value set, so a dereference of it
/// reports an invalid pointer even where the invariant allows only valid ones
/// (#13876). Assigning the pointer to itself, by way of each object the loop
/// may point it to, restores its targets. Those are read before the havoc, into
/// \p dest; the assignments to run after it are returned.
goto_programt goto_loop_invariantt::save_pointers(
  const loopst &loop,
  const locationt &location,
  goto_programt &dest)
{
  goto_programt restore;
  for (const auto &lhs : loop.get_modified_loop_vars())
  {
    if (!is_symbol2t(lhs) || !is_pointer_type(lhs))
      continue;
    std::vector<expr2tc> targets = reachable_at_head(loop, lhs);
    if (targets.empty())
      continue;
    for (expr2tc &target : targets)
      if (is_symbol2t(target))
        target = snapshot(target, "__ESBMC_loop_pointer_", location, dest);
    goto_programt::targett t = restore.add_instruction(ASSIGN);
    t->code = code_assign2tc(lhs, through_targets(lhs, targets));
    t->location = location;
    t->location.comment("loop invariant havoc");
  }
  return restore;
}

/// The condition under which \p head stays in the loop, nil where \p head does
/// not decide that.
static expr2tc
head_condition(const loopst &loop, goto_programt::const_targett head)
{
  if (!head->is_goto())
    return expr2tc();
  for (auto it = head; it != std::next(loop.get_original_loop_exit()); ++it)
    if (it == head->targets.front())
      return expr2tc();
  return is_not2t(head->guard) ? to_not2t(head->guard).value
                               : expr2tc(not2tc(head->guard));
}

void goto_loop_invariantt::assume_frame(
  const loopst &loop,
  goto_programt::const_targett head,
  std::vector<expr2tc> invariants,
  bool complete,
  const std::vector<expr2tc> &loop_assigns,
  const std::vector<expr2tc> *targets,
  goto_programt &dest)
{
  if (!use_frame_rule || !active_frame_enforcer || loop_assigns.empty())
    return;

  if (targets && targets->empty())
  {
    const expr2tc condition = head_condition(loop, head);
    if (condition)
      invariants.push_back(condition);
    active_frame_enforcer->set_iteration_conditions(
      invariants, complete && condition);
  }
  active_frame_enforcer->enforce_frame_rule(loop_assigns, dest, head->location);
}

void goto_loop_invariantt::insert_havoc_and_assume_before_condition(
  goto_programt &dest,
  goto_programt::const_targett loop_head,
  const loopst &loop,
  const std::vector<expr2tc> &invariants,
  const std::vector<expr2tc> &loop_assigns,
  const goto_programt &side_effects,
  const std::vector<expr2tc> *targets)
{
  // The havoc models an arbitrary iteration, so it belongs at the loop head,
  // where the base case and the inductive step already anchor the invariant --
  // not at the guard's IF. A guard with a side effect (`while (cnt--)`), a call
  // (`while (f(&x))`) or a short circuit is lowered to instructions that sit
  // between the two; havoc'ing after them leaves the IF testing a pre-havoc
  // temporary, which makes the loop-exit edge infeasible and silently drops
  // every claim after the loop (issue #7478).
  auto const &loop_vars = loop.get_modified_loop_vars();

  // =========================================================
  // Frame Rule Step 1: Materialize Snapshots (if enabled)
  // Capture pre-state before havoc for frame rule enforcement.
  // The snapshots are also used in the inductive step for ASSERT compliance.
  // =========================================================
  if (use_frame_rule)
  {
    active_frame_enforcer = new frame_enforcert(context);
    active_loop_assigns = loop_assigns;

    std::vector<expr2tc> vars_to_snapshot;
    for (const auto &v : loop_vars)
      vars_to_snapshot.push_back(v);

    active_frame_enforcer->materialize_snapshots(
      vars_to_snapshot, dest, loop_head->location, "loop");
  }

  // Before Step 2: a pointer the loop reassigns is havoc'd there, and writing
  // through it afterwards would reach an arbitrary object rather than the
  // storage this loop writes.
  havoc_pointees(targets, loop_assigns, loop_head->location, dest);

  goto_programt restore = save_pointers(loop, loop_head->location, dest);

  // =========================================================
  // Step 2: Standard Havoc — assign nondet to all modified variables
  // =========================================================
  for (auto const &lhs : loop_vars)
  {
    // Generate a nondeterministic value for the loop variable
    expr2tc rhs = gen_nondet(lhs->type);

    // Create an assignment instruction for the nondeterministic value
    goto_programt::targett t = dest.add_instruction(ASSIGN);
    t->code = code_assign2tc(lhs, rhs);
    t->location = loop_head->location;
    t->location.comment("loop invariant havoc");
    t->loop_invariant_havoc = true;
  }

  dest.destructive_append(restore);

  // Symbols defined by the extracted side-effect block (function-call results
  // and their temporaries). A conjunct that reads one of these is assumed
  // *after* the side effects; one that does not is a pure constraint on the
  // havoc'd variables and is assumed *before* them, so it bounds any havoc'd
  // value feeding a side-effecting invariant — e.g. a function call whose body
  // loops over that value. Without this ordering the call is symex'd with an
  // unconstrained nondet bound and its inner loop's unwinding assertion fails
  // spuriously (issue #6189).
  std::set<irep_idt> side_effect_defs;
  for (const auto &instr : side_effects.instructions)
  {
    if (instr.is_assign() && is_code_assign2t(instr.code))
    {
      const code_assign2t &a = to_code_assign2t(instr.code);
      if (is_symbol2t(a.target))
        side_effect_defs.insert(to_symbol2t(a.target).get_symbol_name());
    }
    else if (instr.is_function_call() && is_code_function_call2t(instr.code))
    {
      const code_function_call2t &fc = to_code_function_call2t(instr.code);
      if (!is_nil_expr(fc.ret) && is_symbol2t(fc.ret))
        side_effect_defs.insert(to_symbol2t(fc.ret).get_symbol_name());
    }
  }

  auto uses_side_effect = [&side_effect_defs](const expr2tc &conjunct) {
    std::set<irep_idt> syms;
    collect_symbols_local(conjunct, syms);
    for (const auto &s : syms)
      if (side_effect_defs.contains(s))
        return true;
    return false;
  };

  // Flatten top-level conjunctions so a pure conjunct can be split out even
  // when the frontend folded it together with a side-effecting one into `a &&
  // b`. The conjunct guards are themselves pure: any embedded call has already
  // been hoisted into the side_effects block (see file header).
  std::function<void(const expr2tc &)> partition;
  std::vector<expr2tc> pure;
  std::vector<expr2tc> impure;
  std::vector<expr2tc> indexed;
  partition = [&](const expr2tc &e) {
    if (is_and2t(e))
    {
      partition(to_and2t(e).side_1);
      partition(to_and2t(e).side_2);
    }
    else if (uses_side_effect(e))
      impure.push_back(e);
    else
      (reads_indexed_memory(e) ? indexed : pure).push_back(e);
  };
  for (const auto &invariant : invariants)
    partition(invariant);

  // =========================================================
  // Frame Rule Step 3: Enforce Frame Conditions (if enabled)
  // ASSUME: for vars NOT in assigns set, assume var == snapshot (k-induction
  // hypothesis)
  // =========================================================
  assume_frame(
    loop,
    loop_head,
    pure,
    impure.empty() && indexed.empty(),
    loop_assigns,
    targets,
    dest);

  // The bounds and validity checks of an indexed conjunct hold only under the
  // other conjuncts, including side-effecting ones such as `in_range(0, i, N)`
  // (#12280), so it is assumed after them. With no side effects the order is
  // the source order.
  if (impure.empty())
  {
    pure.insert(pure.end(), indexed.begin(), indexed.end());
    indexed.clear();
  }

  auto emit_assume = [&](const expr2tc &conjunct) {
    expr2tc inst = conjunct;
    if (use_frame_rule && active_frame_enforcer)
      inst = active_frame_enforcer->replace_old_with_snapshots(conjunct);

    goto_programt::targett t = dest.add_instruction(ASSUME);
    t->guard = inst;
    t->location = loop_head->location;
    t->location.comment(assume_comment);
  };

  // Assume pure conjuncts, run the side effects under those constraints, then
  // assume the side-effect-dependent conjuncts.
  for (const auto &conjunct : pure)
    emit_assume(conjunct);

  // The havoc leaves a pointer with no value set, so a dereference of it
  // reports an invalid pointer even when the invariant pins it (#11995).
  // Re-assign it the value the invariant gives it, so symex tracks its target.
  for (const auto &conjunct : pure)
  {
    if (!is_equality2t(conjunct))
      continue;
    const equality2t &eq = to_equality2t(conjunct);
    for (const auto &[lhs, rhs] :
         {std::pair{eq.side_1, eq.side_2}, std::pair{eq.side_2, eq.side_1}})
    {
      std::set<irep_idt> rhs_symbols;
      collect_symbols_local(rhs, rhs_symbols);
      if (
        !is_symbol2t(lhs) || !is_pointer_type(lhs) ||
        !loop_vars.contains(lhs) ||
        rhs_symbols.contains(to_symbol2t(lhs).get_symbol_name()))
        continue;
      goto_programt::targett t = dest.add_instruction(ASSIGN);
      t->code = code_assign2tc(
        lhs,
        use_frame_rule && active_frame_enforcer
          ? active_frame_enforcer->replace_old_with_snapshots(rhs)
          : rhs);
      t->location = loop_head->location;
      t->location.comment("loop invariant step case");
      break;
    }
  }

  append_side_effects(dest, side_effects);
  for (const auto &conjunct : impure)
    emit_assume(conjunct);
  for (const auto &conjunct : indexed)
    emit_assume(conjunct);

  // Note: active_frame_enforcer is NOT deleted here.
  // It is reused in insert_inductive_step_and_termination for the ASSERT
  // compliance check, then freed in convert_loop_with_invariant.
}

void goto_loop_invariantt::snapshot_variant(
  goto_programt &dest,
  const locationt &location)
{
  if (!is_nil_expr(active_variant))
    active_variant_old =
      snapshot(active_variant, "__ESBMC_loop_variant_", location, dest);
}

expr2tc goto_loop_invariantt::snapshot(
  const expr2tc &value,
  const std::string &prefix,
  const locationt &location,
  goto_programt &dest)
{
  static unsigned counter = 0;
  symbolt symbol;
  symbol.name = prefix + std::to_string(counter++);
  symbol.id = symbol.name;
  set_symbol_type(symbol, value->type);
  symbol.lvalue = true;
  const irep_idt id = context.move_symbol_to_context(symbol)->id;
  const expr2tc copy = symbol2tc(value->type, id);

  goto_programt::targett decl = dest.add_instruction(DECL);
  decl->code = code_decl2tc(value->type, id);
  decl->location = location;
  goto_programt::targett init = dest.add_instruction(ASSIGN);
  init->code = code_assign2tc(copy, value);
  init->location = location;
  return copy;
}

/// After an iteration that continues the loop, the variant must have started
/// it non-negative (when signed) and be smaller now: the order on such values
/// is well-founded, so no execution of the loop runs forever.
void goto_loop_invariantt::check_variant(
  goto_programt &dest,
  const expr2tc &exit_cond,
  const locationt &location)
{
  if (is_nil_expr(active_variant))
    return;

  auto claim = [&](const expr2tc &holds, const char *comment) {
    goto_programt::targett t = dest.add_instruction(ASSERT);
    t->guard = or2tc(exit_cond, holds);
    t->location = location;
    t->location.comment(comment);
    t->location.property("loop-variant");
  };
  if (is_signedbv_type(active_variant))
    claim(
      greaterthanequal2tc(
        active_variant_old, gen_zero(active_variant_old->type)),
      "loop variant non-negative");
  claim(
    lessthan2tc(active_variant, active_variant_old), "loop variant decreases");
}

void goto_loop_invariantt::insert_inductive_step_and_termination(
  const loopst &loop,
  goto_programt::targett loop_exit,
  const std::vector<expr2tc> &invariants,
  const goto_programt &side_effects)
{
  // Insert at the end of loop body (before GOTO back to loop head)
  goto_programt::targett insert_point = loop_exit;

  goto_programt dest;

  add_region_marker(
    dest, "c:@F@__ESBMC_loop_region_end", region_id, loop_exit->location);

  // 1. Emit side-effect instructions (post-iteration values).
  append_side_effects(dest, side_effects);

  // 2. ASSERT loop assigns compliance (frame rule ASSERT mode).
  // After one loop body iteration, assert that variables NOT in the assigns
  // clause still equal their pre-iteration snapshots.
  // This verifies the user's __ESBMC_loop_assigns annotation is accurate,
  // analogous to the function-contract assigns compliance check (Phase 2A).
  if (use_frame_rule && active_frame_enforcer && !active_loop_assigns.empty())
  {
    active_frame_enforcer->enforce_frame_rule(
      active_loop_assigns, dest, loop_exit->location, frame_modet::ASSERT);
  }

  // A `do`-`while` back edge carries the loop's own exit test, so unlike the
  // unconditional back edge of a `while` or `for` loop it cannot be cut with
  // ASSUME(false): the fall-through is the exit path, and killing it drops
  // every claim after the loop (issue #7478). Assume the negated condition
  // instead and drop the back edge outright, and guard the inductive step by
  // that condition so it is required only of an iteration that would actually
  // follow -- the same correction the combined pass made for do-while in
  // PR #3777.
  const bool conditional_back_edge =
    loop_exit->is_goto() && !is_true(loop_exit->guard);
  const expr2tc exit_cond =
    conditional_back_edge ? not2tc(loop_exit->guard) : gen_false_expr();

  // 3. ASSERT for inductive step.
  for (size_t i = 0; i < invariants.size(); ++i)
  {
    goto_programt::targett t = dest.add_instruction(ASSERT);
    t->guard = conditional_back_edge ? expr2tc(or2tc(exit_cond, invariants[i]))
                                     : invariants[i];
    t->location = loop_exit->location;
    t->location.comment("loop invariant inductive step");
    t->location.property("invariant-inductive-step");
    // The witness states the invariant once, at its own loop.
    if (loop_exit == loop.get_original_loop_exit())
      t->location.set(invariant_claim_key, first_claim + i);
  }

  check_variant(dest, exit_cond, loop_exit->location);

  // 4. Cut the back edge: the havoc already covers every iteration.
  goto_programt::targett t = dest.add_instruction(ASSUME);
  t->guard = exit_cond;
  t->location = loop_exit->location;
  t->location.comment("loop termination");

  // ASSUME(false) leaves an unconditional back edge statically unreachable, but
  // a conditional one still has a satisfiable guard and symex would unwind it
  // forever. Remove it; the ASSUME above already constrains the exit path.
  if (conditional_back_edge)
    loop_exit->make_skip();

  // Insert at the insert point
  goto_function.body.insert_swap(insert_point, dest);
}

// ---------------------------------------------------------------------------
// Combined mode implementation
// ---------------------------------------------------------------------------

void goto_loop_invariant_combined(
  goto_functionst &goto_functions,
  contextt &context)
{
  Forall_goto_functions (it, goto_functions)
    if (it->second.body_available)
      goto_loop_invariant_combinedt(
        it->first, goto_functions, it->second, context);

  goto_functions.update();
}

void goto_loop_invariant_combinedt::process_loops_combined()
{
  warn_unattached_invariants(goto_function.body, function_loops);
  for (auto &loop : function_loops)
  {
    const goto_programt::targett head = loop.get_original_loop_head();
    if (!is_nil_expr(find_loop_invariant_before(goto_function.body, head)
                       ->get_loop_decreases()))
      log_warning(
        "loop variant at {} is checked only under --loop-invariant-check",
        head->location.as_string());
    insert_invariant_verification_branch(loop);
  }
}

/// Constrain the copied iteration to one another would follow. A do-while's
/// exit test lives on its back edge, so the copy may be the last iteration, and
/// a head invariant need not hold where the loop exits: `x <= 4` on
/// `do x++; while (x < 5)` holds at every head and is false once the exiting
/// iteration leaves x == 5. No-op for the unconditional back edge of a while or
/// for loop (issue #7494).
static void
assume_continue_cond(goto_programt::targett loop_exit, goto_programt &out)
{
  if (!loop_exit->is_goto() || is_true(loop_exit->guard))
    return;

  auto t = out.add_instruction(ASSUME);
  t->guard = loop_exit->guard;
  t->location = loop_exit->location;
  t->location.comment("loop continue condition (verification branch)");
}

void goto_loop_invariant_combinedt::copy_loop_body(
  goto_programt::targett loop_head,
  goto_programt::targett body_begin,
  goto_programt::targett loop_exit,
  goto_programt &out) const
{
  // Build target map for intra-loop jumps (similar to loop_unroll.cpp)
  std::map<goto_programt::targett, unsigned> target_map;
  {
    unsigned count = 0;
    for (auto t = body_begin; t != loop_exit; ++t, ++count)
      target_map[t] = count;
  }

  // copy instructions and store in vector
  std::vector<goto_programt::targett> target_vector;
  target_vector.reserve(target_map.size());

  for (auto t = body_begin; t != loop_exit; ++t)
  {
    goto_programt::targett copied_t = out.add_instruction(*t);
    target_vector.push_back(copied_t);
  }

  // Falling off the body or jumping to the back edge takes the back edge, and
  // a jump to the head starts the next iteration without the back edge's test.
  // Left on the original, either would leave the copy for the real loop and
  // skip the checks that follow it. A jump out of the loop ends the branch: an
  // iteration that exits need not keep the invariant, and the havoced state
  // must not reach the code after the loop.
  goto_programt::targett skip_leave = out.add_instruction(GOTO);
  skip_leave->location = loop_exit->location;
  goto_programt::targett leave = out.add_instruction(ASSUME);
  leave->guard = gen_false_expr();
  leave->location = loop_exit->location;
  leave->location.comment("loop exit (verification branch)");
  goto_programt::targett back_edge = out.add_instruction(SKIP);
  back_edge->location = loop_exit->location;
  skip_leave->targets.push_back(back_edge);
  assume_continue_cond(loop_exit, out);
  goto_programt::targett end = out.add_instruction(SKIP);
  end->location = loop_exit->location;

  // rewrite targets using index-based mapping
  bool exits = false;
  for (unsigned i = 0; i < target_vector.size(); i++)
  {
    goto_programt::targett t = target_vector[i];
    for (auto &target : t->targets)
    {
      std::map<goto_programt::targett, unsigned>::const_iterator m_it =
        target_map.find(target);
      if (target == loop_head)
        target = end;
      else if (m_it != target_map.end()) // intra-loop?
        target = target_vector[m_it->second];
      else if (target == loop_exit)
        target = back_edge;
      else
      {
        target = leave;
        exits = true;
      }
    }
  }
  if (!exits)
  {
    out.instructions.erase(skip_leave);
    out.instructions.erase(leave);
  }
}

/// Where the copied body starts: after the head when ASSUME(entry_cond) stands
/// in for it, at the head otherwise, because a do-while head is a body
/// instruction and skipping it left the verification branch empty (#7494).
static goto_programt::targett
loop_body_begin(goto_programt::targett loop_head, const expr2tc &entry_cond)
{
  return is_nil_expr(entry_cond) ? loop_head : std::next(loop_head);
}

void goto_loop_invariant_combinedt::insert_invariant_verification_branch(
  loopst &loop)
{
  goto_programt::targett loop_head = loop.get_original_loop_head();
  goto_programt::targett loop_exit = loop.get_original_loop_exit();

  // ── 1. Collect invariant expressions ──────────────────────────────────────
  std::vector<expr2tc> invariants =
    combined_invariants(goto_function.body, function_loops, loop);

  if (invariants.empty())
    return;

  // Branch 2 assumes the invariant, so Branch 1 has to cover every iteration.
  const char *uncovered =
    untracked_change(goto_functions, goto_function.body, loop, function_name);
  const std::optional<std::vector<expr2tc>> targets = written_targets(loop);
  if (!targets)
    uncovered = uncovered_write;
  else if (loses_writes(loop, targets))
    uncovered = lost_write;
  if (uncovered)
  {
    log_warning(
      "loop invariant at {} not used: {}",
      loop_head->location.as_string(),
      uncovered);
    return;
  }

  // Reuse the legacy side-effect extraction so that any temporaries or
  // function calls used in the invariant are re-evaluated in Branch 1 and
  // when inserting ASSUME(INV) for Branch 2.
  goto_programt side_effects;
  extract_and_remove_side_effects_impl(
    goto_function, loop_head, loop, invariants, side_effects);
  goto_programt old_captures;
  capture_old_values(context, side_effects, old_captures);

  // ── 2. Copy loop body, and the entry condition that stands in for the head
  const expr2tc entry_cond = head_condition(loop, loop_head);

  goto_programt body_copy;
  copy_loop_body(
    loop_head, loop_body_begin(loop_head, entry_cond), loop_exit, body_copy);

  // ── 4. Build Branch 1 ─────────────────────────────────────────────────────
  goto_programt branch1;

  // [4a] Base-case ASSERT(INV)
  append_side_effects(branch1, side_effects);
  const unsigned first_claim = reserve_invariant_claims(invariants.size());
  for (size_t i = 0; i < invariants.size(); ++i)
  {
    auto t = branch1.add_instruction(ASSERT);
    t->guard = invariants[i];
    t->location = loop_head->location;
    t->location.comment("loop invariant base case");
    t->location.property("invariant-base-case");
    t->location.set(invariant_claim_key, first_claim + i);
  }

  // [4b] HAVOC all the loop writes, [4c] ASSUME(INV)
  insert_havoc_and_assume_before_condition(
    branch1, loop_head, loop, invariants, {}, side_effects, &*targets);

  // [4d] ASSUME(entry_cond)  — model being inside the loop
  if (!is_nil_expr(entry_cond) && !is_true(entry_cond))
  {
    auto t = branch1.add_instruction(ASSUME);
    t->guard = entry_cond;
    t->location = loop_head->location;
    t->location.comment("loop entry condition (verification branch)");
  }

  // [4e] One iteration of the loop body
  branch1.destructive_insert(branch1.instructions.end(), body_copy);

  // [4f] Inductive-step ASSERT(INV)
  append_side_effects(branch1, side_effects);
  for (size_t i = 0; i < invariants.size(); ++i)
  {
    auto t = branch1.add_instruction(ASSERT);
    t->guard = invariants[i];
    t->location = loop_exit->location;
    t->location.comment("loop invariant inductive step");
    t->location.property("invariant-inductive-step");
    t->location.set(invariant_claim_key, first_claim + i);
  }

  // [4g] ASSUME(false) — terminate Branch 1; never falls through
  {
    auto t = branch1.add_instruction(ASSUME);
    t->guard = gen_false_expr();
    t->location = loop_exit->location;
    t->location.comment("end invariant verification branch");
  }

  // ── 5. Prepend the nondet gate ────────────────────────────────────────────
  // "IF !nondet_bool() GOTO loop_head"  →  skip Branch 1 on false branch
  {
    goto_programt gate;
    auto t = gate.add_instruction(GOTO);
    t->guard = not2tc(gen_nondet(get_bool_type()));
    t->targets.push_back(loop_head); // jump to original loop head
    t->location = loop_head->location;

    // Splice the gate at the front of branch1
    branch1.destructive_insert(branch1.instructions.begin(), gate);
  }

  // Ahead of the gate, so that Branch 2 reads the same entry values.
  branch1.destructive_insert(branch1.instructions.begin(), old_captures);

  // ── 6. Add ASSUME(INV) at the loop head (Branch 2) ───────────────────────
  // The invariant holds where it is annotated, at the head of an iteration, so
  // that is where k-induction gets to assume it. For a while or for loop the
  // head is the guard, and the assumption goes just inside it, where the body
  // begins. A do-while head is already the first body instruction: advancing
  // past it puts the ASSUME at the body tail, ahead of the loop's own exit
  // test, where a head invariant need not hold -- the exiting iteration then
  // contradicts it, the exit edge is assumed away and every claim after the
  // loop silently disappears (issue #7494).

  // ── 7. Insert before loop_head using splice (NOT insert_swap) ─────────────
  // splice() inserts before loop_head without moving it, so any existing
  // backward-GOTO target that points to loop_head continues to do so.
  goto_function.body.destructive_insert(loop_head, branch1);

  for (const auto &inv : invariants)
  {
    goto_programt assume_inv;
    append_side_effects(assume_inv, side_effects);
    auto t = assume_inv.add_instruction(ASSUME);
    t->guard = inv;
    t->location = loop_head->location;
    t->location.comment("loop invariant assume (k-induction hint)");
    if (!is_nil_expr(entry_cond))
      loop_head++;
    goto_function.body.insert_swap(loop_head, assume_inv);
  }
}

/// Whether @p sym is a program variable that its own name denotes in
/// @p function: no other global, nor local of @p function, shares it.
static bool is_plain_c_symbol(
  const symbol2t &sym,
  const namespacet &ns,
  const irep_idt &function)
{
  const symbolt *s = ns.lookup(sym.thename);
  if (
    !s || s->id.as_string().contains('$') ||
    s->id.as_string().contains("__ESBMC"))
    return false;
  unsigned named = 0;
  ns.get_context().foreach_operand([&](const symbolt &other) {
    if (
      other.is_type || is_code_type(migrate_symbol_type(other)) ||
      other.name != s->name)
      return;
    const irep_idt owner = other.get_function_name();
    if (owner.empty() || owner == function)
      ++named;
  });
  return named == 1;
}

/// The value a C integer constant without a suffix has, which is the
/// constant's own only when it fits in int (C11 6.4.4.1p5).
static bool is_plain_c_constant(const constant_int2t &c)
{
  return c.value >= INT_MIN && c.value <= INT_MAX &&
         (is_signedbv_type(c.type) || c.value >= 0);
}

/// Whether a witness can state @p e as written: integer and Boolean C
/// operators over program variables whose names are not shadowed in
/// @p function. Everything else, including floats, pointers, quantifiers and
/// ESBMC temporaries, is left out.
static bool
is_plain_c(const expr2tc &e, const namespacet &ns, const irep_idt &function)
{
  // C compares and computes only on scalars; an aggregate can only be named.
  const bool aggregate = is_array_type(e->type) || is_struct_type(e->type);
  if (!aggregate && !is_bv_type(e->type) && !is_bool_type(e->type))
    return false;
  if (aggregate && !is_symbol2t(e) && !is_member2t(e) && !is_index2t(e))
    return false;

  switch (e->expr_id)
  {
  case expr2t::symbol_id:
    return is_plain_c_symbol(to_symbol2t(e), ns, function);
  case expr2t::constant_int_id:
    return is_plain_c_constant(to_constant_int2t(e));
  case expr2t::constant_bool_id:
    return true;
  case expr2t::typecast_id:
    // Its other operand is the rounding mode, which a C cast leaves implicit.
    return is_plain_c(to_typecast2t(e).from, ns, function);
  case expr2t::not_id:
  case expr2t::and_id:
  case expr2t::or_id:
  case expr2t::if_id:
  case expr2t::equality_id:
  case expr2t::notequal_id:
  case expr2t::lessthan_id:
  case expr2t::greaterthan_id:
  case expr2t::lessthanequal_id:
  case expr2t::greaterthanequal_id:
  case expr2t::neg_id:
  case expr2t::add_id:
  case expr2t::sub_id:
  case expr2t::mul_id:
  case expr2t::div_id:
  case expr2t::modulus_id:
  case expr2t::bitand_id:
  case expr2t::bitor_id:
  case expr2t::bitxor_id:
  case expr2t::bitnot_id:
  case expr2t::shl_id:
  case expr2t::ashr_id:
  case expr2t::lshr_id:
  case expr2t::index_id:
  case expr2t::member_id:
  {
    bool plain = true;
    e->foreach_operand([&](const expr2tc &op) {
      plain = plain && is_plain_c(op, ns, function);
    });
    return plain;
  }
  default:
    return false;
  }
}

std::vector<std::pair<locationt, std::string>> checked_loop_invariants(
  const goto_functionst &goto_functions,
  const namespacet &ns)
{
  std::map<irep_idt, expr2tc> base_cases;
  std::vector<std::pair<irep_idt, locationt>> steps;
  forall_goto_functions (f_it, goto_functions)
    forall_goto_program_instructions (it, f_it->second.body)
    {
      const irep_idt &claim = it->location.get(invariant_claim_key);
      if (!it->is_assert() || claim.empty())
        continue;
      if (it->location.property() == "invariant-base-case")
        base_cases.emplace(claim, it->guard);
      else if (it->location.property() == "invariant-inductive-step")
        steps.emplace_back(claim, it->location);
    }

  std::vector<std::pair<locationt, std::string>> invariants;
  for (const auto &[claim, location] : steps)
  {
    const auto base = base_cases.find(claim);
    if (
      base != base_cases.end() &&
      is_plain_c(base->second, ns, location.get_function()))
      invariants.emplace_back(
        location, from_expr(ns, "", base->second, presentationt::WITNESS));
  }
  return invariants;
}
