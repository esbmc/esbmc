#include <esbmc/ranking_synthesis.h>

#include <goto-programs/goto_loops.h>
#include <goto-programs/loopst.h>
#include <solvers/solve.h>
#include <solvers/smt/smt_conv.h>
#include <irep2/irep2_expr.h>
#include <langapi/language_util.h>
#include <util/lang/c_types.h>
#include <util/arith/arith_tools.h>
#include <util/expr/expr_util.h>
#include <util/expr/type_byte_size.h>
#include <util/message/message.h>
#include <util/irep/std_expr.h>

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <unordered_map>
#include <vector>

namespace
{
/// A recognized loop in the supported shape:
///   loop_head:  IF !(a REL b) GOTO exit     (REL is a relational compare)
///   <straight-line body of assigns>
///   GOTO loop_head
/// We record the guard relation operands and the body's assignment
/// effects so the ranking obligations can be built.
/// A nil @ref lhs marks an ASSUME of @ref rhs at this point of the body.
struct assignt
{
  expr2tc lhs;
  expr2tc rhs;
};

struct ranking_loopt
{
  // The loop-head IF instruction (guard is its (negated) condition).
  goto_programt::targett head;
  // The back-edge GOTO.
  goto_programt::targett back;
  // Guard, expressed positively (loop continues while this holds):
  // i.e. the negation of the IF guard. A relational compare a REL b.
  expr2tc guard;
  // Whether the guard also holds on the first iteration (not in a do-while).
  bool guarded_entry = true;
  // The body's set of straight-line execution paths. A non-branching body
  // produces exactly one path (the assignment sequence). A body with N
  // sequential `if (cond)`/`if (cond) else` blocks produces up to 2^N
  // paths (capped). The ranking obligations and invariant inductiveness
  // must hold on EVERY feasible path; failure on any feasible path falls
  // back to UNKNOWN. Each path also carries its path condition (the
  // conjunction of branch selectors that this path requires), so when an
  // infeasible-under-the-supporting-invariant path appears its obligation
  // is vacuously discharged rather than forcing UNKNOWN.
  struct loop_patht
  {
    std::vector<assignt> assigns;
    expr2tc cond; // path condition, defaults to true
  };
  std::vector<loop_patht> paths;
  // Substitution map: `*p` (loop-invariant dereference) → fresh scalar
  // symbol. Used by the supporting-invariant synthesiser to rewrite
  // prefix instructions of the form `*p = c` into a synthetic scalar
  // seed `fresh_p_scalar = c`, so seed-based bounds (`fresh_p >= c`)
  // are visible to the invariant fixpoint exactly as they would be for
  // a scalar-typed `p`.
  std::map<expr2tc, expr2tc> deref_map;
  // Locals a dereference in the body reaches. The model gives `*p` a scalar of
  // its own or elides the write, so it must not also name such a local.
  std::set<irep_idt> pointees;
  // An elided write whose pointer the prefix does not resolve.
  bool unresolved_write = false;
};

/// A table of "other loops in this function" plus their modified sets.
/// The prefix walkers (`scan_prefix_defs`, `reaches_head`,
/// `collect_seeds`) use it to skip past loops that lie strictly inside
/// the dominator prefix: a backwards-goto belonging to such a loop is
/// not the dominator path breaking, it's just the inner control flow
/// of a loop we already passed. Walkers step the iterator past the
/// loop's back-edge instead of bailing, and invalidate any tracked
/// fact (constant assign, pending path atom) referencing a variable
/// the skipped loop modifies.
///
/// The map is keyed by the loop's HEAD location number — the back-edge
/// instruction's target. When a walker encounters a forward-then-
/// backwards-goto pair entering a loop, it looks up the head and uses
/// the entry to find the corresponding back-edge iterator and the
/// modified-symbol set. The CURRENTLY-analysed loop is excluded by the
/// caller before passing the map in (we don't want to skip ourselves).
struct loop_skipt
{
  struct entry
  {
    goto_programt::const_targett back; // the back-edge GOTO
    std::set<irep_idt> modified;       // symbols any path writes
    // The location_number of the loop's exit target (where the loop's
    // head IF jumps when the guard fails). When the prefix walker
    // skips over the loop and lands at `back+1`, it's typically right
    // on this label; the walker needs to know the target is reached
    // via the loop's natural exit edge (so it can be added to the
    // justified-targets set, not bailed on as unreachable).
    unsigned exit_target_locnum = 0;
    // The full expressions of the modified symbols (keyed by name).
    // Used by the body parser when summarising an inner loop: it needs
    // the type of each modified symbol to emit a fresh-symbol havoc
    // assignment, which the bare `modified` name set doesn't carry.
    std::map<irep_idt, expr2tc> modified_vars;
    // The inner loop's head guard — used by the body parser to attach
    // `!guard` as a post-summary path condition (the only state we
    // know about after the inner exits is that its guard is false).
    expr2tc guard;
    // The location_number of the loop's ORIGINAL head (back-edge
    // target). May differ from the map key when --interval-analysis
    // inserts ASSUMEs via insert_swap at the back-edge target — the
    // entry key is then the effective head (the IF after the ASSUMEs)
    // but the back-edge actually lands here. Prefix walkers mark
    // BOTH locnums as justified targets.
    unsigned original_head_locnum = 0;
    // The loop or a callee writes through a pointer, so `modified` may miss an
    // object it changes.
    bool writes_memory = false;
  };
  std::map<unsigned, entry> by_head_locnum;
  // Variables a write through a pointer may change.
  std::unordered_set<irep_idt, irep_id_hash> address_taken;
};

// Forward declarations: subst_parallel and apply_body are used by the
// loop recognizer (subst_parallel for dereference substitution, apply_body
// to express path conditions in pre-iteration state) but are defined
// further down alongside the other transition-relation helpers.
// reaches_head is reused by the
// dominance-aware prefix scan below. touches_memory is used by
// try_inline_pure_helper before its definition.
expr2tc
subst_parallel(const expr2tc &e, const std::map<expr2tc, expr2tc> &post);
bool reaches_head(
  goto_programt::const_targett start,
  goto_programt::const_targett head,
  goto_programt::const_targett branch);
void flatten_and(const expr2tc &e, std::vector<expr2tc> &out);
expr2tc apply_body(const expr2tc &e, const std::vector<assignt> &body);
bool touches_memory(
  const expr2tc &e,
  const std::set<expr2tc> &exempt_derefs = {});

/// Is @p e a relational comparison (>, >=, <, <=) — the guard shape we
/// can derive a difference measure from?
bool is_relational(const expr2tc &e)
{
  return is_greaterthan2t(e) || is_greaterthanequal2t(e) || is_lessthan2t(e) ||
         is_lessthanequal2t(e);
}

/// True iff @p e is a disequality `a != b`. Treated as a "guard shape"
/// for the certifier: while `a != b` holds, the loop runs; either `a -
/// b` or `b - a` must strictly decrease toward 0 — we emit BOTH
/// candidates and prove termination if EITHER discharges.
bool is_disequality(const expr2tc &e)
{
  return is_notequal2t(e);
}

/// Try to expand a `FUNCTION_CALL` to a "pure helper" into the
/// equivalent sequence of `assignt` entries by walking the callee's
/// straight-line body. On success, returns true and appends the
/// expanded assigns to @p out; on any disqualifying shape returns
/// false (the caller treats the call as a rejection).
///
/// Purity criteria — the callee must be:
///   * Body-available, non-hidden, non-recursive.
///   * Straight-line: no internal GOTO, no inner function call (other
///     than nondet helpers, which are handled through the assignment
///     hoisting the frontend does), no RETURN before END_FUNCTION.
///   * Composed of at most kMaxInlineAssigns ASSIGN/DECL/DEAD/SKIP/
///     LOCATION/END_FUNCTION instructions.
///   * All ASSIGNs targeting scalars or exempt dereferences (memory
///     stores are filtered by the same `touches_memory` check used
///     elsewhere).
///
/// The caller's actual arguments are substituted for the callee's
/// formal parameters via a prefix of synthesized assigns: each formal
/// `f_i` gets `f_i = actual_i` prepended before the body, and the call's own
/// lhs is assigned the returned expression after it.
bool try_inline_pure_helper(
  const goto_programt::instructiont &call_instr,
  const goto_functionst &goto_functions,
  const std::set<expr2tc> &exempt_derefs,
  std::vector<assignt> &out)
{
  static constexpr size_t kMaxInlineAssigns = 16;

  const code_function_call2t &c = to_code_function_call2t(call_instr.code);
  if (!is_symbol2t(c.function))
    return false;
  irep_idt callee_name = to_symbol2t(c.function).thename;
  auto it = goto_functions.function_map.find(callee_name);
  if (it == goto_functions.function_map.end())
    return false;
  const goto_functiont &callee = it->second;
  if (!callee.body_available || callee.body.hide)
    return false;

  // Walk the callee body up to its RETURN, collecting ASSIGNs, but reject
  // anything else
  // (GOTO/inner FUNCTION_CALL/ASSERT/ASSUME/OTHER/THROW).
  std::vector<assignt> body_assigns;
  expr2tc result;
  for (const auto &cins : callee.body.instructions)
  {
    switch (cins.type)
    {
    case SKIP:
    case LOCATION:
    case DEAD:
    case DECL:
    case END_FUNCTION:
      continue;
    case ASSIGN:
    case RETURN:
      break;
    default:
      return false;
    }
    if (cins.is_return())
    {
      result = to_code_return2t(cins.code).operand;
      break;
    }
    const code_assign2t &ca = to_code_assign2t(cins.code);
    if (
      touches_memory(ca.target, exempt_derefs) ||
      touches_memory(ca.source, exempt_derefs))
      return false;
    body_assigns.push_back({ca.target, ca.source});
    if (body_assigns.size() > kMaxInlineAssigns)
      return false;
  }
  if (!is_nil_expr(c.ret))
  {
    if (
      is_nil_expr(result) || touches_memory(c.ret, exempt_derefs) ||
      touches_memory(result, exempt_derefs))
      return false;
    body_assigns.push_back(
      {c.ret,
       result->type == c.ret->type ? result
                                   : typecast2tc(c.ret->type, result)});
  }
  if (body_assigns.empty())
    return true; // pure no-op helper (e.g. an empty `void` body)

  // Prepend formal := actual assigns. The callee's `code_type2t::
  // argument_names` lists the formal parameter symbol ids; the caller
  // provides matching positional actuals in `c.operands`. Skip any
  // formal whose name is empty (rare; means the frontend dropped the
  // name, in which case we can't bind it safely — bail).
  if (!is_code_type(callee.type))
    return false;
  const code_type2t &ct = to_code_type(callee.type);
  if (ct.argument_names.size() != c.operands.size())
    return false;
  for (size_t i = 0; i < ct.argument_names.size(); ++i)
  {
    const irep_idt &formal_name = ct.argument_names[i];
    if (formal_name.empty())
      return false;
    expr2tc lhs = symbol2tc(ct.arguments[i], formal_name);
    expr2tc rhs = c.operands[i];
    if (
      touches_memory(lhs, exempt_derefs) || touches_memory(rhs, exempt_derefs))
      return false;
    out.push_back({lhs, rhs});
  }
  for (const auto &ba : body_assigns)
    out.push_back(ba);
  return true;
}

/// True iff @p instr is a `FUNCTION_CALL` to a helper that has no effect
/// on whether the loop terminates. The SV-COMP convention has these
/// helpers either no-op the property entirely (`__VERIFIER_assume` is
/// `assume(c)` — a path filter that doesn't change state or whether the
/// loop runs forever) or end the program via abort if the predicate
/// fails (`assert`, `reach_error`, `__assert_fail`, `abort`, `exit`, or a
/// function that aborts unless its argument holds). An execution that aborts is
/// *terminating*, so for the termination property these are equivalent to a
/// no-op: they neither preserve nor invent infinite executions, and their
/// counterfactual (where the assert didn't fire) is the path the
/// certifier already analyses.
///
/// We let these survive `collect_straight_line` / Shape B's span
/// collector so loop bodies of the form `foo(); assert(P);
/// bar();` are recognized — without this filter the certifier rejects
/// every such loop and the user has to manually strip the assertions
/// before analysis.
bool is_termination_irrelevant_call(
  const goto_programt::instructiont &instr,
  const goto_functionst *goto_functions)
{
  if (!instr.is_function_call())
    return false;
  const code_function_call2t &c = to_code_function_call2t(instr.code);
  if (!is_symbol2t(c.function))
    return false;
  irep_idt fname = to_symbol2t(c.function).thename;
  static const char *allowlist[] = {
    "c:@F@__VERIFIER_assume",
    "c:@F@assert",
    "c:@F@__assert_fail",
    "c:@F@reach_error",
    "c:@F@abort",
    "c:@F@exit"};
  for (const char *nm : allowlist)
    if (fname == nm)
      return true;
  return goto_functions && aborts_unless_argument(instr.code, *goto_functions);
}

/// Whether @p instr calls a library function that does not return.
bool ends_program(const goto_programt::instructiont &instr)
{
  if (!instr.is_function_call())
    return false;
  const expr2tc &function = to_code_function_call2t(instr.code).function;
  if (!is_symbol2t(function))
    return false;
  const irep_idt &name = to_symbol2t(function).thename;
  return name == "c:@F@abort" || name == "c:@F@exit" ||
         name == "c:@F@__assert_fail";
}

/// True if @p e contains a memory-dependent subexpression (dereference,
/// array index, struct/union member, byte op). Such expressions can't
/// be handed to the solver directly — they need symex's dereferencing
/// and memory model to be resolved first. We only build obligations
/// from scalar (symbol/constant/arithmetic) expressions, so loops whose
/// guard or transition touch memory are out of scope for this pass and
/// must fall back to UNKNOWN rather than crash the solver.
///
/// The optional @p exempt_derefs set lists `dereference2t` expressions
/// that the caller has proven safe to treat as scalars (e.g. dereferences
/// of loop-invariant pointers with distinct allocation provenance). A
/// deref appearing structurally in @p exempt_derefs is NOT counted as a
/// memory touch — but any other deref, index, or member access still is.
bool touches_memory(const expr2tc &e, const std::set<expr2tc> &exempt_derefs)
{
  if (is_nil_expr(e))
    return false;
  if (is_dereference2t(e) && exempt_derefs.contains(e))
    return false;
  if (
    is_dereference2t(e) || is_index2t(e) || is_member2t(e) ||
    is_byte_extract2t(e) || is_byte_update2t(e))
    return true;
  bool found = false;
  e->foreach_operand([&](const expr2tc &op) {
    if (!found)
      found = touches_memory(op, exempt_derefs);
  });
  return found;
}

/// Collect every `dereference2t` subexpression appearing in @p e into
/// @p out (keyed structurally). Other memory operations (index, member,
/// byte ops) are not collected — the caller separately rejects loops
/// that contain them. We only look at dereferences because the only
/// memory-handling extension supported here is treating a loop-invariant
/// `*p` as a scalar.
void collect_derefs(const expr2tc &e, std::set<expr2tc> &out)
{
  if (is_nil_expr(e))
    return;
  if (is_dereference2t(e))
  {
    out.insert(e);
    // Don't recurse into the pointer expression — we only care that the
    // deref ITSELF can be treated as a scalar; the pointer being indexed
    // is not part of the scalar arithmetic.
    return;
  }
  e->foreach_operand([&](const expr2tc &op) { collect_derefs(op, out); });
}

/// Peel surrounding `typecast2t`s off @p e, returning the innermost
/// non-typecast expression. Useful for inspecting an rhs like
/// `(int*) malloc(...)` where the cast is incidental to the analysis.
const expr2tc &peel_typecasts(const expr2tc &e)
{
  const expr2tc *cur = &e;
  while (!is_nil_expr(*cur) && is_typecast2t(*cur))
    cur = &to_typecast2t(*cur).from;
  return *cur;
}

/// Walk the function prefix from entry to the loop @p head along the
/// single dominator path and build a map from each symbol's name to the
/// rhs of its (typecast-peeled) assignment on that path. The walk is the
/// same single-path traversal collect_seeds uses: at each conditional IF
/// we ask reaches_head whether the fall-through or the jump branch leads
/// to the loop head; if exactly one does, we follow it. If both branches
/// reach the head the prefix isn't a single dominator path (a merge of
/// two assignments to the same pointer could give a non-dominating fact)
/// and we bail. The has_invalid flag is set on any unsupported prefix
/// instruction (FUNCTION_CALL, OTHER, RETURN, back-edge, multi-target
/// GOTO, jump target reached from outside an accepted IF), at which point
/// callers (notably the deref-substitution check) treat the prefix as
/// unsafe and refuse the substitution.
struct prefix_defst
{
  std::map<irep_idt, expr2tc> defs;
  bool has_invalid = false;

  /// Forget what a write through a pointer may have changed.
  void write_memory(const loop_skipt *skip)
  {
    if (!skip)
      defs.clear();
    else
      for (const irep_idt &n : skip->address_taken)
        defs.erase(n);
  }
};
prefix_defst scan_prefix_defs(
  const goto_programt &body,
  goto_programt::const_targett head,
  const goto_functionst *goto_functions,
  const loop_skipt *skip = nullptr)
{
  prefix_defst out;
  std::set<unsigned> justified_targets;
  // Loop heads in this function are always justified targets on a
  // forward walk: their only "extra" incoming edge is the back-edge,
  // and the back-edge fires only after we've already entered the loop
  // body. On the dominator path from function entry, hitting a loop
  // head from the forward direction is exactly the path we want to
  // take. Mark all of them up front. This includes the containing
  // outer loop when we analyse a nested inner — the outer head
  // dominates the inner head and must be traversable, not treated as
  // an unjustified merge.
  //
  // Mark BOTH the effective head (map key) and the original head
  // (entry.original_head_locnum). They differ when
  // --interval-analysis has inserted ASSUMEs at the back-edge
  // target — the back-edge actually lands on the original head
  // (the ASSUME), not the effective head (the IF), so the walker
  // encounters the original locnum first.
  if (skip)
    for (const auto &kv : skip->by_head_locnum)
    {
      justified_targets.insert(kv.first);
      if (kv.second.original_head_locnum != 0)
        justified_targets.insert(kv.second.original_head_locnum);
    }

  for (auto it = body.instructions.begin(); it != head;)
  {
    // If we hit the head of an earlier loop in the function, skip past
    // its back-edge instead of treating the loop body as part of the
    // dominator prefix. The loop's body is not on the dominator path
    // from function entry to the analysed loop's head — only the
    // loop's entry and exit are. The loop's modified set invalidates
    // any tracked defs for variables it could have written.
    //
    // A loop is "earlier" iff its back-edge lies strictly before the
    // analysed loop's head. Loops whose back is at-or-past the head
    // are NOT earlier — they're either the analysed loop itself
    // (already excluded by the driver) or they CONTAIN the analysed
    // loop. Skipping past a containing loop's back would jump RIGHT
    // OVER the analysed loop's head, walking the iterator off the
    // dominator path.
    if (skip)
    {
      auto skip_it = skip->by_head_locnum.find(it->location_number);
      // A containing loop's modified symbols are dropped too: its
      // back-edge re-enters its head after the body has run, so a def
      // made before that head need not hold there.
      if (skip_it != skip->by_head_locnum.end())
      {
        for (const irep_idt &n : skip_it->second.modified)
          out.defs.erase(n);
        if (skip_it->second.writes_memory)
          out.write_memory(skip);
        if (skip_it->second.back->location_number < head->location_number)
        {
          // The loop's exit-target label is the natural landing point
          // after the loop exits; mark it as justified so the walker
          // doesn't bail when it lands there.
          if (skip_it->second.exit_target_locnum != 0)
            justified_targets.insert(skip_it->second.exit_target_locnum);
          it = std::next(skip_it->second.back);
          continue;
        }
      }
    }
    if (it->is_target() && !justified_targets.contains(it->location_number))
    {
      // Reached a merge point we didn't justify by an accepted IF jump:
      // some other edge can land here, so the dominator-path assumption
      // breaks.
      out.has_invalid = true;
      return out;
    }
    if (
      it->is_skip() || it->is_location() || it->type == DECL ||
      it->type == DEAD)
    {
      ++it;
      continue;
    }
    // Termination markers ASSERT(0) and the assume-abort-marker-style
    // FUNCTION_CALL helpers inserted by goto_termination behave like
    // SKIP for the dominator-prefix walk: an aborting execution
    // terminates, so they cannot mutate state visible at the head.
    if (it->is_assert())
    {
      ++it;
      continue;
    }
    if (is_termination_irrelevant_call(*it, goto_functions))
    {
      ++it;
      continue;
    }
    // ASSUMEs from --interval-analysis (and inductive-step preamble
    // markers from goto_termination's havoc machinery). They constrain
    // values but don't introduce new merge points and don't modify
    // any symbol's def — treat as pass-through.
    if (it->is_assume())
    {
      ++it;
      continue;
    }
    if (it->is_assign())
    {
      const code_assign2t &a = to_code_assign2t(it->code);
      if (is_symbol2t(a.target))
      {
        // A copy takes the value the source has here, which may change later.
        expr2tc value = peel_typecasts(a.source);
        if (is_symbol2t(value))
        {
          auto def = out.defs.find(to_symbol2t(value).thename);
          value = def == out.defs.end() ? expr2tc() : def->second;
        }
        if (is_nil_expr(value))
          out.defs.erase(to_symbol2t(a.target).thename);
        else
          out.defs[to_symbol2t(a.target).thename] = value;
      }
      else
        out.write_memory(skip);
      ++it;
      continue;
    }
    if (
      it->is_goto() && !is_true(it->guard) && !it->is_backwards_goto() &&
      it->targets.size() == 1)
    {
      auto tgt = it->targets.front();
      bool fall_reaches = reaches_head(std::next(it), head, it);
      bool jump_reaches = reaches_head(tgt, head, it);
      // If both branches reach the head, two assignments before the merge
      // could disagree on a tracked pointer's value. Bail.
      if (fall_reaches == jump_reaches)
      {
        out.has_invalid = true;
        return out;
      }
      if (fall_reaches)
      {
        ++it; // follow fall-through
        continue;
      }
      justified_targets.insert(tgt->location_number);
      it = tgt; // follow the jump
      continue;
    }
    // FUNCTION_CALL, OTHER, RETURN, back-edge, multi-target GOTO, etc.:
    // any of these may mutate memory or break the single-path walk in a
    // way we don't track.
    out.has_invalid = true;
    return out;
  }
  return out;
}

/// Name the object pointer @p p points to at the loop head: a local whose
/// address was taken, or the allocation expression, identified by its address.
/// Empty if the prefix does not say.
std::string pointer_cell_identity(const irep_idt &p, const prefix_defst &defs)
{
  auto it = defs.defs.find(p);
  if (defs.has_invalid || it == defs.defs.end())
    return {};
  const expr2tc &src = it->second;
  if (is_sideeffect2t(src))
  {
    auto k = to_sideeffect2t(src).kind;
    if (
      k != sideeffect2t::allockind::malloc &&
      k != sideeffect2t::allockind::realloc &&
      k != sideeffect2t::allockind::alloca)
      return {};
    char buf[32];
    std::snprintf(
      buf, sizeof(buf), "alloc:%p", static_cast<const void *>(src.get()));
    return buf;
  }
  // Richer lvalues (a[i].f) are not pointer-disjoint in general.
  if (is_address_of2t(src) && is_symbol2t(to_address_of2t(src).ptr_obj))
    return "local:" +
           id2string(to_symbol2t(to_address_of2t(src).ptr_obj).thename);
  return {};
}

/// Attempt to emit an inner-loop summary as a flat assigns sequence,
/// for use inside Shape B branch arms (where the arm's contents are
/// otherwise restricted to straight-line assigns).
///
/// Returns true iff @p it points at the head of a loop whose head
/// location number is in @p skip's by_head_locnum map AND that loop
/// matches the conservative monotone-counter shape (see the longer
/// comment in recognize_loop's body parser). On true, @p out_assigns
/// is filled with the refined `pre_sym := v` capture + `v := ite(...)`
/// post-update ASSIGNs, and @p out_advance is set to one past the
/// inner's back-edge — the caller advances its iterator there.
///
/// All-or-nothing: any check that fails returns false WITHOUT
/// modifying @p out_assigns, so the caller can cleanly fall back to
/// today's behaviour (reject the arm as unrecognized). We refuse to
/// emit the pure-havoc fallback here: a Shape B arm has no place to
/// carry the `!G_inner` post-condition that pure havoc relies on, so
/// emitting just the havoc assigns would be unsound.
bool try_emit_inner_summary_assigns(
  goto_programt::const_targett it,
  const loop_skipt *skip,
  const std::map<expr2tc, expr2tc> &deref_map,
  std::vector<assignt> &out_assigns,
  goto_programt::const_targett &out_advance)
{
  if (!skip || !it->is_goto())
    return false;
  auto skip_it = skip->by_head_locnum.find(it->location_number);
  if (skip_it == skip->by_head_locnum.end())
    return false;
  const auto &inner = skip_it->second;

  // 1. Match `c > 0` (positive form) or `c <= 0` (stored form).
  if (is_nil_expr(inner.guard))
    return false;
  expr2tc anchor_orig;
  {
    expr2tc g = inner.guard;
    if (is_not2t(g))
    {
      expr2tc pos = to_not2t(g).value;
      if (is_greaterthan2t(pos))
      {
        const greaterthan2t &gt = to_greaterthan2t(pos);
        if (
          is_constant_int2t(gt.side_2) &&
          to_constant_int2t(gt.side_2).value == 0)
          anchor_orig = gt.side_1;
      }
    }
    else if (is_lessthanequal2t(g))
    {
      const lessthanequal2t &le = to_lessthanequal2t(g);
      if (
        is_constant_int2t(le.side_2) && to_constant_int2t(le.side_2).value == 0)
        anchor_orig = le.side_1;
    }
  }
  if (is_nil_expr(anchor_orig))
    return false;

  // 2. Walk body, collect per-scalar ±1 steps.
  std::map<irep_idt, int> steps;
  std::map<irep_idt, expr2tc> var_orig;
  for (auto bp = std::next(it); bp != inner.back; ++bp)
  {
    if (
      bp->is_skip() || bp->is_location() || bp->type == DEAD ||
      bp->type == DECL)
      continue;
    if (!bp->is_assign())
      return false;
    const code_assign2t &a = to_code_assign2t(bp->code);
    expr2tc lhs_s = subst_parallel(a.target, deref_map);
    expr2tc rhs_s = subst_parallel(a.source, deref_map);
    if (!is_symbol2t(lhs_s))
      return false;
    const irep_idt &lname = to_symbol2t(lhs_s).thename;
    int step = 0;
    if (is_add2t(rhs_s))
    {
      const add2t &ad = to_add2t(rhs_s);
      if (
        is_symbol2t(ad.side_1) && to_symbol2t(ad.side_1).thename == lname &&
        is_constant_int2t(ad.side_2) && to_constant_int2t(ad.side_2).value == 1)
        step = 1;
      else if (
        is_symbol2t(ad.side_2) && to_symbol2t(ad.side_2).thename == lname &&
        is_constant_int2t(ad.side_1) && to_constant_int2t(ad.side_1).value == 1)
        step = 1;
    }
    else if (is_sub2t(rhs_s))
    {
      const sub2t &sb = to_sub2t(rhs_s);
      if (
        is_symbol2t(sb.side_1) && to_symbol2t(sb.side_1).thename == lname &&
        is_constant_int2t(sb.side_2) && to_constant_int2t(sb.side_2).value == 1)
        step = -1;
    }
    if (step == 0)
      return false;
    if (steps.contains(lname))
      return false;
    steps[lname] = step;
    var_orig[lname] = a.target;
  }
  if (steps.empty())
    return false;

  // 3. Anchor must be modified with step -1.
  expr2tc anchor_rewritten = subst_parallel(anchor_orig, deref_map);
  if (!is_symbol2t(anchor_rewritten))
    return false;
  const irep_idt &anchor_name = to_symbol2t(anchor_rewritten).thename;
  auto anchor_step_it = steps.find(anchor_name);
  if (anchor_step_it == steps.end() || anchor_step_it->second != -1)
    return false;

  // 4. Build refined assigns.
  char salt[64];
  std::snprintf(salt, sizeof(salt), "$rank_nest_pre$%u$", it->location_number);
  expr2tc anchor_orig_lhs = var_orig[anchor_name];
  expr2tc anchor_s = subst_parallel(anchor_orig_lhs, deref_map);
  type2tc anchor_t = anchor_s->type;

  std::vector<assignt> assigns;
  std::map<irep_idt, expr2tc> pre_map;
  for (const auto &kv : steps)
  {
    const irep_idt &name = kv.first;
    expr2tc v_orig_lhs = var_orig[name];
    expr2tc v_s = subst_parallel(v_orig_lhs, deref_map);
    std::string pre_name = std::string(salt) + id2string(name);
    expr2tc pre_sym = symbol2tc(v_s->type, pre_name);
    pre_map[name] = pre_sym;
    assignt seed;
    seed.lhs = pre_sym;
    seed.rhs = v_orig_lhs;
    assigns.push_back(std::move(seed));
  }
  expr2tc anchor_pre = pre_map[anchor_name];
  expr2tc zero_t = constant_int2tc(anchor_t, BigInt(0));
  expr2tc pos_pre = greaterthan2tc(anchor_pre, zero_t);
  for (const auto &kv : steps)
  {
    const irep_idt &name = kv.first;
    int k = kv.second;
    expr2tc v_orig_lhs = var_orig[name];
    expr2tc v_s = subst_parallel(v_orig_lhs, deref_map);
    expr2tc v_pre = pre_map[name];
    expr2tc anchor_cast = (anchor_t == v_s->type)
                            ? anchor_pre
                            : expr2tc(typecast2tc(v_s->type, anchor_pre));
    expr2tc rhs_post;
    if (k == 1)
      rhs_post = add2tc(v_s->type, v_pre, anchor_cast);
    else
      rhs_post = sub2tc(v_s->type, v_pre, anchor_cast);
    expr2tc rhs_ite = if2tc(v_s->type, pos_pre, rhs_post, v_pre);
    assignt up;
    up.lhs = v_orig_lhs;
    up.rhs = rhs_ite;
    assigns.push_back(std::move(up));
  }

  out_assigns = std::move(assigns);
  out_advance = std::next(inner.back);
  return true;
}

/// Collect straight-line assigns in [@p first, @p last). Returns false if
/// any instruction is anything other than DECL/ASSIGN/skip/location/DEAD,
/// or a memory-touching assign — the caller treats that as an unrecognized
/// body shape. ASSIGNs are appended to @p out in program order. The
/// @p exempt_derefs set lists dereferences already proven safe to treat as
/// scalars (see compute_safe_derefs); they don't count as memory touches.
bool collect_straight_line(
  goto_programt::const_targett first,
  goto_programt::const_targett last,
  std::vector<assignt> &out,
  const std::set<expr2tc> &exempt_derefs = {},
  const goto_functionst *goto_functions = nullptr,
  const loop_skipt *loop_skip = nullptr,
  const std::map<expr2tc, expr2tc> *deref_map = nullptr,
  const std::set<expr2tc> *elidable_write_targets = nullptr)
{
  for (auto it = first; it != last;)
  {
    // Inline-summary a strict-monotone inner loop encountered inside
    // this arm — Shape B IF/else with an inner loop in one or both
    // branches (e.g. b.18-alloca). Only the refined monotone-counter
    // shape is acceptable here; the pure-havoc fallback needs a
    // path-cond that a flat arm-assigns vector can't carry, so we
    // reject and let the outer parser bail.
    if (loop_skip && deref_map && it->is_goto())
    {
      std::vector<assignt> summary_assigns;
      goto_programt::const_targett advance_to;
      if (
        try_emit_inner_summary_assigns(
          it, loop_skip, *deref_map, summary_assigns, advance_to))
      {
        for (assignt &a : summary_assigns)
          out.push_back(std::move(a));
        it = advance_to;
        continue;
      }
    }
    if (it->is_assign())
    {
      const code_assign2t &a = to_code_assign2t(it->code);
      // Elide writes-through-pointers to memory the loop never
      // reads. compute_safe_derefs has confirmed the LHS deref
      // doesn't appear anywhere as a read; the write therefore has
      // no effect on the guard or any other body expression, so it
      // can't influence whether the loop terminates.
      if (
        elidable_write_targets != nullptr && is_dereference2t(a.target) &&
        elidable_write_targets->contains(a.target))
      {
        ++it;
        continue;
      }
      if (
        touches_memory(a.target, exempt_derefs) ||
        touches_memory(a.source, exempt_derefs))
        return false;
      out.push_back({a.target, a.source});
      ++it;
      continue;
    }
    if (
      it->is_skip() || it->is_location() || it->type == DEAD ||
      it->type == DECL)
    {
      ++it;
      continue;
    }
    // Kept in program order: the predicate constrains the state here, which
    // later assigns may change before the next loop head. Memory-touching
    // predicates are skipped (we can't lower them safely).
    if (it->is_assume())
    {
      if (
        !is_nil_expr(it->guard) && !is_true(it->guard) &&
        !touches_memory(it->guard, exempt_derefs) &&
        !contains_sideeffect(it->guard))
        out.push_back({expr2tc(), it->guard});
      ++it;
      continue;
    }
    // FUNCTION_CALL to a termination-irrelevant helper (assert, assume,
    // abort, exit, ...) — skip; see `is_termination_irrelevant_call`.
    if (is_termination_irrelevant_call(*it, goto_functions))
    {
      ++it;
      continue;
    }
    // FUNCTION_CALL to a pure helper (straight-line body, no calls of
    // its own, no memory writes) — inline the callee body's assigns
    // here, after prepending formal := actual binding assigns. See
    // `try_inline_pure_helper`.
    if (
      (it->is_function_call() && goto_functions != nullptr) &&
      (try_inline_pure_helper(*it, *goto_functions, exempt_derefs, out)))

    {
      ++it;
      continue;
    }

    return false;
  }
  return true;
}

/// Variables the loop body may change.
struct changed_varst
{
  // Pointers in this set are NOT loop-invariant, so their read derefs are
  // unsafe to substitute with scalars. Write-only targets don't care (they get
  // elided, not substituted).
  std::set<irep_idt> assigned;
  // Pointers assigned something other than an offset from themselves, which is
  // all that keeps them in the same object (C17 6.5.6p8).
  std::set<irep_idt> repointed;
};

changed_varst find_changed_vars(
  const loopst &loop,
  goto_programt::const_targett body_begin,
  goto_programt::const_targett back,
  const goto_functionst *goto_functions,
  const loop_skipt *loop_skip)
{
  changed_varst out;
  for (auto it = body_begin; it != back; ++it)
  {
    if (!it->is_assign())
      continue;
    const code_assign2t &a = to_code_assign2t(it->code);
    if (!is_symbol2t(a.target))
      continue;
    const irep_idt &name = to_symbol2t(a.target).thename;
    out.assigned.insert(name);
    const expr2tc &src = peel_typecasts(a.source);
    if (
      !(is_add2t(src) && (to_add2t(src).side_1 == a.target ||
                          to_add2t(src).side_2 == a.target)) &&
      !(is_sub2t(src) && to_sub2t(src).side_1 == a.target))
      out.repointed.insert(name);
  }
  // A callee, or a write through a pointer to the pointer, may repoint it too.
  std::set<irep_idt> indirect;
  const bool calls = std::any_of(body_begin, back, [&](const auto &ins) {
    return ins.is_function_call() &&
           !is_termination_irrelevant_call(ins, goto_functions);
  });
  if (calls)
    for (const expr2tc &v : loop.get_modified_loop_vars())
      collect_symbol_names(v, indirect);
  if (loop.writes_memory())
    indirect.insert(
      loop_skip->address_taken.begin(), loop_skip->address_taken.end());
  out.assigned.insert(indirect.begin(), indirect.end());
  out.repointed.insert(indirect.begin(), indirect.end());
  return out;
}

/// Inspect every expression mentioned in the loop body (instructions
/// (head, back)) plus the loop's guard; collect all dereference2t
/// subexpressions; check that EVERY dereference is of the shape `*p`
/// where p is a plain symbol with distinct-allocation provenance from
/// the function prefix, and that p is not assigned anywhere in the loop
/// body. On success, populate @p out_exempt with the set of safe
/// dereferences and @p out_map with a substitution from each deref to a
/// fresh free symbol of the appropriate scalar type — the rest of the
/// pipeline runs on the scalar-substituted expressions and never sees a
/// dereference. Returns true on success; on failure (any deref not safe)
/// returns false with both outputs empty, and the caller proceeds with
/// the original (memory-touching) rejection.
///
/// Soundness rationale: each loop-invariant pointer dereferences a fixed
/// memory cell every iteration, so morally `*p` IS a scalar. Distinct
/// allocations (malloc/realloc/alloca/address_of of distinct locals)
/// cannot alias each other by C semantics, so substituting each `*p` with
/// a DISTINCT fresh symbol is sound even when several derefs appear.
bool compute_safe_derefs(
  const loopst &loop,
  goto_programt::const_targett head,
  goto_programt::const_targett body_begin,
  goto_programt::const_targett back,
  const expr2tc &guard,
  const goto_programt &fn_body,
  std::set<expr2tc> &out_exempt,
  std::map<expr2tc, expr2tc> &out_map,
  std::set<expr2tc> &out_elidable_write_targets,
  ranking_loopt &rl,
  const goto_functionst *goto_functions,
  const loop_skipt *loop_skip = nullptr)
{
  out_exempt.clear();
  out_map.clear();
  out_elidable_write_targets.clear();

  // First pass: collect derefs separately by role. A deref that ONLY
  // appears as the simple top-level target of an ASSIGN (e.g. `*d = c`
  // where `d` is body-modified) is a write-through-pointer to memory
  // we never read. Eliding such writes is sound for termination
  // analysis — the loop's iteration count depends on the guard and
  // read values, not on the memory it writes.
  std::set<expr2tc> read_derefs;
  std::set<expr2tc> write_only_targets;
  collect_derefs(guard, read_derefs);
  for (auto it = body_begin; it != back; ++it)
  {
    if (it->is_assign())
    {
      const code_assign2t &a = to_code_assign2t(it->code);
      collect_derefs(a.source, read_derefs);
      if (is_dereference2t(a.target))
      {
        // Simple `*p = ...` write. Track for elision unless the same
        // deref is also used as a read elsewhere (handled below).
        write_only_targets.insert(a.target);
      }
      else
      {
        // Complex LHS (index, member, ...). Treat its derefs as reads
        // -- substituting them with scalars wouldn't preserve the
        // structural address computation.
        collect_derefs(a.target, read_derefs);
      }
    }
    else if (it->is_goto() && !is_nil_expr(it->guard))
      collect_derefs(it->guard, read_derefs);
  }

  // A deref that appears both as a read AND as a write-target is NOT
  // write-only -- the read constrains the rank/guard. Promote it back
  // to read_derefs.
  std::erase_if(write_only_targets, [&](const expr2tc &d) {
    return read_derefs.contains(d);
  });

  if (read_derefs.empty() && write_only_targets.empty())
    return true; // nothing to do; existing pipeline handles it

  const changed_varst changed =
    find_changed_vars(loop, body_begin, back, goto_functions, loop_skip);

  // Validate each READ deref: pointer must be a plain symbol, loop-
  // invariant, have distinct-allocation provenance in the prefix, AND
  // its memory cell must be disjoint from every other dereffed
  // pointer's cell.
  prefix_defst defs =
    scan_prefix_defs(fn_body, head, goto_functions, loop_skip);
  std::set<std::string> seen_cells;
  auto add_pointee = [&rl](const std::string &cell) {
    static const std::string local = "local:";
    if (cell.starts_with(local))
      rl.pointees.insert(cell.substr(local.size()));
  };
  for (const expr2tc &d : read_derefs)
  {
    const dereference2t &deref = to_dereference2t(d);
    if (!is_symbol2t(deref.value))
      return false;
    const irep_idt &p = to_symbol2t(deref.value).thename;
    if (changed.assigned.contains(p))
      return false;
    std::string cell = pointer_cell_identity(p, defs);
    if (cell.empty())
      return false;
    if (!seen_cells.insert(cell).second)
      return false; // two pointers share this cell — aliasing risk
    add_pointee(cell);
  }

  // Write-only targets: the pointer can be body-assigned (e.g. `d++;
  // *d = c`), as we elide the write entirely. We still require the target to
  // be a plain `*p` (no compound addressing), and the object it is in to be
  // none that the body reads through another pointer.
  for (const expr2tc &d : write_only_targets)
  {
    const dereference2t &deref = to_dereference2t(d);
    if (!is_symbol2t(deref.value))
      return false;
    const irep_idt &p = to_symbol2t(deref.value).thename;
    const std::string cell = changed.repointed.contains(p)
                               ? std::string()
                               : pointer_cell_identity(p, defs);
    if (cell.empty() ? !seen_cells.empty() : seen_cells.contains(cell))
      return false;
    if (cell.empty())
      rl.unresolved_write = true;
    add_pointee(cell);
  }

  // Build the substitution map for READ derefs only. Write-only
  // targets do NOT get a map entry — the body parser elides their
  // assigns instead.
  for (const expr2tc &d : read_derefs)
  {
    const dereference2t &deref = to_dereference2t(d);
    const irep_idt &p = to_symbol2t(deref.value).thename;
    char buf[64];
    std::snprintf(
      buf, sizeof(buf), "$rank_deref$%p$", static_cast<const void *>(d.get()));
    std::string sym_name = std::string(buf) + id2string(p);
    out_map[d] = symbol2tc(d->type, sym_name);
  }
  out_exempt = std::move(read_derefs);
  out_elidable_write_targets = std::move(write_only_targets);
  return true;
}

/// Try to recognize the supported loop shape. Fills @p out and returns
/// true on success. Returns false (caller treats as UNKNOWN) for any
/// shape we don't handle yet. Two body shapes are accepted:
///
///   (A) Straight-line. The instructions strictly between head and back-
///       edge are scalar ASSIGNs only (one path).
///
///   (B) A single in-body `if/else` of straight-line arms. The instruction
///       sequence between head and back-edge looks like
///         <pre-assigns>
///         IF !cond GOTO else_label
///         <then-assigns>
///         GOTO merge_label
///         else_label:
///         <else-assigns>
///         merge_label:
///         <post-assigns>
///       (the `else` arm may be empty: then `IF !cond GOTO merge_label`
///       and there is no inner GOTO/else_label). We yield two paths,
///       <pre> ++ <then> ++ <post> and <pre> ++ <else> ++ <post>; the
///       ranking obligations and invariant inductiveness must hold on
///       both.
///
/// In all cases the loop head must be `IF !(a REL b) GOTO exit` with a
/// relational guard over scalar BV operands, and the back-edge must be an
/// unconditional GOTO to the head.
bool recognize_loop(
  const loopst &loop,
  const goto_programt &fn_body,
  ranking_loopt &out,
  const goto_functionst *goto_functions = nullptr,
  const loop_skipt *loop_skip = nullptr)
{
  // Use the effective loop head (skips ASSUMEs etc. inserted by
  // --interval-analysis at the back-edge target). See
  // loopst::effective_loop_head documentation for rationale.
  out.head = loop.effective_loop_head();
  out.back = loop.get_original_loop_exit();

  if (out.head == out.back)
    return false;

  // Two shapes:
  //   - Top-test (`while (G) {B}`):
  //       head: IF !G GOTO exit
  //       body: [head+1, back)
  //       back: GOTO head (unconditional)
  //   - Bottom-test (`do {B} while (G)`):
  //       head: <first body instr>
  //       body: [head, back)
  //       back: IF G GOTO head (conditional backwards goto)
  //
  // For top-test, the guard's continue-direction is the NEGATION of
  // the head IF's branch direction (`IF !G THEN ...` means continue
  // when G).
  // For bottom-test, the guard's continue-direction IS the back
  // edge's branch condition (`IF G THEN GOTO head` means continue
  // when G).
  bool bottom_test = false;
  expr2tc pos_guard;
  if (!out.back->is_backwards_goto())
    return false;
  if (is_true(out.back->guard))
  {
    // Top-test shape. An IF that stays in the loop is a branch of the body of
    // a loop without a guard.
    if (
      !out.head->is_goto() || out.head->targets.size() != 1 ||
      out.head->targets.front()->location_number <= out.back->location_number ||
      is_nil_expr(out.head->guard) || is_true(out.head->guard))
      return false;
    pos_guard = out.head->guard;
    make_not(pos_guard);
    simplify(pos_guard);
  }
  else if (!is_nil_expr(out.back->guard))
  {
    // Bottom-test (do-while): the back edge carries the continue
    // condition directly.
    bottom_test = true;
    out.guarded_entry = false;
    pos_guard = out.back->guard;
    simplify(pos_guard);
  }
  else
    return false;

  // Compute safe dereferences: any *p where p is a loop-invariant pointer
  // with distinct-allocation provenance from the function prefix. Each is
  // substituted by a fresh scalar symbol, turning a pointer-as-scalar loop
  // (e.g. `while (*p >= 0) (*p)--;` after `p = malloc(...)`) into the
  // ordinary scalar shape the rest of the pipeline already handles. If the
  // analysis fails for any deref, we treat the loop as memory-touching and
  // fall back to UNKNOWN (the substitution either succeeds for all derefs
  // or not at all — partial substitution would be unsound).
  // Body window: top-test loops have head=IF, so the body is
  // strictly after head. Bottom-test loops have head as the first
  // body instruction, so head itself is in the body window.
  auto body_begin = bottom_test ? out.head : std::next(out.head);

  std::set<expr2tc> exempt_derefs;
  std::map<expr2tc, expr2tc> deref_map;
  std::set<expr2tc> elidable_write_targets;
  if (!compute_safe_derefs(
        loop,
        out.head,
        body_begin,
        out.back,
        pos_guard,
        fn_body,
        exempt_derefs,
        deref_map,
        elidable_write_targets,
        out,
        goto_functions,
        loop_skip))
    return false;

  // The guard is a relational atom, or a top-level conjunction or disjunction.
  // measure_candidates_from_guard reads no measure from a disjunction, which
  // leaves the loop to synthesize_linear_ranking.
  if (touches_memory(pos_guard, exempt_derefs))
    return false;
  if (
    !is_relational(pos_guard) && !is_disequality(pos_guard) &&
    !is_and2t(pos_guard) && !is_or2t(pos_guard))
    return false;
  out.guard = subst_parallel(pos_guard, deref_map);
  // Stash the map so the supporting-invariant synthesiser can rewrite
  // prefix `*p = c` assigns into seed constraints on the fresh scalar.
  out.deref_map = deref_map;

  out.paths.clear();

  // Shape (A): straight-line body — no GOTO/IF instructions between
  // head and back-edge. (For bottom-test loops, the back edge IS an
  // IF -- but it's the loop-exit conditional, not a body branch. We
  // already pinned body_begin above so we only iterate the body.)
  const bool has_internal_goto = std::any_of(
    body_begin, out.back, [](const auto &ins) { return ins.is_goto(); });
  auto rewrite = [&](std::vector<assignt> &path) {
    for (assignt &a : path)
    {
      a.lhs = subst_parallel(a.lhs, deref_map);
      a.rhs = subst_parallel(a.rhs, deref_map);
    }
  };

  // Add @p cond, or its negation, to the path condition. It holds after
  // @p path, so apply_body expresses it over the pre-iteration state. An atom
  // with a sideeffect can't be handed to the solver and is dropped, which only
  // weakens the condition.
  auto push_cond_atom = [&](
                          const expr2tc &cond,
                          bool negate,
                          const std::vector<assignt> &path,
                          std::vector<expr2tc> &cond_atoms) {
    if (is_nil_expr(cond))
      return;
    expr2tc atom = apply_body(cond, path);
    if (negate)
      make_not(atom);
    simplify(atom);
    atom = subst_parallel(atom, deref_map);
    if (!contains_sideeffect(atom))
      cond_atoms.push_back(atom);
  };

  // Move the path's ASSUMEs into its condition, over the pre-iteration state.
  auto extract_assumes =
    [&](std::vector<assignt> &path, std::vector<expr2tc> &cond_atoms) {
      std::vector<assignt> assigns;
      for (assignt &a : path)
      {
        if (is_nil_expr(a.lhs))
          push_cond_atom(a.rhs, false, assigns, cond_atoms);
        else
          assigns.push_back(std::move(a));
      }
      path = std::move(assigns);
    };

  if (!has_internal_goto)
  {
    std::vector<assignt> path;
    if (!collect_straight_line(
          body_begin,
          out.back,
          path,
          exempt_derefs,
          goto_functions,
          /*loop_skip*/ nullptr,
          /*deref_map*/ nullptr,
          &elidable_write_targets))
      return false;
    std::vector<expr2tc> cond_atoms;
    extract_assumes(path, cond_atoms);
    rewrite(path);
    out.paths.push_back({std::move(path), conjunction(cond_atoms)});
    return true;
  }

  // Shape (B): a sequence of straight-line spans and if/else blocks at
  // top level. Parse the body into a list of "blocks", each either one
  // straight-line span or one if/else pair, then enumerate paths as the
  // cartesian product. Refuse if the projected path count would exceed a
  // small cap (the solver pays per-path obligations, and the underlying
  // invariant inductiveness check pays per-path-per-atom).
  struct block_t
  {
    bool is_span; // span vs. if/else
    std::vector<assignt> span;
    std::vector<assignt> then_arm, else_arm; // if !is_span
    expr2tc if_cond; // raw IF guard (NEGATION of the C-source if-condition):
                     // then-arm runs when !if_cond holds, else-arm when if_cond
                     // holds.
    // Set when the THEN arm is an early-return out of the loop. The
    // path enumerator emits only the else-arm path with conjunct
    // `if_cond` (since the THEN side exits and contributes no
    // ranking obligation).
    bool then_returns = false;
    // For `if (c1) S1 else if (c2) S2 else S3` (nested else-if chain
    // with a common merge target). When `is_three_way` is true the
    // block has three arms taken under three disjoint path
    // conditions:
    //   Path A: !if_cond  holds                          -> then_arm
    //   Path B: if_cond  ∧ !inner_if_cond  holds          -> else_arm
    //   Path C: if_cond  ∧  inner_if_cond  holds          -> arm_c
    // `if_cond` is the outer IF's guard; `inner_if_cond` is the inner
    // IF's guard.
    bool is_three_way = false;
    expr2tc inner_if_cond;
    std::vector<assignt> arm_c;
    // Summary block (nested loop): `is_span` stays true, `span` holds
    // havoc assigns of fresh symbols to the inner's modified vars,
    // and `summary_cond` is the inner's exit guard (`!G_inner`). The
    // path enumerator treats this like a span for branching (1 path
    // contribution) but additionally appends `summary_cond` as a
    // path-cond atom after the havoc assigns.
    expr2tc summary_cond;
  };
  std::vector<block_t> blocks;
  static constexpr size_t kMaxPaths = 16;

  // const iterator so we can assign jump targets (which are const_targett)
  // back into it when we skip past an if/else block.
  goto_programt::const_targett it = body_begin;
  goto_programt::const_targett back_it = out.back;
  while (it != back_it)
  {
    // Skip skip/location/DECL/DEAD that aren't significant.
    if (
      it->is_skip() || it->is_location() || it->type == DEAD ||
      it->type == DECL)
    {
      ++it;
      continue;
    }
    // Inner loop summary: if `it` is the head of an inner natural
    // loop (known to the loop_skip map), turn the entire inner loop
    // into a summary block. Soundness: the top-level driver iterates
    // over ALL loops via `loops.get_loops()` and independently
    // proves each one terminates — if the inner doesn't terminate,
    // the function as a whole still returns UNKNOWN. So treating it
    // as a havoc-with-exit-guard block here is sound *as long as*
    // every modified symbol's type is recoverable. We require the
    // inner's modified set to be tractable (all symbols; full
    // expressions retained in `modified_vars`), no dereferences or
    // members in the modified set, and the inner's exit-target to
    // land at-or-before the outer's back-edge.
    if (loop_skip && it->is_goto())
    {
      auto skip_it = loop_skip->by_head_locnum.find(it->location_number);
      if (skip_it != loop_skip->by_head_locnum.end())
      {
        const auto &inner = skip_it->second;
        // Inner's back-edge must be strictly before the outer's
        // back-edge: this rules out the case where `it` is the
        // outer loop's own head (which we've already excluded from
        // `loop_skip`) and the malformed case where an inner's
        // back-edge falls outside the outer's body.
        if (inner.back->location_number >= back_it->location_number)
          return false;
        if (inner.modified_vars.size() != inner.modified.size())
          return false; // some modified entry wasn't a plain symbol
        // The summary continues after the inner loop, so its exits must lead
        // there or out of the outer loop. A `break` skips the guard.
        bool guard_exits = true;
        for (auto bp = it; bp != inner.back; ++bp)
          for (const auto &target : bp->targets)
          {
            const unsigned to = target->location_number;
            if (to > back_it->location_number)
              continue;
            if (to == std::next(inner.back)->location_number)
              guard_exits &= bp == it;
            else if (
              to < it->location_number || to > inner.back->location_number)
              return false;
          }

        // Attempt monotone-counter refinement before falling back to
        // pure havoc. The refinement matches the conservative shape:
        //
        //   while (c > 0) { v_1 := v_1 ± 1; ... v_n := v_n ± 1; }
        //
        // where every modified scalar v_i has exactly one assign of
        // the form `v_i := v_i + k_i` with k_i in {-1, +1} on a
        // single straight-line body path, the anchor c is one of the
        // v_i with k_c = -1, the guard is strict (`>`) so the exit
        // value is exactly 0 (no underflow for any signed/unsigned
        // BV width ≥ 1), no calls/non-exempt-memory writes appear
        // in the body, and every body write is in the rewritten-
        // scalar namespace. Under those checks the inner runs
        // exactly N = max(0, pre_c) iterations and each v_i ends
        // at v_i_pre + N * k_i exactly. All-or-nothing: any failure
        // skips the refinement and falls through to pure havoc
        // (this is the safe direction — a less precise summary
        // never causes wrong-true).
        std::vector<assignt> refined_assigns;
        bool refined = false;
        do
        {
          // 1. Extract `c > 0` from the inner's stored IR guard.
          //    The IR may store the exit guard either pre-simplified
          //    as `c <= 0` or in its `!(c > 0)` shape; accept both.
          if (is_nil_expr(inner.guard))
            break;
          expr2tc anchor_orig;
          {
            expr2tc g = inner.guard;
            // Peel a top-level NOT to recover the positive form
            // (the continue-condition), then match `c > 0`.
            if (is_not2t(g))
            {
              expr2tc pos = to_not2t(g).value;
              if (is_greaterthan2t(pos))
              {
                const greaterthan2t &gt = to_greaterthan2t(pos);
                if (
                  is_constant_int2t(gt.side_2) &&
                  to_constant_int2t(gt.side_2).value == 0)
                  anchor_orig = gt.side_1;
              }
            }
            else if (is_lessthanequal2t(g))
            {
              const lessthanequal2t &le = to_lessthanequal2t(g);
              if (
                is_constant_int2t(le.side_2) &&
                to_constant_int2t(le.side_2).value == 0)
                anchor_orig = le.side_1;
            }
          }
          if (is_nil_expr(anchor_orig))
            break;
          // 2. Walk the inner body and collect per-scalar steps.
          //    Body is [it+1, inner.back) — i.e. everything between
          //    the head IF and the back-edge GOTO. Single straight-
          //    line path: only assigns/skips/locations/DECLs/DEADs
          //    allowed. No calls, no IFs, no other GOTOs.
          //
          //    The modified-set is built FROM the body, not from
          //    inner.modified_vars (which is empty when all writes
          //    are through derefs). We require every assign to be
          //    representable in the rewritten-scalar namespace —
          //    each lhs must either already be a symbol, OR be a
          //    dereference present in the outer recognizer's
          //    deref_map (so subst_parallel rewrites it to a fresh
          //    scalar). Any other shape (member, index, byte-op)
          //    causes the detector to bail. Codex flagged this as
          //    the most common wrong-true vector: a missed write
          //    through a deref the outer didn't track.
          std::map<irep_idt, int> steps;        // rewritten-name → ±1
          std::map<irep_idt, expr2tc> var_orig; // rewritten-name → orig lhs
          bool ok = true;
          for (auto bp = std::next(it); bp != inner.back; ++bp)
          {
            if (
              bp->is_skip() || bp->is_location() || bp->type == DEAD ||
              bp->type == DECL)
              continue;
            if (!bp->is_assign())
            {
              ok = false;
              break;
            }
            const code_assign2t &a = to_code_assign2t(bp->code);
            expr2tc lhs_s = subst_parallel(a.target, deref_map);
            expr2tc rhs_s = subst_parallel(a.source, deref_map);
            // After substitution every write must land on a plain
            // symbol — otherwise we have an unexempt deref / member
            // / index write that the refinement can't model.
            if (!is_symbol2t(lhs_s))
            {
              ok = false;
              break;
            }
            const irep_idt &lname = to_symbol2t(lhs_s).thename;
            // RHS shape: lname + k or lname - k with k literal 1.
            int step = 0;
            if (is_add2t(rhs_s))
            {
              const add2t &ad = to_add2t(rhs_s);
              if (
                is_symbol_named(ad.side_1, lname) &&
                is_constant_int2t(ad.side_2) &&
                to_constant_int2t(ad.side_2).value == 1)
                step = 1;
              else if (
                is_symbol_named(ad.side_2, lname) &&
                is_constant_int2t(ad.side_1) &&
                to_constant_int2t(ad.side_1).value == 1)
                step = 1;
            }
            else if (is_sub2t(rhs_s))
            {
              const sub2t &sb = to_sub2t(rhs_s);
              if (
                is_symbol_named(sb.side_1, lname) &&
                is_constant_int2t(sb.side_2) &&
                to_constant_int2t(sb.side_2).value == 1)
                step = -1;
            }
            if (step == 0)
            {
              ok = false;
              break;
            }
            // Exactly one update per scalar on the body path.
            if (steps.contains(lname))
            {
              ok = false;
              break;
            }
            steps[lname] = step;
            // Preserve the ORIGINAL (pre-substitution) lhs so the
            // emitted ASSIGNs use the same namespace the rest of
            // the body parser does — apply_body / subst_parallel
            // downstream then handle the rewriting consistently.
            var_orig[lname] = a.target;
          }
          if (!ok)
            break;
          if (steps.empty())
            break;
          // 3. Anchor must be among the body-modified scalars with
          //    step -1. Compute anchor_name in the rewritten-scalar
          //    namespace (same as `steps`).
          expr2tc anchor_rewritten = subst_parallel(anchor_orig, deref_map);
          if (!is_symbol2t(anchor_rewritten))
            break;
          const irep_idt &anchor_name = to_symbol2t(anchor_rewritten).thename;
          auto anchor_step_it = steps.find(anchor_name);
          if (anchor_step_it == steps.end() || anchor_step_it->second != -1)
            break;
          // 4. Build the refined assigns.
          //    For each body-modified scalar v_i with step k_i:
          //      v_i := ite(anchor_pre > 0, v_i_pre + N * k_i, v_i_pre)
          //    where N = anchor_pre. The pre-state captures use
          //    location-salted fresh symbols (distinct from any
          //    other Phase 2b emission's symbols).
          char salt[64];
          std::snprintf(
            salt, sizeof(salt), "$rank_nest_pre$%u$", it->location_number);
          // Determine the anchor's rewritten BV type by looking up
          // its original lhs in var_orig and substituting.
          expr2tc anchor_orig_lhs = var_orig[anchor_name];
          expr2tc anchor_s = subst_parallel(anchor_orig_lhs, deref_map);
          type2tc anchor_t = anchor_s->type;
          // Pre-capture: seed pre_sym := v_orig for every modified
          // scalar. The capture assigns must come first so the
          // subsequent ITE-RHS can read pre_sym.
          std::map<irep_idt, expr2tc> pre_map;
          for (const auto &kv : steps)
          {
            const irep_idt &name = kv.first;
            expr2tc v_orig_lhs = var_orig[name];
            expr2tc v_s = subst_parallel(v_orig_lhs, deref_map);
            std::string pre_name = std::string(salt) + id2string(name);
            expr2tc pre_sym = symbol2tc(v_s->type, pre_name);
            pre_map[name] = pre_sym;
            assignt seed;
            seed.lhs = pre_sym;
            seed.rhs = v_orig_lhs; // capture the current (pre-inner) value
            refined_assigns.push_back(std::move(seed));
          }
          expr2tc anchor_pre = pre_map[anchor_name];
          expr2tc zero_t = constant_int2tc(anchor_t, BigInt(0));
          expr2tc pos_pre = greaterthan2tc(anchor_pre, zero_t);
          for (const auto &kv : steps)
          {
            const irep_idt &name = kv.first;
            int k = kv.second;
            expr2tc v_orig_lhs = var_orig[name];
            expr2tc v_s = subst_parallel(v_orig_lhs, deref_map);
            expr2tc v_pre = pre_map[name];
            // Width-match anchor_pre to v_s's BV width.
            expr2tc anchor_cast =
              (anchor_t == v_s->type)
                ? anchor_pre
                : expr2tc(typecast2tc(v_s->type, anchor_pre));
            expr2tc rhs_post;
            if (k == 1)
              rhs_post = add2tc(v_s->type, v_pre, anchor_cast);
            else
              rhs_post = sub2tc(v_s->type, v_pre, anchor_cast);
            expr2tc rhs_ite = if2tc(v_s->type, pos_pre, rhs_post, v_pre);
            assignt up;
            up.lhs = v_orig_lhs;
            up.rhs = rhs_ite;
            refined_assigns.push_back(std::move(up));
          }
          refined = true;
        } while (false);

        block_t b;
        b.is_span = true;
        if (refined)
        {
          // Use the refined relations. The post-condition `!G_inner`
          // is implied by `anchor := ite(pre>0, 0, pre)` (in both
          // branches anchor <= 0), so we omit it: keeping it would
          // be redundant but harmless. We omit to keep the path's
          // cond simpler for the solver.
          b.span = std::move(refined_assigns);
        }
        else
        {
          // Fall back to pure havoc + raw `!G_inner` path-cond.
          std::map<irep_idt, expr2tc> havoced = inner.modified_vars;
          for (auto bp = std::next(it); bp != inner.back; ++bp)
          {
            if (bp->is_assign())
            {
              const expr2tc &target = to_code_assign2t(bp->code).target;
              auto cell = deref_map.find(target);
              std::set<expr2tc> derefs;
              collect_derefs(target, derefs);
              if (cell != deref_map.end())
                havoced.emplace(to_symbol2t(cell->second).thename, target);
              else if (!derefs.empty() && !is_dereference2t(target))
                return false; // writes part of a `*p` scalar
            }
            else if (bp->is_function_call() && inner.writes_memory)
            {
              if (!deref_map.empty())
                return false; // the callee may write a `*p` scalar
              out.unresolved_write = true;
            }
          }
          for (const auto &kv : havoced)
          {
            const expr2tc &v = kv.second;
            char buf[64];
            std::snprintf(
              buf, sizeof(buf), "$rank_nest$%u$", it->location_number);
            std::string sym_name = std::string(buf) + id2string(kv.first);
            expr2tc fresh = symbol2tc(v->type, sym_name);
            assignt a;
            a.lhs = v;
            a.rhs = fresh;
            b.span.push_back(std::move(a));
          }
          if (guard_exits && !is_nil_expr(inner.guard))
            b.summary_cond = inner.guard;
        }
        blocks.push_back(std::move(b));
        // Advance past the inner's back-edge. The back-edge GOTO is
        // typically followed by the exit-target label, which is
        // either a real next instruction or the outer's back-edge.
        it = std::next(inner.back);
        continue;
      }
    }
    if (it->is_assign() || it->is_function_call() || it->is_assume())
    {
      // Greedily collect a straight-line span up to the next GOTO or end.
      // Termination-irrelevant FUNCTION_CALLs (assert/assume/abort/...)
      // count as part of the span — collect_straight_line will skip
      // over them. Other FUNCTION_CALLs join the span tentatively: if
      // they're pure helpers, try_inline_pure_helper will expand them;
      // otherwise collect_straight_line returns false and we bail at
      // the call site below. ASSUMEs join the span as path filters
      // kept in the span.
      auto span_begin = it;
      while (it != out.back && !it->is_goto() &&
             (it->is_assign() || it->is_skip() || it->is_location() ||
              it->type == DEAD || it->type == DECL || it->is_function_call() ||
              it->is_assume()))
        ++it;
      block_t b;
      b.is_span = true;
      if (!collect_straight_line(
            span_begin, it, b.span, exempt_derefs, goto_functions))
        return false;
      blocks.push_back(std::move(b));
      continue;
    }
    if (
      it->is_goto() && !is_true(it->guard) && !it->is_backwards_goto() &&
      it->targets.size() == 1)
    {
      // An if/else block. Same layout as before: IF !cond GOTO else_label;
      // <then>; [GOTO merge; else_label: <else>;] merge_label: ...
      auto if_target = it->targets.front();
      if (if_target->location_number <= it->location_number)
        return false; // not forward
      if (touches_memory(it->guard, exempt_derefs))
        return false;
      auto then_begin = std::next(it);
      auto then_end = then_begin;
      // Helper: are we at an inner-loop head we'd summarise inline?
      // Skip past its back-edge if so, so the arm-end scan doesn't
      // stop on the inner's head IF (a forward GOTO from the parser's
      // POV) and chop the arm in half.
      auto try_skip_inner = [&](goto_programt::const_targett &p) -> bool {
        if (!loop_skip || !p->is_goto())
          return false;
        auto sit = loop_skip->by_head_locnum.find(p->location_number);
        if (sit == loop_skip->by_head_locnum.end())
          return false;
        // Inner's back-edge must lie strictly inside the outer body
        // (between p and out.back). If it doesn't, the loop isn't
        // really nested here — bail and let the surrounding logic
        // decide.
        if (sit->second.back->location_number >= out.back->location_number)
          return false;
        p = std::next(sit->second.back);
        return true;
      };
      while (then_end != if_target && !then_end->is_return())
      {
        if (try_skip_inner(then_end))
          continue;
        if (then_end->is_goto())
          break;
        ++then_end;
      }

      // Inner-if-return shape: the THEN arm reaches a RETURN before
      // crossing `if_target`. The RETURN exits the loop, so no path
      // is generated for the THEN side. We model this as a span whose
      // path is the rest of the body starting at `if_target` (i.e.
      // the else-arm-as-loop-continuation), with the IF's guard as
      // the path's continue-condition. Body picks up at `if_target`.
      if (then_end != if_target && then_end->is_return())
      {
        // The continue side starts at `if_target` (the IF jump target,
        // which is the label past the early return). Collect everything
        // from `if_target` up to the *next* GOTO/RETURN/end (the body
        // will normally fall through to either the back-edge GOTO or
        // another in-body IF). Cap the continue span at the next
        // control transfer — the outer Shape B loop picks up from
        // there.
        if (if_target->location_number > out.back->location_number)
          return false;
        auto cont_begin = if_target;
        auto cont_end = cont_begin;
        while (cont_end != out.back && !cont_end->is_goto() &&
               !cont_end->is_return() && !cont_end->is_function_call())
          ++cont_end;
        // Build a block whose path condition is `if_cond` (taking the
        // jump = entering the continue arm) and whose assigns are the
        // continue arm's. Represent it as an if/else block with
        // empty then-arm and the continue assigns in else-arm — the
        // existing enumeration will then only generate the
        // take_else=true path (we mark `then_returns` so the
        // enumeration skips the dead side).
        block_t b;
        b.is_span = false;
        b.if_cond = it->guard;
        b.then_returns = true;
        if (!collect_straight_line(
              cont_begin,
              cont_end,
              b.else_arm,
              exempt_derefs,
              goto_functions,
              loop_skip,
              &deref_map))
          return false;
        blocks.push_back(std::move(b));
        it = cont_end;
        continue;
      }

      goto_programt::const_targett merge_label;
      if (then_end == if_target)
        merge_label = if_target; // no else
      else
      {
        if (
          !then_end->is_goto() || !is_true(then_end->guard) ||
          then_end->is_backwards_goto() || then_end->targets.size() != 1)
          return false;
        merge_label = then_end->targets.front();
        if (merge_label->location_number <= then_end->location_number)
          return false;
      }
      // The merge must not lie PAST the back-edge (that would be outside
      // the loop body). The merge IS the back-edge in the no-post-assigns
      // case (e.g. `while (G) { if (X) S1 else S2 }` with nothing after
      // the if/else); that's accepted — the outer while loop simply has
      // no post-arm.
      if (merge_label->location_number > out.back->location_number)
        return false;

      // Detect the `if (c1) S1 else if (c2) S2 else S3` shape. When
      // the ELSE-arm begins (after skip/location/decl) with another
      // IF that targets a label whose merge converges with the outer
      // IF's merge, treat the whole thing as a 3-way block.
      if (then_end != if_target)
      {
        auto inner_it = if_target;
        while (inner_it != merge_label &&
               (inner_it->is_skip() || inner_it->is_location() ||
                inner_it->type == DEAD || inner_it->type == DECL))
          ++inner_it;
        if (
          inner_it != merge_label && inner_it->is_goto() &&
          !is_true(inner_it->guard) && !inner_it->is_backwards_goto() &&
          inner_it->targets.size() == 1 &&
          !touches_memory(inner_it->guard, exempt_derefs))
        {
          auto inner_target = inner_it->targets.front();
          if (
            inner_target->location_number > inner_it->location_number &&
            inner_target->location_number <= merge_label->location_number)
          {
            // Inner then-arm runs from after the inner IF up to its
            // own GOTO (which must jump to the outer's merge_label).
            auto inner_then_begin = std::next(inner_it);
            auto inner_then_end = inner_then_begin;
            while (inner_then_end != inner_target &&
                   !inner_then_end->is_goto() && !inner_then_end->is_return())
              ++inner_then_end;
            // The inner's then-arm should end with `GOTO merge_label`
            // and the inner's else-arm should run from inner_target
            // to merge_label.
            if (
              inner_then_end != inner_target && inner_then_end->is_goto() &&
              is_true(inner_then_end->guard) &&
              !inner_then_end->is_backwards_goto() &&
              inner_then_end->targets.size() == 1 &&
              inner_then_end->targets.front() == merge_label)
            {
              block_t b;
              b.is_span = false;
              b.is_three_way = true;
              b.if_cond = it->guard;
              b.inner_if_cond = inner_it->guard;
              if (!collect_straight_line(
                    then_begin,
                    then_end,
                    b.then_arm,
                    exempt_derefs,
                    goto_functions,
                    loop_skip,
                    &deref_map))
                return false;
              if (!collect_straight_line(
                    inner_then_begin,
                    inner_then_end,
                    b.else_arm,
                    exempt_derefs,
                    goto_functions,
                    loop_skip,
                    &deref_map))
                return false;
              if (!collect_straight_line(
                    inner_target,
                    merge_label,
                    b.arm_c,
                    exempt_derefs,
                    goto_functions,
                    loop_skip,
                    &deref_map))
                return false;
              blocks.push_back(std::move(b));
              it = merge_label;
              continue;
            }
          }
        }
      }

      block_t b;
      b.is_span = false;
      b.if_cond = it->guard;
      if (!collect_straight_line(
            then_begin,
            then_end,
            b.then_arm,
            exempt_derefs,
            goto_functions,
            loop_skip,
            &deref_map))
        return false;
      if (
        then_end != if_target && !collect_straight_line(
                                   if_target,
                                   merge_label,
                                   b.else_arm,
                                   exempt_derefs,
                                   goto_functions,
                                   loop_skip,
                                   &deref_map))
        return false;
      blocks.push_back(std::move(b));
      it = merge_label;
      continue;
    }
    // Any other instruction shape (backwards/multi-target GOTO, RETURN,
    // FUNCTION_CALL, OTHER, etc.) — not handled.
    return false;
  }

  // Bound the projected number of paths up front. Each if/else doubles
  // the count; a three-way block triples it; spans don't. Refusing high
  // path counts protects the solver from a body with many branches that
  // would explode obligation work.
  size_t n_paths = 1;
  for (const block_t &b : blocks)
    if (!b.is_span)
    {
      size_t arms = b.is_three_way ? 3 : 2;
      if (n_paths > kMaxPaths / arms)
        return false;
      n_paths *= arms;
    }

  // Enumerate paths by iterating a mixed-base counter over the if/else
  // blocks. Each two-arm block contributes a digit in {0,1} (0 = then,
  // 1 = else); each three-way block contributes a digit in {0,1,2}
  // (0 = then-arm, 1 = else-arm, 2 = arm_c). The path is the
  // concatenation of every span and the chosen arm of every if/else,
  // in program order.
  std::vector<size_t> if_indices; // indices into blocks of the non-span ones
  for (size_t i = 0; i < blocks.size(); ++i)
    if (!blocks[i].is_span)
      if_indices.push_back(i);
  for (size_t path_idx = 0; path_idx < n_paths; ++path_idx)
  {
    // Decompose path_idx into a digit per if-block.
    std::vector<size_t> choices(if_indices.size(), 0);
    {
      size_t rem = path_idx;
      for (size_t k = 0; k < if_indices.size(); ++k)
      {
        size_t arms = blocks[if_indices[k]].is_three_way ? 3 : 2;
        choices[k] = rem % arms;
        rem /= arms;
      }
    }

    // Skip permutations that pick a THEN arm whose body is a
    // loop-exiting RETURN. Those arms don't contribute a path; the
    // only live arm is the else (continue) side.
    bool skip_this_path = false;
    for (size_t k = 0; k < if_indices.size(); ++k)
    {
      const block_t &b = blocks[if_indices[k]];
      if (!b.then_returns)
        continue;
      // For a then_returns block, only arm index 1 (the continue/else
      // side) is live; 0 (then) is dead.
      if (choices[k] == 0)
      {
        skip_this_path = true;
        break;
      }
    }
    if (skip_this_path)
      continue;

    std::vector<assignt> path;
    std::vector<expr2tc> cond_atoms;
    for (size_t i = 0; i < blocks.size(); ++i)
    {
      const block_t &b = blocks[i];
      if (b.is_span)
      {
        path.insert(path.end(), b.span.begin(), b.span.end());
        // Summary blocks ride on `is_span=true` with an extra
        // post-condition (`!G_inner`, the guard of the inner's exit IF);
        // attach it after the havoc assigns are in the path so apply_body's
        // substitution sees the right post-inner-loop state.
        push_cond_atom(b.summary_cond, false, path, cond_atoms);
        continue;
      }
      // Find which choice slot corresponds to this if/else.
      size_t which =
        std::find(if_indices.begin(), if_indices.end(), i) - if_indices.begin();
      size_t choice = choices[which];
      const std::vector<assignt> &arm = choice == 0   ? b.then_arm
                                        : choice == 1 ? b.else_arm
                                                      : b.arm_c;

      // Path-condition atoms. For a two-arm block, conjoin `if_cond`
      // (else) or `!if_cond` (then). For a three-way block:
      //   choice 0 (then_arm):       !if_cond
      //   choice 1 (else_arm):        if_cond ∧ !inner_if_cond
      //   choice 2 (arm_c):           if_cond ∧  inner_if_cond
      push_cond_atom(b.if_cond, choice == 0, path, cond_atoms);
      if (b.is_three_way && choice != 0)
        push_cond_atom(b.inner_if_cond, choice == 1, path, cond_atoms);
      path.insert(path.end(), arm.begin(), arm.end());
    }
    extract_assumes(path, cond_atoms);
    rewrite(path);
    out.paths.push_back({std::move(path), conjunction(cond_atoms)});
  }
  return true;
}

/// Substitute every occurrence of @p from with @p to inside @p e
/// (structural value equality on expr2tc). Used to compute m' = m after
/// the loop body's transition: replace each assigned lhs by its rhs.
expr2tc subst(const expr2tc &e, const expr2tc &from, const expr2tc &to)
{
  if (is_nil_expr(e))
    return e;
  if (e == from)
    return to;
  expr2tc r = e;
  r->Foreach_operand([&](expr2tc &op) { op = subst(op, from, to); });
  return r;
}

/// Simultaneously replace every variable that is a key of @p post by its
/// mapped expression inside @p e, in a SINGLE traversal: a replacement is
/// never re-scanned for further substitution. This gives parallel-
/// assignment semantics, unlike repeated single substitutions which would
/// let one mapping cascade into another.
expr2tc subst_parallel(const expr2tc &e, const std::map<expr2tc, expr2tc> &post)
{
  if (is_nil_expr(e))
    return e;
  auto it = post.find(e);
  if (it != post.end())
    return it->second;
  expr2tc r = e;
  r->Foreach_operand([&](expr2tc &op) { op = subst_parallel(op, post); });
  return r;
}

/// Whether converting @p from to @p to keeps every value (C17 6.3.1.3p1).
bool preserves_value(const type2tc &from, const type2tc &to)
{
  if (!is_bv_type(to) || (!is_bv_type(from) && !is_bool_type(from)))
    return false;
  if (is_signedbv_type(from))
    return is_signedbv_type(to) && from->get_width() <= to->get_width();
  return from->get_width() + is_signedbv_type(to) <= to->get_width();
}

/// Recompute a scalar integer expression in the int64 domain: cast every
/// leaf (symbol / constant) to int64 and rebuild each signed arithmetic node
/// so the operation itself is performed in 64 bits. With operands at most
/// 32-bit, sums/differences of a few terms stay well inside int64, so this
/// removes the modular-bitvector wraparound that a 32-bit add (e.g.
/// d1 = d2 + 1 at INT_MAX) would otherwise introduce when reasoning about
/// invariant bounds; signed overflow is undefined (C17 6.5p5). Unsigned
/// arithmetic wraps (C17 6.2.5p9) and a narrowing conversion changes the value,
/// so both are evaluated at their own width and only the result is cast.
/// Returns nil if @p e contains a non-arithmetic node we
/// can't faithfully widen (e.g. NONDET sideeffects, function-call results,
/// or any other opaque construct), so the caller drops the atom rather
/// than feed an unsound or solver-stalling expression to the solver.
expr2tc widen_arith(const expr2tc &e)
{
  if (is_nil_expr(e))
    return expr2tc();
  type2tc wide = get_int_type(64);
  switch (e->expr_id)
  {
  case expr2t::symbol_id:
  case expr2t::constant_int_id:
    return typecast2tc(wide, e);
  case expr2t::typecast_id:
  {
    const expr2tc &from = to_typecast2t(e).from;
    expr2tc v = widen_arith(from);
    return is_nil_expr(v) || preserves_value(from->type, e->type)
             ? v
             : typecast2tc(wide, e);
  }
  case expr2t::neg_id:
  {
    expr2tc v = widen_arith(to_neg2t(e).value);
    if (is_nil_expr(v))
      return expr2tc();
    return is_unsignedbv_type(e) ? typecast2tc(wide, e) : neg2tc(wide, v);
  }
  case expr2t::add_id:
  case expr2t::sub_id:
  case expr2t::mul_id:
  {
    expr2tc l = widen_arith(*e->get_sub_expr(0));
    expr2tc r = widen_arith(*e->get_sub_expr(1));
    if (is_nil_expr(l) || is_nil_expr(r))
      return expr2tc();
    if (is_unsignedbv_type(e))
      return typecast2tc(wide, e);
    if (is_add2t(e))
      return add2tc(wide, l, r);
    return is_sub2t(e) ? sub2tc(wide, l, r) : mul2tc(wide, l, r);
  }
  default:
    // Anything else (NONDET sideeffect, function call, dereference, etc.):
    // we cannot faithfully widen, so signal "skip this atom".
    return expr2tc();
  }
}

/// Build the loop body's transition as a parallel substitution and apply
/// it to @p e, yielding e in the post-iteration state. Each assignment
/// lhs := rhs is evaluated against the PRE-state: we process assignments
/// in program order, resolving each rhs through the post-state values
/// computed so far (so `t = x; y = t` sees t's pre-iteration definition),
/// then substitute all resulting lhs ↦ value pairs into @p e at once.
/// This is faithful to simultaneous body semantics, whereas substituting
/// each assignment into @p e in sequence would let a later rhs read an
/// earlier assignment's already-rewritten value — an unfaithful
/// transition (e.g. `a = a - b; b = a` would collapse to `a - a`).
expr2tc apply_body(const expr2tc &e, const std::vector<assignt> &body)
{
  // post[v] = value of v after the body, expressed in pre-state terms.
  std::map<expr2tc, expr2tc> post;
  for (const auto &a : body)
    if (!is_nil_expr(a.lhs))
      post[a.lhs] = subst_parallel(a.rhs, post);
  return subst_parallel(e, post);
}

/// True iff `formula` is UNSATISFIABLE under a fresh solver. A false
/// return (SAT / error / unknown) means the obligation is not
/// discharged.
bool is_unsat(const expr2tc &formula, optionst &options, const namespacet &ns)
{
  std::unique_ptr<smt_convt> solver(create_solver("", ns, options));
  solver->assert_expr(formula);
  return solver->dec_solve() == P_UNSATISFIABLE;
}

/// Build the widened-int64 difference `(int64)a - (int64)b` if both
/// operands are scalar BV that we can safely lift without wraparound.
/// Returns true on success and writes the lifted expression to @p out;
/// returns false (and leaves @p out untouched) if either operand is
/// not a BV or a 64-bit non-constant operand could produce a
/// difference outside int64. Used both by `measure_from_relational`
/// (which produces a single candidate from a `<`/`<=`/`>`/`>=` atom)
/// and by `measure_from_disequality` (which produces two candidates
/// from a `!=` atom — one for each potential direction).
bool make_widened_difference(
  const expr2tc &a_in,
  const expr2tc &b_in,
  expr2tc &out)
{
  expr2tc a = peel_typecasts(a_in);
  expr2tc b = peel_typecasts(b_in);

  if (!is_bv_type(a->type) || !is_bv_type(b->type))
    return false;

  // 32-bit source operands give a difference in [-(2^32-1), 2^32-1],
  // far inside int64. A 64-bit source operand could overflow int64 —
  // refuse unless the wide side is a constant fitting in int32.
  auto wide_side_is_int32_constant = [](const expr2tc &e) -> bool {
    if (e->type->get_width() <= 32)
      return true;
    if (!is_constant_int2t(e))
      return false;
    const BigInt &v = to_constant_int2t(e).value;
    BigInt lo(-2147483648LL);
    BigInt hi(2147483647LL);
    return v >= lo && v <= hi;
  };
  if (!wide_side_is_int32_constant(a) || !wide_side_is_int32_constant(b))
    return false;

  type2tc wide = get_int_type(64);
  out = sub2tc(wide, typecast2tc(wide, a), typecast2tc(wide, b));
  return true;
}

/// Build a single candidate (m, L) from one relational atom @p atom.
/// Returns false if the atom is not relational or its operands are not
/// scalar BV of width <= 32. The measure is m = (int64)a - (int64)b with
/// L = 0 or 1 depending on strict/non-strict.
bool measure_from_relational(const expr2tc &atom, expr2tc &m, expr2tc &L)
{
  expr2tc a;
  expr2tc b;
  BigInt bound;
  if (is_greaterthan2t(atom))
  {
    a = to_greaterthan2t(atom).side_1;
    b = to_greaterthan2t(atom).side_2;
    bound = 1;
  }
  else if (is_greaterthanequal2t(atom))
  {
    a = to_greaterthanequal2t(atom).side_1;
    b = to_greaterthanequal2t(atom).side_2;
    bound = 0;
  }
  else if (is_lessthan2t(atom))
  {
    a = to_lessthan2t(atom).side_2;
    b = to_lessthan2t(atom).side_1;
    bound = 1;
  }
  else if (is_lessthanequal2t(atom))
  {
    a = to_lessthanequal2t(atom).side_2;
    b = to_lessthanequal2t(atom).side_1;
    bound = 0;
  }
  else
    return false;

  if (!make_widened_difference(a, b, m))
    return false;
  type2tc wide = get_int_type(64);
  L = constant_int2tc(wide, bound);
  return true;
}

/// Build TWO candidates (m, L) from a disequality atom `a != b`. The
/// guard `a != b` holds iff `a > b` OR `a < b`; we don't know which,
/// so we emit both `(a-b, 1)` and `(b-a, 1)`. The candidate-discharge
/// loop tries each independently; whichever direction admits a strict
/// decrease + bounded-below proof yields termination.
///
/// Returns false if the operands are not scalar BV of width <= 32, or
/// the lifted differences would overflow int64 (see
/// `make_widened_difference`).
bool measure_from_disequality(
  const expr2tc &atom,
  std::vector<std::pair<expr2tc, expr2tc>> &out)
{
  if (!is_notequal2t(atom))
    return false;
  const notequal2t &neq = to_notequal2t(atom);
  expr2tc m_ab;
  expr2tc m_ba;
  if (!make_widened_difference(neq.side_1, neq.side_2, m_ab))
    return false;
  if (!make_widened_difference(neq.side_2, neq.side_1, m_ba))
    return false;
  type2tc wide = get_int_type(64);
  expr2tc L = constant_int2tc(wide, BigInt(1));
  out.emplace_back(m_ab, L);
  out.emplace_back(m_ba, L);
  return true;
}

/// Build ranking candidates from a loop guard. A single relational atom
/// yields one candidate. A top-level `&&` conjunction yields one
/// candidate per relational conjunct (any conjunct whose decrease and
/// boundedness obligations BOTH discharge proves the loop terminates --
/// the guard `g1 && g2` is false as soon as either conjunct becomes
/// false, so making either rank-derived measure decrease to its floor is
/// enough). Returns false if the guard yields no usable candidate.
///
/// A disjunctive (||) guard yields no candidate here: neither disjunct bounds
/// a measure on its own. synthesize_linear_ranking covers such loops.
bool measure_candidates_from_guard(
  const expr2tc &guard,
  std::vector<std::pair<expr2tc, expr2tc>> &out)
{
  std::vector<expr2tc> atoms;
  flatten_and(guard, atoms);
  for (const expr2tc &atom : atoms)
  {
    expr2tc m;
    expr2tc L;
    if (measure_from_relational(atom, m, L))
    {
      out.emplace_back(m, L);
      continue;
    }
    // Disequality `a != b` yields two direction candidates.
    measure_from_disequality(atom, out);
  }
  return !out.empty();
}

/// Flatten a conjunction `a && b && ...` into its individual atoms,
/// dropping `true` operands. Anything not an `and` is returned as a single
/// atom (the caller decides whether it's usable).
void flatten_and(const expr2tc &e, std::vector<expr2tc> &out)
{
  if (is_nil_expr(e) || is_true(e))
    return;
  if (is_and2t(e))
  {
    flatten_and(to_and2t(e).side_1, out);
    flatten_and(to_and2t(e).side_2, out);
    return;
  }
  out.push_back(e);
}

/// Decompose a relational atom into one or two one-sided atoms suitable
/// for the synthesizer's atom pool: `a == b` ↦ {a ≥ b, a ≤ b}; the four
/// inequalities pass through. Returns false if the atom isn't a usable
/// relational shape (or touches memory).
bool decompose_relational(const expr2tc &e, std::vector<expr2tc> &out)
{
  if (is_nil_expr(e) || touches_memory(e))
    return false;
  if (is_relational(e))
  {
    out.push_back(e);
    return true;
  }
  if (is_equality2t(e))
  {
    const equality2t &eq = to_equality2t(e);
    if (!is_bv_type(eq.side_1->type) || !is_bv_type(eq.side_2->type))
      return false;
    out.push_back(greaterthanequal2tc(eq.side_1, eq.side_2));
    out.push_back(lessthanequal2tc(eq.side_1, eq.side_2));
    return true;
  }
  return false;
}

/// Seeds collected from the loop's pre-header, used as base-case facts.
/// `constants[v]` is the value of the LAST `ASSIGN v = <int constant>`
/// before the head from a dominating straight-line position; `path_atoms`
/// are extra relational atoms that hold at loop entry because they come
/// from `IF guard GOTO past_loop` instructions whose fall-through edge
/// (which leads to the loop) implies `¬guard`, and whose free variables
/// are not reassigned between the IF and the loop head.
struct prefix_seedst
{
  std::map<irep_idt, BigInt> constants;
  std::vector<expr2tc> path_atoms;
};

/// Whether control can get from @p start, a successor of the IF @p branch, to
/// @p head without passing @p branch again. Calls are assumed to return, except
/// to the functions that end the program.
bool reaches_head(
  goto_programt::const_targett start,
  goto_programt::const_targett head,
  goto_programt::const_targett branch)
{
  std::set<unsigned> visited;
  std::vector<goto_programt::const_targett> stack = {start};
  while (!stack.empty())
  {
    auto it = stack.back();
    stack.pop_back();
    if (it->location_number <= branch->location_number)
      continue;
    if (!visited.insert(it->location_number).second)
      continue;
    if (it == head)
      return true;
    if (it->is_return() || it->is_end_function() || ends_program(*it))
      continue;
    if (it->is_goto())
    {
      stack.insert(stack.end(), it->targets.begin(), it->targets.end());
      if (is_true(it->guard))
        continue;
    }
    stack.push_back(std::next(it));
  }
  return false;
}

/// Collect seeds from the loop's pre-header. The base case of an assumed
/// invariant requires every seed to hold on EVERY first entry to the loop
/// head. We enforce this with a forward sweep from function entry to the
/// head, allowing the following:
///
///  * DECL / ASSIGN / skip / location instructions (an assign updates the
///    constant-seed map and invalidates any path atom mentioning the
///    target's name).
///  * Conditional IFs: for each IF we use a bounded forward reachability
///    check from each branch (target and fall-through) to determine which
///    one carries control to the loop head. If exactly one branch reaches
///    the head, the corresponding condition (the IF's guard for the jump
///    branch, its negation for the fall-through branch) holds on every
///    path to the head and contributes a path atom. If neither branch
///    reaches the head we bail (the loop must be unreachable from here);
///    if both reach we get no path atom from this IF (the conditions on
///    the two branches are disjunctive, so no useful fact holds on every
///    path through them).
///  * Targets that are reached only via a previously-traversed IF jump
///    (i.e., we have already promoted that IF's seed): the target marks
///    the merge point of the IF, control through it satisfies the seed.
///
/// Anything else (FUNCTION_CALL, back-edge, multi-target GOTO, memory-
/// touching assign, jump targets reachable from an unanalysed edge) makes
/// the prefix unsafe for syntactic seeding, and we return empty seeds so
/// the loop falls back to the bare ranking check.
prefix_seedst collect_seeds(
  const goto_programt &body,
  goto_programt::const_targett head,
  const ranking_loopt &rl,
  const loop_skipt *loop_skip = nullptr)
{
  prefix_seedst seeds;
  // Targets we've justified by an earlier accepted IF jump (so meeting one
  // of them mid-sweep is not a soundness break).
  std::set<unsigned> justified_targets;
  // Loop heads are auto-justified on a forward walk; see the matching
  // initialisation in scan_prefix_defs for the soundness argument.
  // Both effective head (map key) and original head (entry's
  // original_head_locnum) are marked — back-edge lands on the
  // original when --interval-analysis has inserted ASSUMEs.
  if (loop_skip)
    for (const auto &kv : loop_skip->by_head_locnum)
    {
      justified_targets.insert(kv.first);
      if (kv.second.original_head_locnum != 0)
        justified_targets.insert(kv.second.original_head_locnum);
    }
  // Pending IF-derived atoms: free-vars set so a later assign to one of
  // those vars can invalidate the atom before it reaches the head.
  struct pending_atom
  {
    expr2tc atom;
    std::set<irep_idt> free_vars;
  };
  std::vector<pending_atom> pending;

  auto invalidate_pending_by = [&](const std::set<irep_idt> &names) {
    pending.erase(
      std::remove_if(
        pending.begin(),
        pending.end(),
        [&](const pending_atom &p) {
          for (const irep_idt &n : names)
            if (p.free_vars.contains(n))
              return true;
          return false;
        }),
      pending.end());
    for (const irep_idt &n : names)
      seeds.constants.erase(n);
  };
  // `*p` and the variables p may point to have separate names, so a write to
  // one, or to p, drops the facts about the others.
  auto invalidate_cells = [&](const std::function<bool(const expr2tc &)> &of) {
    std::set<irep_idt> cells;
    for (const auto &kv : rl.deref_map)
      if (of(kv.first))
        cells.insert(to_symbol2t(kv.second).thename);
    invalidate_pending_by(cells);
  };
  auto invalidate_memory = [&] {
    invalidate_cells([](const expr2tc &) { return true; });
    std::set<irep_idt> reachable = rl.pointees;
    if (loop_skip)
      reachable.insert(
        loop_skip->address_taken.begin(), loop_skip->address_taken.end());
    invalidate_pending_by(reachable);
  };

  auto add_pending = [&](const expr2tc &cond) {
    std::vector<expr2tc> conjuncts;
    flatten_and(cond, conjuncts);
    for (const expr2tc &c : conjuncts)
    {
      std::vector<expr2tc> atoms;
      if (!decompose_relational(c, atoms))
        continue;
      for (const expr2tc &a : atoms)
      {
        std::set<irep_idt> fv;
        collect_symbol_names(a, fv);
        if (!fv.empty())
          pending.push_back({a, std::move(fv)});
      }
    }
  };

  // We walk a single live path from entry to the loop head, advancing one
  // instruction at a time except at conditional IFs where we may have to
  // jump to the target if the fall-through doesn't lead to the head. The
  // sweep terminates when @p it reaches @p head.
  for (auto it = body.instructions.begin(); it != head;)
  {
    // Skip past earlier loops the function's goto_loopst already told us
    // about. The loop's body is not on the dominator path; only its
    // entry and exit are. Variables the loop modifies invalidate both
    // pending atoms and constant seeds referencing them.
    //
    // "Earlier" means back-edge strictly before the analysed head;
    // see the matching guard in scan_prefix_defs.
    if (loop_skip)
    {
      auto skip_it = loop_skip->by_head_locnum.find(it->location_number);
      // A containing loop's modified symbols are dropped too: its
      // back-edge re-enters its head after the body has run, so a fact
      // established before that head need not hold there.
      if (skip_it != loop_skip->by_head_locnum.end())
      {
        invalidate_pending_by(skip_it->second.modified);
        if (skip_it->second.writes_memory)
          invalidate_memory();
        else
          invalidate_cells([&](const expr2tc &d) {
            std::set<irep_idt> names = rl.pointees;
            collect_symbol_names(d, names);
            return std::any_of(
              names.begin(), names.end(), [&](const irep_idt &n) {
                return skip_it->second.modified.count(n);
              });
          });
        if (skip_it->second.back->location_number < head->location_number)
        {
          it = std::next(skip_it->second.back);
          continue;
        }
      }
    }
    if (it->is_target() && !justified_targets.contains(it->location_number))
      return {};
    if (it->is_skip() || it->is_location() || it->type == DECL)
    {
      ++it;
      continue;
    }
    // ASSUMEs from --interval-analysis (or k-induction's post-havoc
    // entry condition). They constrain values along the dominator
    // path, so their predicate's relational atoms are usable seeds —
    // same treatment as the IF-derived path atoms below. Skip
    // memory-touching guards (we can't lower them safely).
    if (it->is_assume())
    {
      if (
        !is_nil_expr(it->guard) && !is_true(it->guard) &&
        !touches_memory(it->guard))
        add_pending(it->guard);
      ++it;
      continue;
    }
    if (it->is_assign())
    {
      const code_assign2t &a = to_code_assign2t(it->code);
      // Prefix assignment through a loop-invariant pointer: `*p = c`
      // where `*p` is in the recogniser's deref_map. Treat as if the
      // fresh scalar were assigned -- the synthesiser sees a seed
      // constraint for the substituted scalar exactly as it would
      // for a scalar-typed `p`.
      if (is_dereference2t(a.target) && !touches_memory(a.source))
      {
        auto map_it = rl.deref_map.find(a.target);
        if (map_it != rl.deref_map.end())
        {
          // The cells are disjoint, so the other scalars keep their values.
          const irep_idt &fname = to_symbol2t(map_it->second).thename;
          std::set<irep_idt> changed = rl.pointees;
          changed.insert(fname);
          invalidate_pending_by(changed);
          if (is_constant_int2t(a.source))
            seeds.constants[fname] = to_constant_int2t(a.source).value;
          ++it;
          continue;
        }
      }
      if (touches_memory(a.target) || touches_memory(a.source))
        return {};
      if (!is_symbol2t(a.target))
        return {};
      const irep_idt &name = to_symbol2t(a.target).thename;
      invalidate_pending_by({name});
      invalidate_cells([&](const expr2tc &d) {
        std::set<irep_idt> names = rl.pointees;
        collect_symbol_names(d, names);
        return names.contains(name);
      });
      if (is_constant_int2t(a.source))
        seeds.constants[name] = to_constant_int2t(a.source).value;
      ++it;
      continue;
    }
    if (
      it->is_goto() && !is_true(it->guard) && !it->is_backwards_goto() &&
      it->targets.size() == 1)
    {
      auto tgt = it->targets.front();
      // Determine which branch carries control to the loop head.
      bool fall_reaches = reaches_head(std::next(it), head, it);
      bool jump_reaches = reaches_head(tgt, head, it);
      if (!fall_reaches && !jump_reaches)
        return {}; // loop head unreachable through this IF: bail
      expr2tc seed_cond;
      auto next = std::next(it);
      if (fall_reaches && !jump_reaches)
      {
        // Only fall-through leads to the loop ⇒ ¬guard holds at the head.
        // Continue the sweep at the next sequential instruction.
        seed_cond = it->guard;
        make_not(seed_cond);
        simplify(seed_cond);
      }
      else if (jump_reaches && !fall_reaches)
      {
        // Only the jump leads to the loop ⇒ guard holds at the head.
        // Skip the fall-through (it does not reach the head) and resume
        // the sweep at the jump target, which is justified by this IF.
        seed_cond = it->guard;
        simplify(seed_cond);
        justified_targets.insert(tgt->location_number);
        next = tgt;
      }
      else
      {
        // Both branches reach the head: no useful seed (disjunctive). The
        // sweep must cover both arms, but a linear walk can't — bail to
        // stay sound. (Such shapes are rare and handled by future work.)
        return {};
      }
      add_pending(seed_cond);
      it = next;
      continue;
    }
    // RETURN / END_FUNCTION / FUNCTION_CALL / multi-target GOTO / back-edge:
    // we cannot continue safely.
    return {};
  }
  for (auto &p : pending)
    seeds.path_atoms.push_back(std::move(p.atom));
  return seeds;
}

/// Synthesize a supporting loop invariant as a conjunction of one-sided
/// constant bound atoms (v >= c / v <= c) over body-modified variables.
/// Each atom is seeded from a constant pre-header assignment (so it holds
/// on loop entry — the base case) and kept only if it is inductive: under
/// the current candidate conjunction and the guard, the body preserves it.
/// We reach a fixpoint by repeatedly dropping non-preserved atoms (atoms
/// are only ever removed, so this terminates); the survivors form an
/// inductive invariant that is sound to assume in the ranking obligations.
expr2tc synthesize_invariant(
  const ranking_loopt &rl,
  const goto_programt &body,
  optionst &options,
  const namespacet &ns,
  const loop_skipt *loop_skip = nullptr)
{
  prefix_seedst seeds = collect_seeds(body, rl.head, rl, loop_skip);
  if (seeds.constants.empty() && seeds.path_atoms.empty())
    return gen_true_expr();

  // Build candidate atoms over the int64 domain so the body's arithmetic on
  // these bounds cannot wrap: a 32-bit increment like d1 = d2 + 1 wraps
  // under modular bitvector semantics at INT_MAX, which would spuriously
  // break an otherwise-inductive bound. Operands are at most 32-bit
  // (checked), so widened values stay well inside int64. Each atom is
  // tracked alongside its post-state image (the same atom with body-
  // modified vars rewritten to their post-iteration value), so the
  // inductiveness check reasons entirely in the non-wrapping wide domain.
  struct cand
  {
    expr2tc atom;                // pre-state atom, holds at entry
    std::vector<expr2tc> primes; // post-state image per body path
  };
  // Build one post-substitution map per body path: each `post[i][v]` is the
  // value of `v` after path `i`, expressed in pre-state terms. The atom
  // inductiveness check then needs the atom preserved by EVERY path.
  std::vector<std::map<expr2tc, expr2tc>> path_posts(rl.paths.size());
  for (size_t i = 0; i < rl.paths.size(); ++i)
    for (const auto &a : rl.paths[i].assigns)
      path_posts[i][a.lhs] = subst_parallel(a.rhs, path_posts[i]);

  auto post_state_of = [&](const expr2tc &e, size_t i) {
    return widen_arith(subst_parallel(e, path_posts[i]));
  };

  // Atoms are built for every scalar variable that could matter to the
  // proof: the union of body-modified lhs symbols AND any symbol that
  // appears in a path condition. The latter is essential because a
  // bound on a never-written variable can still rule out an infeasible
  // path's obligation (e.g. `debug = 0` in the prefix lets the path
  // through `if (debug != 0)` be discharged vacuously).
  std::map<irep_idt, expr2tc> body_vars;
  auto register_symbol = [&](const expr2tc &e) {
    if (is_symbol2t(e) && is_bv_type(e->type) && e->type->get_width() <= 32)
      body_vars.emplace(to_symbol2t(e).thename, e);
  };
  std::function<void(const expr2tc &)> collect_path_symbols =
    [&](const expr2tc &e) {
      if (is_nil_expr(e))
        return;
      register_symbol(e);
      e->foreach_operand(collect_path_symbols);
    };
  for (const auto &p : rl.paths)
  {
    for (const auto &a : p.assigns)
      register_symbol(a.lhs);
    collect_path_symbols(p.cond);
  }

  std::vector<cand> atoms;
  // Constant-init seeds: for each body-modified scalar var that has a
  // constant pre-loop assignment c, add both v >= c and v <= c. The
  // fixpoint will drop whichever direction any path doesn't preserve.
  for (const auto &kv : body_vars)
  {
    auto s = seeds.constants.find(kv.first);
    if (s == seeds.constants.end())
      continue;
    type2tc wide = get_int_type(64);
    expr2tc c = constant_int2tc(wide, s->second);
    expr2tc v = widen_arith(kv.second);
    if (is_nil_expr(v))
      continue;
    // Build per-path widened post-state values; skip the atom if any path
    // cannot be faithfully widened (NONDET body assignment, opaque expr).
    std::vector<expr2tc> vps;
    vps.reserve(rl.paths.size());
    bool ok = true;
    for (size_t i = 0; i < rl.paths.size(); ++i)
    {
      expr2tc vp = post_state_of(kv.second, i);
      if (is_nil_expr(vp))
      {
        ok = false;
        break;
      }
      vps.push_back(vp);
    }
    if (!ok)
      continue;
    cand ge;
    cand le;
    ge.atom = greaterthanequal2tc(v, c);
    le.atom = lessthanequal2tc(v, c);
    for (const auto &vp : vps)
    {
      ge.primes.push_back(greaterthanequal2tc(vp, c));
      le.primes.push_back(lessthanequal2tc(vp, c));
    }
    atoms.push_back(std::move(ge));
    atoms.push_back(std::move(le));
  }
  // Path-condition seeds: each atom comes from `IF guard GOTO past_loop`
  // whose fall-through edge (reaching the head) implies `¬guard`, with the
  // free variables proven not to be reassigned between the IF and the
  // head. The atom holds at entry by construction; its post-state image
  // gets the same widened-substitution treatment.
  for (const expr2tc &a : seeds.path_atoms)
  {
    // Rebuild the atom with both sides widened, so the comparison happens
    // in int64 (avoids spurious wrap when the post-state side has +1 etc).
    if (!is_relational(a))
      continue;
    const expr2tc &lhs = *a->get_sub_expr(0);
    const expr2tc &rhs = *a->get_sub_expr(1);
    if (
      !is_bv_type(lhs->type) || !is_bv_type(rhs->type) ||
      lhs->type->get_width() > 32 || rhs->type->get_width() > 32)
      continue;
    expr2tc l = widen_arith(lhs);
    expr2tc r = widen_arith(rhs);
    if (is_nil_expr(l) || is_nil_expr(r))
      continue;
    // Build per-path widened post-state images; skip the atom if any path
    // cannot be faithfully widened.
    std::vector<std::pair<expr2tc, expr2tc>> lr_per_path;
    lr_per_path.reserve(rl.paths.size());
    bool ok = true;
    for (size_t i = 0; i < rl.paths.size(); ++i)
    {
      expr2tc lp = post_state_of(lhs, i);
      expr2tc rp = post_state_of(rhs, i);
      if (is_nil_expr(lp) || is_nil_expr(rp))
      {
        ok = false;
        break;
      }
      lr_per_path.emplace_back(lp, rp);
    }
    if (!ok)
      continue;
    auto make_atom = [&](const expr2tc &x, const expr2tc &y) -> expr2tc {
      if (is_greaterthan2t(a))
        return greaterthan2tc(x, y);
      if (is_greaterthanequal2t(a))
        return greaterthanequal2tc(x, y);
      if (is_lessthan2t(a))
        return lessthan2tc(x, y);
      return lessthanequal2tc(x, y);
    };
    cand c;
    c.atom = make_atom(l, r);
    for (const auto &lr : lr_per_path)
      c.primes.push_back(make_atom(lr.first, lr.second));
    atoms.push_back(std::move(c));
    // If the source atom is strict (`>` or `<`), also try its non-strict
    // counterpart (`>=` / `<=`). The strict one implies the non-strict
    // one, so the non-strict version holds at loop entry; and the non-
    // strict version is typically what's inductive across a decrementing
    // body (`while (x != 0) x = x - 1;` with seed `x > 0` keeps `x >= 0`
    // — `x > 0` itself fails inductiveness when x reaches 1). The
    // fixpoint loop drops whichever variant doesn't survive.
    if (is_greaterthan2t(a) || is_lessthan2t(a))
    {
      auto make_relaxed = [&](const expr2tc &x, const expr2tc &y) -> expr2tc {
        if (is_greaterthan2t(a))
          return greaterthanequal2tc(x, y);
        return lessthanequal2tc(x, y);
      };
      cand rc;
      rc.atom = make_relaxed(l, r);
      for (const auto &lr : lr_per_path)
        rc.primes.push_back(make_relaxed(lr.first, lr.second));
      atoms.push_back(std::move(rc));
    }
  }
  if (atoms.empty())
    return gen_true_expr();

  // Fixpoint: drop atoms not preserved by SOME body path under the guard
  // and the other surviving atoms. An atom A survives iff for EVERY path,
  //   (∧ atoms) ∧ guard ∧ ¬A'_path   is UNSAT,
  // where A'_path is the atom's post-state image on that path. A single
  // failing path drops the atom. Atoms are only ever removed, so this
  // terminates.
  bool changed = true;
  while (changed && !atoms.empty())
  {
    changed = false;
    std::vector<expr2tc> cur;
    cur.reserve(atoms.size());
    for (const auto &a : atoms)
      cur.push_back(a.atom);
    expr2tc inv = conjunction(cur);
    for (size_t i = 0; i < atoms.size(); ++i)
    {
      bool preserved = true;
      for (size_t pi = 0; pi < atoms[i].primes.size(); ++pi)
      {
        // Path infeasible under the invariant ⇒ preservation vacuous.
        expr2tc neg = atoms[i].primes[pi];
        // If the prime atom got an inlined sideeffect (e.g. body
        // does `*y = NONDET()` and the atom references *y), feeding
        // it to the SMT layer crashes the cache lookup. Conservatively
        // drop the atom — same effect as it being non-preserved.
        if (contains_sideeffect(neg))
        {
          preserved = false;
          break;
        }
        make_not(neg);
        expr2tc check = and2tc(inv, rl.paths[pi].cond);
        if (rl.guarded_entry)
          check = and2tc(check, rl.guard);
        check = and2tc(check, neg);
        if (!is_unsat(check, options, ns))
        {
          preserved = false;
          break;
        }
      }
      if (!preserved)
      {
        atoms.erase(atoms.begin() + i);
        changed = true;
        break; // restart with the weakened conjunction
      }
    }
  }

  std::vector<expr2tc> survivors;
  survivors.reserve(atoms.size());
  for (const auto &a : atoms)
    survivors.push_back(a.atom);
  return conjunction(survivors);
}

/// Whether @p e has an operation that can keep the solver busy for long: a
/// product of two variables, a quotient or remainder by anything but a power
/// of two, or floating point.
bool is_hard_to_solve(const expr2tc &e)
{
  if (is_nil_expr(e))
    return false;
  if (is_floatbv_type(e))
    return true;
  if (
    is_mul2t(e) && !is_constant_int2t(to_mul2t(e).side_1) &&
    !is_constant_int2t(to_mul2t(e).side_2))
    return true;
  if (is_div2t(e) || is_modulus2t(e))
  {
    const expr2tc &divisor = *e->get_sub_expr(1);
    if (
      !is_constant_int2t(divisor) ||
      !is_power_of_two(to_constant_int2t(divisor).value))
      return true;
  }
  bool hard = false;
  e->foreach_operand(
    [&hard](const expr2tc &op) { hard = hard || is_hard_to_solve(op); });
  return hard;
}

/// The condition under which a signed operation in @p e overflows.
expr2tc signed_overflow(const expr2tc &e)
{
  expr2tc overflow = gen_false_expr();
  e->foreach_operand([&overflow](const expr2tc &op) {
    if (!is_nil_expr(op))
      overflow = or2tc(overflow, signed_overflow(op));
  });
  if (!is_signedbv_type(e) || e->type->get_width() > 32)
    return overflow;

  const type2tc wide = get_int_type(64);
  const auto side = [&e, &wide](unsigned i) {
    return typecast2tc(wide, *e->get_sub_expr(i));
  };
  expr2tc exact;
  if (is_add2t(e))
    exact = add2tc(wide, side(0), side(1));
  else if (is_sub2t(e))
    exact = sub2tc(wide, side(0), side(1));
  else if (is_mul2t(e))
    exact = mul2tc(wide, side(0), side(1));
  else if (is_neg2t(e))
    exact = neg2tc(wide, side(0));
  else
    return overflow;
  return or2tc(overflow, notequal2tc(exact, typecast2tc(wide, e)));
}

/// Looks for a lexicographic ranking function whose components are linear in
/// the variables the loop assigns (#13764). Weights are guessed from sample
/// transitions, the candidate is checked against every transition at the
/// original bit widths, and a counterexample becomes a new sample.
///
/// A component need not be bounded by the guard: it is a weighted sum of
/// variables of at most 32 bits, computed in 64 bits without overflow, so it
/// takes finitely many values and cannot decrease forever. A variable whose
/// signed update can overflow is left out, as a loop that ends only by
/// undefined behaviour is not one to call terminating.
class linear_rankingt
{
public:
  linear_rankingt(
    const ranking_loopt &rl,
    const expr2tc &inv,
    optionst &options,
    const namespacet &ns)
    : rl(rl), inv(inv), options(options), ns(ns)
  {
  }

  /// On success, @p measures holds the components, the most significant first.
  bool synthesize(std::vector<expr2tc> &measures)
  {
    if (rl.paths.size() > max_paths || !collect_variables())
      return false;
    std::set<size_t> open; // paths no component decreases on yet
    for (size_t i = 0; i < rl.paths.size(); i++)
      open.insert(i);

    std::vector<expr2tc> found;
    while (!open.empty())
    {
      const expr2tc m = next_component(open);
      if (is_nil_expr(m))
        return false;
      found.push_back(m);
      std::erase_if(open, [&](size_t p) { return holds(m, p, true); });
    }
    log_debug(
      "termination",
      "linear ranking proved: first of {} components={} invariant={}",
      found.size(),
      from_expr(ns, "", found.front()),
      from_expr(ns, "", inv));
    measures = std::move(found);
    return true;
  }

private:
  static constexpr size_t max_paths = 8;
  static constexpr size_t max_variables = 8;
  static constexpr unsigned max_queries = 60;

  const ranking_loopt &rl;
  const expr2tc &inv;
  optionst &options;
  const namespacet &ns;
  const type2tc wide = get_int_type(64);
  unsigned queries = 0;

  std::vector<expr2tc> variables;
  /// How much each variable drops on one execution of a path.
  using samplet = std::vector<BigInt>;
  std::map<size_t, std::vector<samplet>> samples;

  expr2tc constant(const BigInt &value) const
  {
    return constant_int2tc(wide, value);
  }

  /// The variables a measure may use: those every path assigns a value the
  /// solver can handle. False if there is none, or a guard is out of reach.
  bool collect_variables()
  {
    const auto unusable = [](const expr2tc &e) {
      return contains_sideeffect(e) || is_hard_to_solve(e);
    };
    if (unusable(rl.guard) || unusable(inv))
      return false;
    std::map<irep_idt, expr2tc> assigned;
    for (const auto &path : rl.paths)
    {
      if (unusable(path.cond))
        return false;
      for (const assignt &a : path.assigns)
        if (
          is_symbol2t(a.lhs) && is_bv_type(a.lhs->type) &&
          a.lhs->type->get_width() <= 32)
          assigned.emplace(to_symbol2t(a.lhs).thename, a.lhs);
    }
    for (const auto &[name, v] : assigned)
      if (std::none_of(rl.paths.begin(), rl.paths.end(), [&](const auto &path) {
            const expr2tc next = apply_body(v, path.assigns);
            return unusable(next) || may_overflow(next, path.cond);
          }))
        variables.push_back(v);
    return !variables.empty() && variables.size() <= max_variables;
  }

  bool may_overflow(const expr2tc &e, const expr2tc &cond) const
  {
    return !is_unsat(
      conjunction({inv, rl.guard, cond, signed_overflow(e)}), options, ns);
  }

  /// A component that increases on no path of @p open and decreases on all of
  /// them or, failing that, on one of them.
  expr2tc next_component(const std::set<size_t> &open)
  {
    expr2tc m = component(open, open);
    if (open.size() == 1)
      return m;
    for (auto p = open.begin(); is_nil_expr(m) && p != open.end(); ++p)
      m = component(open, {*p});
    return m;
  }

  /// A component that increases on no path of @p open and decreases on
  /// @p strict. Nil if no weights fit the samples, or too many queries.
  expr2tc
  component(const std::set<size_t> &open, const std::set<size_t> &strict)
  {
    for (const int limit : {1, 8, 64})
      while (const auto weights = guess(open, strict, limit))
      {
        const expr2tc m = weighted_sum(*weights);
        if (std::all_of(open.begin(), open.end(), [&](size_t p) {
              return holds(m, p, strict.contains(p));
            }))
          return m;
        if (queries >= max_queries)
          return expr2tc();
      }
    return expr2tc();
  }

  expr2tc weighted_sum(const std::vector<BigInt> &weights) const
  {
    expr2tc sum;
    for (size_t i = 0; i < variables.size(); i++)
    {
      if (weights[i].is_zero())
        continue;
      expr2tc term = typecast2tc(wide, variables[i]);
      if (weights[i] != 1)
        term = mul2tc(wide, constant(weights[i]), term);
      sum = is_nil_expr(sum) ? term : add2tc(wide, sum, term);
    }
    return is_nil_expr(sum) ? constant(0) : sum;
  }

  /// Weights of magnitude at most @p limit that every sample allows.
  std::optional<std::vector<BigInt>>
  guess(const std::set<size_t> &open, const std::set<size_t> &strict, int limit)
  {
    std::vector<expr2tc> weights;
    std::vector<expr2tc> constraints;
    expr2tc nonzero = gen_false_expr();
    for (size_t i = 0; i < variables.size(); i++)
    {
      const expr2tc w = symbol2tc(wide, "$rank_weight$" + std::to_string(i));
      weights.push_back(w);
      constraints.push_back(greaterthanequal2tc(w, constant(-limit)));
      constraints.push_back(lessthanequal2tc(w, constant(limit)));
      nonzero = or2tc(nonzero, notequal2tc(w, constant(0)));
    }
    constraints.push_back(nonzero);
    for (size_t p : open)
      for (const samplet &sample : samples[p])
      {
        expr2tc drop = constant(0);
        for (size_t i = 0; i < weights.size(); i++)
          drop =
            add2tc(wide, drop, mul2tc(wide, constant(sample[i]), weights[i]));
        constraints.push_back(
          greaterthanequal2tc(drop, constant(strict.contains(p) ? 1 : 0)));
      }
    return model(conjunction(constraints), weights);
  }

  /// Whether @p m decreases, or without @p strict at least does not increase,
  /// on every execution of path @p p; a counterexample becomes a sample.
  bool holds(const expr2tc &m, size_t p, bool strict)
  {
    const std::vector<assignt> &assigns = rl.paths[p].assigns;
    const expr2tc next = apply_body(m, assigns);
    std::vector<expr2tc> facts{inv, rl.guard, rl.paths[p].cond};
    facts.push_back(
      strict ? greaterthanequal2tc(next, m) : greaterthan2tc(next, m));
    if (is_unsat(conjunction(facts), options, ns))
      return true;

    std::vector<expr2tc> drops;
    for (size_t i = 0; i < variables.size(); i++)
    {
      const expr2tc v = typecast2tc(wide, variables[i]);
      drops.push_back(symbol2tc(wide, "$rank_drop$" + std::to_string(i)));
      facts.push_back(
        equality2tc(drops.back(), sub2tc(wide, v, apply_body(v, assigns))));
    }
    if (const auto sample = model(conjunction(facts), drops))
      samples[p].push_back(*sample);
    else
      queries = max_queries; // no sample to learn from: give up
    return false;
  }

  /// The values of @p symbols in a model of @p formula, if there is one.
  std::optional<std::vector<BigInt>>
  model(const expr2tc &formula, const std::vector<expr2tc> &symbols)
  {
    if (++queries > max_queries)
      return {};
    std::unique_ptr<smt_convt> solver(create_solver("", ns, options));
    solver->assert_expr(formula);
    if (solver->dec_solve() != P_SATISFIABLE || !solver->has_model())
      return {};
    std::vector<BigInt> values;
    for (const expr2tc &symbol : symbols)
    {
      const expr2tc value = solver->get(symbol);
      if (is_nil_expr(value) || !is_constant_int2t(value))
        return {};
      values.push_back(to_constant_int2t(value).value);
    }
    return values;
  }
};

bool prove_loop_terminates(
  const ranking_loopt &rl,
  const goto_programt &body,
  optionst &options,
  const namespacet &ns,
  std::vector<expr2tc> &measures,
  const loop_skipt *loop_skip = nullptr)
{
  // Candidate measures. A simple relational guard yields one candidate; a
  // top-level conjunction yields one per relational conjunct. Termination
  // is proved if ANY candidate satisfies both the bounded-below and the
  // strict-decrease obligations under the synthesized invariant (since
  // the loop guard `g1 && g2 && ...` becomes false as soon as ANY
  // conjunct does, having one rank reach its floor suffices).
  std::vector<std::pair<expr2tc, expr2tc>> candidates;
  measure_candidates_from_guard(rl.guard, candidates);

  // Supporting invariant: an inductive conjunction of constant bounds that
  // holds on entry. Sound to assume in the obligations below (it is true
  // every iteration). For loops that need no extra facts this is just true.
  expr2tc inv = synthesize_invariant(rl, body, options, ns, loop_skip);

  for (const auto &[m, L] : candidates)
  {
    // Bounded-below obligation: inv ∧ guard ∧ (m < L) must be UNSAT.
    if (!is_unsat(
          and2tc(and2tc(inv, rl.guard), lessthan2tc(m, L)), options, ns))
      continue;

    // Decrease obligation: m strictly decreases on every feasible body
    // path. A path whose condition is infeasible under the invariant has
    // the obligation discharged vacuously.
    bool decreases = true;
    for (const auto &p : rl.paths)
    {
      expr2tc m_prime = apply_body(m, p.assigns);
      // If apply_body inlined a NONDET / malloc / function-call result
      // (e.g. body has `*y = NONDET()` and m mentions `*y`), the SMT
      // solver crashes on the resulting sideeffect2t — bail this
      // candidate. Sound: failing to discharge a candidate is the same
      // as the candidate not strictly decreasing.
      if (contains_sideeffect(m_prime))
      {
        decreases = false;
        break;
      }
      expr2tc obligation = and2tc(and2tc(inv, rl.guard), p.cond);
      obligation = and2tc(obligation, greaterthanequal2tc(m_prime, m));
      if (!is_unsat(obligation, options, ns))
      {
        decreases = false;
        break;
      }
    }
    if (!decreases)
      continue;

    log_debug(
      "termination",
      "ranking function proved loop terminates: measure={} invariant={}",
      from_expr(ns, "", m),
      from_expr(ns, "", inv));
    measures = {m};
    return true;
  }

  // 2-D lexicographic fallback. For each ordered pair (m1, m2) of
  // candidate measures (m1 != m2), prove that on every body path
  //   m1' < m1   OR   (m1' == m1 AND m2' < m2)
  // and that the lexicographic floor (m1 < L1) OR (m1 == L1 AND m2 < L2)
  // makes the guard unsatisfiable. This catches two-counter loops
  // common in termination-crafted (c.03: `while (x < y && z < INT_MAX)
  // { if (x < z) x++; else z++; }` — neither x nor z decreases on every
  // path, but (y - x, INT_MAX - z) decreases lex on both).
  //
  // We iterate ordered pairs (i != j) so both directions are tried:
  // either m1 = guard_atom_i / m2 = guard_atom_j, or the swap. With
  // few candidates (typically 2–3 per guard conjunction) the search
  // is cheap — at most ~6 pair attempts per loop, each costing one
  // bounded-below SAT and `|paths|` decrease checks. A pathological
  // guard with many && conjuncts (or many disequalities each
  // doubled into two direction candidates) could push the pair
  // count quadratically, so cap the candidate pool the lex pass
  // considers at a small constant — beyond that we bail to UNKNOWN
  // rather than burn solver time exploring an exponential of pairs
  // the user is unlikely to have written by hand.
  static constexpr size_t kMaxLexCandidates = 8;
  if (candidates.size() >= 2 && candidates.size() <= kMaxLexCandidates)
  {
    for (size_t i = 0; i < candidates.size(); ++i)
    {
      for (size_t j = 0; j < candidates.size(); ++j)
      {
        if (i == j)
          continue;
        const expr2tc &m1 = candidates[i].first;
        const expr2tc &L1 = candidates[i].second;
        const expr2tc &m2 = candidates[j].first;
        const expr2tc &L2 = candidates[j].second;

        // Lex floor: guard must be unsatisfiable when m1 has reached
        // L1 and (if m1 == L1) m2 has reached L2.
        expr2tc floor = or2tc(
          lessthan2tc(m1, L1),
          and2tc(equality2tc(m1, L1), lessthan2tc(m2, L2)));
        if (!is_unsat(and2tc(and2tc(inv, rl.guard), floor), options, ns))
          continue;

        bool decreases = true;
        for (const auto &p : rl.paths)
        {
          expr2tc m1p = apply_body(m1, p.assigns);
          expr2tc m2p = apply_body(m2, p.assigns);
          // See the single-measure pass for why we filter sideeffects
          // out of the post-state measure before handing it to SMT.
          if (contains_sideeffect(m1p) || contains_sideeffect(m2p))
          {
            decreases = false;
            break;
          }
          // Lex-decrease: m1' < m1, or m1' == m1 and m2' < m2.
          expr2tc decr = or2tc(
            lessthan2tc(m1p, m1),
            and2tc(equality2tc(m1p, m1), lessthan2tc(m2p, m2)));
          expr2tc obligation = and2tc(and2tc(inv, rl.guard), p.cond);
          obligation = and2tc(obligation, not2tc(decr));
          if (!is_unsat(obligation, options, ns))
          {
            decreases = false;
            break;
          }
        }
        if (!decreases)
          continue;

        log_debug(
          "termination",
          "ranking proved (lex 2D): m1={} m2={} invariant={}",
          from_expr(ns, "", m1),
          from_expr(ns, "", m2),
          from_expr(ns, "", inv));
        measures = {m1, m2};
        return true;
      }
    }
  }

  // 3-D lexicographic fallback. For each ordered triple (m1, m2, m3)
  // of distinct candidates, prove that on every body path
  //   m1' < m1
  //   OR (m1' == m1 AND m2' < m2)
  //   OR (m1' == m1 AND m2' == m2 AND m3' < m3)
  // and that the lex floor `(m1 < L1) || (m1 == L1 && m2 < L2) ||
  // (m1 == L1 && m2 == L2 && m3 < L3)` makes the guard UNSAT. Catches
  // 3-counter loops like loops/trex03-1.c:
  //   while (x1>0 && x2>0 && x3>0)
  //     if (c1) x1--; else if (c2) x2--; else x3--;
  // where each path decrements exactly one counter — no single
  // measure and no 2-tuple suffices. With the same `kMaxLexCandidates`
  // cap (8) the triple count is bounded at 8*7*6 = 336; each triple
  // costs 1 floor SMT call plus |paths| decrease checks.
  if (candidates.size() >= 3 && candidates.size() <= kMaxLexCandidates)
  {
    for (size_t i = 0; i < candidates.size(); ++i)
    {
      for (size_t j = 0; j < candidates.size(); ++j)
      {
        if (j == i)
          continue;
        for (size_t k = 0; k < candidates.size(); ++k)
        {
          if (k == i || k == j)
            continue;
          const expr2tc &m1 = candidates[i].first;
          const expr2tc &L1 = candidates[i].second;
          const expr2tc &m2 = candidates[j].first;
          const expr2tc &L2 = candidates[j].second;
          const expr2tc &m3 = candidates[k].first;
          const expr2tc &L3 = candidates[k].second;

          expr2tc floor = or2tc(
            lessthan2tc(m1, L1),
            or2tc(
              and2tc(equality2tc(m1, L1), lessthan2tc(m2, L2)),
              and2tc(
                equality2tc(m1, L1),
                and2tc(equality2tc(m2, L2), lessthan2tc(m3, L3)))));
          if (!is_unsat(and2tc(and2tc(inv, rl.guard), floor), options, ns))
            continue;

          bool decreases = true;
          for (const auto &p : rl.paths)
          {
            expr2tc m1p = apply_body(m1, p.assigns);
            expr2tc m2p = apply_body(m2, p.assigns);
            expr2tc m3p = apply_body(m3, p.assigns);
            // See the single-measure pass — sideeffects in the
            // post-state measure crash convert_ast.
            if (
              contains_sideeffect(m1p) || contains_sideeffect(m2p) ||
              contains_sideeffect(m3p))
            {
              decreases = false;
              break;
            }
            expr2tc decr = or2tc(
              lessthan2tc(m1p, m1),
              or2tc(
                and2tc(equality2tc(m1p, m1), lessthan2tc(m2p, m2)),
                and2tc(
                  equality2tc(m1p, m1),
                  and2tc(equality2tc(m2p, m2), lessthan2tc(m3p, m3)))));
            expr2tc obligation = and2tc(and2tc(inv, rl.guard), p.cond);
            obligation = and2tc(obligation, not2tc(decr));
            if (!is_unsat(obligation, options, ns))
            {
              decreases = false;
              break;
            }
          }
          if (!decreases)
            continue;

          log_debug(
            "termination",
            "ranking proved (lex 3D): m1={} m2={} m3={} invariant={}",
            from_expr(ns, "", m1),
            from_expr(ns, "", m2),
            from_expr(ns, "", m3),
            from_expr(ns, "", inv));
          measures = {m1, m2, m3};
          return true;
        }
      }
    }
  }

  return linear_rankingt(rl, inv, options, ns).synthesize(measures);
}

/// Whether an instruction outside @p loop jumps past its head into the body.
bool has_second_entry(const loopst &loop, const goto_programt &body)
{
  const unsigned head = loop.get_original_loop_head()->location_number;
  const unsigned back = loop.get_original_loop_exit()->location_number;
  for (const auto &ins : body.instructions)
    if (ins.location_number < head || ins.location_number > back)
      for (const auto &target : ins.targets)
        if (target->location_number > head && target->location_number <= back)
          return true;
  return false;
}

/// Whether the loop model names a variable that a dereference in the body may
/// also reach, so that a write to one would not be seen through the other.
bool names_a_pointee(
  const ranking_loopt &rl,
  const std::unordered_set<irep_idt, irep_id_hash> &address_taken)
{
  std::set<irep_idt> names;
  collect_symbol_names(rl.guard, names);
  for (const auto &path : rl.paths)
  {
    collect_symbol_names(path.cond, names);
    for (const assignt &a : path.assigns)
    {
      collect_symbol_names(a.lhs, names);
      collect_symbol_names(a.rhs, names);
    }
  }
  return std::any_of(names.begin(), names.end(), [&](const irep_idt &n) {
    return rl.pointees.contains(n) ||
           (rl.unresolved_write && address_taken.contains(n));
  });
}

/// @p e with every variable read in the witness's earlier state.
expr2tc at_any_prev(const namespacet &ns, const expr2tc &e)
{
  if (is_symbol2t(e))
    return symbol2tc(
      e->type,
      "\\at(" + from_expr(ns, "", e, presentationt::WITNESS) + ", AnyPrev)");
  expr2tc out = e;
  out.get()->Foreach_operand([&](expr2tc &op) { op = at_any_prev(ns, op); });
  return out;
}

/// Whether @p e reads only program variables and integer constants, the only
/// leaves at_any_prev moves to the earlier state. A dereference becomes a
/// synthetic symbol (`$rank_deref$...`) that prints as its pointer, so
/// `\at(p, AnyPrev)` would name the old pointer, not the value it pointed to.
bool plain_measure(const namespacet &ns, const expr2tc &e)
{
  if (is_symbol2t(e))
    return ns.lookup(to_symbol2t(e).thename) != nullptr;
  if (is_constant_int2t(e))
    return true;
  if (
    is_dereference2t(e) || is_index2t(e) || is_member2t(e) ||
    is_address_of2t(e) || is_sideeffect2t(e))
    return false;
  bool plain = true;
  bool leaf = true;
  e->foreach_operand([&](const expr2tc &op) {
    leaf = false;
    plain = plain && plain_measure(ns, op);
  });
  return plain && !leaf;
}

/// `\at(m, AnyPrev) > m` for each measure, as a disjunction: each disjunct is
/// well-founded, and a lexicographic decrease satisfies the disjunction against
/// every earlier state because that order is transitive.
std::string
transition_invariant(const namespacet &ns, const std::vector<expr2tc> &measures)
{
  std::string out;
  for (const expr2tc &m : measures)
    out +=
      (out.empty() ? "" : " || ") +
      from_expr(
        ns, "", greaterthan2tc(at_any_prev(ns, m), m), presentationt::WITNESS);
  return out;
}

/// Classification of the program's recursion structure.
enum class recursiont
{
  none,        // no call-graph cycles — pure loop program
  self_only,   // every cycle is a direct self-loop (f calls f); each
               // such f is in @ref self_recursive. Tractable: try to
               // prove each by a ranking function over its parameters.
  unsupported, // mutual recursion (cycle spanning >1 function) or a
               // function-pointer call, or a program that starts threads —
               // out of scope, force UNKNOWN.
};

struct recursion_infot
{
  recursiont kind;
  std::unordered_set<irep_idt, irep_id_hash> self_recursive;
};

/// Build the static call graph (skipping body.hide library helpers, which
/// are verification scaffolding handled by the existing machinery — e.g.
/// __ESBMC_atexit_handler's indirect call, linked into every program)
/// and classify the recursion structure. The ranking check reasons about
/// LOOP termination; recursion is an independent non-termination source,
/// so we must either prove each recursive function by its own ranking
/// argument (self-recursion) or bail to UNKNOWN (mutual recursion /
/// function pointers).
recursion_infot analyze_recursion(const goto_functionst &goto_functions)
{
  recursion_infot info;
  // Each loop is ranked as if no other thread wrote its variables.
  if (spawns_threads(goto_functions))
  {
    info.kind = recursiont::unsupported;
    return info;
  }
  info.kind = recursiont::none;

  std::unordered_map<irep_idt, std::vector<irep_idt>, irep_id_hash> callees;
  for (const auto &fn : goto_functions.function_map)
  {
    if (!fn.second.body_available || fn.second.body.hide)
      continue;
    auto &outs = callees[fn.first];
    for (const auto &ins : fn.second.body.instructions)
    {
      if (!ins.is_function_call())
        continue;
      const code_function_call2t &call = to_code_function_call2t(ins.code);
      if (is_symbol2t(call.function))
        outs.push_back(to_symbol2t(call.function).thename);
      else
      {
        // Function-pointer call: unknown target, can't rule out a cycle.
        info.kind = recursiont::unsupported;
        return info;
      }
    }
  }

  // DFS for cycles. colors: 0=unvisited, 1=on-stack, 2=done. A back-edge
  // to a node on the current stack is a cycle; if that node is the same
  // function (direct self-call) it's self-recursion, otherwise it spans
  // multiple functions (mutual recursion → unsupported).
  std::unordered_map<irep_idt, int, irep_id_hash> color;
  bool mutual = false;
  std::function<void(const irep_idt &)> dfs = [&](const irep_idt &f) {
    color[f] = 1;
    auto it = callees.find(f);
    if (it != callees.end())
    {
      for (const auto &g : it->second)
      {
        if (g == f)
        {
          info.self_recursive.insert(f); // direct self-call
          continue;
        }
        const int c = color[g];
        if (c == 1)
          mutual = true; // back-edge across functions
        else if (c == 0 && callees.contains(g))
          dfs(g);
      }
    }
    color[f] = 2;
  };

  for (const auto &fn : callees)
    if (!color.contains(fn.first))
      dfs(fn.first);

  if (mutual)
    info.kind = recursiont::unsupported;
  else if (!info.self_recursive.empty())
    info.kind = recursiont::self_only;
  return info;
}

/// Prove a directly self-recursive function terminates by a linear
/// ranking function over its parameters. The function must have the
/// shape: a straight-line prefix of forward guard-IFs (each
/// `IF !(g) GOTO L` jumping past the recursive call) leading to one or
/// more recursive call sites; no loops, no other control flow.
///
/// For each recursive call site we form:
///   path_cond  = conjunction of the positive guards g of the IFs fallen
///                through to reach the call;
///   m          = difference measure derived from path_cond's relational
///                atom (the same template as loops);
///   m(args)    = m with each formal parameter replaced by the call-site
///                argument expression (the recursive "transition").
/// and discharge, per call site:
///   bounded:   path_cond ∧ (m < L)         UNSAT
///   decrease:  path_cond ∧ (m(args) >= m)  UNSAT
/// All call sites must pass. Returns false (→ UNKNOWN) on any
/// unsupported shape (loops, memory-touching guards/args, no relational
/// atom, parameter count mismatch).
bool prove_self_recursion_terminates(
  const irep_idt &fname,
  const goto_functiont &fn,
  optionst &options,
  const namespacet &ns)
{
  if (!is_code_type(fn.type))
    return false;
  const code_type2t &ft = to_code_type(fn.type);
  const std::vector<irep_idt> &formals = ft.argument_names;

  // Reject any backwards GOTO: a loop inside the recursive function is a
  // separate non-termination source this per-call ranking doesn't cover.
  for (const auto &ins : fn.body.instructions)
    if (ins.is_backwards_goto())
      return false;

  const auto begin = fn.body.instructions.begin();
  const auto end = fn.body.instructions.end();

  bool found_call = false;
  // Walk to each recursive call site, tracking the path condition as the
  // conjunction of guards of forward-IFs we fall through (i.e. whose
  // jump-over-the-call branch we do NOT take). This is sound only for the
  // straight-line guard-prefix shape; any non-IF branch or unhandled
  // instruction makes us bail.
  std::vector<expr2tc> active_guards; // guards still in scope at this pc
  for (auto it = begin; it != end; ++it)
  {
    if (it->is_function_call())
    {
      const code_function_call2t &call = to_code_function_call2t(it->code);
      if (!is_symbol2t(call.function))
        return false;
      if (to_symbol2t(call.function).thename != fname)
        continue; // call to some other (non-recursive) function: ignore

      // A recursive call site. Build its path condition.
      found_call = true;
      if (call.operands.size() != formals.size())
        return false;

      expr2tc path_cond;
      for (const auto &g : active_guards)
        path_cond = is_nil_expr(path_cond) ? g : and2tc(path_cond, g);
      if (is_nil_expr(path_cond) || touches_memory(path_cond))
        return false;

      // Measure from the path condition's relational atom. For a
      // conjunction we use the first relational conjunct that yields a
      // measure (the guards were collected outermost-first).
      expr2tc m;
      expr2tc L;
      bool got = false;
      for (const auto &g : active_guards)
        if (!touches_memory(g) && measure_from_relational(g, m, L))
        {
          got = true;
          break;
        }
      if (!got)
        return false;

      // m(args): substitute each formal parameter symbol by the
      // corresponding call-site argument expression.
      expr2tc m_args = m;
      for (size_t i = 0; i < formals.size(); ++i)
      {
        if (touches_memory(call.operands[i]))
          return false;
        // The formal appears in m as a symbol named like the parameter;
        // build that symbol from the function type's arg name + type.
        expr2tc formal_sym = symbol2tc(ft.arguments[i], formals[i]);
        m_args = subst(m_args, formal_sym, call.operands[i]);
      }

      // Obligations for this call site.
      if (!is_unsat(and2tc(path_cond, lessthan2tc(m, L)), options, ns))
        return false;
      if (!is_unsat(
            and2tc(path_cond, greaterthanequal2tc(m_args, m)), options, ns))
        return false;
      continue;
    }

    // Track guard scope on forward IFs: `IF !(cond) GOTO L` contributes
    // the positive guard `!(IF guard)` = cond for the fall-through path
    // up to its target L. We approximate scope as "until end" — sound
    // for the straight-line guard-prefix shape where all IFs jump to the
    // common exit past the call.
    if (it->is_goto())
    {
      if (it->is_backwards_goto() || it->targets.size() != 1)
        return false;
      if (is_true(it->guard))
        continue; // unconditional forward goto: tolerate (rare)
      expr2tc pos = it->guard;
      make_not(pos);
      simplify(pos);
      active_guards.push_back(pos);
      continue;
    }

    // Straight-line bookkeeping/assigns are tolerated but do NOT update
    // the measure (a self-recursion measure over parameters only holds
    // if the parameters aren't reassigned before the call; reject that).
    if (it->is_assign())
    {
      const code_assign2t &a = to_code_assign2t(it->code);
      if (is_symbol2t(a.target))
      {
        const irep_idt &tn = to_symbol2t(a.target).thename;
        for (const auto &f : formals)
          if (f == tn)
            return false; // a formal is reassigned before the call
      }
      continue;
    }
    if (
      it->is_skip() || it->is_location() || it->type == DEAD ||
      it->is_end_function() || it->is_return())
      continue;

    return false; // unhandled instruction shape
  }

  return found_call; // proven iff we saw (and discharged) a recursive call
}
} // namespace

tvt try_prove_termination_by_ranking(
  goto_functionst &goto_functions,
  optionst &options,
  const namespacet &ns,
  std::vector<locationt> &terminating_loops,
  std::vector<std::pair<locationt, std::string>> &transition_invariants)
{
  // Classify recursion. Mutual recursion / function pointers are out of
  // scope (UNKNOWN). Self-recursion is handled per-function by a ranking
  // argument over the parameters; if any self-recursive function can't
  // be proven, the whole check is inconclusive.
  recursion_infot rec = analyze_recursion(goto_functions);
  if (rec.kind == recursiont::unsupported)
    return tvt(tvt::TV_UNKNOWN);
  for (const irep_idt &fname : rec.self_recursive)
  {
    auto f_it = goto_functions.function_map.find(fname);
    if (
      f_it == goto_functions.function_map.end() ||
      !prove_self_recursion_terminates(fname, f_it->second, options, ns))
      return tvt(tvt::TV_UNKNOWN);
  }

  // Every loop in every function with a body must be proven terminating
  // for the program to be declared terminating. A single loop we cannot
  // handle makes the whole check inconclusive.
  //
  // Bare unconditional self-loops (`A: goto A;`) are intentionally NOT
  // added to goto_loopst's loop list when --termination is on (see
  // goto_loops.cpp ~line 60, gated against the assume(false) rewrite
  // that would otherwise erase them). They are nevertheless real
  // non-terminating constructs, so we walk every function's
  // instructions directly and refuse to certify termination if any are
  // present — the verdict belongs to the non-termination pass /
  // k-induction's forward condition, not to us.
  std::unordered_set<irep_idt, irep_id_hash> address_taken;
  forall_goto_functions (f_it, goto_functions)
  {
    const bool analysed =
      f_it->second.body_available && !f_it->second.body.hide;
    for (const auto &instr : f_it->second.body.instructions)
    {
      get_address_taken(instr.code, address_taken);
      get_address_taken(instr.guard, address_taken);
      // Bare self-loop: `1: GOTO 1` (target == this instruction itself).
      // Use location_number for identity since goto_programt iterators
      // are unstable across some passes; identical location_number on a
      // backwards goto's target is the definition the frontend uses.
      if (
        analysed && instr.targets.size() == 1 &&
        instr.targets.front()->location_number == instr.location_number)
        return tvt(tvt::TV_UNKNOWN);
    }
  }

  tvt result(tvt::TV_TRUE);
  Forall_goto_functions (f_it, goto_functions)
  {
    if (!f_it->second.body_available)
      continue;
    if (f_it->second.body.hide)
      continue; // library helpers: handled by the existing machinery

    goto_loopst loops(f_it->first, goto_functions, f_it->second);

    // Pre-build the per-loop skip map: for each loop, an entry mapping
    // its head's location number to its back-edge iterator, the
    // names of every symbol it modifies, and its natural exit-target's
    // location number. When we analyse a particular loop, we'll pass
    // a filtered view that excludes that loop itself (the analysed
    // loop must NOT be in its own skip map — otherwise the prefix
    // walker would step right past the loop we're trying to analyse).
    loop_skipt all_loops;
    all_loops.address_taken = address_taken;
    for (const auto &loop : loops.get_loops())
    {
      // Map key: effective head locnum (the IF after any
      // interval-analysis-inserted ASSUMEs at the back-edge target).
      // Consumers like the body parser see the IF when walking past
      // the ASSUMEs and look it up by that locnum.
      auto head = loop.effective_loop_head();
      auto orig_head = loop.get_original_loop_head();
      auto back = loop.get_original_loop_exit();
      loop_skipt::entry e;
      e.back = back;
      e.original_head_locnum = orig_head->location_number;
      if (
        head->is_goto() && !head->targets.empty() && !head->is_backwards_goto())
        e.exit_target_locnum = head->targets.front()->location_number;
      for (const expr2tc &v : loop.get_modified_loop_vars())
        if (is_symbol2t(v))
        {
          const irep_idt &n = to_symbol2t(v).thename;
          e.modified.insert(n);
          e.modified_vars.emplace(n, v);
        }
      e.writes_memory = loop.writes_memory();
      // The inner-loop body parser needs the head IF's guard in its
      // *positive* form (`G`, the continue-condition), so it can attach
      // `!G` as a post-summary path condition. The head is `IF !G THEN
      // GOTO exit`; the stored guard is the IR's `!G`.
      // A do-while whose body starts with an IF has no such head.
      if (
        e.exit_target_locnum > back->location_number &&
        !is_nil_expr(head->guard) && is_true(back->guard))
        e.guard = head->guard;
      all_loops.by_head_locnum[head->location_number] = std::move(e);
    }

    for (const auto &loop : loops.get_loops())
    {
      // Skip map for this loop: every OTHER loop in the function.
      // The single map serves two consumers:
      //   - prefix walkers (scan_prefix_defs, reaches_head,
      //     collect_seeds) accept loops whose back-edge is strictly
      //     before the analysed loop's head; entries that violate
      //     this are filtered IN THE WALKER (see scan_prefix_defs).
      //   - the body parser's inner-loop summary block accepts loops
      //     whose head lies strictly inside (analysed.head,
      //     analysed.back); entries that violate this are filtered
      //     IN THE PARSER (see the summary block in recognize_loop).
      // Including loops irrelevant to one consumer is safe as long
      // as that consumer filters; the consumer-side guard is the
      // source of truth.
      loop_skipt skip = all_loops;
      skip.by_head_locnum.erase(loop.effective_loop_head()->location_number);

      ranking_loopt rl;
      std::vector<expr2tc> measures;
      if (
        has_second_entry(loop, f_it->second.body) ||
        !recognize_loop(loop, f_it->second.body, rl, &goto_functions, &skip) ||
        names_a_pointee(rl, all_loops.address_taken) ||
        !prove_loop_terminates(
          rl, f_it->second.body, options, ns, measures, &skip))
      {
        result = tvt(tvt::TV_UNKNOWN);
        continue;
      }
      terminating_loops.push_back(loop.get_original_loop_head()->location);

      // A transition invariant compares against every earlier state at the
      // loop head, so the measure alone holds only for a loop entered once.
      // ponytail: top-level loops of main only; an inner loop or a loop in a
      // callee would need the enclosing loops' measures in its invariant.
      const auto head = loop.get_original_loop_head();
      const auto back = loop.get_original_loop_exit();
      const bool nested = std::any_of(
        loops.get_loops().begin(),
        loops.get_loops().end(),
        [&](const loopst &outer) {
          return outer.get_original_loop_head()->location_number <
                   head->location_number &&
                 outer.get_original_loop_exit()->location_number >
                   back->location_number;
        });
      // A do-while loop has no instruction at its `do`, and the witness must
      // name the loop statement, not the first statement of its body.
      const bool bottom_tested = !is_true(back->guard);
      if (
        f_it->first == "c:@F@main" && !nested && !bottom_tested &&
        std::all_of(measures.begin(), measures.end(), [&](const expr2tc &m) {
          return plain_measure(ns, m);
        }))
        transition_invariants.emplace_back(
          head->location, transition_invariant(ns, measures));
    }
  }

  // All loops proven terminating. With recursion ruled out above and
  // every natural loop ranked, no non-termination source remains
  // (vacuously true if there are no loops).
  return result;
}
