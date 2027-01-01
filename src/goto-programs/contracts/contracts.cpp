#include <cstdlib>
#include <algorithm>
#include <map>
#include <goto-programs/contracts/contracts.h>
#include <goto-programs/exception_globals.h>
#include <util/config/config.h>
#include <util/expr/type_byte_size.h>
#include <goto-programs/goto_loops.h>
#include <goto-programs/remove_no_op.h>
#include <util/expr/base_type.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <util/base/i2string.h>
#include <util/irep/std_expr.h>
#include <util/irep/pad_names.h>
#include <util/symtab/symbol.h>
#include <util/symtab/pretty.h>
#include <irep2/irep2_expr.h>
#include <irep2/irep2_utils.h>
#include <util/message/message.h>
#include <util/config/options.h>

/// Determine whether a contract clause instruction (ASSERT or ASSUME) should be
/// emitted for the given clause expression.
///
/// Returns false for trivially-redundant constant-bool clauses:
///   - ASSERT false_constant → always failing; keep it (returns true)
///   - ASSERT true_constant  → no-op assertion; skip it (returns false)
///   - ASSUME true_constant  → trivially satisfied; skip it (returns false)
///   - ASSUME false_constant → unsatisfiable; still meaningful; keep it
///   (returns true)
///   - Non-constant          → always emit (returns true)
static bool should_add_clause_instruction(
  const expr2tc &clause,
  goto_program_instruction_typet inst_type)
{
  if (is_nil_expr(clause))
    return false;
  if (is_constant_bool2t(clause))
  {
    bool val = to_constant_bool2t(clause).value;
    return (inst_type == ASSERT) ? !val : val;
  }
  return true;
}

/// Apply a recursive transformation to all operands of an expression,
/// returning a (possibly modified) clone only when a change actually occurred.
/// This avoids an unnecessary clone when the transformation is a no-op.
///
/// \param expr  Source expression (not modified)
/// \param transform  Function applied to each direct sub-expression;
///                   if it returns the same pointer, no change is recorded
/// \return Either \p expr unchanged or a clone with updated operands
static expr2tc transform_operands_if_changed(
  const expr2tc &expr,
  const std::function<expr2tc(const expr2tc &)> &transform)
{
  expr2tc result = expr->clone();
  bool changed = false;
  result->Foreach_operand([&](expr2tc &op) {
    expr2tc new_op = transform(op);
    if (new_op != op)
    {
      op = new_op;
      changed = true;
    }
  });
  return changed ? result : expr;
}

/// Check if function name is __ESBMC_is_fresh (handles Clang USR format)
static bool is_fresh_function(const std::string &funcname)
{
  return funcname == "c:@F@is_fresh" || funcname == "__ESBMC_is_fresh" ||
         funcname.starts_with("c:@F@__ESBMC_is_fresh") ||
         funcname.starts_with("__ESBMC_is_fresh");
}

/// Whether \p e asserts the symbol \p name unconditionally: reachable from the
/// root through conjunctions, never under a disjunction, negation or
/// conditional.
///
/// A conditional `__ESBMC_requires(n <= 0 || __ESBMC_is_fresh(p, n))` claims
/// nothing about p on the other branch, so an obligation derived from it must
/// not be imposed on every caller.
static bool asserted_unconditionally(const expr2tc &e, const irep_idt &name)
{
  if (is_nil_expr(e))
    return false;

  if (is_and2t(e))
    return asserted_unconditionally(to_and2t(e).side_1, name) ||
           asserted_unconditionally(to_and2t(e).side_2, name);

  // A conjunct asserts the temp only by being it. Merely mentioning it, say
  // as an operand of a comparison, says nothing about whether the clause
  // demands it, so recursing into other node kinds would over-approximate.
  // The frontend may wrap the temp in a cast or compare it against zero.
  expr2tc leaf = strip_typecasts(e);
  // The frontend may compare the temp against zero with the constant on
  // either side; both are the same assertion.
  if (is_notequal2t(leaf))
  {
    const notequal2t &ne = to_notequal2t(leaf);
    if (is_constant_number(ne.side_2))
      leaf = ne.side_1;
    else if (is_constant_number(ne.side_1))
      leaf = ne.side_2;
  }
  leaf = strip_typecasts(leaf);

  return is_symbol2t(leaf) && to_symbol2t(leaf).thename == name;
}

/// Check if is_fresh call is in ensures clause by examining next instruction
static bool
is_fresh_in_ensures(goto_programt::const_targett it, const goto_programt &body)
{
  auto next_it = it;
  ++next_it;
  return next_it != body.instructions.end() && next_it->is_assume() &&
         id2string(next_it->location.comment()) == "contract::ensures";
}

/// Whether an __ESBMC_is_fresh call states separation, i.e. the requires
/// clause asserts it unconditionally. Under a guard the contract claims
/// nothing on the other branch, so the harness must not grant it there either.
static bool states_separation(
  const code_function_call2t &call,
  const expr2tc &requires_clause)
{
  return is_symbol2t(call.ret) &&
         asserted_unconditionally(
           requires_clause, to_symbol2t(call.ret).thename);
}

code_contractst::code_contractst(
  goto_functionst &_goto_functions,
  contextt &_context,
  const namespacet &_ns)
  : goto_functions(_goto_functions),
    context(_context),
    ns(_ns),
    frame_enforcer(_context)
{
}

bool code_contractst::is_compiler_generated(
  const std::string &function_name) const
{
  // Extract the short name from a Clang USR-style full ID.
  // C++ USR format: "c:@F@funcname#param_encoding#"
  // Strip everything from the first '#' to get "c:@F@funcname", then take
  // everything after the last '@' to get "funcname".
  // For plain short names (no '@', no '#') this is a no-op.
  std::string short_name = function_name;
  size_t hash_pos = short_name.find('#');
  if (hash_pos != std::string::npos)
    short_name.resize(hash_pos);
  size_t at_pos = short_name.rfind('@');
  if (at_pos != std::string::npos)
    short_name = short_name.substr(at_pos + 1);

  // Skip destructors
  if (!short_name.empty() && short_name[0] == '~')
    return true;

  // Skip C++ runtime helpers
  if (short_name.starts_with("__cxa_"))
    return true;

  // Skip already-processed contract wrappers
  if (function_name.starts_with("__ESBMC_contracts_original_"))
    return true;

  return false;
}

bool code_contractst::declares_contracts(const symbolt &func_sym) const
{
  // The annotation is on the symbol, so it holds whether or not a body is
  // available here; only the clause scan needs one.
  if (is_annotated_contract_function(func_sym))
    return true;

  auto it = goto_functions.function_map.find(func_sym.id);
  return it != goto_functions.function_map.end() && it->second.body_available &&
         has_contracts(it->second.body);
}

/// Code symbols in \p goto_functions whose short name is \p short_name and
/// which satisfy \p accept, in goto-function order.
std::vector<symbolt *> code_contractst::short_name_candidates(
  const std::string &short_name,
  const std::function<bool(const symbolt &)> &accept)
{
  std::vector<symbolt *> found;
  forall_goto_functions (it, goto_functions)
  {
    symbolt *candidate = context.find_symbol(it->first);
    if (
      candidate && is_code_type(migrate_symbol_type(*candidate)) &&
      id2string(candidate->name) == short_name && accept(*candidate))
      found.push_back(candidate);
  }
  return found;
}

symbolt *code_contractst::find_function_symbol(const std::string &function_name)
{
  // Exact match (handles full IDs like "c:@F@fst#*1I#" passed by wildcard
  // expansion)
  symbolt *sym = context.find_symbol(function_name);
  if (sym != nullptr)
    return sym;

  // A short name is resolved against every mode's symbols, and the operational
  // models define plenty of ordinary names. Whichever candidate actually
  // carries a contract is the one the user annotated, so prefer it over
  // whatever the naming conventions below happen to match first: a Python
  // `add` never has the id `c:@F@add`, but umath.c does.
  const std::vector<symbolt *> annotated = short_name_candidates(
    function_name, [this](const symbolt &s) { return declares_contracts(s); });

  if (annotated.size() == 1)
    return annotated.front();

  // Two annotated candidates share the name: skip the convention lookups so
  // the ambiguity is reported rather than silently resolved.
  if (annotated.empty())
  {
    // C convention: c:@F@funcname
    std::string func_id = "c:@F@" + function_name;
    sym = context.find_symbol(func_id);
    if (sym != nullptr)
      return sym;
    // C++ no-parameter free function: c:@F@funcname#
    sym = context.find_symbol(func_id + "#");
    if (sym != nullptr)
      return sym;
  }

  // C++ general fallback: search by short name to handle parameterized free
  // functions like c:@F@fst#*1I# where the user passes just "fst". Detect
  // ambiguity when multiple overloads share the same short name.
  const std::vector<symbolt *> all =
    short_name_candidates(function_name, [](const symbolt &) { return true; });

  if (all.size() > 1)
  {
    std::string ids;
    for (const symbolt *candidate : all)
      ids += (ids.empty() ? "" : ", ") + id2string(candidate->id);
    log_error(
      "Ambiguous function name '{}'; use a full symbol ID to disambiguate."
      " Candidates: {}",
      function_name,
      ids);
    return nullptr;
  }

  return all.empty() ? nullptr : all.front();
}

void code_contractst::rename_function(
  const irep_idt &old_id,
  const irep_idt &new_id)
{
  auto it = goto_functions.function_map.find(old_id);
  if (it == goto_functions.function_map.end())
  {
    log_error("Function {} not found for renaming", old_id);
    abort();
  }

  // Copy function to new name
  goto_functiont &old_func = it->second;
  goto_functions.function_map[new_id] = old_func;

  // Force-retag every instruction to the new function id (the default only
  // tags empty members, which would leave the copied body carrying the old id).
  // This matters for the entry point: when main is renamed to its
  // contracts_original copy, its END_FUNCTION must no longer be seen as main's
  // by symex — otherwise the per-main END_FUNCTION special-casing
  // (assume(false) to stop exploring post-main interleavings) fires inside the
  // wrapper-called original and kills the path before the wrapper's ensures
  // assertion is ever checked.
  goto_functions.function_map[new_id].update_instructions_function(
    new_id, /*force=*/true);

  // Update symbol table
  symbolt *old_sym = context.find_symbol(old_id);
  if (old_sym == nullptr)
  {
    log_error("Function symbol {} must exist in context", old_id);
    abort();
  }
  symbolt new_sym = *old_sym;
  new_sym.name = new_id;
  new_sym.id = new_id;
  context.add(new_sym);

  // Do NOT erase the old function yet - we'll replace it with the wrapper
}

// Forward declaration — defined after find_all_assignments below
static expr2tc inline_temporary_variables(
  const expr2tc &expr,
  const goto_programt &function_body,
  const goto_programt::const_targett &assume_location);

static bool is_clause_assume(const goto_programt::instructiont &i)
{
  if (!i.is_assume())
    return false;
  const irep_idt &comment = i.location.comment();
  return comment == "contract::ensures" || comment == "contract::requires";
}

/// Whether \p it calls a function that evaluates one contract clause, which
/// the frontend marks `#contract_clause`. Such a function has no effects and
/// takes the parameters of the annotated function and, for an ensures, its
/// result. The assume of the clause follows the call and tests only its result.
static bool
is_clause_function_call(goto_programt::const_targett it, const namespacet &ns)
{
  if (!it->is_function_call())
    return false;
  const expr2tc &callee = to_code_function_call2t(it->code).function;
  if (!is_symbol2t(callee))
    return false;
  const symbolt *symbol = ns.lookup(to_symbol2t(callee).thename);
  return symbol && symbol->get_type().get_bool("#contract_clause");
}

static bool is_clause_function_assume(
  const goto_programt &body,
  goto_programt::const_targett it,
  const namespacet &ns)
{
  return is_clause_assume(*it) && it != body.instructions.begin() &&
         is_clause_function_call(std::prev(it), ns);
}

/// Conjunction of the assume guards tagged \p annotation, with Clang
/// temporaries and quantifier return values inlined so the result holds the
/// actual forall/exists expression rather than a dangling SSA symbol (e.g.
/// return_value$___ESBMC_forall$1). emit_clause_functions handles the clauses
/// that are functions.
static expr2tc extract_clauses_from_body(
  const goto_programt &function_body,
  const char *annotation,
  const namespacet &ns)
{
  std::vector<expr2tc> clauses;
  forall_goto_program_instructions (it, function_body)
  {
    if (
      it->is_assume() && id2string(it->location.comment()) == annotation &&
      !is_clause_function_assume(function_body, it, ns))
      clauses.push_back(
        inline_temporary_variables(it->guard, function_body, it));
  }
  return conjunction(std::move(clauses));
}

expr2tc
code_contractst::extract_requires_from_body(const goto_programt &function_body)
{
  return extract_clauses_from_body(function_body, "contract::requires", ns);
}

// Helper structure to track assignments to a variable
/// Contract intrinsics keep their own materialisation in the wrapper, which
/// knows how to turn them into allocations, snapshots or quantifiers rather
/// than a plain re-issued call.
static bool is_contract_intrinsic(const std::string &funcname)
{
  if (is_fresh_function(funcname))
    return true;

  // Compare the base name rather than substring-matching the mangled id, so a
  // user function whose name merely contains one of these tokens is lifted
  // like any other.
  const size_t at = funcname.rfind('@');
  const std::string base =
    at == std::string::npos ? funcname : funcname.substr(at + 1);
  return base == "__ESBMC_old" || base == "__ESBMC_old_raw" ||
         base == "__ESBMC_forall" || base == "__ESBMC_exists";
}

/// Calls in \p body whose results \p referenced depends on, transitively. A
/// clause call may take another call's result (`outer(inner(x))`), so the
/// operands of everything selected are themselves candidates; iterate until the
/// referenced set stops growing. \p referenced is grown in place.
static std::set<goto_programt::const_targett> select_clause_calls(
  std::set<irep_idt> &referenced,
  const std::set<irep_idt> &body_decls,
  const goto_programt &body)
{
  std::set<goto_programt::const_targett> selected;

  for (bool grew = true; grew;)
  {
    grew = false;
    forall_goto_program_instructions (it, body)
    {
      if (!it->is_function_call() || !is_code_function_call2t(it->code))
        continue;
      if (selected.contains(it))
        continue;

      const code_function_call2t &call = to_code_function_call2t(it->code);
      if (is_nil_expr(call.ret) || !is_symbol2t(call.ret))
        continue;

      const irep_idt &ret_name = to_symbol2t(call.ret).thename;
      if (!referenced.contains(ret_name) || !body_decls.contains(ret_name))
        continue;

      // Contract intrinsics keep their own materialisation, which knows how to
      // turn them into allocations and snapshots rather than a plain call.
      if (
        is_symbol2t(call.function) &&
        is_contract_intrinsic(to_symbol2t(call.function).thename.as_string()))
        continue;

      selected.insert(it);
      for (const expr2tc &arg : call.operands)
        collect_symbol_names(arg, referenced);
      grew = true;
    }
  }

  return selected;
}

/// Symbols declared in \p body. A call can bind a global directly
/// (`g = compute();`); re-declaring that in the wrapper would shadow the very
/// object the clause is about, so only body-local temporaries are lifted.
static std::set<irep_idt> declared_in(const goto_programt &body)
{
  std::set<irep_idt> decls;
  forall_goto_program_instructions (it, body)
    if (it->is_decl() && is_code_decl2t(it->code))
      decls.insert(to_code_decl2t(it->code).value);
  return decls;
}

/// Name of the first non-intrinsic call whose result a clause in \p body
/// still depends on, empty when there is none.
///
/// A clause is lowered into a single ASSUME/ASSERT, so a call inside it
/// survives only as the SSA temporary the frontend bound its result to. That
/// temporary is declared in the function body, never in the wrapper or at a
/// replaced call site, so the clause is left over a free symbol: assumed it
/// constrains nothing, asserted it is unprovable (#6941). Contract intrinsics
/// are excluded because they carry their own materialisation.
std::string code_contractst::clause_call_callee(const goto_programt &body) const
{
  std::set<irep_idt> referenced;
  forall_goto_program_instructions (it, body)
    if (is_clause_assume(*it) && !is_clause_function_assume(body, it, ns))
      collect_symbol_names(it->guard, referenced);

  if (referenced.empty())
    return std::string();

  // The set is ordered by instruction address, not by position: operator< on a
  // const_targett is `&*i1 < &*i2` (goto_program.cpp) and instructiont lives in
  // a std::list, so its first element is whichever node the allocator placed
  // lowest. With two eligible calls that names an arbitrary one of them, and a
  // different one on a build whose heap is laid out differently. Walk the body
  // for the first call the program reaches instead.
  const std::set<goto_programt::const_targett> selected =
    select_clause_calls(referenced, declared_in(body), body);

  forall_goto_program_instructions (it, body)
    if (selected.contains(it))
      return id2string(
        to_symbol2t(to_code_function_call2t(it->code).function).thename);

  return std::string();
}

/// Calls of \p function in \p body, by its id.
template <typename bodyt>
static auto calls_of(bodyt &body, const irep_idt &function)
{
  std::vector<decltype(body.instructions.begin())> calls;
  for (auto it = body.instructions.begin(); it != body.instructions.end(); ++it)
  {
    if (!it->is_function_call() || !is_code_function_call2t(it->code))
      continue;
    const expr2tc &callee = to_code_function_call2t(it->code).function;
    if (is_symbol2t(callee) && to_symbol2t(callee).thename == function)
      calls.push_back(it);
  }
  return calls;
}

std::string code_contractst::unusable_contract_reason(
  const irep_idt &function,
  const goto_programt &body,
  bool for_replace) const
{
  const symbolt *symbol = ns.lookup(function);
  const std::string reason =
    symbol ? id2string(symbol->get_type().get("#not_replaceable")) : "";
  // Enforcing a contract replaces the calls of the function in its own body.
  if (!reason.empty() && (for_replace || !calls_of(body, function).empty()))
    return "calls of it" + std::string(for_replace ? "" : " in its own body") +
           " cannot be replaced, as " + reason;

  const std::string callee = clause_call_callee(body);
  if (callee.empty())
    return std::string();

  return "a contract clause calls '" + callee +
         "', whose result the clause cannot name outside the function body";
}

struct var_assignment_info
{
  expr2tc value;                         // The assigned value
  goto_programt::const_targett location; // Where the assignment is
  expr2tc condition; // Condition under which this assignment happens (if any)
};

// Helper function to find all assignments to a variable that can reach a given
// point
static std::vector<var_assignment_info> find_all_assignments(
  const irep_idt &var_name,
  const goto_programt &function_body,
  const goto_programt::const_targett &target_location)
{
  std::vector<var_assignment_info> assignments;

  // Search backwards from target_location to find all assignments
  // We stop at the beginning of function body or a point where the variable is
  // declared
  goto_programt::const_targett search_it = target_location;
  while (search_it != function_body.instructions.begin())
  {
    --search_it;

    // Check if this is a DECL for our variable - stop searching
    if (search_it->is_decl() && is_code_decl2t(search_it->code))
    {
      const code_decl2t &decl = to_code_decl2t(search_it->code);
      if (decl.value == var_name)
        break;
    }

    // Check for assignment to our variable
    if (search_it->is_assign() && is_code_assign2t(search_it->code))
    {
      const code_assign2t &assign = to_code_assign2t(search_it->code);
      if (is_symbol2t(assign.target))
      {
        const symbol2t &target_sym = to_symbol2t(assign.target);
        if (target_sym.thename == var_name)
        {
          var_assignment_info info;
          info.value = assign.source;
          info.location = search_it;
          info.condition = expr2tc(); // Will be filled later if needed
          assignments.push_back(info);
        }
      }
    }
  }

  return assignments;
}

/// Reconstruct the value a temporary holds at \p use, by walking forward over
/// the region between its declaration and \p use and tracking the path
/// condition under which each assignment reaches that point.
///
/// Clang lowers a conditional whose arms contain calls -- in an ensures clause
/// that means __ESBMC_old -- into a temporary written on both arms:
///
///     ASSIGN v = NONDET
///     IF !G THEN GOTO L
///     ASSIGN v = <then>
///     GOTO M
///   L:
///     ASSIGN v = <else>
///   M: <use of v>
///
/// Picking one assignment loses the guard and the other arm, which yields an
/// ensures that is neither what was written nor a safe approximation of it: it
/// can be stronger (a false failure) or weaker (a false VERIFICATION
/// SUCCESSFUL). See #6499. Folding the reaching assignments back into an
/// if-then-else recovers the clause exactly.
///
/// \return The reconstructed value, or nil when the region is not a
///         forward-only DAG. Nil means "cannot reconstruct", never "no value":
///         callers must diagnose rather than fall back to a guess.
static expr2tc reconstruct_conditional_value(
  const irep_idt &var_name,
  const goto_programt &body,
  const goto_programt::const_targett &use)
{
  // Region start: the variable's declaration, or the start of the body.
  goto_programt::const_targett start = body.instructions.begin();
  for (goto_programt::const_targett it = use; it != body.instructions.begin();)
  {
    --it;
    if (
      (it->is_decl() && is_code_decl2t(it->code)) &&
      (to_code_decl2t(it->code).value == var_name))
    {
      start = it;
      break;
    }
  }

  // Index the region so branch targets can be ordered against it.
  std::vector<goto_programt::const_targett> region;
  std::map<const goto_programt::instructiont *, size_t> index;
  for (goto_programt::const_targett it = start; it != use; ++it)
  {
    index[&*it] = region.size();
    region.push_back(it);
  }
  index[&*use] = region.size();
  region.push_back(use);

  // (path condition, value) pairs reaching each point. A nil value means the
  // variable is not yet assigned on that path. Paths carrying the same value
  // are merged on arrival: without that the list doubles at every branch, and
  // a clause with a handful of nested conditionals exhausts memory.
  std::vector<std::vector<std::pair<expr2tc, expr2tc>>> reaching(region.size());
  auto push = [&reaching](size_t at, const expr2tc &pc, const expr2tc &val) {
    for (auto &e : reaching[at])
      if (e.second == val)
      {
        e.first = or2tc(e.first, pc);
        return true;
      }
    // A clause needing more distinct values than this is beyond what a linear
    // fold should be trusted with; the caller diagnoses rather than guesses.
    if (reaching[at].size() >= 32)
      return false;
    reaching[at].emplace_back(pc, val);
    return true;
  };
  reaching[0].emplace_back(gen_true_expr(), expr2tc());

  for (size_t i = 0; i + 1 < region.size(); ++i)
  {
    if (reaching[i].empty())
      continue;

    goto_programt::const_targett it = region[i];

    // An assignment to the variable replaces the value on every path here.
    std::vector<std::pair<expr2tc, expr2tc>> out = reaching[i];
    if (it->is_assign() && is_code_assign2t(it->code))
    {
      const code_assign2t &a = to_code_assign2t(it->code);
      if (is_symbol2t(a.target) && to_symbol2t(a.target).thename == var_name)
      {
        // Expand the right-hand side once, here, so the two arms of the
        // if-then-else below share it. Leaving it to the caller re-expands
        // every nested temporary once per arm, and the clause grows
        // exponentially in its nesting depth.
        expr2tc v = inline_temporary_variables(a.source, body, it);
        for (auto &p : out)
          p.second = v;
      }
    }

    if (!it->is_goto())
    {
      for (auto &p : out)
        if (!push(i + 1, p.first, p.second))
          return expr2tc();
      continue;
    }

    // Only forward branches with a single in-region target are handled. A
    // backwards branch is a loop, which this linear fold cannot express.
    if (it->is_backwards_goto() || it->targets.size() != 1)
      return expr2tc();
    auto tgt = index.find(&*it->targets.front());
    if (tgt == index.end() || tgt->second <= i)
      return expr2tc();

    bool unconditional =
      is_constant_bool2t(it->guard) && to_constant_bool2t(it->guard).is_true();
    for (auto &p : out)
    {
      if (unconditional)
      {
        if (!push(tgt->second, p.first, p.second))
          return expr2tc();
        continue;
      }
      expr2tc g = inline_temporary_variables(it->guard, body, it);
      if (
        !push(tgt->second, and2tc(p.first, g), p.second) ||
        !push(i + 1, and2tc(p.first, not2tc(g)), p.second))
        return expr2tc();
    }
  }

  // Fold the paths that define the variable into nested if-then-elses.
  expr2tc result;
  for (const auto &p : reaching.back())
  {
    if (is_nil_expr(p.second))
      continue;
    expr2tc guard = p.first;
    simplify(guard);
    result = is_nil_expr(result)
               ? p.second
               : if2tc(p.second->type, guard, p.second, result);
  }
  return result;
}

// Helper function to inline temporary variables generated by Clang for
// short-circuit evaluation When ensures contains complex expressions like (a &&
// b) || (c && d) with __ESBMC_old calls, Clang generates control flow with
// temporary variables (tmp$1, tmp$2, etc). This function recursively inlines
// these temporaries to get back the original expression.
//
// A temporary with several (conditional) assignments is folded back into an
// if-then-else under the guards that select them.
static expr2tc inline_temporary_variables(
  const expr2tc &expr,
  const goto_programt &function_body,
  const goto_programt::const_targett &assume_location)
{
  if (is_nil_expr(expr))
    return expr;

  // If this is a symbol that looks like a Clang temporary (tmp$...), try to
  // inline it
  if (is_symbol2t(expr))
  {
    const symbol2t &sym = to_symbol2t(expr);
    std::string sym_name = id2string(sym.thename);

    // Check if this is a Clang-generated temporary variable or a quantifier
    // return value that needs to be inlined.
    // Matches:
    //   "$tmp"                     — Clang short-circuit temporaries
    //   "return_value$___ESBMC_forall$"  — result of __ESBMC_forall() call
    //   "return_value$___ESBMC_exists$"  — result of __ESBMC_exists() call
    // Note: We DON'T inline return_value$___ESBMC_old$X because those need to
    // be matched against snapshots by replace_old_in_expr, nor the result of
    // __ESBMC_is_fresh, which replace_is_fresh_temps lowers by its name.
    bool is_clang_tmp = sym_name.contains("$tmp");
    bool is_quantifier_retval =
      sym_name.contains("return_value$___ESBMC_forall$") ||
      sym_name.contains("return_value$___ESBMC_exists$");
    if (
      (is_clang_tmp || is_quantifier_retval) &&
      !sym_name.contains("___ESBMC_old") &&
      !sym_name.contains("return_value$___ESBMC_is_fresh$"))
    {
      // Find all assignments to this variable
      std::vector<var_assignment_info> assignments =
        find_all_assignments(sym.thename, function_body, assume_location);

      if (assignments.empty())
      {
        // No assignment found, return as-is
        log_warning(
          "Could not find definition for temporary variable: {}", sym_name);
        return expr;
      }

      // If there's only one assignment, use it directly
      if (assignments.size() == 1)
      {
        const auto &assign = assignments[0];

        // Special case: if RHS is an old_snapshot sideeffect, DON'T inline
        // further
        if (
          is_sideeffect2t(assign.value) &&
          to_sideeffect2t(assign.value).kind ==
            sideeffect2t::allockind::old_snapshot)
        {
          return expr;
        }

        // Recursively inline the RHS
        return inline_temporary_variables(
          assign.value, function_body, assign.location);
      }

      // Multiple assignments - this happens with conditional control flow
      // For short-circuit evaluation, Clang typically generates:
      //   if (!cond) goto fallback
      //   tmp = complex_expr
      //   goto end
      //   fallback: tmp = 0  (or 1)
      //   end: use tmp
      //
      // For OR expressions like (A && B) || (C && D), Clang generates:
      //   tmp$7 = NONDET      (initialization)
      //   tmp$7 = 1           (when first branch succeeds - short circuit)
      //   tmp$7 = tmp$6 ? 1:0 (when first branch fails, use second branch
      //   result)
      //
      // Fold the assignments back into an if-then-else under the guards that
      // select them, rather than choosing one and discarding the rest (#6499).
      expr2tc folded = reconstruct_conditional_value(
        sym.thename, function_body, assume_location);
      if (!is_nil_expr(folded))
        return folded;

      // Reconstruction failed, so any value chosen here would be a guess that
      // is neither the written clause nor a safe approximation of it.
      log_error(
        "cannot reconstruct the contract clause holding '{}': its control flow "
        "is not a forward-only region. Rewrite the clause without a "
        "conditional or short-circuit operator around __ESBMC_old.",
        sym_name);
      abort();
    }
  }

  // For all other expression types, recursively process operands
  expr2tc result = expr->clone();
  result->Foreach_operand([&](expr2tc &op) {
    op = inline_temporary_variables(op, function_body, assume_location);
  });

  return result;
}

expr2tc
code_contractst::extract_ensures_from_body(const goto_programt &function_body)
{
  return extract_clauses_from_body(function_body, "contract::ensures", ns);
}

// Helper function to check if function has an explicit empty assigns clause
// This distinguishes __ESBMC_assigns(0) from no assigns clause at all
static bool has_empty_assigns_marker(const goto_programt &function_body)
{
  forall_goto_program_instructions (it, function_body)
  {
    if (it->is_assert())
    {
      std::string comment = id2string(it->location.comment());
      if (comment == "contract::assigns_empty")
      {
        return true;
      }
    }
  }
  return false;
}

// A frame condition is declared whether or not it names any target: an
// explicit __ESBMC_assigns() names nothing, which enforce_frame_rule reads as
// "every snapshotted global must be unchanged" -- the check that makes the
// empty clause mean anything (#6555).
static bool declares_frame_condition(
  const std::vector<expr2tc> &assigns_targets,
  const goto_programt &function_body)
{
  return !assigns_targets.empty() || has_empty_assigns_marker(function_body);
}

// Helper function to unwrap array-to-pointer decay in assigns targets
// In C, when an array is passed to a function, it decays to &arr[0].
// This function detects this pattern and returns the original array.
// Whether reaching \p e goes through a pointer, which is what decides whether
// an array-typed place can be written in one assignment.
static bool reaches_through_pointer(const expr2tc &e)
{
  if (is_nil_expr(e))
    return false;
  if (is_dereference2t(e))
    return true;

  bool found = false;
  e->foreach_operand([&found](const expr2tc &op) {
    if (reaches_through_pointer(op))
      found = true;
  });
  return found;
}

static expr2tc unwrap_array_decay(const expr2tc &expr)
{
  // Pattern: address_of(index(array, 0))
  if (is_address_of2t(expr))
  {
    const address_of2t &addr = to_address_of2t(expr);
    if (is_index2t(addr.ptr_obj))
    {
      const index2t &idx = to_index2t(addr.ptr_obj);
      // Any constant index, not only 0. `&b[2]` is not the decay a compiler
      // produces, but it names a place inside b that the callee then writes
      // forward from, and the array is the only object we can widen to. That
      // over-havocs b[0..1]; havocking more than the callee writes loses the
      // caller information rather than granting it any, so it is the safe
      // direction, and it is what a decayed `b` already does.
      if (is_constant_int2t(idx.index) && is_array_type(idx.source_value->type))
        return idx.source_value;
    }
  }

  return expr;
}

// The place a havoc writes to. Substituting a formal with an array argument
// re-introduces the decay the collection step stripped once — `p` becomes
// `&b[0]` — and an address is not a place to assign to. Widening back to the
// whole array also covers everything the callee reaches through the decayed
// pointer (#6961). Any other address_of names its own operand.
static expr2tc havoc_place(const expr2tc &target)
{
  expr2tc place = unwrap_array_decay(target);
  if (is_address_of2t(place))
    return to_address_of2t(place).ptr_obj;
  return place;
}

// Pointees a havoc has nothing to write through: void and function pointees
// name no object, and a pointer pointee is left alone under
// --add-symex-value-sets, as the loop-invariant havoc does. Shared by both
// pointer-havoc paths so the two cannot drift apart.
static bool skip_pointee_havoc(const type2tc &pointee)
{
  if (is_empty_type(pointee) || is_code_type(pointee) || is_nil_type(pointee))
    return true;

  return config.options.get_bool_option("add-symex-value-sets") &&
         is_pointer_type(pointee);
}

// A pointer parameter is pass-by-value, so the callee cannot change the
// caller's pointer, only what it points at. Havocking the argument itself both
// misses that write and invents a bogus pointer, which the ensures ASSUME then
// dereferences. The callee may write every element from there on, and a pointer
// names neither its object nor, for void *, a type (#7067), so havoc each
// object it may point to, which symex resolves against its value set (#6961).
// Returns the place still to havoc: the first element, which also reports a
// null pointer, or nil when there is none.
static expr2tc havoc_pointees(
  const expr2tc &pointer,
  const namespacet &ns,
  const locationt &location,
  goto_programt &dest)
{
  if (!is_pointer_type(pointer))
    return pointer;

  const type2tc pointee = ns.follow(to_pointer_type(pointer->type).subtype);
  if (!is_empty_type(pointee) && skip_pointee_havoc(pointee))
  {
    // The frame the contract named cannot be written, so say so: a dropped
    // target reads exactly like one that was havocked.
    log_warning(
      "__ESBMC_assigns: nothing can be written through the pointer parameter "
      "named at {}; the caller keeps its pre-call value",
      location.as_string());
    return expr2tc();
  }

  goto_programt::targett t = dest.add_instruction(FUNCTION_CALL);
  t->code = code_function_call2tc(
    expr2tc(),
    havoc_object_function(),
    std::vector<expr2tc>{
      typecast2tc(pointer_type2tc(get_empty_type()), pointer)});
  t->location = location;
  t->location.comment("contract havoc assigns");
  return is_empty_type(pointee) ? expr2tc() : dereference2tc(pointee, pointer);
}

expr2tc code_contractst::instantiate_assigns_target(
  const expr2tc &target_expr,
  const symbolt &function_symbol,
  const std::vector<expr2tc> &actual_args,
  bool &is_pointer_param) const
{
  is_pointer_param = false;
  expr2tc instantiated = target_expr;

  const type2tc func_type = migrate_symbol_type(function_symbol);
  if (!is_code_type(func_type))
    return instantiated;

  const code_type2t &code_type = to_code_type(func_type);

  for (size_t i = 0; i < code_type.arguments.size() && i < actual_args.size();
       ++i)
  {
    irep_idt param_id = code_type.argument_names[i];
    if (param_id.empty() || is_nil_expr(actual_args[i]))
      continue;

    type2tc param_type = code_type.arguments[i];
    expr2tc param_symbol = symbol2tc(param_type, param_id);
    // The whole target is the formal, so the havoc has an argument to follow
    // rather than a subexpression that already names its own place.
    if (instantiated == param_symbol)
      is_pointer_param = is_pointer_type(param_type);
    // A void * formal names no pointee, but the argument usually is a typed
    // pointer the call converted, such as `(void *)&x`: follow that (#7067).
    const expr2tc &actual =
      is_pointer_param && is_empty_type(to_pointer_type(param_type).subtype) &&
          is_typecast2t(actual_args[i]) &&
          is_pointer_type(to_typecast2t(actual_args[i]).from)
        ? to_typecast2t(actual_args[i]).from
        : actual_args[i];
    instantiated = replace_symbol_in_expr(instantiated, param_symbol, actual);
  }

  return instantiated;
}

std::vector<expr2tc>
code_contractst::extract_assigns_from_body(const goto_programt &function_body)
{
  std::vector<expr2tc> assigns_targets;

  log_debug(
    "contracts",
    "extract_assigns_from_body: scanning {} instructions",
    function_body.instructions.size());

  // Scan function body for assigns_target sideeffect assignments
  // These were created by __ESBMC_assigns() in builtin_functions.cpp
  forall_goto_program_instructions (it, function_body)
  {
    if (it->is_assign())
    {
      const code_assign2t &assign = to_code_assign2t(it->code);

      // Check if RHS is a sideeffect with assigns_target
      if (
        is_sideeffect2t(assign.source) &&
        to_sideeffect2t(assign.source).kind ==
          sideeffect2t::allockind::assigns_target)
      {
        const sideeffect2t &se = to_sideeffect2t(assign.source);
        expr2tc target_expr = se.operand;

        // Unwrap array-to-pointer decay: &arr[0] -> arr
        // This happens when an array is passed to __ESBMC_assigns()
        target_expr = unwrap_array_decay(target_expr);

        // An array target travels as its address, so the marker instruction
        // does not read the array itself. Recover the place it names.
        if (
          is_address_of2t(target_expr) &&
          is_array_type(to_address_of2t(target_expr).ptr_obj->type))
          target_expr = to_address_of2t(target_expr).ptr_obj;

        log_debug("contracts", "  Found assigns target expression");
        assigns_targets.push_back(target_expr);
      }
    }
  }

  log_debug(
    "contracts",
    "extract_assigns_from_body: found {} assigns targets",
    assigns_targets.size());
  return assigns_targets;
}

// Python module-level globals carry static_lifetime=false so the C-side
// static-init pass does not const-propagate them (converter_stmt.cpp). They are
// still program-wide state a replaced call can write, and rw_set.cpp:180
// already recognises them by this rule.
static bool is_python_module_global(const symbolt &s)
{
  return s.mode == "Python" && !s.file_local;
}

// The name alone does not identify one: a symbol carries its module prefix in
// the id, so `c:@__ESBMC_exc_thrown` passed a base-name test, and havocking it
// raised a spurious uncaught exception (#7356).
static bool is_esbmc_internal_symbol(const symbolt &s)
{
  return id2string(s.name).starts_with("__ESBMC_") ||
         id2string(s.id).contains("__ESBMC_");
}

void code_contractst::havoc_static_globals(
  goto_programt &dest,
  const locationt &location)
{
  // Iterate over all symbols in context to find static lifetime globals
  ns.get_context().foreach_operand([&dest, &location](const symbolt &s) {
    // Skip functions, types, and non-lvalue symbols
    if (is_code_type(migrate_symbol_type(s)) || s.is_type || !s.lvalue)
      return;

    // Only process static lifetime variables (globals and static locals)
    if (!s.static_lifetime && !is_python_module_global(s))
      return;

    if (is_esbmc_internal_symbol(s))
      return;

    // A const global holds its initialiser for every caller, so havocking one
    // would refute a `requires` that reads it rather than widen the check.
    if (s.get_type().cmt_constant())
      return;

    // Build LHS symbol expression
    type2tc global_type = migrate_symbol_type(s);
    expr2tc lhs = symbol2tc(global_type, s.id);

    // Do not assign nondeterministic values to pointers when value-set based
    // symex objects are enabled, to be consistent with loop invariant havoc.
    if (
      config.options.get_bool_option("add-symex-value-sets") &&
      is_pointer_type(lhs))
      return;

    // Generate nondeterministic value and create assignment
    expr2tc rhs = gen_nondet(lhs->type);
    goto_programt::targett t = dest.add_instruction(ASSIGN);
    t->code = code_assign2tc(lhs, rhs);
    t->location = location;
    t->location.comment("contract havoc global");
  });
}

void code_contractst::havoc_globals_for_entry_harness(
  goto_programt &dest,
  const locationt &location,
  bool is_entry_harness)
{
  if (is_entry_harness)
    havoc_static_globals(dest, location);
}

// --- Stack-exhaustion ghost support (CWE-674) -------------------------------
// A contract may constrain the built-in ghost __ESBMC_stack_used (cumulative
// stack bits of the recursive frames on the current path). The enforce side
// charges each function's real frame size on entry; the replace side havocs the
// ghost so the callee's ensures bounds the folded subtree. The amount is taken
// from the same per-local bit count ESBMC's own --stack-limit accounting uses
// (framet::grow_stack_frame at each DECL). The ghost is otherwise an ordinary
// global, so __ESBMC_old() over it needs no special threading.

// The exact symbol a clause uses for the ghost, or nil. Matching on the base
// name keeps this independent of the frontend's mangling, and reusing the
// clause's own symbol2tc guarantees the injected update writes what the clause
// reads. Old-snapshot variables are named __ESBMC_old_snapshot_* and so never
// match, so this picks the bare current-value reference even in a clause that
// also reads __ESBMC_old(__ESBMC_stack_used).
static expr2tc find_stack_used_symbol(const expr2tc &e)
{
  if (is_nil_expr(e))
    return expr2tc();
  if (
    is_symbol2t(e) &&
    to_symbol2t(e).thename.as_string().contains("__ESBMC_stack_used"))
    return e;

  expr2tc found;
  e->foreach_operand([&found](const expr2tc &op) {
    if (is_nil_expr(found))
      found = find_stack_used_symbol(op);
  });
  return found;
}

// Bits of stack the callee's frame occupies: sum of type_byte_size * 8 over its
// declared locals, mirroring framet::grow_stack_frame at each DECL.
static BigInt callee_frame_bits(const goto_programt &body, const namespacet &ns)
{
  BigInt bits(0);
  forall_goto_program_instructions (it, body)
    if (it->is_decl() && is_code_decl2t(it->code))
      bits += type_byte_size(to_code_decl2t(it->code).type, &ns) * 8;
  return bits;
}

// Substitute the built-in __ESBMC_frame_size with the function's real frame
// size in bits, so a contract can scale a depth bound by the exact amount the
// enforce-side entry charge adds; the literal and the charge then always agree.
static expr2tc substitute_frame_size(const expr2tc &e, const BigInt &bits)
{
  if (is_nil_expr(e))
    return e;
  if (
    is_symbol2t(e) &&
    to_symbol2t(e).thename.as_string().contains("__ESBMC_frame_size"))
    return constant_int2tc(e->type, bits);

  expr2tc result = e->clone();
  result->Foreach_operand(
    [&bits](expr2tc &op) { op = substitute_frame_size(op, bits); });
  return result;
}

// Append `ghost = value(ghost)` when either clause reads __ESBMC_stack_used.
template <typename Value>
static void assign_stack_used(
  goto_programt &dest,
  const expr2tc &first,
  const expr2tc &second,
  Value value,
  const locationt &location,
  const char *comment)
{
  expr2tc ghost = find_stack_used_symbol(first);
  if (is_nil_expr(ghost))
    ghost = find_stack_used_symbol(second);
  if (is_nil_expr(ghost))
    return;
  goto_programt::targett t = dest.add_instruction(ASSIGN);
  t->code = code_assign2tc(ghost, value(ghost));
  t->location = location;
  t->location.comment(comment);
}

/// The GOTO pointer/arithmetic-safety pass emits auto-generated ASSERTs (e.g.
/// SAME-OBJECT for a pointer comparison) from a clause expression, immediately
/// preceding its ASSUME; for an ensures clause they reference
/// __ESBMC_return_value, which is unbound in the original body, yielding a
/// spurious violation (#5043). goto_check gives each of them the clause's own
/// location. A user assertion can share it when it comes from the same macro
/// expansion, so it is told apart by its property.
static bool is_clause_check(
  const goto_programt::instructiont &i,
  const goto_programt::instructiont &clause)
{
  const irep_idt &property = i.location.property();
  return i.is_assert() && property != "assertion" &&
         property != "error label" &&
         i.location.get_file() == clause.location.get_file() &&
         i.location.get_line() == clause.location.get_line() &&
         i.location.get_column() == clause.location.get_column();
}

/// Erase \p doomed from \p body, retargeting jumps to the next survivor.
static void erase_instructions(
  goto_programt &body,
  const std::set<goto_programt::targett> &doomed)
{
  std::map<goto_programt::targett, goto_programt::targett> retarget;
  for (auto it : doomed)
  {
    auto next_it = std::next(it);
    while (next_it != body.instructions.end() && doomed.contains(next_it))
      next_it = std::next(next_it);
    retarget[it] = next_it;
  }

  for (auto &inst : body.instructions)
  {
    if (!inst.is_goto() && !inst.is_catch())
      continue;
    for (auto &target : inst.targets)
    {
      auto map_it = retarget.find(target);
      if (map_it != retarget.end())
        target = map_it->second;
    }
  }

  for (auto it : doomed)
    body.instructions.erase(it);
}

/// Remove the requires/ensures ASSUMEs goto_convert emitted into \p body,
/// with the safety assertions generated from each, and the calls of clauses
/// that are functions.
static void remove_clause_assumes(goto_programt &body, const namespacet &ns)
{
  std::set<goto_programt::targett> doomed;
  for (auto it = body.instructions.begin(); it != body.instructions.end(); ++it)
  {
    if (!is_clause_assume(*it))
      continue;
    doomed.insert(it);
    if (is_clause_function_assume(body, it, ns))
      doomed.insert(std::prev(it));
    for (auto p = it;
         p != body.instructions.begin() && is_clause_check(*std::prev(p), *it);)
      doomed.insert(--p);
  }
  erase_instructions(body, doomed);
}

void code_contractst::emit_clause_functions(
  const goto_programt &function_body,
  const char *annotation,
  const std::vector<expr2tc> &arguments,
  const expr2tc &result,
  goto_program_instruction_typet type,
  const locationt &location,
  goto_programt &dest) const
{
  const bool ensures = annotation == std::string("contract::ensures");
  forall_goto_program_instructions (it, function_body)
  {
    if (
      !is_clause_function_assume(function_body, it, ns) ||
      id2string(it->location.comment()) != annotation)
      continue;

    const code_function_call2t &call =
      to_code_function_call2t(std::prev(it)->code);
    std::vector<expr2tc> operands = arguments;
    if (ensures)
      operands.push_back(
        is_nil_expr(result) || is_empty_type(result)
          ? gen_zero(call.operands.back()->type)
          : result);
    assert(operands.size() == call.operands.size());

    static size_t counter = 0;
    const expr2tc holds = declare_local_symbol(
      "__ESBMC_contract_clause$" + std::to_string(counter++), call.ret->type);

    const auto add = [&](goto_program_instruction_typet kind) {
      goto_programt::targett t = dest.add_instruction(kind);
      // The Rust frontend gives its function symbols no location.
      t->location = location.get_line().empty() ? it->location : location;
      t->location.comment("");
      return t;
    };
    add(DECL)->code = code_decl2tc(holds->type, to_symbol2t(holds).thename);
    add(FUNCTION_CALL)->code =
      code_function_call2tc(holds, call.function, operands);
    goto_programt::targett t = add(type);
    t->guard = typecast2tc(get_bool_type(), holds);
    simplify(t->guard);
    const char *const name = ensures ? "contract ensures" : "contract requires";
    t->location.comment(name);
    if (type == ASSERT)
      t->location.property(name);
  }
}

std::set<std::string> code_contractst::enforce_contracts(
  const std::set<std::string> &to_enforce,
  const std::string &entry_function,
  bool check_assigns_compliance)
{
  std::set<std::string> enforced;
  for (const auto &function_name : to_enforce)
  {
    // Skip compiler-generated functions (destructors, constructors, exception
    // handlers) These functions are automatically generated by the compiler and
    // should not have user-defined contracts. Attempting to enforce contracts
    // on them would be incorrect.
    if (is_compiler_generated(function_name))
    {
      continue;
    }

    symbolt *func_sym = find_function_symbol(function_name);
    if (func_sym == nullptr)
    {
      // Not necessarily absent: find_function_symbol also returns nullptr for
      // an ambiguous short name, and logs which candidates it found.
      log_warning("Could not resolve {} to a single function", function_name);
      continue;
    }

    // Find the function in goto_functions
    auto func_it = goto_functions.function_map.find(func_sym->id);
    if (
      func_it == goto_functions.function_map.end() ||
      !func_it->second.body_available)
    {
      log_warning("Function body for {} not available", function_name);
      continue;
    }

    // Quick check: skip if function has no contracts and no annotation
    // Functions can have contracts via:
    // 1. Explicit contract clauses in body (__ESBMC_requires, __ESBMC_ensures,
    // __ESBMC_assigns)
    // 2. __attribute__((annotate("__ESBMC_contract"))) annotation (defaults to
    // requires(true), ensures(true))
    bool has_explicit_contracts = has_contracts(func_it->second.body);
    bool has_annotation = is_annotated_contract_function(*func_sym);
    if (!has_explicit_contracts && !has_annotation)
    {
      continue;
    }

    // Save the original function body BEFORE renaming
    // Make a copy to avoid issues with iterator invalidation
    goto_programt original_body_copy = func_it->second.body;

    // Extract contract clauses from function body
    expr2tc requires_clause = extract_requires_from_body(original_body_copy);
    expr2tc ensures_clause = extract_ensures_from_body(original_body_copy);

    // Resolve __ESBMC_frame_size to this function's real frame bits, the same
    // amount the stack-used entry charge adds in generate_checking_wrapper.
    {
      BigInt frame_bits = callee_frame_bits(original_body_copy, ns);
      requires_clause = substitute_frame_size(requires_clause, frame_bits);
      ensures_clause = substitute_frame_size(ensures_clause, frame_bits);
    }

    // Skip if no contracts found and no annotation
    // For annotated functions, we use default contracts (requires(true),
    // ensures(true)) A contract exists if it's not a constant bool, or if it's
    // a constant false (gen_true_expr() is returned when no contract is found)
    bool has_requires = !is_constant_bool2t(requires_clause) ||
                        (is_constant_bool2t(requires_clause) &&
                         !to_constant_bool2t(requires_clause).value);
    bool has_ensures = !is_constant_bool2t(ensures_clause) ||
                       (is_constant_bool2t(ensures_clause) &&
                        !to_constant_bool2t(ensures_clause).value);

    // Extract assigns targets here so we can check them in the skip condition.
    // Functions with only __ESBMC_assigns (and no requires/ensures) still
    // deserve enforcement: the assigns compliance check is the contract.
    std::vector<expr2tc> assigns_targets_early =
      extract_assigns_from_body(original_body_copy);
    bool has_assigns =
      declares_frame_condition(assigns_targets_early, original_body_copy);

    // For annotated functions without explicit contracts, use default true/true
    // This allows the function to be processed with default contract semantics.
    // Also proceed if only an assigns clause is present (assigns-only
    // contract).
    bool has_clause_function = false;
    forall_goto_program_instructions (it, original_body_copy)
      has_clause_function |= is_clause_function_call(it, ns);

    if (
      !has_requires && !has_ensures && !has_assigns && !has_annotation &&
      !has_clause_function)
    {
      continue;
    }

    // CRITICAL: Always remove ensures ASSUME from renamed function
    // The ensures clause is checked in the wrapper function, not in the
    // original function body. Leaving ensures ASSUME in the original function
    // would:
    // 1. Make the postcondition a precondition (assume before execution)
    // 2. Cause dereference failures for struct return values (accessing
    // __ESBMC_return_value) Therefore, we ALWAYS remove all contract::ensures
    // assumptions.

    // Rename original function
    irep_idt original_id = func_sym->id;
    std::string original_name_str =
      "__ESBMC_contracts_original_" + function_name;
    irep_idt original_name_id(original_name_str);

    rename_function(original_id, original_name_id);

    // Remove requires/ensures ASSUMEs from renamed function.
    // The wrapper handles all contract enforcement; leaving them in
    // contracts_original causes:
    // 1. Ensures: forcing postconditions as preconditions (wrong semantics)
    // 2. Requires with __ESBMC_old: dereference of void* value as pointer →
    // alignment error
    remove_clause_assumes(
      goto_functions.function_map[original_name_id].body, ns);

    // Recursive self-calls: under enforcement the function body is executed by
    // the checking wrapper, and a self-call resolves to that same wrapper, so
    // the real recursion is unwound unboundedly (OOM) instead of using the
    // function's own contract (#5313). Replace each self-call in the original
    // body with the contract (assert requires → havoc assigns → assume
    // ensures), exactly as --replace-call-with-contract does.
    // original_body_copy still carries the contract clauses (the renamed body
    // has them stripped), so use it as the contract source.
    {
      goto_programt &self_body =
        goto_functions.function_map[original_name_id].body;
      for (auto call_it : calls_of(self_body, original_id))
        generate_replacement_at_call(
          *func_sym, original_body_copy, call_it, self_body);
    }

    // Extract is_fresh mappings from function body for ensures clause
    // replacement
    std::vector<code_contractst::is_fresh_mapping_t> is_fresh_mappings =
      extract_is_fresh_mappings_from_body(original_body_copy);

    // assigns_targets already extracted above (assigns_targets_early)
    // Reuse to avoid double scan.
    std::vector<expr2tc> assigns_targets = std::move(assigns_targets_early);

    // Allocate fresh malloc backing for pointer parameters when this function
    // is the --function entry point. In that mode ESBMC's harness passes nil
    // for all pointer args; without backing storage, dereferences in the body
    // or ensures clause would be invalid. When called from real code (no
    // entry_function, or a different function is the entry) the caller already
    // provides real pointers, so we must not overwrite them.
    //
    // NOTE: When --enforce-contract '*' is used, the wildcard expansion in
    // esbmc_parseoptions.cpp inserts full IDs like "c:@F@fst#*1I#" into
    // to_enforce, while --function gives only the short name "fst". Match
    // against both func_sym->name (short) and func_sym->id (full) to handle
    // both forms correctly.
    bool alloc_ptr_params =
      !entry_function.empty() && (id2string(func_sym->name) == entry_function ||
                                  id2string(func_sym->id) == entry_function);

    // Generate wrapper function, passing the original body
    goto_programt wrapper = generate_checking_wrapper(
      *func_sym,
      requires_clause,
      ensures_clause,
      original_name_id,
      original_body_copy,
      is_fresh_mappings,
      alloc_ptr_params,
      assigns_targets,
      check_assigns_compliance);

    // Create new function entry
    goto_functiont new_func;
    new_func.body = wrapper;
    if (is_code_type(migrate_symbol_type(*func_sym)))
      new_func.type = migrate_symbol_type(*func_sym);
    new_func.body_available = true;
    new_func.update_instructions_function(original_id);

    goto_functions.function_map[original_id] = new_func;

    log_status("Enforced contract for function {}", function_name);
    enforced.insert(function_name);
  }

  goto_functions.update();
  return enforced;
}

/// Build `malloc(size_bytes)` typed as u8*, so the allocation is exactly
/// size_bytes regardless of the pointee width.
///
/// The result is assigned to a `T *` lvalue without a cast. That is deliberate
/// and load-bearing: symex_assign dispatches on is_sideeffect2t(rhs) at the top
/// level, so wrapping the malloc in a typecast hides it and the assignment is
/// never routed to symex_mem. symex_mem inserts the cast itself
/// (memory_alloc.cpp: `if (rhs->type != lhs->type) rhs = typecast2tc(...)`).
static expr2tc byte_malloc(const expr2tc &size_bytes)
{
  type2tc char_type = get_uint8_type();
  return sideeffect2tc(
    pointer_type2tc(char_type),
    expr2tc(),
    size_bytes,
    std::vector<expr2tc>(),
    char_type,
    sideeffect2t::allockind::malloc);
}

/// The Clang temporaries that carry an __ESBMC_old() value all have
/// "___ESBMC_old" in their name; that name is the only handle on them, which is
/// why replace_old_in_expr matches on it too.
static bool is_old_temp_symbol(const expr2tc &expr)
{
  return is_symbol2t(expr) &&
         id2string(to_symbol2t(expr).thename).contains("___ESBMC_old");
}

static bool reads_old(const expr2tc &expr)
{
  if (is_nil_expr(expr))
    return false;
  if (is_old_temp_symbol(expr))
    return true;

  bool found = false;
  expr->foreach_operand([&found](const expr2tc &op) {
    if (!found)
      found = reads_old(op);
  });
  return found;
}

/// A replaced call always returns, so the body must not leave by an exception
/// either (#14077).
static void check_normal_return(
  goto_programt &wrapper,
  const contextt &context,
  const locationt &location)
{
  if (!context.find_symbol(exception_globals::thrown_id))
    return;

  const expr2tc returns =
    not2tc(symbol2tc(get_bool_type(), exception_globals::thrown_id));
  for (const auto type : {ASSERT, ASSUME})
  {
    goto_programt::targett t = wrapper.add_instruction(type);
    t->guard = returns;
    t->location = location;
    t->location.comment("contract returns without an exception");
  }
}

static std::vector<expr2tc> parameters_of(const symbolt &function)
{
  std::vector<expr2tc> parameters;
  const type2tc type = migrate_symbol_type(function);
  if (!is_code_type(type))
    return parameters;
  const code_type2t &code_type = to_code_type(type);
  for (size_t i = 0; i < code_type.arguments.size(); ++i)
    parameters.push_back(
      symbol2tc(code_type.arguments[i], code_type.argument_names[i]));
  return parameters;
}

goto_programt code_contractst::generate_checking_wrapper(
  const symbolt &original_func,
  const expr2tc &requires_clause,
  const expr2tc &ensures_clause,
  const irep_idt &original_func_id,
  const goto_programt &original_body,
  const std::vector<is_fresh_mapping_t> &is_fresh_mappings,
  bool alloc_ptr_params,
  const std::vector<expr2tc> &assigns_targets,
  bool check_assigns_compliance)
{
  goto_programt wrapper;
  locationt location = original_func.location;

  const bool declares_frame =
    declares_frame_condition(assigns_targets, original_body);

  // The wrapper doubles as the function real callers invoke, so it must not
  // havoc their state. Entry-harness mode is the exception: nothing called
  // this function, and the globals still hold their static initialisers even
  // though a caller could have written anything a `requires` admits. That
  // makes a `requires` the initial state fails unsatisfiable, discharging the
  // check vacuously, and leaves a violating state unreachable even when the
  // initialiser does satisfy it (#7356). Parameters are already nondet here,
  // which is why only globals need this.

  // Havoc first of all: after step 0 it would overwrite the pointer
  // __ESBMC_is_fresh just allocated for a global, and after step 2 the
  // __ESBMC_old snapshots would record the initialiser rather than the
  // havoc'd value.
  havoc_globals_for_entry_harness(wrapper, location, alloc_ptr_params);

  // 0. Process __ESBMC_is_fresh in requires: allocate memory FIRST.
  //    This must come before both pointer-validity assumptions and old-snapshot
  //    materialization so that:
  //      (a) valid_object(p) is true after the malloc, preventing vacuous
  //          ASSUME(false) from the entry-function pointer-validity path, and
  //      (b) old-snapshot assignments (e.g. __ESBMC_old(p->field)) can safely
  //          dereference pointers that the caller declared via
  //          __ESBMC_is_fresh.
  //    Ensures-clause is_fresh calls are handled separately via
  //    replace_is_fresh_in_ensures_expr and are excluded here.
  struct is_fresh_info
  {
    expr2tc ptr_arg;
    expr2tc size_expr;
    bool states_separation;
  };
  std::vector<is_fresh_info> is_fresh_calls;

  // Pointer-typed lvalues that received a heap allocation in this wrapper
  // (is_fresh requires-side mallocs and add_pointer_validity_assumptions
  // mallocs). Each gets a matching free() before the wrapper returns so that
  // --memory-leak-check does not blame the user's function for the
  // wrapper-internal allocation (CWE-401, see GitHub issue #4908).
  std::vector<expr2tc> wrapper_heap_ptrs;

  forall_goto_program_instructions (it, original_body)
  {
    if (it->is_function_call() && is_code_function_call2t(it->code))
    {
      const code_function_call2t &call = to_code_function_call2t(it->code);
      if (is_symbol2t(call.function))
      {
        std::string funcname = to_symbol2t(call.function).thename.as_string();
        if (
          is_fresh_function(funcname) &&
          !is_fresh_in_ensures(it, original_body) && call.operands.size() >= 2)
        {
          log_debug(
            "contracts",
            "is_fresh call found: funcname={}, noperands={}, "
            "op0_nil={}, op1_nil={}",
            funcname,
            call.operands.size(),
            is_nil_expr(call.operands[0]),
            is_nil_expr(call.operands[1]));
          is_fresh_info info;
          info.ptr_arg = call.operands[0]->clone();
          info.size_expr = call.operands[1]->clone();
          info.states_separation = states_separation(call, requires_clause);
          is_fresh_calls.push_back(info);
        }
      }
    }
  }

  // Byte extent of each harness-allocated pointer param, tagged with whether
  // the backing may be dereferenced. See param_extentt.
  //
  // Keyed by the pointer symbol's id. A consumer that looks up a different id
  // degrades silently to the WITNESS_IDX_FALLBACK_ELEMS path with no
  // diagnostic, so the two producers below must keep agreeing on it.
  std::map<irep_idt, param_extentt> param_extents;

  // Sequence number for the retained-allocation symbols below. An is_fresh
  // lvalue may be indirect (a->p), so there is no parameter name to build a
  // unique symbol from.
  size_t is_fresh_alloc_seq = 0;

  // Emit the malloc + non-null assume for one resolved is_fresh pointer lvalue.
  auto emit_is_fresh_alloc =
    [&](const expr2tc &ptr_var, const expr2tc &size_expr) {
      goto_programt::targett assign_inst = wrapper.add_instruction(ASSIGN);
      assign_inst->code = code_assign2tc(ptr_var, byte_malloc(size_expr));
      assign_inst->location = location;
      assign_inst->location.comment("__ESBMC_is_fresh memory allocation");

      // Remember the allocation so the wrapper can free it before returning.
      // Freeing a snapshot rather than the lvalue itself matters when two
      // parameters alias: `a->p` and `b->p` are then the same lvalue, the
      // second malloc overwrites the first, and freeing the lvalue twice is a
      // double free of one object while the other leaks.
      wrapper_heap_ptrs.push_back(retain_allocation_for_free(
        wrapper,
        ptr_var,
        "isfresh" + std::to_string(is_fresh_alloc_seq++),
        original_func,
        location));

      // The contract asked for this allocation, so its extent is justified.
      if (is_symbol2t(ptr_var) && is_pointer_type(ptr_var->type))
        param_extents[to_symbol2t(ptr_var).thename] = {size_expr, true, true};

      // Assume the pointer is non-null: __ESBMC_is_fresh guarantees a fresh,
      // valid memory block.  Without this, symex_mem's non-deterministic
      // malloc-failure path can produce NULL, causing later derefs to fail.
      auto assume_nn = wrapper.add_instruction(ASSUME);
      assume_nn->guard = notequal2tc(ptr_var, gen_zero(ptr_var->type));
      assume_nn->location = location;
      assume_nn->location.comment("__ESBMC_is_fresh: pointer is non-null");
    };

  // is_fresh pointers whose lvalue reads through another pointer — e.g. a
  // member access `this->p` in a C++ method — must be allocated AFTER that base
  // pointer's harness storage is set up. add_pointer_validity_assumptions (step
  // 1) havocs the receiver struct with NONDET, which would otherwise clobber a
  // malloc emitted here, leaving `this->p` pointing at a nondet (invalid)
  // address. Defer those to step 1b. Plain symbol params are not havoced in
  // enforce mode, so allocate them up-front where old-snapshots and validity
  // assumptions can see them. Issue #6.
  std::vector<is_fresh_info> deferred_is_fresh;

  for (const auto &info : is_fresh_calls)
  {
    // Strip typecasts (e.g. (void*)(&hdr_len) → &hdr_len) to recover the
    // true type.  __ESBMC_is_fresh takes void* so the frontend inserts an
    // implicit cast, losing the actual type of the pointed-to pointer.
    expr2tc stripped = strip_typecasts(info.ptr_arg);

    // Determine the lvalue to assign the malloc result to.
    //
    // __ESBMC_is_fresh(EXPR, n) means "EXPR points to a fresh n-byte
    // allocation".  The malloc result therefore goes INTO EXPR — EXPR is
    // already the pointer-typed lvalue we want to write.  Two equivalent
    // surface forms appear in practice:
    //
    //   __ESBMC_is_fresh(p,  n)   — bare pointer (the canonical form per
    //                                docs/function-contracts.md);
    //                                stripped is the pointer expression p.
    //   __ESBMC_is_fresh(&p, n)   — address-of-variable form;
    //                                stripped is &p, so the lvalue is *(&p) =
    //                                p.
    //
    // Both forms must end up assigning the malloc result to p itself, never
    // to *p.  Earlier revisions had a "fallback" else branch that emitted
    // *p = malloc(...), which dereferenced an uninitialised p and tripped
    // alignment / pointer-validity checks before the body even ran.
    // Peeling the address-of is only sound when what it wraps is itself a
    // pointer.  For &obj with obj a struct or scalar, the peel would assign
    // the malloc result into obj: value-set analysis then walks a pointer as
    // if it were a struct and aborts (#6469), and for a scalar obj the
    // assignment silently clobbers it and the contract means nothing.
    // An address_of is itself pointer-typed, so it has to be matched before
    // the bare-pointer case or it falls through to an unassignable lvalue.
    expr2tc ptr_var;
    bool assignable = true;
    if (is_address_of2t(stripped))
    {
      const expr2tc &obj = to_address_of2t(stripped).ptr_obj;
      assignable = is_pointer_type(obj->type);
      ptr_var = obj;
    }
    else
    {
      assignable = is_pointer_type(stripped->type);
      ptr_var = stripped;
    }

    if (!assignable)
    {
      log_error(
        "__ESBMC_is_fresh needs a pointer it can point at fresh storage, but "
        "the contract of '{}' gives it the address of a non-pointer object. "
        "Take that object as a pointer parameter, or allocate it with malloc "
        "and pass the pointer.",
        id2string(original_func.name));
      abort();
    }

    // A plain symbol lvalue is independent of any harness setup — allocate now.
    // An indirect lvalue (member/index/dereference) reads through a base
    // pointer that step 1 sets up, so defer it.
    if (is_symbol2t(ptr_var))
      emit_is_fresh_alloc(ptr_var, info.size_expr);
    else
    {
      is_fresh_info deferred;
      deferred.ptr_arg = ptr_var;
      deferred.size_expr = info.size_expr;
      deferred_is_fresh.push_back(deferred);
    }
  }

  // Collect the set of params already allocated by __ESBMC_is_fresh so that
  // add_pointer_validity_assumptions can skip them (avoids overwriting a
  // correctly-sized is_fresh allocation with a single-element malloc).
  // Both surface forms must be recognised: __ESBMC_is_fresh(&p, n) yields
  // an address_of2t over symbol p; __ESBMC_is_fresh(p, n) yields the
  // bare symbol expression p.
  //
  // Allocation and separation are tracked apart. A guarded is_fresh still owns
  // its allocation, so it must be skipped here too, but it states no
  // separation, so it stays aliasable: otherwise the harness grants a callee
  // separation on a branch the contract says nothing about, and the replace
  // side -- which gates its obligation on the same test -- asks the caller for
  // nothing. That is the composition hole this pass exists to close, reopened.
  std::set<irep_idt> is_fresh_allocated_params;
  std::set<irep_idt> is_fresh_separated_params;
  for (const auto &info : is_fresh_calls)
  {
    expr2tc stripped = strip_typecasts(info.ptr_arg);
    if (is_address_of2t(stripped))
      stripped = to_address_of2t(stripped).ptr_obj;
    if (!is_symbol2t(stripped))
      continue;

    const irep_idt name = to_symbol2t(stripped).thename;
    is_fresh_allocated_params.insert(name);
    if (info.states_separation)
      is_fresh_separated_params.insert(name);
  }

  // 1. Allocate fresh backing storage for pointer parameters (entry-function
  //    harness mode only). Comes after is_fresh allocation so that pointers
  //    declared via __ESBMC_is_fresh already have valid storage and are
  //    skipped.
  if (alloc_ptr_params)
  {
    add_pointer_validity_assumptions(
      wrapper,
      original_func,
      location,
      is_fresh_allocated_params,
      is_fresh_separated_params,
      wrapper_heap_ptrs,
      param_extents);
  }

  // 1b. Allocate deferred is_fresh pointers (those reading through a base
  //     pointer, e.g. a C++ method's this->member) now that the base pointer's
  //     harness storage exists and has been havoced. See the note where
  //     deferred_is_fresh is populated. Issue #6.
  for (const auto &info : deferred_is_fresh)
    emit_is_fresh_alloc(info.ptr_arg, info.size_expr);

  // 2. Extract and create snapshots for __ESBMC_old() expressions.
  //    Comes after is_fresh allocation so that old-snapshot assignments can
  //    safely dereference pointers that were set up above.
  std::vector<old_snapshot_t> old_snapshots =
    collect_old_snapshots_from_body(original_body);

  // Lambda function to add contract clause instruction (ASSERT or ASSUME)
  // Used for both requires (ASSUME) and ensures (ASSERT) clauses in enforce
  // mode
  auto add_contract_clause = [&wrapper, &location](
                               const expr2tc &clause,
                               const goto_program_instruction_typet inst_type,
                               const std::string &comment) {
    if (!should_add_clause_instruction(clause, inst_type))
      return;

    goto_programt::targett t = wrapper.add_instruction(inst_type);
    t->guard = clause;
    t->location = location;
    t->location.comment(comment);
  };

  // 3. Assume requires clause (after memory allocation for is_fresh), then
  // materialize the __ESBMC_old() snapshots under it: __ESBMC_old(arr[i])
  // dereferences at a symbolic index, and snapshotting it before the
  // precondition is assumed reads out of bounds for free (#7184). A requires
  // that reads __ESBMC_old itself cannot precede its own snapshots, so that
  // case keeps the original order.
  const bool requires_reads_old = reads_old(requires_clause);

  const std::vector<expr2tc> parameters = parameters_of(original_func);
  emit_clause_functions(
    original_body,
    "contract::requires",
    parameters,
    expr2tc(),
    ASSUME,
    location,
    wrapper);

  if (!requires_reads_old)
    add_contract_clause(requires_clause, ASSUME, "contract requires");

  materialize_old_snapshots_at_wrapper(
    old_snapshots,
    wrapper,
    id2string(original_func.name),
    location,
    param_extents);

  if (requires_reads_old)
    add_contract_clause(
      replace_old_in_expr(requires_clause, old_snapshots),
      ASSUME,
      "contract requires");

  // 2.c Charge this function's own frame to the __ESBMC_stack_used ghost, when
  // a contract constrains it. The amount is this function's real frame size in
  // bits, the same quantity ESBMC charges natively at DECL
  // (framet::grow_stack_frame), so a contract that bounds the ghost is checked
  // against genuine, byte-accurate per-level stack growth. After the
  // old-snapshots and the requires ASSUME, so __ESBMC_old() reads the value on
  // entry and the charge starts from a state the precondition admits. Deeper
  // levels are reached through replaced recursive calls in the body, whose
  // havoc + ensures ASSUME (section 3.c of generate_replacement_at_call) admit
  // the folded subtree. Together these make the stack-exhaustion property
  // provable compositionally, without unwinding the recursion.
  assign_stack_used(
    wrapper,
    requires_clause,
    ensures_clause,
    [&](const expr2tc &ghost) {
      return add2tc(
        ghost->type,
        ghost,
        constant_int2tc(ghost->type, callee_frame_bits(original_body, ns)));
    },
    location,
    "contract stack-used entry charge");

  // 3b. Snapshot globals and ptr->field targets for assigns compliance
  //     (before function call).
  // Only runs when assigns clause is explicitly declared: without an assigns
  // clause the function may modify anything, so there is nothing to check.
  std::vector<ptr_field_snapshot_t> ptr_field_snaps;
  std::vector<ptr_deref_snapshot_t> ptr_deref_snaps;
  std::vector<arr_elem_snapshot_t> arr_elem_snaps;
  std::vector<global_ptr_snapshot_t> global_ptr_snaps;
  frame_enforcert::classified_assignst classified_assigns;
  if (check_assigns_compliance && declares_frame)
  {
    std::string func_name = id2string(original_func.name);

    // 3b-i. Snapshot global variables
    auto globals = frame_enforcert::collect_global_variables(context);
    log_debug(
      "contracts",
      "generate_checking_wrapper: snapshotting {} globals for assigns "
      "compliance of {}",
      globals.size(),
      func_name);
    // Also when empty, to drop the snapshots of the previous function.
    frame_enforcer.materialize_snapshots(
      globals, wrapper, location, "contract_" + func_name);
    frame_enforcer.capture_pointee_targets(assigns_targets, wrapper, location);

    // 3b-ii. Classify assigns targets (needed for both ptr-field and ptr-deref)
    classified_assigns =
      frame_enforcert::classify_assigns_targets(assigns_targets);

    // 3b-iii. Snapshot ptr->field targets (for local pointer parameter fields)
    if (!classified_assigns.ptr_field_targets.empty())
    {
      ptr_field_snaps = materialize_ptr_field_snapshots(
        classified_assigns, original_func, wrapper, location, func_name);
      log_debug(
        "contracts",
        "generate_checking_wrapper: created {} ptr-field snapshots for {}",
        ptr_field_snaps.size(),
        func_name);
    }

    // 3b-iv. Phase 2C: snapshot *p for pointer params NOT in assigns at all
    ptr_deref_snaps = materialize_ptr_deref_snapshots(
      classified_assigns,
      assigns_targets,
      original_func,
      wrapper,
      location,
      func_name,
      param_extents);
    if (!ptr_deref_snaps.empty())
    {
      log_debug(
        "contracts",
        "generate_checking_wrapper: created {} ptr-deref snapshots for {} "
        "(Phase 2C)",
        ptr_deref_snaps.size(),
        func_name);
    }

    global_ptr_snaps = materialize_global_ptr_snapshots(
      assigns_targets, wrapper, location, func_name);
    materialize_param_field_pointee_snapshots(
      assigns_targets,
      original_func,
      param_extents,
      wrapper,
      location,
      func_name,
      global_ptr_snaps);

    // 3b-v. Phase 2B: nondet-witness snapshot for array element assigns
    arr_elem_snaps = materialize_arr_elem_snapshots(
      classified_assigns,
      assigns_targets,
      wrapper,
      location,
      func_name,
      param_extents);
    if (!arr_elem_snaps.empty())
    {
      log_debug(
        "contracts",
        "generate_checking_wrapper: created {} array-elem snapshots for {} "
        "(Phase 2B)",
        arr_elem_snaps.size(),
        func_name);
    }
  }

  // 2. Declare return value variable (if function has return type)
  expr2tc ret_val;
  type2tc ret_type;
  const type2tc func_type = migrate_symbol_type(original_func);
  if (is_code_type(func_type))
  {
    // Resolve symbol_type to the concrete type: value set analysis cannot
    // handle symbol_type.
    ret_type = ns.follow(to_code_type(func_type).ret_type);
    log_debug(
      "contracts",
      "generate_checking_wrapper: ret_type type_id={}",
      ret_type ? get_type_id(*ret_type) : "nil");

    if (!is_nil_type(ret_type))
    {
      // Create and add symbol to symbol table
      irep_idt ret_val_id("__ESBMC_return_value");
      symbolt ret_val_symbol;
      ret_val_symbol.name = ret_val_id;
      ret_val_symbol.id = ret_val_id;
      ret_val_symbol.set_type(ret_type);
      ret_val_symbol.lvalue = true;
      ret_val_symbol.static_lifetime = false;
      ret_val_symbol.location = location;
      ret_val_symbol.mode = original_func.mode;

      // Add symbol to context
      symbolt *added_symbol = context.move_symbol_to_context(ret_val_symbol);
      ret_val = symbol2tc(ret_type, added_symbol->id);

      log_debug(
        "contracts",
        "generate_checking_wrapper: created ret_val symbol, type_id={}, "
        "is_symbol_type={}",
        ret_val->type ? get_type_id(*ret_val->type) : "nil",
        ret_val->type && is_symbol_type(ret_val->type));

      goto_programt::targett decl_inst = wrapper.add_instruction(DECL);
      decl_inst->code = code_decl2tc(ret_type, added_symbol->id);
      decl_inst->location = location;
      decl_inst->location.comment("contract return value");

      log_debug(
        "contracts",
        "generate_checking_wrapper: created DECL instruction, type_id={}, "
        "is_symbol_type={}",
        ret_type ? get_type_id(*ret_type) : "nil",
        ret_type && is_symbol_type(ret_type));

      // Note: We don't initialize return_value here for struct/union types.
      // The function call will assign the complete struct/union value to
      // return_value, which will completely overwrite any member-level
      // initialization. Initializing members individually would be redundant
      // and can cause issues in symbolic execution when the function call
      // overwrites the entire struct.
      //
      // This aligns with the behavior in mark_decl_as_non_det.cpp which skips
      // initialization for return_value$ prefixed variables.
      log_debug(
        "contracts",
        "generate_checking_wrapper: skipping return_value initialization for "
        "struct/union type (will be assigned by function call)");
    }
  }

  // 3. Call original function
  if (is_code_type(func_type))
  {
    // Create function call
    expr2tc func_symbol = symbol2tc(func_type, original_func_id);
    expr2tc call_expr = code_function_call2tc(ret_val, func_symbol, parameters);

    goto_programt::targett call_inst = wrapper.add_instruction(FUNCTION_CALL);
    call_inst->code = call_expr;
    call_inst->location = location;
    call_inst->location.comment("contract call original function");
  }

  check_normal_return(wrapper, context, location);

  // 3c. Assert assigns compliance (after function call, before ensures)
  if (check_assigns_compliance && declares_frame)
  {
    log_debug(
      "contracts",
      "generate_checking_wrapper: checking assigns compliance for {}",
      id2string(original_func.name));
    // 3c-i. Assert global assigns compliance
    frame_enforcer.enforce_frame_rule(
      assigns_targets, wrapper, location, frame_modet::ASSERT);
    // 3c-ii. Assert ptr->field assigns compliance
    if (!ptr_field_snaps.empty())
      emit_ptr_field_assertions(ptr_field_snaps, wrapper, location);
    // 3c-iii. Phase 2C: assert *p assigns compliance for uncovered pointer
    // params
    if (!ptr_deref_snaps.empty())
      emit_ptr_deref_assertions(ptr_deref_snaps, wrapper, location);
    // 3c-iv. Phase 2B: assert array element assigns compliance
    if (!arr_elem_snaps.empty())
      emit_arr_elem_assertions(arr_elem_snaps, wrapper, location);
    emit_global_ptr_assertions(global_ptr_snaps, wrapper, location);
  }

  // 4. Assert ensures clause (replace __ESBMC_return_value and __ESBMC_old)
  // Process ensures clause: replace return_value, old(), and is_fresh
  expr2tc ensures_guard = ensures_clause;
  if (!is_nil_expr(ensures_clause))
  {
    log_debug(
      "contracts",
      "generate_checking_wrapper: processing ensures clause, ret_val "
      "type_id={}, is_symbol_type={}",
      ret_val && ret_val->type ? get_type_id(*ret_val->type) : "nil",
      ret_val && ret_val->type && is_symbol_type(ret_val->type));

    // Replace __ESBMC_old() expressions
    if (!old_snapshots.empty())
      ensures_guard = replace_old_in_expr(ensures_guard, old_snapshots);

    // Replace is_fresh temp vars with verification: valid_object(ptr) &&
    // is_dynamic[ptr]
    if (!is_fresh_mappings.empty())
      ensures_guard = replace_is_fresh_temps(
        ensures_guard, is_fresh_mappings, /*require_dynamic=*/true);
  }

  // Extract struct member accesses to temporary variables before ASSERT
  // This avoids symbolic execution issues with accessing members from 'with'
  // expressions
  if (!is_nil_expr(ensures_guard) && !is_nil_expr(ret_val))
  {
    log_debug(
      "contracts",
      "Before extract_struct_members_to_temps: ret_val type_id={}, "
      "is_struct={}, is_union={}",
      ret_val->type ? get_type_id(*ret_val->type) : "nil",
      ret_val->type && is_struct_type(ret_val->type),
      ret_val->type && is_union_type(ret_val->type));

    if (is_struct_type(ret_val->type) || is_union_type(ret_val->type))
    {
      ensures_guard = extract_struct_members_to_temps(
        ensures_guard, ret_val, wrapper, location);
    }
  }

  // Normalize ensures guard: replace return_value, fix types, normalize
  // floating-point This unified helper applies all return_value-related
  // transformations
  ensures_guard =
    normalize_ensures_guard_for_return_value(ensures_guard, ret_val);

  // Add ASSERT instruction for ensures clause with property
  if (should_add_clause_instruction(ensures_guard, ASSERT))
  {
    goto_programt::targett t = wrapper.add_instruction(ASSERT);
    t->guard = ensures_guard;
    t->location = location;
    t->location.comment("contract ensures");
    t->location.property("contract ensures");
  }

  emit_clause_functions(
    original_body,
    "contract::ensures",
    parameters,
    ret_val,
    ASSERT,
    location,
    wrapper);

  // 4b. Free every heap allocation the wrapper performed for the parameters
  //     (is_fresh requires-side mallocs and add_pointer_validity_assumptions
  //     mallocs). Must happen AFTER the ensures assertion — which may
  //     dereference these buffers — and BEFORE the RETURN, so that
  //     --memory-leak-check no longer attributes a CWE-401 forgotten-memory
  //     leak to the user's function (issue #4908).
  for (const expr2tc &ptr : wrapper_heap_ptrs)
  {
    goto_programt::targett free_inst = wrapper.add_instruction(OTHER);
    free_inst->code = code_free2tc(ptr);
    free_inst->location = location;
    free_inst->location.comment("contract: free wrapper-allocated backing");
  }

  // 5. Return the value (if function has return type)
  if (!is_nil_expr(ret_val))
  {
    goto_programt::targett ret_inst = wrapper.add_instruction(RETURN);
    ret_inst->code = code_return2tc(ret_val);
    ret_inst->location = location;
    ret_inst->location.comment("contract return");
  }

  goto_programt::targett end_func = wrapper.add_instruction(END_FUNCTION);
  end_func->location = std::move(location);
  return wrapper;
}

expr2tc code_contractst::replace_return_value_in_expr(
  const expr2tc &expr,
  const expr2tc &ret_val) const
{
  if (is_nil_expr(expr))
    return expr;

  // Handle address_of(index(symbol(__ESBMC_return_value))) pattern
  // This is how __ESBMC_return_value appears in GOTO programs when declared as
  // char[]
  if (is_address_of2t(expr))
  {
    const address_of2t &addr = to_address_of2t(expr);
    expr2tc addr_source = addr.ptr_obj;

    if (is_index2t(addr_source))
    {
      const index2t &index = to_index2t(addr_source);
      expr2tc index_source = index.source_value;

      if (is_symbol2t(index_source))
      {
        const symbol2t &sym = to_symbol2t(index_source);
        std::string sym_name = id2string(sym.get_symbol_name());

        if (
          sym_name.contains("__ESBMC_return_value") ||
          sym_name == "return_value")
        {
          // Replace &__ESBMC_return_value[0] with ret_val
          // The original expr is address_of, so its type is pointer
          // But ret_val is the actual return value (not a pointer)
          // We should return ret_val directly, as it has the correct type
          return ret_val;
        }
      }
    }
  }

  // If this is a symbol with name __ESBMC_return_value, replace it
  if (is_symbol2t(expr))
  {
    const symbol2t &sym = to_symbol2t(expr);
    std::string sym_name = id2string(sym.get_symbol_name());

    // Check if symbol name contains __ESBMC_return_value (may have prefix)
    // Also check for "return_value" which is how it appears in GOTO programs
    if (sym_name.contains("__ESBMC_return_value") || sym_name == "return_value")
    {
      return ret_val;
    }
  }

  // Handle type casting pattern: ((Type*)(&__ESBMC_return_value))->member
  // Pattern:
  // member(dereference(typecast(address_of(index(symbol(__ESBMC_return_value))))))
  // or: member(dereference(typecast(address_of(symbol(__ESBMC_return_value)))))
  if (is_member2t(expr))
  {
    const member2t &member = to_member2t(expr);
    expr2tc source = member.source_value;

    // Check if source is a dereference (for -> operator)
    expr2tc deref_source = source;
    if (is_dereference2t(source))
    {
      const dereference2t &deref = to_dereference2t(source);
      deref_source = deref.value;
    }

    // Check if deref_source (or source if no dereference) is a typecast
    if (is_typecast2t(deref_source))
    {
      const typecast2t &cast = to_typecast2t(deref_source);
      expr2tc cast_source = cast.from;

      // Check if cast source is address_of
      if (is_address_of2t(cast_source))
      {
        const address_of2t &addr = to_address_of2t(cast_source);
        expr2tc addr_source = addr.ptr_obj;

        // Check if address_of source is __ESBMC_return_value symbol (direct or
        // via index)
        expr2tc final_symbol = addr_source;
        if (is_index2t(addr_source))
        {
          // Handle case: ((Type*)(&__ESBMC_return_value[0]))->member
          const index2t &index = to_index2t(addr_source);
          final_symbol = index.source_value;
        }

        if (is_symbol2t(final_symbol))
        {
          const symbol2t &sym = to_symbol2t(final_symbol);
          std::string sym_name = id2string(sym.get_symbol_name());

          if (
            sym_name.contains("__ESBMC_return_value") ||
            sym_name == "return_value")
          {
            // Replace the entire pattern:
            // ((Type*)(&__ESBMC_return_value))->member with: ret_val.member
            // (direct member access) ret_val is already the struct value, not a
            // pointer But we need to check if ret_val is actually a
            // struct/union type
            if (is_struct_type(ret_val->type) || is_union_type(ret_val->type))
            {
              return member2tc(member.type, ret_val, member.member);
            }
            else
            {
              // If ret_val is not a struct/union, we can't create member access
              // This shouldn't happen for struct return types, but handle it
              // gracefully
              log_warning(
                "contracts: cannot create member access: ret_val type is not "
                "struct/union (type={})",
                get_type_id(*ret_val->type));
              // Continue with recursive replacement
            }
          }
        }
      }
      // Handle pointer-return pattern: ((T*)__ESBMC_return_value)->member
      // When the function returns T*, ret_val is T* and cast_source may be
      // the return_value symbol directly, or wrapped in intermediate typecasts
      // (e.g. ((T*)((signed int)return_value))->member when
      // __ESBMC_return_value is declared as extern int).
      else
      {
        // Peel any intermediate typecasts to find the underlying symbol.
        expr2tc inner = strip_typecasts(cast_source);

        if (is_symbol2t(inner))
        {
          const symbol2t &sym = to_symbol2t(inner);
          std::string sym_name = id2string(sym.get_symbol_name());

          // ret_val holds the actual return value; for pointer-return
          // functions it has type T*. Generate: (*ret_val).member
          if (
            (sym_name.contains("__ESBMC_return_value") ||
             sym_name == "return_value") &&
            (is_pointer_type(ret_val->type)))
          {
            const pointer_type2t &ptr_type = to_pointer_type(ret_val->type);
            // The subtype may be a symbol_type2t — resolve it so that
            // member2tc's assertion (source must be struct/union) passes.
            type2tc pointee = ptr_type.subtype;
            if (is_symbol_type(pointee))
              pointee = ns.follow(pointee);
            if (is_struct_type(pointee) || is_union_type(pointee))
            {
              return member2tc(
                member.type, dereference2tc(pointee, ret_val), member.member);
            }
          }
        }
      }
    }
  }

  // Recursively replace in all operands
  expr2tc new_expr = expr;
  new_expr->Foreach_operand([this, &ret_val](expr2tc &op) {
    op = replace_return_value_in_expr(op, ret_val);
  });

  // After replacing __ESBMC_return_value, check if we can simplify typecasts
  // If a typecast was added to match __ESBMC_return_value's pointer type,
  // but __ESBMC_return_value is now replaced with ret_val (non-pointer),
  // we may be able to remove the typecast
  if (is_typecast2t(new_expr))
  {
    const typecast2t &cast = to_typecast2t(new_expr);

    // If the cast source type matches the cast target type, remove the typecast
    if (cast.from->type == cast.type)
    {
      return cast.from;
    }

    // If cast target is pointer but cast source is not, and ret_val is not a
    // pointer, this typecast was likely added to match __ESBMC_return_value's
    // pointer type Since we've replaced __ESBMC_return_value with ret_val, we
    // can try to remove it
    if (
      is_pointer_type(cast.type) && !is_pointer_type(cast.from->type) &&
      ret_val && !is_pointer_type(ret_val->type))
    {
      return cast.from;
    }
  }

  return new_expr;
}

expr2tc code_contractst::replace_symbol_in_expr(
  const expr2tc &expr,
  const expr2tc &old_symbol,
  const expr2tc &new_expr) const
{
  if (is_nil_expr(expr))
    return expr;

  // If this is the symbol we want to replace, return the new expression
  if (is_symbol2t(expr) && is_symbol2t(old_symbol))
  {
    const symbol2t &sym = to_symbol2t(expr);
    const symbol2t &old_sym = to_symbol2t(old_symbol);

    // Compare symbol names
    if (sym.thename == old_sym.thename)
    {
      return new_expr;
    }
  }

  // Recursively replace in all operands
  expr2tc result = expr->clone();
  result->Foreach_operand([this, &old_symbol, &new_expr](expr2tc &op) {
    op = replace_symbol_in_expr(op, old_symbol, new_expr);
  });

  return result;
}

expr2tc code_contractst::extract_struct_members_to_temps(
  const expr2tc &expr,
  const expr2tc &ret_val,
  goto_programt &wrapper,
  const locationt &location)
{
  if (is_nil_expr(expr) || is_nil_expr(ret_val) || !is_symbol2t(ret_val))
    return expr;

  const symbol2t &ret_sym = to_symbol2t(ret_val);

  // Map from member name to temporary variable
  std::map<irep_idt, expr2tc> member_to_temp;

  // Recursive function to collect and replace member accesses
  std::function<expr2tc(const expr2tc &)> process_expr =
    [&](const expr2tc &e) -> expr2tc {
    if (is_nil_expr(e))
      return e;

    // Check if this is a member access to ret_val
    if (is_member2t(e))
    {
      const member2t &member = to_member2t(e);

      // Check if the source is ret_val
      if (
        is_symbol2t(member.source_value) &&
        ret_sym.thename == to_symbol2t(member.source_value).thename)
      {
        // Check if we already created a temp for this member
        auto it = member_to_temp.find(member.member);
        if (it != member_to_temp.end())
        {
          return it->second;
        }

        // Create temporary variable for this member
        std::string temp_name =
          id2string(ret_sym.thename) + "$member$" + id2string(member.member);
        irep_idt temp_id(temp_name);

        // Create temporary variable symbol
        symbolt temp_symbol;
        temp_symbol.name = temp_id;
        temp_symbol.id = temp_id;
        set_symbol_type(temp_symbol, member.type);
        temp_symbol.lvalue = true;
        temp_symbol.static_lifetime = false;
        temp_symbol.location = location;
        temp_symbol.mode = "C";

        // Add to context
        symbolt *added_symbol = context.move_symbol_to_context(temp_symbol);
        expr2tc temp_var = symbol2tc(member.type, added_symbol->id);

        // Add DECL instruction
        goto_programt::targett decl_inst = wrapper.add_instruction(DECL);
        decl_inst->code = code_decl2tc(member.type, added_symbol->id);
        decl_inst->location = location;
        decl_inst->location.comment("temp for struct member");

        // Add ASSIGN instruction: temp = ret_val.member
        goto_programt::targett assign_inst = wrapper.add_instruction(ASSIGN);
        assign_inst->code = code_assign2tc(temp_var, e->clone());
        assign_inst->location = location;
        assign_inst->location.comment("extract struct member");

        member_to_temp[member.member] = temp_var;

        log_debug(
          "contracts",
          "extract_struct_members_to_temps: created temp {} for member {}",
          temp_name,
          id2string(member.member));

        return temp_var;
      }
    }

    // Recursively process operands
    expr2tc result = e->clone();
    result->Foreach_operand([&](expr2tc &op) { op = process_expr(op); });

    return result;
  };

  expr2tc result = process_expr(expr);

  log_debug(
    "contracts",
    "extract_struct_members_to_temps: extracted {} members",
    member_to_temp.size());

  return result;
}

// ========== __ESBMC_is_fresh support for ensures implementation ==========

std::vector<code_contractst::is_fresh_mapping_t>
code_contractst::extract_is_fresh_mappings_from_body(
  const goto_programt &function_body) const
{
  std::vector<code_contractst::is_fresh_mapping_t> mappings;

  forall_goto_program_instructions (it, function_body)
  {
    if (it->is_function_call() && is_code_function_call2t(it->code))
    {
      const code_function_call2t &call = to_code_function_call2t(it->code);
      if (
        is_symbol2t(call.function) &&
        is_fresh_function(to_symbol2t(call.function).thename.as_string()) &&
        call.operands.size() >= 2 && !is_nil_expr(call.ret) &&
        is_symbol2t(call.ret))
      {
        code_contractst::is_fresh_mapping_t mapping;
        mapping.temp_var_name = to_symbol2t(call.ret).thename;

        expr2tc ptr_arg = call.operands[0];
        if (is_pointer_type(ptr_arg->type))
        {
          type2tc target_ptr_type = to_pointer_type(ptr_arg->type).subtype;
          if (is_empty_type(target_ptr_type))
            target_ptr_type = pointer_type2tc(get_empty_type());
          mapping.ptr_expr = dereference2tc(target_ptr_type, ptr_arg);
          mappings.push_back(mapping);
        }
      }
    }
  }

  return mappings;
}

// The object a pointer names directly -- `&v`, `&v.f`, `&v.a[i]` -- as opposed
// to one reached through another pointer. Nil for any other shape, including
// `&p[i]` and `&p->f`, whose base symbol is itself a pointer and so says
// nothing about what it points at.
static expr2tc named_base_object(const expr2tc &ptr_arg)
{
  // A pointer cast, such as the conversion to a `void *` parameter, names the
  // same object at the same offset.
  expr2tc ptr = ptr_arg;
  while (is_typecast2t(ptr) && is_pointer_type(ptr) &&
         is_pointer_type(to_typecast2t(ptr).from))
    ptr = to_typecast2t(ptr).from;

  if (!is_address_of2t(ptr))
    return expr2tc();

  const expr2tc obj = whole_object(to_address_of2t(ptr).ptr_obj);

  if (!is_symbol2t(obj) || is_pointer_type(obj->type))
    return expr2tc();

  return obj;
}

expr2tc code_contractst::replace_is_fresh_temps(
  const expr2tc &expr,
  const std::vector<is_fresh_mapping_t> &mappings,
  bool require_dynamic) const
{
  if (is_nil_expr(expr))
    return expr;

  if (is_symbol2t(expr))
  {
    const symbol2t &sym = to_symbol2t(expr);
    for (const auto &mapping : mappings)
    {
      if (sym.thename == mapping.temp_var_name)
      {
        // Lower is_fresh(p) to a concrete predicate on the pointed-to object.
        //
        // ensures side (require_dynamic == true):
        //   valid_object(p) && is_dynamic[POINTER_OBJECT(p)] -- the
        //   postcondition promises a freshly heap-allocated object.
        //
        // requires side at a --replace-call-with-contract call site
        // (require_dynamic == false):
        //   valid_object(p) and the stated extent, but not is_dynamic. The
        //   precondition is *asserted* against the caller's argument here, and
        //   a real caller legitimately passes a live stack object or an
        //   interior sub-object (e.g. &v->vec[k] of a fresh vector) -- valid,
        //   but not heap-dynamic. Requiring is_dynamic would reject every such
        //   caller and make is_fresh unusable under contract replacement; the
        //   frame guarantee is carried by the callee's assigns clause, not by
        //   heap-freshness. (#6380)
        //
        //   plus the extent the contract asked for, which the caller has to
        //   supply. dynamic_size is a byte count, the currency is_fresh states
        //   its extent in, and the offset term is what keeps
        //   is_fresh(&a[i], n) working. It says nothing about an object with
        //   automatic storage -- __ESBMC_alloc_size is only maintained for
        //   heap objects -- so the extent is owed only where it is meaningful,
        //   which keeps the stack caller above working. (#6542)
        expr2tc valid_obj = valid_object2tc(mapping.ptr_expr);
        expr2tc ptr_obj = pointer_object2tc(pointer_type2(), mapping.ptr_expr);

        const symbolt *dyn_sym = ns.lookup("c:@__ESBMC_is_dynamic");
        if (dyn_sym == nullptr)
        {
          log_error("__ESBMC_is_dynamic symbol not found");
          abort();
        }
        type2tc dyn_arr_type = array_type2tc(get_bool_type(), expr2tc(), true);
        expr2tc dyn_arr = symbol2tc(dyn_arr_type, dyn_sym->id);
        expr2tc is_dynamic = index2tc(get_bool_type(), dyn_arr, ptr_obj);

        if (require_dynamic)
          return and2tc(valid_obj, is_dynamic);

        if (is_nil_expr(mapping.size_expr))
          return valid_obj;

        // off + n <= have would wrap for a large n and pass vacuously, so ask
        // the same question without an addition.
        expr2tc off = typecast2tc(
          size_type2(),
          pointer_offset2tc(
            get_int_type(config.ansi_c.address_width), mapping.ptr_expr));
        expr2tc n = typecast2tc(size_type2(), mapping.size_expr);

        // A named object answers both halves from its declaration rather than
        // from __ESBMC_alloc, which is written for the heap alone. VALID_OBJECT
        // of an automatic or static object is a free boolean a solver may pick
        // false, so a caller passing `&v` could not discharge the precondition
        // at all (#6542); goto-symex/engine/dynamic_allocation.cpp guards
        // invalid_pointer the same way, for the same reason. Dropping the
        // conjunct is not "assume valid": an object is valid for as long as its
        // name is in scope, and this expression was written at the call site.
        // Its extent is the size of its type, which also replaces the
        // DYNAMIC_SIZE the old `!is_dynamic` escape left unchecked.
        expr2tc base = named_base_object(mapping.ptr_expr);
        if (!is_nil_expr(base))
        {
          expr2tc have =
            constant_int2tc(size_type2(), type_byte_size(base->type, &ns));
          return and2tc(
            lessthanequal2tc(off, have),
            lessthanequal2tc(n, sub2tc(size_type2(), have, off)));
        }

        expr2tc have =
          typecast2tc(size_type2(), dynamic_size2tc(mapping.ptr_expr));
        expr2tc fits = and2tc(
          lessthanequal2tc(off, have),
          lessthanequal2tc(n, sub2tc(size_type2(), have, off)));

        // The !is_dynamic escape was here because DYNAMIC_SIZE says nothing
        // about automatic storage, so demanding the extent would have rejected
        // every stack caller (#6542). symex now resolves DYNAMIC_SIZE and
        // VALID_OBJECT against the object the value set names (#7464), so the
        // extent is meaningful there too, and the escape would only make the
        // check vacuous for exactly the callers it was meant to admit.
        return and2tc(valid_obj, fits);
      }
    }
  }

  expr2tc new_expr = expr;
  new_expr->Foreach_operand([this, &mappings, require_dynamic](expr2tc &op) {
    op = replace_is_fresh_temps(op, mappings, require_dynamic);
  });

  return new_expr;
}

// ========== __ESBMC_old support implementation ==========

bool code_contractst::is_old_call(const expr2tc &expr) const
{
  if (is_nil_expr(expr))
    return false;

  // Check if this is a sideeffect with kind old_snapshot
  if (is_sideeffect2t(expr))
  {
    const sideeffect2t &se = to_sideeffect2t(expr);
    return se.kind == sideeffect2t::allockind::old_snapshot;
  }

  return false;
}

// A fresh lvalue of \p type registered under \p name.
//
// Note: symbolt uses IRep1 (typet) while we work with IRep2 (type2tc). This is
// ESBMC's architecture: the symbol table is IRep1-based for global state, while
// modern code (GOTO programs, contracts) uses IRep2 for local logic. Set the
// symbol's IREP2 type directly via the migrate-layer chokepoint;
// set_symbol_type stores the cache authoritatively and derives the legacy field
// via migrate_type_back exactly once (esbmc/esbmc#4715, B2 S4b).
expr2tc code_contractst::declare_local_symbol(
  const std::string &name,
  const type2tc &type) const
{
  symbolt symbol;
  symbol.name = name;
  symbol.id = name;
  set_symbol_type(symbol, type);
  symbol.lvalue = true;
  symbol.static_lifetime = false;
  symbol.file_local = false;

  return symbol2tc(type, context.move_symbol_to_context(symbol)->id);
}

expr2tc code_contractst::create_snapshot_variable(
  const expr2tc &expr,
  const std::string &func_name,
  size_t index) const
{
  return declare_local_symbol(
    "__ESBMC_old_snapshot_" + func_name + "_" + std::to_string(index),
    expr->type);
}

/// The snapshot whose original_expr symbol matches \p thename and whose
/// is_ptr_region equals \p want_region, nil if none. Filtering by
/// is_ptr_region matters both ways: a region snapshot's snapshot_var is
/// array-typed and only safe to return when the caller supplies its own
/// index (want_region=true, try_replace_ptr_region_old); every other
/// caller wants a scalar/pointer value returned bare, which a region
/// snapshot's array-typed snapshot_var is not (want_region=false) (#7057).
expr2tc code_contractst::find_snapshot_by_symbol(
  const irep_idt &thename,
  const std::vector<code_contractst::old_snapshot_t> &snapshots,
  bool want_region)
{
  for (const auto &snapshot : snapshots)
  {
    if (snapshot.is_ptr_region != want_region)
      continue;
    if (
      is_symbol2t(snapshot.original_expr) &&
      to_symbol2t(snapshot.original_expr).thename == thename)
      return snapshot.snapshot_var;
  }
  return expr2tc();
}

/// __ESBMC_old(ptr[j]), ptr a pointer parameter: goto_sideeffects.cpp's lift
/// produces dereference(add(typecast(old-temp-symbol), j)) rather than the
/// named-array case's dereference(typecast(old-temp-symbol)) wrapped in an
/// outer index -- there is no array rvalue to dereference into, only a
/// pointer, so the offset has to be folded in here instead of left for an
/// outer index expression. Returns nil if \p ptr_expr isn't this shape.
/// #7057.
expr2tc code_contractst::try_replace_ptr_region_old(
  const type2tc &result_type,
  const expr2tc &ptr_expr,
  const std::vector<code_contractst::old_snapshot_t> &snapshots,
  const namespacet &ns)
{
  if (!is_add2t(ptr_expr))
    return expr2tc();

  // The lift recovers the snapshotted pointer value with one dereference
  // before doing arithmetic, so there is a dereference2t to strip here too
  // (see the matching comment in find_ptr_region_use).
  const add2t &add = to_add2t(ptr_expr);
  expr2tc base = add.side_1;
  if (is_dereference2t(base))
    base = to_dereference2t(base).value;
  base = strip_typecasts(base);

  if (!is_symbol2t(base) || !is_old_temp_symbol(base))
    return expr2tc();

  // A hand-written *(__ESBMC_old(p) + i) outside a quantifier shares this
  // exact shape (see the comment on find_ptr_region_use) but was correctly
  // left unclassified there; only actually index snapshot_var when it was
  // classified as a region -- otherwise it is scalar/pointer typed, not
  // array typed, and index2tc on it produces malformed IR (#7057).
  expr2tc snapshot_var =
    find_snapshot_by_symbol(to_symbol2t(base).thename, snapshots, true);
  if (!snapshot_var)
    return expr2tc();
  // result_type comes from the user's own p[j] expression as parsed, which
  // for a struct element is an unfollowed "symbol" type2tc -- the same
  // resolution materialize_old_snapshots_at_wrapper's region branch needs
  // for the snapshot array itself, needed again here since this index
  // becomes part of the ensures guard, not just the array declaration
  // (#7057).
  return index2tc(ns.follow(result_type), snapshot_var, add.side_2);
}

expr2tc code_contractst::replace_old_in_expr(
  const expr2tc &expr,
  const std::vector<old_snapshot_t> &snapshots) const
{
  if (is_nil_expr(expr))
    return expr;

  // Handle *(T*)old_raw_temp pattern (from __typeof__ macro: __ESBMC_old_raw
  // approach) The macro expands __ESBMC_old(x) to *(T*)__ESBMC_old_raw(&x), so
  // the ensures expression has dereference(typecast(T*,
  // symbol_with___ESBMC_old_raw_in_name)). We replace the entire
  // dereference-cast-symbol subtree with the snapshot variable.
  if (is_dereference2t(expr))
  {
    const dereference2t &deref = to_dereference2t(expr);
    // Strip typecasts to find the underlying symbol
    expr2tc ptr_expr = strip_typecasts(deref.value);

    if (
      expr2tc region_replacement =
        try_replace_ptr_region_old(expr->type, ptr_expr, snapshots, ns))
      return region_replacement;

    if (is_old_temp_symbol(ptr_expr))
    {
      if (
        expr2tc snapshot_var = find_snapshot_by_symbol(
          to_symbol2t(ptr_expr).thename, snapshots, false))
        return snapshot_var;
    }
  }

  // Legacy path for any direct symbol reference to the old temp var, not
  // under a dereference. Only process symbols related to __ESBMC_old, to
  // avoid accidentally replacing __ESBMC_return_value or other symbols.
  if (is_old_temp_symbol(expr))
  {
    if (
      expr2tc snapshot_var =
        find_snapshot_by_symbol(to_symbol2t(expr).thename, snapshots, false))
      return snapshot_var;
  }

  // Check if this is an old_snapshot sideeffect (for compatibility)
  if (is_old_call(expr))
  {
    // Get the expression inside old()
    const sideeffect2t &se = to_sideeffect2t(expr);
    expr2tc original_expr = se.operand;

    // Find matching snapshot
    for (const auto &snapshot : snapshots)
    {
      if (snapshot.original_expr == original_expr)
      {
        return snapshot.snapshot_var;
      }
    }

    log_error("Cannot find snapshot for __ESBMC_old expression");
    abort();
  }

  // Recursively replace in all operands
  expr2tc new_expr = expr->clone();
  new_expr->Foreach_operand([this, &snapshots](expr2tc &op) {
    op = replace_old_in_expr(op, snapshots);
  });

  return new_expr;
}

// ========== Old snapshot collection and materialization helpers ==========

/// After the goto_sideeffects.cpp pointer-parameter lift,
/// __ESBMC_old(ptr[j]) reaches this pass as
/// dereference2t(add2t(typecast2t(old-temp-symbol), j)) -- the
/// pointer-region counterpart of the array case's already-working
/// index2t(dereference2t(typecast2t(old-temp-symbol)), j). Find such a use
/// of old_temp_thename anywhere under expr, recording its index expression
/// and element type. #7057.
/// A user can hand-write *(__ESBMC_old(p) + i) outside any quantifier and
/// get the identical dereference(add(dereference(typecast(old-temp)), i))
/// shape the pointer-region lift produces for __ESBMC_old(p[j]) -- the
/// __ESBMC_old(x) macro's own *(T*)old_raw(&x) already contributes the
/// inner dereference, so the two are structurally indistinguishable. The
/// lift can only ever fire inside a quantifier's body (it is only invoked
/// from convert_quantifier_calls), so \p inside_quantifier restricts
/// matches to there, excluding a hand-written use outside one. #7057.
static bool find_ptr_region_use(
  const expr2tc &expr,
  const irep_idt &old_temp_thename,
  type2tc &out_elem_type,
  bool inside_quantifier = false)
{
  if (is_nil_expr(expr))
    return false;

  if (inside_quantifier && is_dereference2t(expr))
  {
    const dereference2t &deref = to_dereference2t(expr);
    expr2tc ptr_expr = strip_typecasts(deref.value);

    if (is_add2t(ptr_expr))
    {
      // The pointer-region lift (goto_sideeffects.cpp) recovers the
      // snapshotted pointer VALUE with one dereference before doing
      // arithmetic on it (T**  -> deref -> T*), so the add's first operand
      // is dereference2t(typecast2t(old-temp-symbol)), not just
      // typecast2t(old-temp-symbol).
      expr2tc base = to_add2t(ptr_expr).side_1;
      if (is_dereference2t(base))
        base = to_dereference2t(base).value;
      base = strip_typecasts(base);
      if (is_symbol2t(base) && to_symbol2t(base).thename == old_temp_thename)
      {
        out_elem_type = deref.type;
        return true;
      }
    }
  }

  const bool inside_for_children =
    inside_quantifier || is_forall2t(expr) || is_exists2t(expr);

  bool found = false;
  expr->foreach_operand([&](const expr2tc &op) {
    if (!found)
      found = find_ptr_region_use(
        op, old_temp_thename, out_elem_type, inside_for_children);
  });
  return found;
}

/// Classify: does this old-temp's hoisted symbol appear under a
/// pointer-region dereference shape somewhere in the body -- i.e. was this
/// __ESBMC_old(ptr[j]) with ptr a pointer parameter, not a named array or a
/// scalar? #7057.
void code_contractst::classify_ptr_region_snapshots(
  std::vector<code_contractst::old_snapshot_t> &old_snapshots,
  const goto_programt &function_body)
{
  for (auto &snapshot : old_snapshots)
  {
    // At this point, before materialize_old_snapshots_at_wrapper runs,
    // snapshot_var still holds the Clang-hoisted temp from the function
    // body (see the comment at its use in
    // materialize_old_snapshots_at_wrapper).
    if (!is_symbol2t(snapshot.snapshot_var))
      continue;
    const irep_idt &temp_thename = to_symbol2t(snapshot.snapshot_var).thename;

    type2tc found_elem_type;
    bool found = false;
    forall_goto_program_instructions (it, function_body)
    {
      if (
        find_ptr_region_use(it->code, temp_thename, found_elem_type) ||
        find_ptr_region_use(it->guard, temp_thename, found_elem_type))
      {
        found = true;
        break;
      }
    }

    if (found)
    {
      snapshot.is_ptr_region = true;
      snapshot.region_elem_type = found_elem_type;
    }
  }
}

/// A pointer symbol used both as a bare __ESBMC_old(ptr) (pointer-value
/// snapshot) and as a region __ESBMC_old(ptr[j]) within the same contract is
/// ambiguous to materialize (one shared temp, two incompatible treatments)
/// -- reject rather than silently pick one. Not known to occur in practice;
/// flagged so a real case surfaces as a clear diagnostic rather than a
/// miscompile. #7057.
void code_contractst::check_old_snapshot_pointer_ambiguity(
  const std::vector<code_contractst::old_snapshot_t> &old_snapshots)
{
  std::map<irep_idt, bool> region_by_expr;
  for (const auto &snapshot : old_snapshots)
  {
    if (!is_symbol2t(snapshot.original_expr))
      continue;
    const irep_idt &thename = to_symbol2t(snapshot.original_expr).thename;
    auto it = region_by_expr.find(thename);
    if (it == region_by_expr.end())
    {
      region_by_expr.emplace(thename, snapshot.is_ptr_region);
      continue;
    }
    if (it->second == snapshot.is_ptr_region)
      continue;

    log_error(
      "__ESBMC_old({}) is used both as a whole-pointer snapshot and as "
      "a per-element __ESBMC_old({}[i]) snapshot in the same contract; "
      "this is not supported (#7057)",
      id2string(thename),
      id2string(thename));
    abort();
  }
}

std::vector<code_contractst::old_snapshot_t>
code_contractst::collect_old_snapshots_from_body(
  const goto_programt &function_body) const
{
  std::vector<code_contractst::old_snapshot_t> old_snapshots;

  // Track seen expressions to deduplicate
  // Map: original_expr -> {first_temp_var, all_temp_vars}
  struct expr_info
  {
    expr2tc original_expr;
    std::vector<expr2tc> temp_vars;
  };
  std::vector<expr_info> unique_exprs;

  // Scan for assignments from old_snapshot sideeffects
  forall_goto_program_instructions (it, function_body)
  {
    if (it->is_assign() && is_code_assign2t(it->code))
    {
      const code_assign2t &assign = to_code_assign2t(it->code);
      if (is_sideeffect2t(assign.source))
      {
        const sideeffect2t &se = to_sideeffect2t(assign.source);
        if (se.kind == sideeffect2t::allockind::old_snapshot)
        {
          // Found an old_snapshot assignment!
          // The operand is the original expression, the target is the temp
          // variable
          expr2tc original_expr = se.operand;
          expr2tc temp_var = assign.target;

          // Check if we've seen this expression before
          auto it = std::find_if(
            unique_exprs.begin(),
            unique_exprs.end(),
            [&original_expr](const expr_info &info) {
              return info.original_expr == original_expr;
            });

          if (it != unique_exprs.end())
          {
            // Same expression - add this temp var to the list
            it->temp_vars.push_back(temp_var);
          }
          else
          {
            // New expression - create a new entry
            unique_exprs.push_back({original_expr, {temp_var}});
          }
        }
      }
    }
  }

  // Create one snapshot entry per unique expression, BUT create entries for ALL
  // temp vars This ensures that all temp vars get mapped to the same wrapper
  // snapshot later
  for (const auto &info : unique_exprs)
  {
    // Add an entry for EACH temp var that references this expression
    // They all have the same original_expr, so they'll all get mapped to the
    // same wrapper snapshot
    for (const auto &temp_var : info.temp_vars)
    {
      old_snapshot_t entry;
      entry.original_expr = info.original_expr;
      entry.snapshot_var = temp_var;
      old_snapshots.push_back(entry);
    }

    // Log if there are multiple temp vars for the same expression
    if (info.temp_vars.size() > 1)
    {
      log_debug(
        "contracts",
        "Found {} temp variables for the same __ESBMC_old expression - all "
        "will map to one snapshot",
        info.temp_vars.size());
    }
  }

  classify_ptr_region_snapshots(old_snapshots, function_body);
  check_old_snapshot_pointer_ambiguity(old_snapshots);

  return old_snapshots;
}

// ---------------------------------------------------------------------------
// Pointer-struct-field assigns compliance helpers
// ---------------------------------------------------------------------------

/// The object that \p e is a member of, `*p` for `p->x.y`.
static expr2tc strip_members(expr2tc e)
{
  while (is_member2t(e))
    e = to_member2t(e).source_value;
  return e;
}

void code_contractst::snapshot_unlisted_members(
  const expr2tc &object,
  const std::string &label,
  const std::vector<irep_idt> &prefix,
  const std::set<std::vector<irep_idt>> &assigned_paths,
  goto_programt &wrapper,
  const locationt &location,
  const std::string &func_name,
  std::vector<ptr_field_snapshot_t> &result)
{
  const type2tc object_type = ns.follow(object->type);
  const struct_type2t &stype = to_struct_type(object_type);
  for (size_t i = 0; i < stype.member_names.size(); ++i)
  {
    const irep_idt &field = stype.member_names[i];
    // Padding holds no value; a whole-struct havoc changes it
    if (is_padding_name(id2string(field)))
      continue;
    std::vector<irep_idt> path = prefix;
    path.push_back(field);
    if (assigned_paths.contains(path))
      continue;

    const type2tc &ftype = stype.members[i];
    const expr2tc field_expr = member2tc(ftype, object, field);
    const bool partly_listed = std::any_of(
      assigned_paths.begin(), assigned_paths.end(), [&path](const auto &p) {
        return p.size() > path.size() &&
               std::equal(path.begin(), path.end(), p.begin());
      });
    if (partly_listed && is_struct_type(ns.follow(ftype)))
    {
      snapshot_unlisted_members(
        field_expr,
        label + id2string(field) + ".",
        path,
        assigned_paths,
        wrapper,
        location,
        func_name,
        result);
      continue;
    }

    std::string snap_name = "__ESBMC_frame_snap_ptrf_" + func_name + "_" +
                            id2string(field) + "_" +
                            std::to_string(ptr_field_snap_counter++);

    symbolt snap_sym_obj;
    snap_sym_obj.name = snap_name;
    snap_sym_obj.id = snap_name;
    set_symbol_type(snap_sym_obj, ftype);
    snap_sym_obj.lvalue = true;
    snap_sym_obj.static_lifetime = false;
    snap_sym_obj.file_local = false;
    symbolt *added = context.move_symbol_to_context(snap_sym_obj);
    expr2tc snap_expr = symbol2tc(ftype, added->id);

    goto_programt::targett decl_inst = wrapper.add_instruction(DECL);
    decl_inst->code = code_decl2tc(ftype, added->id);
    decl_inst->location = location;
    decl_inst->location.comment("frame: ptr-field snapshot declaration");

    goto_programt::targett assign_inst = wrapper.add_instruction(ASSIGN);
    assign_inst->code = code_assign2tc(snap_expr, field_expr);
    assign_inst->location = location;
    assign_inst->location.comment("frame: capture ptr-field pre-state");

    const expr2tc &ptr = to_dereference2t(strip_members(object)).value;
    result.push_back(
      {field_expr,
       label + id2string(field),
       snap_expr,
       frame_enforcer.named_by_pointer(
         ptr,
         to_pointer_type(ptr->type).subtype,
         path,
         [&ptr](const expr2tc &other) {
           return is_symbol2t(other) &&
                  to_symbol2t(other).thename == to_symbol2t(ptr).thename;
         })});
  }
}

std::vector<code_contractst::ptr_field_snapshot_t>
code_contractst::materialize_ptr_field_snapshots(
  const frame_enforcert::classified_assignst &classified,
  const symbolt &original_func,
  goto_programt &wrapper,
  const locationt &location,
  const std::string &func_name)
{
  std::vector<ptr_field_snapshot_t> result;

  if (classified.ptr_field_targets.empty())
    return result;
  const type2tc func_type = migrate_symbol_type(original_func);
  if (!is_code_type(func_type))
    return result;

  const code_type2t &code_type = to_code_type(func_type);

  for (const auto &[ptr_name, assigned_paths] : classified.ptr_field_targets)
  {
    // Find the parameter whose identifier matches ptr_name
    for (size_t i = 0; i < code_type.arguments.size(); ++i)
    {
      if (code_type.argument_names[i] != ptr_name)
        continue;

      type2tc param_type = code_type.arguments[i];
      if (!is_pointer_type(param_type))
        break;

      // Resolve the pointed-to struct type
      type2tc pointee_type = to_pointer_type(param_type).subtype;
      if (is_symbol_type(pointee_type))
        pointee_type = ns.follow(pointee_type);
      if (!is_struct_type(pointee_type))
        break;

      const expr2tc ptr_sym = symbol2tc(param_type, ptr_name);
      snapshot_unlisted_members(
        dereference2tc(pointee_type, ptr_sym),
        id2string(ptr_name) + "->",
        {},
        assigned_paths,
        wrapper,
        location,
        func_name,
        result);
      break; // matched the parameter
    }
  }
  return result;
}

void code_contractst::emit_ptr_field_assertions(
  const std::vector<ptr_field_snapshot_t> &snapshots,
  goto_programt &wrapper,
  const locationt &location)
{
  for (const auto &entry : snapshots)
  {
    expr2tc guard = equality2tc(entry.field_expr, entry.snapshot_sym);
    if (!is_false(entry.excused))
      guard = or2tc(guard, entry.excused);

    goto_programt::targett t = wrapper.add_instruction(ASSERT);
    t->guard = guard;
    t->location = location;
    t->location.comment(
      "assigns compliance: " + entry.label + " not in assigns clause");
    t->location.property("assigns compliance");
  }
}

// ---------------------------------------------------------------------------
// Phase 2C: pointer-parameter dereference assigns compliance
// ---------------------------------------------------------------------------

void code_contractst::materialize_ptr_deref_array_field(
  const irep_idt &param_id,
  const irep_idt &field,
  const type2tc &ftype,
  const type2tc &pointee,
  const expr2tc &ptr_sym,
  const expr2tc &deref_expr,
  goto_programt &wrapper,
  const locationt &location,
  const std::string &func_name,
  std::vector<ptr_deref_snapshot_t> &result)
{
  const array_type2t &atype = to_array_type(ftype);
  type2tc elem_type = atype.subtype;
  if (is_symbol_type(elem_type))
    elem_type = ns.follow(elem_type);
  // Only constant-size arrays of scalar elements (skip VLAs and nested
  // array/struct elements, which would recurse into the same array-rvalue
  // problem).
  if (!is_constant_int2t(atype.array_size) || !is_scalar_type(elem_type))
    return;
  // A zero-length array member -- the GCC trailing-flexible-member idiom --
  // has no element to snapshot, and no index is valid in it. The witness range
  // used to be assumed, so an empty one assumed `false` ahead of the call and
  // discharged every assertion in the wrapper, verifying the contract
  // vacuously (#6513).
  if (to_constant_int2t(atype.array_size).value == 0)
    return;
  type2tc k_type = atype.array_size->type;

  std::string base = func_name + "_" + id2string(param_id) + "_" +
                     id2string(field) + "_" +
                     std::to_string(ptr_deref_snap_counter++);

  // nondet witness index k, constrained to [0, n)
  symbolt k_obj;
  k_obj.name = k_obj.id = "__ESBMC_frame_pderef_k_" + base;
  set_symbol_type(k_obj, k_type);
  k_obj.lvalue = true;
  k_obj.static_lifetime = false;
  k_obj.file_local = false;
  symbolt *k_added = context.move_symbol_to_context(k_obj);
  expr2tc witness_k = symbol2tc(k_type, k_added->id);

  goto_programt::targett k_decl = wrapper.add_instruction(DECL);
  k_decl->code = code_decl2tc(k_type, k_added->id);
  k_decl->location = location;
  k_decl->location.comment("frame: ptr-deref array witness (Phase 2C)");

  goto_programt::targett k_asg = wrapper.add_instruction(ASSIGN);
  k_asg->code = code_assign2tc(witness_k, gen_nondet(k_type));
  k_asg->location = location;

  // Clamp rather than ASSUME, as Phase 2B does: an assumption over the witness
  // index excludes paths whenever the range is empty. Element 0 exists here
  // because the empty case was skipped above, so it is always a valid fallback
  // (#6513).
  goto_programt::targett k_rng = wrapper.add_instruction(ASSIGN);
  k_rng->code = code_assign2tc(
    witness_k,
    if2tc(
      k_type,
      and2tc(
        greaterthanequal2tc(witness_k, gen_zero(k_type)),
        lessthan2tc(witness_k, atype.array_size)),
      witness_k,
      gen_zero(k_type)));
  k_rng->location = location;
  k_rng->location.comment(
    "frame: clamp ptr-deref index to valid array range (Phase 2C)");

  // scalar snapshot of (*p).field[k]
  symbolt s_obj;
  s_obj.name = s_obj.id = "__ESBMC_frame_snap_pderef_" + base;
  set_symbol_type(s_obj, elem_type);
  s_obj.lvalue = true;
  s_obj.static_lifetime = false;
  s_obj.file_local = false;
  symbolt *s_added = context.move_symbol_to_context(s_obj);
  expr2tc snap_expr = symbol2tc(elem_type, s_added->id);

  goto_programt::targett s_decl = wrapper.add_instruction(DECL);
  s_decl->code = code_decl2tc(elem_type, s_added->id);
  s_decl->location = location;
  s_decl->location.comment("frame: ptr-deref array snapshot (Phase 2C)");

  expr2tc field_arr = member2tc(ftype, deref_expr, field);
  goto_programt::targett s_asg = wrapper.add_instruction(ASSIGN);
  s_asg->code =
    code_assign2tc(snap_expr, index2tc(elem_type, field_arr, witness_k));
  s_asg->location = location;
  s_asg->location.comment("frame: capture (ptr->field)[k] (Phase 2C)");

  ptr_deref_snapshot_t entry;
  entry.ptr_sym = ptr_sym;
  entry.pointee_type = pointee;
  entry.field_name = field;
  entry.value_type = elem_type;
  entry.snapshot_sym = snap_expr;
  entry.array_index = witness_k;
  entry.member_type = ftype; // array type, for member access at assert time
  result.push_back(entry);
}

/// The size of \p type in bits, or 0 if it has none that is constant.
static BigInt constant_size_bits(const type2tc &type, const namespacet &ns)
{
  try
  {
    return type_byte_size_bits(type, &ns);
  }
  catch (const array_type2t::array_size_excp &)
  {
  }
  catch (const type2t::symbolic_type_excp &)
  {
  }
  return 0;
}

/// The base pointer of an assigns target that covers a part of \p field, which
/// has type \p field_type, of a \p pointee; an empty \p field names all of it.
/// Nil if the target has some other shape. Used to decide whether a snapshotted
/// parameter could be another name for memory the clause permits writing.
///
/// Two shapes qualify. `__ESBMC_assigns(*p)` covers the whole pointee and so
/// every field. `p->field` covers just the bytes of that field, which is what
/// keeps the exemption from reaching a sibling. The bytes are compared, not the
/// names, as a parameter of another type may take the storage: `int &k` can be
/// `a.x`. An index is not looked at, so that it covers the whole array. A bare
/// `p` names the pointer rather than the pointee, so it grants nothing here.
///
/// Note that array decay already lowers `p->arr` to `index(member(...), 0)`
/// upstream, so stripping indices here does not lose a distinction that
/// existed: `assigns(p->arr)` and `assigns(p->arr[0])` reach this identically.
/// Should per-index checking of the declared base ever be tightened, this
/// stripping has to be revisited with it.
static expr2tc assigns_target_base(
  const expr2tc &target,
  const type2tc &pointee,
  const irep_idt &field,
  const type2tc &field_type,
  const namespacet &ns)
{
  expr2tc e = strip_typecasts(target);
  const bool whole = is_dereference2t(e);

  BigInt from = 0;
  type2tc type = e->type;
  while (is_member2t(e) || is_index2t(e))
    if (is_index2t(e))
    {
      e = to_index2t(e).source_value;
      from = 0;
      type = e->type;
    }
    else
    {
      const member2t &member = to_member2t(e);
      from += member_offset_bits(
        ns.follow(member.source_value->type), member.member, &ns);
      e = member.source_value;
    }
  if (!is_dereference2t(e))
    return expr2tc();
  const expr2tc ptr = strip_typecasts(to_dereference2t(e).value);
  if (!is_symbol2t(ptr))
    return expr2tc();
  if (whole)
    return ptr;

  const BigInt field_from =
    field.empty() ? BigInt(0) : member_offset_bits(pointee, field, &ns);
  const BigInt size = constant_size_bits(type, ns);
  const BigInt field_size = constant_size_bits(field_type, ns);
  const bool overlap = (size == 0 || field_from < from + size) &&
                       (field_size == 0 || from < field_from + field_size);
  return overlap ? ptr : expr2tc();
}

std::vector<code_contractst::ptr_deref_snapshot_t>
code_contractst::materialize_ptr_deref_snapshots(
  const frame_enforcert::classified_assignst &classified,
  const std::vector<expr2tc> &assigns_targets,
  const symbolt &original_func,
  goto_programt &wrapper,
  const locationt &location,
  const std::string &func_name,
  const std::map<irep_idt, param_extentt> &param_extents)
{
  std::vector<ptr_deref_snapshot_t> result;

  // Only check when an assigns clause was explicitly declared.
  // If assigns_targets is empty there is no clause → function may modify
  // anything.
  if (assigns_targets.empty())
    return result;
  const type2tc func_type = migrate_symbol_type(original_func);
  if (!is_code_type(func_type))
    return result;

  const code_type2t &code_type = to_code_type(func_type);

  for (size_t i = 0; i < code_type.arguments.size(); ++i)
  {
    const type2tc &param_type = code_type.arguments[i];
    if (!is_pointer_type(param_type))
      continue;

    irep_idt param_id = code_type.argument_names[i];

    // The snapshot below reads *p. Against an unjustified backing that read is
    // out of bounds, so the wrapper would report a violation in a parameter
    // the contract never mentions and the body never touches. There is nothing
    // to protect either: the body cannot validly dereference it.
    auto extent_it = param_extents.find(param_id);
    if (extent_it != param_extents.end() && !extent_it->second.justified)
      continue;

    type2tc pointee = to_pointer_type(param_type).subtype;
    if (is_symbol_type(pointee))
      pointee = ns.follow(pointee);

    // Skip void*, function pointers, pointer-to-pointer (for now)
    if (
      is_empty_type(pointee) || is_code_type(pointee) || is_nil_type(pointee) ||
      is_pointer_type(pointee))
      continue;

    expr2tc ptr_sym = symbol2tc(param_type, param_id);

    // If *p is fully covered by the assigns clause → skip.
    // Also skip when a pointer-arithmetic target involves this param
    // (e.g. arr[idx] = *(arr+idx) yields pointer_target = arr+idx, which
    // contains param_id as a sub-expression).
    for (const auto &t : classified.pointer_targets)
    {
      // Direct: pointer_target IS the param symbol
      if (is_symbol2t(t) && to_symbol2t(t).thename == param_id)
        goto next_param;

      // A view of the param, such as the byte view *(uint8_t(*)[n])p that
      // CBMC's memory_slice(p, n) becomes, covers *p when it spans at least
      // sizeof(*p).
      if (is_typecast2t(t) && is_pointer_type(t->type))
      {
        expr2tc base = strip_typecasts(t);
        if (is_symbol2t(base) && to_symbol2t(base).thename == param_id)
        {
          try
          {
            if (
              ns.follow(to_pointer_type(t->type).subtype)->get_width() >=
              pointee->get_width())
              goto next_param;
          }
          catch (const array_type2t::array_size_excp &)
          {
          }
          catch (const type2t::symbolic_type_excp &)
          {
          }
        }
      }

      // Pointer arithmetic (arr+idx, arr-off, ...): check both operands
      // arr[idx] compiles to *(arr+idx), so pointer_target = arr + idx.
      // We check whether the base operand is the param.
      auto has_param_base = [&param_id](const expr2tc &e) -> bool {
        const expr2tc *lhs = nullptr;
        if (is_add2t(e))
          lhs = &to_add2t(e).side_1;
        else if (is_sub2t(e))
          lhs = &to_sub2t(e).side_1;
        if (lhs && is_symbol2t(*lhs) && to_symbol2t(*lhs).thename == param_id)
          return true;
        // Also check side_2 in case compiler swapped operands
        const expr2tc *rhs = nullptr;
        if (is_add2t(e))
          rhs = &to_add2t(e).side_2;
        if (rhs && is_symbol2t(*rhs) && to_symbol2t(*rhs).thename == param_id)
          return true;
        return false;
      };
      if (has_param_base(t))
        goto next_param;
    }

    // If specific fields of *p are declared → already handled by
    // ptr_field_snaps
    if (classified.ptr_field_targets.contains(param_id))
      continue;

    // Skip if any direct_target contains this param symbol.
    // This handles patterns like p[0].x, p[1].y in assigns which are
    // classified as direct_targets (member through pointer-arithmetic
    // dereference). In that case the assigns clause already covers writes
    // through p at some index, so Phase 2C's whole-object snapshot would
    // produce false positives.
    {
      // Recursively search for param_id symbol in an expression tree.
      std::function<bool(const expr2tc &)> contains_param =
        [&](const expr2tc &e) -> bool {
        if (!e)
          return false;
        if (is_symbol2t(e) && to_symbol2t(e).thename == param_id)
          return true;
        for (size_t i = 0; i < e->get_num_sub_exprs(); ++i)
          if (contains_param(*e->get_sub_expr(i)))
            return true;
        return false;
      };
      if (
        std::any_of(
          classified.direct_targets.begin(),
          classified.direct_targets.end(),
          contains_param))
        goto next_param;
    }

    // This pointer param is NOT in the assigns clause at all → snapshot *p.
    if (is_structure_type(pointee))
    {
      // Snapshot each scalar field of the struct.
      const struct_type2t &stype = to_struct_type(pointee);
      expr2tc deref_expr = dereference2tc(pointee, ptr_sym);

      for (size_t fi = 0; fi < stype.member_names.size(); ++fi)
      {
        const irep_idt &field = stype.member_names[fi];
        const type2tc &ftype = stype.members[fi];
        // Skip pointer and function-type fields to avoid complications
        if (is_pointer_type(ftype) || is_code_type(ftype))
          continue;

        if (is_array_type(ftype))
        {
          materialize_ptr_deref_array_field(
            param_id,
            field,
            ftype,
            pointee,
            ptr_sym,
            deref_expr,
            wrapper,
            location,
            func_name,
            result);
          continue;
        }

        std::string snap_name = "__ESBMC_frame_snap_pderef_" + func_name + "_" +
                                id2string(param_id) + "_" + id2string(field) +
                                "_" + std::to_string(ptr_deref_snap_counter++);

        symbolt snap_obj;
        snap_obj.name = snap_name;
        snap_obj.id = snap_name;
        set_symbol_type(snap_obj, ftype);
        snap_obj.lvalue = true;
        snap_obj.static_lifetime = false;
        snap_obj.file_local = false;
        symbolt *added = context.move_symbol_to_context(snap_obj);
        expr2tc snap_expr = symbol2tc(ftype, added->id);

        goto_programt::targett decl_t = wrapper.add_instruction(DECL);
        decl_t->code = code_decl2tc(ftype, added->id);
        decl_t->location = location;
        decl_t->location.comment("frame: ptr-deref field snapshot (Phase 2C)");

        expr2tc field_expr = member2tc(ftype, deref_expr, field);
        goto_programt::targett assign_t = wrapper.add_instruction(ASSIGN);
        assign_t->code = code_assign2tc(snap_expr, field_expr);
        assign_t->location = location;
        assign_t->location.comment(
          "frame: capture ptr->field pre-state (Phase 2C)");

        ptr_deref_snapshot_t entry;
        entry.ptr_sym = ptr_sym;
        entry.pointee_type = pointee;
        entry.field_name = field;
        entry.value_type = ftype;
        entry.snapshot_sym = snap_expr;
        result.push_back(entry);
      }
    }
    else
    {
      // Scalar pointee: snapshot *p directly.
      std::string snap_name = "__ESBMC_frame_snap_pderef_" + func_name + "_" +
                              id2string(param_id) + "_" +
                              std::to_string(ptr_deref_snap_counter++);

      symbolt snap_obj;
      snap_obj.name = snap_name;
      snap_obj.id = snap_name;
      set_symbol_type(snap_obj, pointee);
      snap_obj.lvalue = true;
      snap_obj.static_lifetime = false;
      snap_obj.file_local = false;
      symbolt *added = context.move_symbol_to_context(snap_obj);
      expr2tc snap_expr = symbol2tc(pointee, added->id);

      goto_programt::targett decl_t = wrapper.add_instruction(DECL);
      decl_t->code = code_decl2tc(pointee, added->id);
      decl_t->location = location;
      decl_t->location.comment("frame: ptr-deref snapshot (Phase 2C)");

      expr2tc deref_expr = dereference2tc(pointee, ptr_sym);
      goto_programt::targett assign_t = wrapper.add_instruction(ASSIGN);
      assign_t->code = code_assign2tc(snap_expr, deref_expr);
      assign_t->location = location;
      assign_t->location.comment("frame: capture *ptr pre-state (Phase 2C)");

      ptr_deref_snapshot_t entry;
      entry.ptr_sym = ptr_sym;
      entry.pointee_type = pointee;
      // field_name left empty → scalar dereference
      entry.value_type = pointee;
      entry.snapshot_sym = snap_expr;
      result.push_back(entry);
    }

  next_param:;
  }

  // A parameter that aliases an assigns target's base pointer is another name
  // for the same memory, so a write the clause permits necessarily shows up
  // under both names. Exempt exactly that, matched on the bytes so a sibling
  // field stays protected. Without it the aliasing introduced for #6551 turns
  // sound contracts into spurious frame violations: the mlk_poly_add(r, b)
  // shape called as add(p, p) writes only r->coeffs, which it does declare.
  attach_alias_exemptions(
    result, assigns_targets, original_func, wrapper, location, func_name);

  return result;
}

/// \brief Mark snapshots whose location an assigns target may also name.
///
/// Pointer parameters may alias (see emit_pointer_param_aliasing), so a
/// parameter can be another name for memory the clause permits writing. The
/// frame assertion would then report a violation that is not one. Each
/// exemption is matched on the bytes, so a sibling field stays protected.
void code_contractst::attach_alias_exemptions(
  std::vector<ptr_deref_snapshot_t> &result,
  const std::vector<expr2tc> &assigns_targets,
  const symbolt &original_func,
  goto_programt &wrapper,
  const locationt &location,
  const std::string &func_name)
{
  // One snapshot per distinct base, not per (snapshot, target) pair: the same
  // base recurs across targets and across snapshots, and each extra copy is a
  // symbol plus a DECL and an ASSIGN in every wrapper.
  //
  // The base has to be read in the pre-state, because the exemption is
  // asserted after the call while the value it guards was snapshotted before
  // it. A callee free to assign a global base could otherwise point it at the
  // checked object on the way out and launder a write that was outside the
  // frame when it happened.
  std::map<irep_idt, expr2tc> base_snapshots;
  auto snapshot_of = [&](const expr2tc &base) {
    const irep_idt key = to_symbol2t(base).thename;
    auto it = base_snapshots.find(key);
    if (it != base_snapshots.end())
      return it->second;

    std::string base_name = "__ESBMC_frame_aliasbase_" + func_name + "_" +
                            get_pretty_name(id2string(key));
    symbolt base_sym;
    base_sym.name = base_name;
    base_sym.id = base_name;
    set_symbol_type(base_sym, base->type);
    base_sym.lvalue = true;
    base_sym.static_lifetime = false;
    base_sym.location = location;
    base_sym.mode = original_func.mode;
    const irep_idt base_id = context.move_symbol_to_context(base_sym)->id;
    expr2tc snapshot = symbol2tc(base->type, base_id);

    auto base_decl = wrapper.add_instruction(DECL);
    base_decl->code = code_decl2tc(base->type, base_id);
    base_decl->location = location;
    base_decl->location.comment("frame: assigns-target base, pre-state");

    auto base_assign = wrapper.add_instruction(ASSIGN);
    base_assign->code = code_assign2tc(snapshot, base);
    base_assign->location = location;
    base_assign->location.comment("frame: assigns-target base, pre-state");

    base_snapshots.emplace(key, snapshot);
    return snapshot;
  };

  for (auto &snap : result)
  {
    expr2tc exemption;
    for (const expr2tc &target : assigns_targets)
    {
      const expr2tc base = assigns_target_base(
        target,
        snap.pointee_type,
        snap.field_name,
        is_nil_type(snap.member_type) ? snap.value_type : snap.member_type,
        ns);
      if (is_nil_expr(base) || base == snap.ptr_sym)
        continue;

      expr2tc same = same_object2tc(snap.ptr_sym, snapshot_of(base));
      exemption = is_nil_expr(exemption) ? same : or2tc(exemption, same);
    }
    snap.alias_exemption = exemption;
  }
}

void code_contractst::emit_ptr_deref_assertions(
  const std::vector<ptr_deref_snapshot_t> &snapshots,
  goto_programt &wrapper,
  const locationt &location)
{
  for (const auto &snap : snapshots)
  {
    expr2tc current_val;
    std::string var_label;

    if (snap.field_name.empty())
    {
      // Scalar: assert *p == snapshot
      current_val = dereference2tc(snap.value_type, snap.ptr_sym);
      var_label = "*" + id2string(to_symbol2t(snap.ptr_sym).thename);
    }
    else
    {
      // Struct field: assert p->field == snapshot
      expr2tc deref_expr = dereference2tc(snap.pointee_type, snap.ptr_sym);
      if (snap.array_index)
      {
        // Array field: compare the scalar element at the nondet witness index.
        // The member's array type was captured at snapshot time, so we need not
        // rediscover it from the (possibly typedef'd) struct.
        expr2tc field_arr =
          member2tc(snap.member_type, deref_expr, snap.field_name);
        current_val = index2tc(snap.value_type, field_arr, snap.array_index);
        var_label = id2string(to_symbol2t(snap.ptr_sym).thename) + "->" +
                    id2string(snap.field_name) +
                    "[k] (k: nondet witness index)";
      }
      else
      {
        current_val = member2tc(snap.value_type, deref_expr, snap.field_name);
        var_label = id2string(to_symbol2t(snap.ptr_sym).thename) + "->" +
                    id2string(snap.field_name);
      }
    }

    expr2tc guard = equality2tc(current_val, snap.snapshot_sym);
    if (!is_nil_expr(snap.alias_exemption))
      guard = or2tc(guard, snap.alias_exemption);

    goto_programt::targett t = wrapper.add_instruction(ASSERT);
    t->guard = guard;
    t->location = location;
    t->location.comment(
      "assigns compliance: " + var_label + " not in assigns clause");
    t->location.property("assigns compliance");
  }
}

namespace
{
/// User-visible global variables of pointer type.
std::vector<symbolt> collect_global_pointer_symbols(const contextt &context)
{
  std::vector<symbolt> globals;
  context.foreach_operand([&](const symbolt &s) {
    if (!s.lvalue || s.is_type || !s.static_lifetime || s.is_extern)
      return;
    if (id2string(s.name).starts_with("__ESBMC_"))
      return;
    if (is_pointer_type(migrate_symbol_type(s)))
      globals.push_back(s);
  });
  return globals;
}

/// True if \p e is `p->f1->...->fn`: the first \p n fields of \p path, read
/// from what the pointer \p root points at.
bool is_pointer_path(
  const expr2tc &e,
  const irep_idt &root,
  const std::vector<irep_idt> &path,
  size_t n)
{
  const expr2tc s = strip_typecasts(e);
  if (n == 0)
    return is_symbol2t(s) && to_symbol2t(s).thename == root;
  if (!is_member2t(s) || to_member2t(s).member != path[n - 1])
    return false;
  const expr2tc src = strip_typecasts(to_member2t(s).source_value);
  return is_dereference2t(src) &&
         is_pointer_path(to_dereference2t(src).value, root, path, n - 1);
}

/// What an assigns target names of the object that a pointer points at.
enum class named_partt
{
  none,
  member,
  whole
};

/// What \p target names of the object that the pointer \p path of \p root
/// points at, and in \p member which member: x for `p->x`, `p->x.y` and
/// `p->x[i]`. `p->x->y` names nothing of it.
named_partt named_part(
  const expr2tc &target,
  const irep_idt &root,
  const std::vector<irep_idt> &path,
  irep_idt &member)
{
  auto is_path = [&](const expr2tc &e) {
    return is_pointer_path(e, root, path, path.size());
  };
  // A bare pointer covers its pointee, but a pointer field is the field.
  if (!is_member2t(target) && is_path(target))
    return named_partt::whole;

  bool in_member = false;
  for (expr2tc e = strip_typecasts(target); !is_symbol2t(e);)
  {
    if (is_address_of2t(e))
      e = strip_typecasts(to_address_of2t(e).ptr_obj);
    else if (is_member2t(e))
    {
      member = to_member2t(e).member;
      in_member = true;
      e = strip_typecasts(to_member2t(e).source_value);
    }
    else if (is_index2t(e) || is_dereference2t(e))
    {
      expr2tc from = strip_typecasts(
        is_index2t(e) ? to_index2t(e).source_value : to_dereference2t(e).value);
      while (is_add2t(from))
        from = strip_typecasts(to_add2t(from).side_1);
      if (is_path(from))
        return in_member ? named_partt::member : named_partt::whole;
      if (is_dereference2t(e) || is_pointer_type(from))
        return named_partt::none;
      e = from;
    }
    else
      return named_partt::whole;
  }
  return named_partt::none;
}

/// True if \p e reads memory through the pointer \p path of \p root, as
/// `*p->f`, `p->f->x` and `p->f[i]` do.
bool goes_through(
  const expr2tc &e,
  const irep_idt &root,
  const std::vector<irep_idt> &path)
{
  if (!e)
    return false;
  const expr2tc *from = is_dereference2t(e) ? &to_dereference2t(e).value
                        : is_index2t(e)     ? &to_index2t(e).source_value
                                            : nullptr;
  if (from)
  {
    expr2tc p = strip_typecasts(*from);
    while (is_add2t(p))
      p = strip_typecasts(to_add2t(p).side_1);
    if (is_pointer_path(p, root, path, path.size()))
      return true;
  }
  for (size_t i = 0; i < e->get_num_sub_exprs(); ++i)
    if (goes_through(*e->get_sub_expr(i), root, path))
      return true;
  return false;
}

/// Note in \p entry what \p targets name of the object that the pointer \p path
/// of \p root points at. Returns false if that may be all of it.
bool note_named_members(
  const std::vector<expr2tc> &targets,
  const irep_idt &root,
  const std::vector<irep_idt> &path,
  code_contractst::global_ptr_snapshot_t &entry)
{
  for (const expr2tc &t : targets)
  {
    irep_idt member;
    const named_partt part = named_part(t, root, path, member);
    if (part == named_partt::whole)
      return false;
    if (part == named_partt::member)
      entry.assigned_members.insert(member);
    entry.named_through |= goes_through(t, root, path);
  }
  return entry.assigned_members.empty() || is_struct_type(entry.pointee);
}

/// A pointer to the object that target \p t names, or an empty expression when
/// finding it takes more than one dereference.
expr2tc target_object(const expr2tc &t, const contextt &context)
{
  const expr2tc e = strip_typecasts(t);
  if (is_address_of2t(e))
    return target_object(to_address_of2t(e).ptr_obj, context);
  if (is_member2t(e))
    return target_object(to_member2t(e).source_value, context);
  if (is_index2t(e))
    return target_object(to_index2t(e).source_value, context);
  if (is_dereference2t(e))
  {
    expr2tc p = strip_typecasts(to_dereference2t(e).value);
    while (is_add2t(p))
      p = strip_typecasts(to_add2t(p).side_1);
    return is_symbol2t(p) && is_pointer_type(p) ? p : expr2tc();
  }
  if (!is_symbol2t(e))
    return expr2tc();

  // A pointer parameter names what it points at, not itself.
  const symbolt *s = context.find_symbol(to_symbol2t(e).thename);
  return s && !s->static_lifetime && is_pointer_type(e)
           ? e
           : address_of2tc(e->type, e);
}

/// The pointee of \p gtype whose value can be snapshotted, or an empty
/// type when there is none (void, code, nil or array pointees).
type2tc snapshot_pointee(const type2tc &gtype, const namespacet &ns)
{
  type2tc pointee = to_pointer_type(gtype).subtype;
  if (is_symbol_type(pointee))
    pointee = ns.follow(pointee);
  if (
    is_empty_type(pointee) || is_code_type(pointee) || is_nil_type(pointee) ||
    is_array_type(pointee))
    return type2tc();
  return pointee;
}
} // namespace

expr2tc code_contractst::named_elsewhere(
  const expr2tc &ptr,
  const type2tc &pointee,
  const std::vector<expr2tc> &targets,
  const irep_idt &root,
  const std::vector<irep_idt> &path) const
{
  expr2tc elsewhere =
    frame_enforcer.named_by_pointer(ptr, pointee, {}, [&](const expr2tc &p) {
      return is_pointer_path(p, root, path, path.size());
    });
  for (const expr2tc &t : targets)
  {
    irep_idt member;
    const expr2tc object = target_object(t, context);
    if (object && named_part(t, root, path, member) == named_partt::none)
      elsewhere = or2tc(elsewhere, same_object2tc(ptr, object));
  }
  return elsewhere;
}

expr2tc
code_contractst::is_readable(const expr2tc &ptr, const type2tc &pointee) const
{
  const type2tc size = size_type2();
  const expr2tc offset = typecast2tc(
    size, pointer_offset2tc(get_int_type(config.ansi_c.address_width), ptr));
  const expr2tc extent = typecast2tc(size, dynamic_size2tc(ptr));
  const expr2tc align =
    constant_int2tc(size, alignment(migrate_type_back(pointee), ns));
  const expr2tc needed = constant_int2tc(size, type_byte_size(pointee, &ns));
  return and2tc(
    and2tc(notequal2tc(ptr, gen_zero(ptr->type)), valid_object2tc(ptr)),
    and2tc(
      equality2tc(modulus2tc(size, offset, align), gen_zero(size)),
      and2tc(
        lessthanequal2tc(offset, extent),
        lessthanequal2tc(needed, sub2tc(size, extent, offset)))));
}

std::vector<code_contractst::global_ptr_snapshot_t>
code_contractst::materialize_global_ptr_snapshots(
  const std::vector<expr2tc> &assigns_targets,
  goto_programt &wrapper,
  const locationt &location,
  const std::string &func_name)
{
  std::vector<global_ptr_snapshot_t> result;
  for (const symbolt &g : collect_global_pointer_symbols(context))
  {
    const type2tc gtype = migrate_symbol_type(g);
    const type2tc pointee = snapshot_pointee(gtype, ns);
    if (!pointee)
      continue;

    const expr2tc sym = symbol2tc(gtype, g.id);
    global_ptr_snapshot_t entry;
    entry.pointee = pointee;
    if (!note_named_members(assigns_targets, g.id, {}, entry))
      continue;

    const std::string base =
      func_name + "_" + std::to_string(ptr_deref_snap_counter++);
    auto capture = [&](const std::string &tag, const expr2tc &rhs) {
      return capture_pre_state(
        "__ESBMC_frame_gptr_" + tag + "_" + base,
        rhs,
        wrapper,
        location,
        "frame: capture global pointer pointee pre-state");
    };

    entry.label = "*" + get_pretty_name(id2string(g.name));
    entry.ptr_snap = capture("p", sym);
    entry.valid_snap = capture(
      "v",
      and2tc(
        is_readable(sym, pointee),
        not2tc(named_elsewhere(sym, pointee, assigns_targets, g.id, {}))));
    entry.val_snap = capture(
      "x",
      if2tc(
        pointee,
        entry.valid_snap,
        dereference2tc(pointee, sym),
        gen_zero(pointee)));
    result.push_back(entry);
  }
  return result;
}

void code_contractst::emit_global_ptr_assertions(
  const std::vector<global_ptr_snapshot_t> &snapshots,
  goto_programt &wrapper,
  const locationt &location)
{
  auto check = [&](
                 const global_ptr_snapshot_t &snap,
                 const std::string &label,
                 const expr2tc &post,
                 const expr2tc &pre) {
    expr2tc same = equality2tc(post, pre);
    if (is_floatbv_type(post))
      same = or2tc(same, and2tc(isnan2tc(post), isnan2tc(pre)));
    goto_programt::targett t = wrapper.add_instruction(ASSERT);
    t->guard = or2tc(not2tc(snap.valid_snap), same);
    t->location = location;
    t->location.comment(
      "assigns compliance: " + label + " not in assigns clause");
    t->location.property("assigns compliance");
  };

  for (const auto &snap : snapshots)
  {
    const expr2tc post = dereference2tc(snap.pointee, snap.ptr_snap);
    if (!snap.named_through || !is_struct_type(snap.pointee))
    {
      check(snap, snap.label, post, snap.val_snap);
      continue;
    }

    const struct_type2t &st = to_struct_type(snap.pointee);
    for (size_t i = 0; i < st.members.size(); ++i)
    {
      const irep_idt &name = st.member_names[i];
      if (
        !snap.assigned_members.count(name) &&
        !is_padding_name(id2string(name)) && !is_array_type(st.members[i]))
        check(
          snap,
          snap.label.substr(1) + "->" + id2string(name),
          member2tc(st.members[i], post, name),
          member2tc(st.members[i], snap.val_snap, name));
    }
  }
}

expr2tc code_contractst::capture_pre_state(
  const std::string &name,
  const expr2tc &rhs,
  goto_programt &wrapper,
  const locationt &location,
  const std::string &comment)
{
  expr2tc snap = declare_local_symbol(name, rhs->type);
  auto decl = wrapper.add_instruction(DECL);
  decl->code = code_decl2tc(rhs->type, to_symbol2t(snap).thename);
  decl->location = location;
  auto asg = wrapper.add_instruction(ASSIGN);
  asg->code = code_assign2tc(snap, rhs);
  asg->location = location;
  asg->location.comment(comment);
  return snap;
}

namespace
{
/// The number of pointer fields followed from a parameter, which bounds the
/// snapshots on a wide graph of struct types.
const size_t max_field_depth = 3;
} // namespace

void code_contractst::materialize_param_field_pointee_snapshots(
  const std::vector<expr2tc> &assigns_targets,
  const symbolt &original_func,
  const std::map<irep_idt, param_extentt> &param_extents,
  goto_programt &wrapper,
  const locationt &location,
  const std::string &func_name,
  std::vector<global_ptr_snapshot_t> &result)
{
  const type2tc func_type = migrate_symbol_type(original_func);
  if (assigns_targets.empty() || !is_code_type(func_type))
    return;
  const code_type2t &code_type = to_code_type(func_type);
  std::vector<expr2tc> params;
  for (size_t i = 0; i < code_type.arguments.size(); ++i)
    if (is_pointer_type(code_type.arguments[i]))
      params.push_back(
        symbol2tc(code_type.arguments[i], code_type.argument_names[i]));

  std::vector<field_pointer_t> level;
  auto start_at = [&](const expr2tc &p, const std::string &label) {
    const type2tc pointee = snapshot_pointee(p->type, ns);
    if (pointee && is_struct_type(pointee))
      level.push_back(
        {to_symbol2t(p).thename,
         label,
         {},
         p,
         is_readable(p, pointee),
         pointee,
         {pointee}});
  };
  for (const expr2tc &p : params)
  {
    // As for *p itself, an unjustified backing cannot be read.
    auto extent = param_extents.find(to_symbol2t(p).thename);
    if (extent == param_extents.end() || extent->second.justified)
      start_at(p, id2string(to_symbol2t(p).thename));
  }

  // An object a pointer parameter, or a shorter path, points at is checked
  // through that pointer, where the assigns clause may allow its writes.
  std::vector<expr2tc> shallower = params;
  for (const symbolt &g : collect_global_pointer_symbols(context))
    if (
      std::any_of(
        assigns_targets.begin(), assigns_targets.end(), [&g](const auto &t) {
          return goes_through(t, g.id, {});
        }))
    {
      shallower.push_back(symbol2tc(migrate_symbol_type(g), g.id));
      start_at(shallower.back(), get_pretty_name(id2string(g.name)));
    }
  for (size_t depth = 0; depth < max_field_depth && !level.empty(); ++depth)
    level = snapshot_field_pointees(
      level, shallower, assigns_targets, wrapper, location, func_name, result);
}

std::vector<code_contractst::field_pointer_t>
code_contractst::snapshot_field_pointees(
  const std::vector<field_pointer_t> &level,
  std::vector<expr2tc> &shallower,
  const std::vector<expr2tc> &assigns_targets,
  goto_programt &wrapper,
  const locationt &location,
  const std::string &func_name,
  std::vector<global_ptr_snapshot_t> &result)
{
  auto capture = [&](const std::string &tag, const expr2tc &rhs) {
    return capture_pre_state(
      "__ESBMC_frame_fptr_" + tag + "_" + func_name + "_" +
        std::to_string(ptr_deref_snap_counter++),
      rhs,
      wrapper,
      location,
      "frame: capture field pointee pre-state");
  };

  std::vector<field_pointer_t> fields;
  for (const field_pointer_t &node : level)
  {
    const struct_type2t &st = to_struct_type(node.pointee);
    for (size_t f = 0; f < st.members.size(); ++f)
    {
      const type2tc &ftype = st.members[f];
      const type2tc target =
        is_pointer_type(ftype) ? snapshot_pointee(ftype, ns) : type2tc();
      if (!target)
        continue;
      field_pointer_t field = node;
      field.path.push_back(st.member_names[f]);
      field.label += "->" + id2string(st.member_names[f]);
      field.ptr = capture(
        "p",
        if2tc(
          ftype,
          node.reached,
          member2tc(
            ftype, dereference2tc(node.pointee, node.ptr), st.member_names[f]),
          gen_zero(ftype)));
      field.pointee = target;
      fields.push_back(field);
    }
  }

  std::vector<field_pointer_t> next;
  for (field_pointer_t &field : fields)
  {
    expr2tc reached = is_readable(field.ptr, field.pointee);
    for (const expr2tc &q : shallower)
      reached = and2tc(reached, not2tc(same_object2tc(field.ptr, q)));
    field.reached = capture("v", reached);

    global_ptr_snapshot_t entry;
    entry.pointee = field.pointee;
    if (note_named_members(assigns_targets, field.root, field.path, entry))
    {
      entry.label = "*" + field.label;
      entry.ptr_snap = field.ptr;
      entry.valid_snap = capture(
        "c",
        and2tc(
          field.reached,
          not2tc(named_elsewhere(
            field.ptr,
            field.pointee,
            assigns_targets,
            field.root,
            field.path))));
      entry.val_snap = capture(
        "x",
        if2tc(
          field.pointee,
          field.reached,
          dereference2tc(field.pointee, field.ptr),
          gen_zero(field.pointee)));
      result.push_back(entry);
    }

    // A struct type already on the path, as in a list, ends the walk.
    if (
      is_struct_type(field.pointee) &&
      std::find(field.seen.begin(), field.seen.end(), field.pointee) ==
        field.seen.end())
    {
      field.seen.push_back(field.pointee);
      next.push_back(field);
    }
  }
  for (const field_pointer_t &field : fields)
    shallower.push_back(field.ptr);
  return next;
}

// ========== Phase 2B: array element assigns compliance ==========

namespace
{
/// One array the assigns clause names, with every index it names on that array.
struct arr_elem_groupt
{
  expr2tc arr_ptr;
  type2tc arr_add_type; ///< Result type of the (arr + idx) pointer arithmetic
  type2tc elem_type;
  std::vector<expr2tc> indices;
};

/// Collect the add(arr_sym, idx) entries of \p pointer_targets into one group
/// per array symbol, in first-seen order. Targets this check does not cover
/// (complex pointer expressions, void / function / pointer element types) are
/// dropped here rather than in the caller.
std::vector<arr_elem_groupt> group_arr_elem_targets(
  const std::vector<expr2tc> &pointer_targets,
  const namespacet &ns)
{
  std::vector<arr_elem_groupt> groups;
  std::map<irep_idt, size_t> group_of;

  for (const auto &t : pointer_targets)
  {
    if (!is_add2t(t))
      continue;

    const add2t &add = to_add2t(t);

    // Identify which side is the array pointer and which is the index
    expr2tc arr_ptr;
    expr2tc idx_expr;
    if (is_pointer_type(add.side_1) && is_symbol2t(add.side_1))
    {
      arr_ptr = add.side_1;
      idx_expr = add.side_2;
    }
    else if (is_pointer_type(add.side_2) && is_symbol2t(add.side_2))
    {
      arr_ptr = add.side_2;
      idx_expr = add.side_1;
    }
    else
      continue;

    type2tc elem_type = to_pointer_type(arr_ptr->type).subtype;
    if (is_symbol_type(elem_type))
      elem_type = ns.follow(elem_type);

    if (
      is_empty_type(elem_type) || is_code_type(elem_type) ||
      is_nil_type(elem_type) || is_pointer_type(elem_type))
      continue;

    auto [it, fresh] =
      group_of.emplace(to_symbol2t(arr_ptr).thename, groups.size());
    if (fresh)
      groups.push_back({arr_ptr, add.type, elem_type, {}});
    groups[it->second].indices.push_back(idx_expr);
  }

  return groups;
}
} // namespace

std::vector<code_contractst::arr_elem_snapshot_t>
code_contractst::materialize_arr_elem_snapshots(
  const frame_enforcert::classified_assignst &classified,
  const std::vector<expr2tc> &assigns_targets,
  goto_programt &wrapper,
  const locationt &location,
  const std::string &func_name,
  const std::map<irep_idt, param_extentt> &param_extents)
{
  std::vector<arr_elem_snapshot_t> result;

  if (assigns_targets.empty())
    return result;

  // One witness per array, not per target: N per-target assertions carrying the
  // same exemption set are the same formula modulo witness renaming (#7184).
  for (const auto &group :
       group_arr_elem_targets(classified.pointer_targets, ns))
  {
    const expr2tc &arr_ptr = group.arr_ptr;
    const type2tc &elem_type = group.elem_type;
    const expr2tc &idx_expr = group.indices.front();

    type2tc j_type = idx_expr->type;
    std::string cnt_str = std::to_string(arr_elem_snap_counter);
    const irep_idt &arr_id = to_symbol2t(arr_ptr).thename;
    const std::string &arr_name = id2string(arr_id);

    // A clause names its targets in the pre-state: `__ESBMC_assigns(buf[head])`
    // grants the element `head` denoted on entry. Read back after the body, a
    // body that moves `head` -- itself in the clause, as the ring-buffer idiom
    // needs -- chooses after the fact which element it had been granted, so an
    // off-by-one write verifies. Same defect as #7103 on the global-array path.
    //
    // That path maps the index through `in_pre_state`, which resolves a symbol
    // against `active_snapshots` -- the globals snapshotted at 3b-i. Not enough
    // here: an index reached through a pointer (`__ESBMC_assigns(buf[*p], *p)`,
    // the same idiom with the cursor passed in rather than global) is still
    // read back live. Capturing each index outright covers both.
    std::vector<expr2tc> declared_indices;
    for (const expr2tc &idx : group.indices)
    {
      std::string didx_sym_name = "__ESBMC_frame_arr_didx_" + func_name + "_" +
                                  arr_name + "_" + cnt_str + "_" +
                                  std::to_string(declared_indices.size());

      symbolt didx_obj;
      didx_obj.name = didx_sym_name;
      didx_obj.id = didx_sym_name;
      set_symbol_type(didx_obj, idx->type);
      didx_obj.lvalue = true;
      didx_obj.static_lifetime = false;
      didx_obj.file_local = false;
      symbolt *didx_added = context.move_symbol_to_context(didx_obj);
      expr2tc didx = symbol2tc(idx->type, didx_added->id);

      goto_programt::targett didx_decl = wrapper.add_instruction(DECL);
      didx_decl->code = code_decl2tc(idx->type, didx_added->id);
      didx_decl->location = location;
      didx_decl->location.comment(
        "frame: array-elem declared index (Phase 2B)");

      goto_programt::targett didx_assign = wrapper.add_instruction(ASSIGN);
      didx_assign->code = code_assign2tc(didx, idx);
      didx_assign->location = location;
      didx_assign->location.comment(
        "frame: capture declared index pre-state (Phase 2B)");

      declared_indices.push_back(didx);
    }

    // Create nondet witness index j
    std::string j_sym_name =
      "__ESBMC_frame_arr_j_" + func_name + "_" + arr_name + "_" + cnt_str;

    symbolt j_obj;
    j_obj.name = j_sym_name;
    j_obj.id = j_sym_name;
    set_symbol_type(j_obj, j_type);
    j_obj.lvalue = true;
    j_obj.static_lifetime = false;
    j_obj.file_local = false;
    symbolt *j_added = context.move_symbol_to_context(j_obj);
    expr2tc witness_j = symbol2tc(j_type, j_added->id);

    goto_programt::targett j_decl = wrapper.add_instruction(DECL);
    j_decl->code = code_decl2tc(j_type, j_added->id);
    j_decl->location = location;
    j_decl->location.comment("frame: array-elem witness index (Phase 2B)");

    goto_programt::targett j_assign = wrapper.add_instruction(ASSIGN);
    j_assign->code = code_assign2tc(witness_j, gen_nondet(j_type));
    j_assign->location = location;
    j_assign->location.comment("frame: nondet witness index (Phase 2B)");

    // Bound j to the allocated range so that arr[j] is a valid access.
    // Over-bounding j makes arr[j] read past the real allocation and trips a
    // spurious "array bounds violated" (#5314), so prefer the recorded extent
    // and fall back to the constant only when there is none (e.g. globals).
    auto extent_it = param_extents.find(arr_id);
    BigInt elem_sz = type_byte_size(elem_type, &ns);
    expr2tc j_hi = constant_int2tc(j_type, BigInt(WITNESS_IDX_FALLBACK_ELEMS));
    if (extent_it != param_extents.end() && elem_sz > 0)
    {
      // Divide in the extent's own unsigned type before casting, so the
      // quotient is not computed on a truncated value. An extent above
      // LONG_MAX still casts negative, which degrades to the clamp fallback.
      const expr2tc &bytes = extent_it->second.bytes;
      j_hi = typecast2tc(
        j_type,
        div2tc(bytes->type, bytes, constant_int2tc(bytes->type, elem_sz)));
      simplify(j_hi);
    }

    // Clamp rather than ASSUME. The range can be empty -- a zero or
    // sub-element extent, or a symbolic one the solver may pick 0 for -- and a
    // straight-line ASSUME of an empty range discharges every assertion after
    // it, verifying the whole function vacuously. Assuming a non-empty range
    // instead forces the extent to be at least one element, which is #6212 in
    // another guise. Clamping to the declared index does neither.
    // Phase 2C takes the same approach, skipping a zero-length member outright
    // and clamping to element 0 otherwise (#6513).
    goto_programt::targett j_clamp = wrapper.add_instruction(ASSIGN);
    j_clamp->code = code_assign2tc(
      witness_j,
      if2tc(
        j_type,
        and2tc(
          greaterthanequal2tc(witness_j, gen_zero(j_type)),
          lessthan2tc(witness_j, j_hi)),
        witness_j,
        declared_indices.front()));
    j_clamp->location = location;
    j_clamp->location.comment(
      "frame: clamp witness index to valid array range (Phase 2B)");

    // Create snapshot arr[j] = *(arr + j)
    std::string snap_sym_name =
      "__ESBMC_frame_arr_snap_" + func_name + "_" + arr_name + "_" + cnt_str;

    symbolt snap_obj;
    snap_obj.name = snap_sym_name;
    snap_obj.id = snap_sym_name;
    set_symbol_type(snap_obj, elem_type);
    snap_obj.lvalue = true;
    snap_obj.static_lifetime = false;
    snap_obj.file_local = false;
    symbolt *snap_added = context.move_symbol_to_context(snap_obj);
    expr2tc snapshot_sym = symbol2tc(elem_type, snap_added->id);

    // arr + j (pointer arithmetic, same result type as arr + idx)
    const type2tc &arr_add_type = group.arr_add_type;
    expr2tc arr_plus_j = add2tc(arr_add_type, arr_ptr, witness_j);
    expr2tc arr_at_j = dereference2tc(elem_type, arr_plus_j);

    goto_programt::targett snap_decl = wrapper.add_instruction(DECL);
    snap_decl->code = code_decl2tc(elem_type, snap_added->id);
    snap_decl->location = location;
    snap_decl->location.comment("frame: array-elem snapshot (Phase 2B)");

    goto_programt::targett snap_assign = wrapper.add_instruction(ASSIGN);
    snap_assign->code = code_assign2tc(snapshot_sym, arr_at_j);
    snap_assign->location = location;
    snap_assign->location.comment("frame: capture arr[j] pre-state (Phase 2B)");

    arr_elem_snapshot_t entry;
    entry.arr_ptr = arr_ptr;
    entry.arr_add_type = arr_add_type;
    entry.elem_type = elem_type;
    entry.declared_indices = declared_indices;
    entry.witness_idx = witness_j;
    entry.snapshot_sym = snapshot_sym;
    result.push_back(entry);

    arr_elem_snap_counter++;
  }

  return result;
}

void code_contractst::emit_arr_elem_assertions(
  const std::vector<arr_elem_snapshot_t> &snapshots,
  goto_programt &wrapper,
  const locationt &location)
{
  for (const auto &snap : snapshots)
  {
    // Re-read arr[j] after the call (same j, new SSA version of arr)
    expr2tc arr_plus_j =
      add2tc(snap.arr_add_type, snap.arr_ptr, snap.witness_idx);
    expr2tc arr_at_j_after = dereference2tc(snap.elem_type, arr_plus_j);

    // Guard: arr[j] == snap, excused at every index the clause named.
    // Compare the addresses rather than the index values: the indices of one
    // clause need not share a type, and narrowing them to the witness's type
    // could make a wide index alias a witnessed element and excuse it.
    expr2tc guard = equality2tc(arr_at_j_after, snap.snapshot_sym);
    for (const expr2tc &idx : snap.declared_indices)
      guard = or2tc(
        guard,
        equality2tc(arr_plus_j, add2tc(snap.arr_add_type, snap.arr_ptr, idx)));

    goto_programt::targett t = wrapper.add_instruction(ASSERT);
    t->guard = guard;
    t->location = location;
    std::string arr_name = id2string(to_symbol2t(snap.arr_ptr).thename);
    t->location.comment(
      "assigns compliance: " + arr_name +
      "[j] not in assigns clause (Phase 2B)");
    t->location.property("assigns compliance");
  }
}

expr2tc code_contractst::materialize_ptr_region_old_snapshot(
  const expr2tc &original_expr,
  const type2tc &region_elem_type,
  goto_programt &wrapper,
  const std::string &func_name,
  const locationt &location,
  const expr2tc &extent_bytes,
  size_t snap_idx) const
{
  // __ESBMC_old(ptr[j]): no named object to snapshot -- only N bytes
  // reachable through ptr, N given by ptr's __ESBMC_is_fresh extent (already
  // resolved to \p extent_bytes by the caller, which -- unlike this function
  // -- knows whether that resolution came from param_extents (wrapper mode)
  // or a call-site is_fresh rebinding (call-site mode, #7057), and validates
  // accordingly). \p original_expr only needs to be POINTER-TYPED, not a
  // bare symbol: wrapper mode always passes the callee's own parameter
  // symbol, but a replaced call site's actual argument is frequently an
  // array-decay expression instead (`address_of(index(x, 0))` for `foo(x,
  // ...)` where `x` is `int x[N]`) -- perfectly valid to do pointer
  // arithmetic on, just not a symbol2t. Requiring one here would reject
  // exactly the common case call-site materialization needs (#7057).
  if (!is_pointer_type(original_expr->type))
  {
    log_error(
      "{}: __ESBMC_old(...[...]) region snapshot expected a pointer-typed "
      "expression (#7057)",
      func_name);
    abort();
  }

  // A struct element type is a "symbol" type2tc (a named reference
  // into the symbol table) until followed; array_type2tc and the
  // later dereference/index construction both need the concrete
  // struct_type2t, or symex aborts trying to treat an unresolved
  // symbol reference as a struct (#7057).
  const type2tc elem_type = ns.follow(region_elem_type);
  type2tc idx_type = size_type2();

  BigInt elem_sz = type_byte_size(elem_type, &ns);
  if (elem_sz <= 0)
  {
    log_error(
      "{}: __ESBMC_old(...[...]) has a zero-size element type, so no "
      "element count can be derived from its byte extent (#7057)",
      func_name);
    abort();
  }
  const expr2tc &bytes = extent_bytes;
  expr2tc n_elems = typecast2tc(
    idx_type,
    div2tc(bytes->type, bytes, constant_int2tc(bytes->type, elem_sz)));
  simplify(n_elems);

  type2tc arr_type = array_type2tc(elem_type, n_elems, false);
  expr2tc new_snapshot_var = declare_local_symbol(
    "__ESBMC_old_region_snapshot_" + func_name + "_" + std::to_string(snap_idx),
    arr_type);

  goto_programt::targett arr_decl = wrapper.add_instruction(DECL);
  arr_decl->code =
    code_decl2tc(arr_type, to_symbol2t(new_snapshot_var).thename);
  arr_decl->location = location;
  arr_decl->location.comment("__ESBMC_old region snapshot declaration");

  expr2tc i_sym = declare_local_symbol(
    "__ESBMC_old_region_i_" + func_name + "_" + std::to_string(snap_idx),
    idx_type);

  goto_programt::targett i_decl = wrapper.add_instruction(DECL);
  i_decl->code = code_decl2tc(idx_type, to_symbol2t(i_sym).thename);
  i_decl->location = location;

  goto_programt::targett i_init = wrapper.add_instruction(ASSIGN);
  i_init->code = code_assign2tc(i_sym, gen_zero(idx_type));
  i_init->location = location;

  // i = 0; while (i < n_elems) { snap[i] = *(ptr + i); i = i + 1; }
  // Built as separate fragments with their own stable targets before
  // being appended, following goto_convertt::convert_for's pattern
  // for a forward goto whose target doesn't exist yet.
  goto_programt tmp_exit;
  goto_programt::targett loop_exit = tmp_exit.add_instruction(SKIP);
  loop_exit->location = location;
  loop_exit->location.comment("__ESBMC_old region snapshot: loop exit");

  goto_programt tmp_head;
  goto_programt::targett loop_head = tmp_head.add_instruction(SKIP);
  loop_head->location = location;

  goto_programt tmp_body;
  goto_programt::targett cond_goto = tmp_body.add_instruction();
  cond_goto->make_goto(loop_exit);
  cond_goto->guard = not2tc(lessthan2tc(i_sym, n_elems));
  cond_goto->location = location;

  // original_expr->type's own subtype is the same unfollowed struct
  // reference elem_type was just resolved from -- build the pointer
  // arithmetic's type from the already-followed elem_type instead of
  // reusing it (#7057).
  expr2tc elem_addr = add2tc(pointer_type2tc(elem_type), original_expr, i_sym);
  expr2tc elem_val = dereference2tc(elem_type, elem_addr);
  expr2tc dest_elem = index2tc(elem_type, new_snapshot_var, i_sym);

  goto_programt::targett copy_inst = tmp_body.add_instruction(ASSIGN);
  copy_inst->code = code_assign2tc(dest_elem, elem_val);
  copy_inst->location = location;
  copy_inst->location.comment("__ESBMC_old region snapshot: capture element");

  goto_programt::targett incr_inst = tmp_body.add_instruction(ASSIGN);
  incr_inst->code = code_assign2tc(
    i_sym, add2tc(idx_type, i_sym, constant_int2tc(idx_type, BigInt(1))));
  incr_inst->location = location;

  goto_programt::targett back_goto = tmp_body.add_instruction();
  back_goto->make_goto(loop_head);
  back_goto->guard = gen_true_expr();
  back_goto->location = location;

  wrapper.destructive_append(tmp_head);
  wrapper.destructive_append(tmp_body);
  wrapper.destructive_append(tmp_exit);

  return new_snapshot_var;
}

void code_contractst::materialize_old_snapshots_at_wrapper(
  std::vector<code_contractst::old_snapshot_t> &old_snapshots,
  goto_programt &wrapper,
  const std::string &func_name,
  const locationt &location,
  const std::map<irep_idt, param_extentt> &param_extents) const
{
  // Generate snapshot assignments in the wrapper BEFORE calling the original
  // function We'll update old_snapshots to contain new wrapper snapshot
  // variables

  // Map to track: original_expr -> wrapper_snapshot_var
  // This ensures we only create ONE wrapper snapshot per unique expression.
  // Uses expr2tc semantic comparison (operator< / operator==) instead of
  // raw pointer addresses, so structurally equal expressions share a snapshot.
  std::map<expr2tc, expr2tc> expr_to_wrapper_snapshot;

  size_t unique_snapshot_count = 0;

  for (size_t i = 0; i < old_snapshots.size(); ++i)
  {
    expr2tc original_expr = old_snapshots[i].original_expr;
    expr2tc old_temp_var =
      old_snapshots[i].snapshot_var; // The temp var from function body

    expr2tc new_snapshot_var;

    // Check if we've already created a wrapper snapshot for this expression
    auto it = expr_to_wrapper_snapshot.find(original_expr);
    if (it != expr_to_wrapper_snapshot.end())
    {
      // Reuse existing wrapper snapshot
      new_snapshot_var = it->second;
      log_debug(
        "contracts",
        "Reusing wrapper snapshot for duplicate __ESBMC_old expression");
    }
    else
    {
      const size_t snap_idx = unique_snapshot_count++;

      if (old_snapshots[i].is_ptr_region)
      {
        // Wrapper mode: original_expr is always the callee's own parameter
        // symbol (never an array-decay expression, since this path never
        // substitutes a caller's actual argument), so param_extents' lookup
        // key and the extent's own validation both belong here, before
        // calling into the now mode-agnostic materializer (#7057).
        if (!is_symbol2t(original_expr))
        {
          log_error(
            "{}: __ESBMC_old(...[...]) region snapshot expected a bare "
            "pointer parameter symbol (#7057)",
            func_name);
          abort();
        }
        const irep_idt &ptr_thename = to_symbol2t(original_expr).thename;
        auto extent_it = param_extents.find(ptr_thename);
        // from_is_fresh, not just justified: justified is also true for the
        // one-element backing of a C++ `this`, which is real memory but not
        // an extent the contract itself stated (#7057).
        if (
          extent_it == param_extents.end() || !extent_it->second.from_is_fresh)
        {
          log_error(
            "{}: __ESBMC_old({}[...]) needs its pointer parameter's extent "
            "stated by an unconditional, direct __ESBMC_is_fresh({}, N); "
            "none found (#7057)",
            func_name,
            id2string(ptr_thename),
            id2string(ptr_thename));
          abort();
        }

        new_snapshot_var = materialize_ptr_region_old_snapshot(
          original_expr,
          old_snapshots[i].region_elem_type,
          wrapper,
          func_name,
          location,
          extent_it->second.bytes,
          snap_idx);
      }
      else
      {
        // Create a NEW snapshot variable for the wrapper
        new_snapshot_var = create_snapshot_variable(
          original_expr, func_name + "_wrapper", snap_idx);

        // Generate snapshot declaration
        goto_programt::targett decl_inst = wrapper.add_instruction(DECL);
        decl_inst->code = code_decl2tc(
          original_expr->type, to_symbol2t(new_snapshot_var).thename);
        decl_inst->location = location;
        decl_inst->location.comment("__ESBMC_old snapshot declaration");

        // Generate snapshot assignment: new_snapshot_var = original_expr
        goto_programt::targett assign_inst = wrapper.add_instruction(ASSIGN);
        assign_inst->code = code_assign2tc(new_snapshot_var, original_expr);
        assign_inst->location = location;
        assign_inst->location.comment("__ESBMC_old snapshot assignment");
      }

      // Remember this mapping
      expr_to_wrapper_snapshot[original_expr] = new_snapshot_var;
    }

    // Store both old and new variables in the snapshot structure
    // We'll keep the old temp var as original_expr for matching,
    // and new snapshot var as snapshot_var for replacement
    old_snapshots[i].original_expr = old_temp_var;    // What to find
    old_snapshots[i].snapshot_var = new_snapshot_var; // What to replace with
  }
}

std::vector<code_contractst::old_snapshot_t>
code_contractst::materialize_old_snapshots_at_callsite(
  const std::vector<code_contractst::old_snapshot_t> &old_snapshots,
  const symbolt &function_symbol,
  const goto_programt &function_body,
  const expr2tc &requires_clause,
  const std::vector<expr2tc> &actual_args,
  goto_programt &replacement,
  const locationt &call_location) const
{
  std::vector<old_snapshot_t> callsite_snapshots;

  const type2tc func_type = migrate_symbol_type(function_symbol);
  const code_type2t *params =
    is_code_type(func_type) ? &to_code_type(func_type) : nullptr;

  // For each old() in the original body, create a call-site snapshot:
  //   - Evaluate the original expression with actual arguments
  //   - Store it in a fresh snapshot variable before havoc
  //   - Remember mapping from the original temp variable to the snapshot
  for (size_t i = 0; i < old_snapshots.size(); ++i)
  {
    // raw_ptr_param keeps the callee's OWN parameter symbol (e.g. `r`), as
    // named in the callee's own __ESBMC_is_fresh(r, ...) clause -- needed
    // to look that clause up below, before the substitution two lines down
    // rebinds it to whatever the caller actually passed.
    expr2tc raw_ptr_param = old_snapshots[i].original_expr;
    expr2tc original_expr = old_snapshots[i].original_expr;
    expr2tc temp_var = old_snapshots[i].snapshot_var; // temp var from body

    // Apply the same parameter substitution used for requires/ensures
    if (params)
    {
      for (size_t j = 0; j < params->arguments.size() && j < actual_args.size();
           ++j)
      {
        irep_idt param_id = params->argument_names[j];
        expr2tc param_expr = symbol2tc(params->arguments[j], param_id);
        original_expr =
          replace_symbol_in_expr(original_expr, param_expr, actual_args[j]);
      }
    }

    expr2tc snapshot_var;

    if (old_snapshots[i].is_ptr_region)
    {
      // __ESBMC_old(ptr[j]), ptr a pointer parameter: no named object to
      // snapshot at the call site either, same as the
      // materialize_ptr_region_old_snapshot (wrapper/enforce-mode) case --
      // only N bytes reachable through the CALLER's actual argument, N
      // given by the callee's own __ESBMC_is_fresh(ptr, N) clause. That
      // clause is stated in terms of the callee's formal parameters, so
      // rebind it to the caller's actual arguments the same way
      // lower_is_fresh_in_requires rebinds the requires-clause copy of it a
      // few lines later in generate_replacement_at_call, then reuse the
      // now mode-agnostic copy-loop builder the enforce-mode path already
      // uses -- it only needs a target program to append to and the
      // already-resolved extent, neither of which is enforce-mode-specific
      // (#7057). Unlike wrapper mode, original_expr here is frequently NOT
      // a bare symbol -- a decayed array argument (`foo(x, ...)` for `int
      // x[N]`) substitutes to `address_of(index(x, 0))` -- so the lookup
      // below is keyed on raw_ptr_param (the callee's OWN, pre-substitution
      // parameter name, always a symbol) rather than original_expr itself.
      expr2tc extent_size;
      bool found = params && find_callsite_is_fresh_extent(
                               function_body,
                               raw_ptr_param,
                               requires_clause,
                               *params,
                               actual_args,
                               extent_size);
      if (!found)
      {
        log_error(
          "{}: __ESBMC_old({}[...]) needs its pointer parameter's extent "
          "stated by an unconditional, direct __ESBMC_is_fresh({}, N); "
          "none found (#7057)",
          id2string(function_symbol.name),
          is_symbol2t(raw_ptr_param)
            ? id2string(to_symbol2t(raw_ptr_param).thename)
            : "<non-symbol>",
          is_symbol2t(raw_ptr_param)
            ? id2string(to_symbol2t(raw_ptr_param).thename)
            : "<non-symbol>");
        abort();
      }

      snapshot_var = materialize_ptr_region_old_snapshot(
        original_expr,
        old_snapshots[i].region_elem_type,
        replacement,
        id2string(function_symbol.name) + "_call",
        call_location,
        extent_size,
        i);
    }
    else
    {
      // Create a NEW snapshot variable for the call site
      snapshot_var = create_snapshot_variable(
        original_expr, id2string(function_symbol.name) + "_call", i);

      // Generate snapshot declaration at call site
      goto_programt::targett decl_inst = replacement.add_instruction(DECL);
      decl_inst->code =
        code_decl2tc(original_expr->type, to_symbol2t(snapshot_var).thename);
      decl_inst->location = call_location;
      decl_inst->location.comment("__ESBMC_old call-site snapshot declaration");

      // Generate snapshot assignment: snapshot_var = original_expr
      goto_programt::targett assign_inst = replacement.add_instruction(ASSIGN);
      assign_inst->code = code_assign2tc(snapshot_var, original_expr);
      assign_inst->location = call_location;
      assign_inst->location.comment(
        "__ESBMC_old call-site snapshot assignment");
    }

    // Store mapping: temp var from original body -> call-site snapshot var.
    code_contractst::old_snapshot_t snap_entry;
    snap_entry.original_expr = temp_var;    // what to find in ensures
    snap_entry.snapshot_var = snapshot_var; // what to replace with
    // A region snapshot is an array: replace_old_in_expr must index it rather
    // than put it where the old pointer was, which leaves pointer arithmetic
    // on an array that the SMT encoding rejects (#7057).
    snap_entry.is_ptr_region = old_snapshots[i].is_ptr_region;
    snap_entry.region_elem_type = old_snapshots[i].region_elem_type;
    callsite_snapshots.push_back(snap_entry);
  }

  if (!callsite_snapshots.empty())
  {
    log_debug(
      "contracts",
      "materialize_old_snapshots_at_callsite: created {} __ESBMC_old call-site "
      "snapshot(s) for function {}",
      callsite_snapshots.size(),
      id2string(function_symbol.name));
  }

  return callsite_snapshots;
}

// ========== Type fixing for return value comparisons ==========

bool code_contractst::is_return_value_symbol(const symbol2t &sym) const
{
  std::string name = id2string(sym.thename);

  // Match various return value patterns:
  // - "return_value"
  // - "__ESBMC_return_value"
  // - "return_value$..." (with suffix)
  // - "tag-return_value$..." (with tag prefix)
  if (name == "return_value" || name == "__ESBMC_return_value")
    return true;

  if (name.contains("return_value"))
    return true;

  return false;
}

expr2tc code_contractst::remove_incorrect_casts(
  const expr2tc &expr,
  const expr2tc &ret_val) const
{
  if (is_nil_expr(expr) || is_nil_expr(ret_val))
    return expr;

  // Strip a chain of typecasts wrapping a return_value symbol.
  //
  // When __ESBMC_return_value is undeclared in C source, Clang assigns it the
  // implicit-int type.  An expression like (size_t)__ESBMC_return_value then
  // compiles to (size_t)(int)rv — two nested casts.  After the symbol is
  // replaced by the actual ret_val (e.g. void*), we need to remove ALL
  // intermediate casts whose type disagrees with ret_val's type, not just the
  // outermost one.
  if (is_typecast2t(expr))
  {
    // Peel off typecasts until we reach a non-cast expression.
    expr2tc inner = strip_typecasts(expr);

    // If the innermost expression is a return_value symbol, discard all casts.
    if (is_symbol2t(inner) && is_return_value_symbol(to_symbol2t(inner)))
    {
      const typecast2t &outermost = to_typecast2t(expr);
      if (!base_type_eq(outermost.type, ret_val->type, ns))
      {
        log_debug(
          "contracts",
          "Removing cast chain down to return_value symbol "
          "(outer cast type={}, ret_val type={})",
          get_type_id(*outermost.type),
          get_type_id(*ret_val->type));
        return inner;
      }
    }
  }

  return expr;
}

/// Helper: extract mutable pointers to side_1 and side_2 of any comparison
/// expression.  Returns false if the expression is not a comparison.
static bool
get_comparison_sides(expr2tc &expr, expr2tc *&side1, expr2tc *&side2)
{
  side1 = side2 = nullptr;
  if (is_lessthan2t(expr))
  {
    auto &r = to_lessthan2t(expr);
    side1 = &r.side_1;
    side2 = &r.side_2;
  }
  else if (is_lessthanequal2t(expr))
  {
    auto &r = to_lessthanequal2t(expr);
    side1 = &r.side_1;
    side2 = &r.side_2;
  }
  else if (is_greaterthan2t(expr))
  {
    auto &r = to_greaterthan2t(expr);
    side1 = &r.side_1;
    side2 = &r.side_2;
  }
  else if (is_greaterthanequal2t(expr))
  {
    auto &r = to_greaterthanequal2t(expr);
    side1 = &r.side_1;
    side2 = &r.side_2;
  }
  else if (is_equality2t(expr))
  {
    auto &r = to_equality2t(expr);
    side1 = &r.side_1;
    side2 = &r.side_2;
  }
  else if (is_notequal2t(expr))
  {
    auto &r = to_notequal2t(expr);
    side1 = &r.side_1;
    side2 = &r.side_2;
  }
  return side1 != nullptr;
}

expr2tc code_contractst::fix_comparison_types(
  const expr2tc &expr,
  const expr2tc &ret_val) const
{
  if (is_nil_expr(expr) || is_nil_expr(ret_val))
    return expr;

  // NON-RECURSIVE APPROACH: Use explicit stack-based traversal to avoid
  // infinite loops We only need to fix comparison expressions, so we traverse
  // the tree explicitly and only process comparison nodes and their direct
  // children

  // Step 1: Handle top-level comparison expressions
  if (is_comp_expr(expr))
  {
    expr2tc new_expr = expr->clone();

    // Get the two sides of the comparison
    expr2tc *side1 = nullptr;
    expr2tc *side2 = nullptr;
    get_comparison_sides(new_expr, side1, side2);

    if (side1 && side2)
    {
      // Step 1a: Remove incorrect casts on direct return_value symbols
      *side1 = remove_incorrect_casts(*side1, ret_val);
      *side2 = remove_incorrect_casts(*side2, ret_val);

      // Step 1b: Handle nested typecasts wrapping add/sub expressions
      // Example: (double)(old_snapshot + (signed int)return_value)
      // Only process one level: typecast -> add/sub -> operands
      for (expr2tc *side_ptr : {side1, side2})
      {
        if (is_typecast2t(*side_ptr))
        {
          const typecast2t &cast = to_typecast2t(*side_ptr);
          expr2tc inner = cast.from;

          // If inner is add/sub, fix its operands (one level only)
          if (is_add2t(inner))
          {
            const add2t &add = to_add2t(inner);
            expr2tc fixed_op1 = remove_incorrect_casts(add.side_1, ret_val);
            expr2tc fixed_op2 = remove_incorrect_casts(add.side_2, ret_val);

            // Only recreate if something changed
            if (fixed_op1 != add.side_1 || fixed_op2 != add.side_2)
            {
              // For floating-point types, use IEEE addition instead of regular
              // addition This matches how floating-point operations are
              // compiled in the actual code
              if (is_fractional_type(cast.type))
              {
                // Use IEEE floating-point addition with default rounding mode
                expr2tc rounding_mode =
                  symbol2tc(get_int32_type(), "c:@__ESBMC_rounding_mode");
                expr2tc new_add =
                  ieee_add2tc(cast.type, fixed_op1, fixed_op2, rounding_mode);
                *side_ptr = new_add; // No need for outer typecast, ieee_add
                                     // already has correct type
              }
              else
              {
                // For non-floating-point types, use regular addition
                type2tc add_type = inner->type;
                if (
                  fixed_op1->type == fixed_op2->type &&
                  fixed_op1->type == cast.type)
                {
                  add_type = cast.type;
                }
                expr2tc new_add = add2tc(add_type, fixed_op1, fixed_op2);
                *side_ptr = typecast2tc(cast.type, new_add);
              }
            }
          }
          else if (is_sub2t(inner))
          {
            const sub2t &sub = to_sub2t(inner);
            expr2tc fixed_op1 = remove_incorrect_casts(sub.side_1, ret_val);
            expr2tc fixed_op2 = remove_incorrect_casts(sub.side_2, ret_val);

            if (fixed_op1 != sub.side_1 || fixed_op2 != sub.side_2)
            {
              type2tc sub_type = inner->type;
              expr2tc new_sub = sub2tc(sub_type, fixed_op1, fixed_op2);
              *side_ptr = typecast2tc(cast.type, new_sub);
            }
          }
          else
          {
            // Simple typecast - fix inner expression
            expr2tc fixed = remove_incorrect_casts(inner, ret_val);
            if (fixed != inner)
            {
              *side_ptr = typecast2tc(cast.type, fixed);
            }
          }
        }
      }

      // Step 1c: Check if one side is return_value and fix type mismatches
      bool side1_is_retval =
        is_symbol2t(*side1) && is_return_value_symbol(to_symbol2t(*side1));
      bool side2_is_retval =
        is_symbol2t(*side2) && is_return_value_symbol(to_symbol2t(*side2));

      // Case 1: return_value compared with integer constant, but return_value
      // is pointer
      if (is_pointer_type(ret_val->type))
      {
        if (side1_is_retval && is_constant_int2t(*side2))
        {
          const constant_int2t &c = to_constant_int2t(*side2);
          if (c.value.is_zero())
          {
            *side2 = gen_zero(ret_val->type);
            log_debug(
              "contracts", "Fixed pointer comparison: replaced 0 with NULL");
          }
        }
        else if (side2_is_retval && is_constant_int2t(*side1))
        {
          const constant_int2t &c = to_constant_int2t(*side1);
          if (c.value.is_zero())
          {
            *side1 = gen_zero(ret_val->type);
            log_debug(
              "contracts", "Fixed pointer comparison: replaced 0 with NULL");
          }
        }
      }
      // Case 2: return_value is float/double, constant needs cast
      else if (is_fractional_type(ret_val->type))
      {
        if (side1_is_retval && is_constant_int2t(*side2))
        {
          *side2 = typecast2tc(ret_val->type, *side2);
          log_debug(
            "contracts",
            "Fixed fractional comparison: cast constant to {}",
            get_type_id(*ret_val->type));
        }
        else if (side2_is_retval && is_constant_int2t(*side1))
        {
          *side1 = typecast2tc(ret_val->type, *side1);
          log_debug(
            "contracts",
            "Fixed fractional comparison: cast constant to {}",
            get_type_id(*ret_val->type));
        }
      }
      // Cases 3 & 4: a comparison where one side is the return_value symbol.
      // Two SMT-level sort mismatches can survive Clang's typing once
      // get_decl_ref has corrected the symbol to the function's real return
      // type, both because the global __ESBMC_return_value is declared `int`:
      //
      //   * Bool vs BitVector (issue #4): `__ESBMC_return_value == (c > 0)`
      //     promotes the boolean operand to int. For a bool-returning function
      //     the symbol is bool, leaving one side Bool and the other
      //     (_ BitVec 32) — which Z3 rejects with "Sorts Bool and
      //     (_ BitVec 32) are incompatible" (and core-dumps).
      //
      //   * Integer width (issue #5312): an `int` return value compared with a
      //     wider integer operand after remove_incorrect_casts stripped the
      //     usual-arithmetic-conversion cast (mk_bvsgt requires equal widths).
      else if (side1_is_retval || side2_is_retval)
      {
        expr2tc *rv = side1_is_retval ? side1 : side2;
        expr2tc *other = side1_is_retval ? side2 : side1;

        auto is_int = [](const type2tc &t) {
          return is_signedbv_type(t) || is_unsignedbv_type(t);
        };

        if (is_bool_type((*rv)->type) != is_bool_type((*other)->type))
        {
          // Bool vs BitVector sort mismatch: promote the boolean side to the
          // other operand's type, matching C's usual arithmetic conversions
          // (a bool is widened to int, never the reverse). Casting the boolean
          // up is value-preserving ({0,1} fits any wider type); demoting the
          // other side to bool would collapse values >1 and silently satisfy
          // postconditions such as `__ESBMC_return_value == (x & 3)`.
          expr2tc *boolean = is_bool_type((*rv)->type) ? rv : other;
          expr2tc *wider = (boolean == rv) ? other : rv;
          *boolean = typecast2tc((*wider)->type, *boolean);
          log_debug(
            "contracts",
            "Fixed bool/bitvector comparison: promoted boolean operand to {}",
            get_type_id(*(*wider)->type));
        }
        else if (
          is_int((*rv)->type) && is_int((*other)->type) &&
          (*rv)->type->get_width() != (*other)->type->get_width())
        {
          // Integer width mismatch: widen the narrower side.
          if ((*rv)->type->get_width() < (*other)->type->get_width())
            *rv = typecast2tc((*other)->type, *rv);
          else
            *other = typecast2tc((*rv)->type, *other);
          log_debug(
            "contracts",
            "Fixed integer comparison: widened return_value comparison to "
            "matching width");
        }
      }
    }

    return new_expr;
  }

  // Step 2: Handle logical operators (AND, OR) and quantifiers that may
  // contain comparisons. Recurse into every operand so that nested logical
  // sub-expressions (e.g. and(or(equality(rv, 0), ...), equality(...))) are
  // fully processed.
  if (is_and2t(expr) || is_or2t(expr) || is_forall2t(expr) || is_exists2t(expr))
    return transform_operands_if_changed(
      expr, [this, &ret_val](const expr2tc &op) {
        return fix_comparison_types(op, ret_val);
      });

  // Step 3: For all other expressions, return unchanged
  // We don't recursively process arbitrary expression trees to avoid infinite
  // loops
  return expr;
}

expr2tc code_contractst::normalize_fp_add_in_ensures(const expr2tc &expr) const
{
  if (is_nil_expr(expr))
    return expr;

  // NON-RECURSIVE: Only process floating-point add2t expressions
  // Convert regular floating-point addition to IEEE_ADD to match implementation
  // semantics

  if (is_add2t(expr))
  {
    const add2t &add = to_add2t(expr);

    // Only convert if this is a floating-point type
    if (is_fractional_type(add.type))
    {
      // Use default rounding mode symbol (same as implementation)
      expr2tc rounding_mode =
        symbol2tc(get_int32_type(), "c:@__ESBMC_rounding_mode");

      // Convert to IEEE floating-point addition
      expr2tc new_expr =
        ieee_add2tc(add.type, add.side_1, add.side_2, rounding_mode);

      log_debug(
        "contracts",
        "Normalized floating-point addition to IEEE_ADD in ensures clause");

      return new_expr;
    }
  }

  // For non-add expressions or non-floating-point types, process operands
  // but only one level deep to avoid recursion issues
  if (is_and2t(expr) || is_or2t(expr))
    return transform_operands_if_changed(expr, [this](const expr2tc &op) {
      return normalize_fp_add_in_ensures(op);
    });

  // For comparison expressions, process both sides
  if (is_comp_expr(expr))
  {
    expr2tc new_expr = expr->clone();
    bool changed = false;
    expr2tc *s1 = nullptr;
    expr2tc *s2 = nullptr;
    if (get_comparison_sides(new_expr, s1, s2))
    {
      expr2tc norm1 = normalize_fp_add_in_ensures(*s1);
      expr2tc norm2 = normalize_fp_add_in_ensures(*s2);
      if (norm1 != *s1 || norm2 != *s2)
      {
        *s1 = norm1;
        *s2 = norm2;
        changed = true;
      }
    }
    return changed ? new_expr : expr;
  }

  // For typecast expressions, process the inner expression
  if (is_typecast2t(expr))
  {
    const typecast2t &cast = to_typecast2t(expr);
    expr2tc normalized = normalize_fp_add_in_ensures(cast.from);
    if (normalized != cast.from)
    {
      return typecast2tc(cast.type, normalized);
    }
  }

  // For all other expressions, return unchanged
  return expr;
}

// ========== Unified ensures guard normalization ==========

expr2tc code_contractst::normalize_ensures_guard_for_return_value(
  const expr2tc &ensures_clause,
  const expr2tc &ret_val) const
{
  if (is_nil_expr(ensures_clause))
    return ensures_clause;

  expr2tc ensures_guard = ensures_clause;

  // Step 1: Replace __ESBMC_return_value with actual ret_val symbol
  if (!is_nil_expr(ret_val))
  {
    ensures_guard = replace_return_value_in_expr(ensures_guard, ret_val);
  }

  // Step 2: Fix type mismatches in comparison expressions involving return
  // values This removes incorrect casts and adds correct casts for constants
  if (!is_nil_expr(ret_val))
  {
    ensures_guard = fix_comparison_types(ensures_guard, ret_val);
  }

  // Step 3: Normalize floating-point addition to use IEEE semantics (matching
  // implementation) This ensures contracts use IEEE_ADD instead of regular +
  // for floating-point operations
  ensures_guard = normalize_fp_add_in_ensures(ensures_guard);

  return ensures_guard;
}

bool code_contractst::has_contracts(const goto_programt &function_body) const
{
  // __ESBMC_assigns() lowers to an ASSERT marker, not an ASSUME, so the comment
  // scan below cannot see it. An empty frame condition is a whole contract on
  // its own: it states the function writes nothing outside its locals (#6555).
  if (has_empty_assigns_marker(function_body))
    return true;

  // Quick check: scan for contract markers without extracting full clauses
  forall_goto_program_instructions (it, function_body)
  {
    // Check ASSUME instructions for requires/ensures/assigns
    if (it->is_assume())
    {
      std::string comment = id2string(it->location.comment());
      if (
        comment == "contract::requires" || comment == "contract::ensures" ||
        comment == "contract::assigns")
      {
        return true;
      }
    }
    // Also detect assigns-only contracts: __ESBMC_assigns() generates an ASSIGN
    // instruction with a sideeffect of kind assigns_target. A function with
    // only __ESBMC_assigns (no requires/ensures) still has a contract.
    if (it->is_assign())
    {
      const code_assign2t &assign = to_code_assign2t(it->code);
      if (
        is_sideeffect2t(assign.source) &&
        to_sideeffect2t(assign.source).kind ==
          sideeffect2t::allockind::assigns_target)
      {
        return true;
      }
    }
  }
  return false;
}

/// Helper: check if a function name matches any pattern in to_replace.
/// Matching rules:
///   - "*" matches everything
///   - Otherwise, exact match against func_name or its unqualified tail
///     (the part after the last "@"), e.g. pattern "foo" matches "c:@F@foo"
static bool matches_replace_pattern(
  const std::string &func_name,
  const std::set<std::string> &to_replace)
{
  for (const auto &pattern : to_replace)
  {
    if (pattern == "*")
      return true;
    // Exact match on full qualified name (e.g. "c:@F@foo")
    if (func_name == pattern)
      return true;
    // Match unqualified name: extract the part after the last '@'
    // e.g. "c:@F@foo" → "foo", "c:@F@foo#" (C++ free func) → "foo"
    auto pos = func_name.rfind('@');
    if (pos != std::string::npos)
    {
      std::string tail = func_name.substr(pos + 1);
      // Strip trailing '#' used by C++ free function symbols
      if (!tail.empty() && tail.back() == '#')
        tail.pop_back();
      if (tail == pattern)
        return true;
    }
  }
  return false;
}

bool code_contractst::is_annotated_contract_function(
  const symbolt &func_sym) const
{
  // Check if function type has #annotated_contract attribute set
  // This is set in clang_c_convert.cpp when parsing
  // __attribute__((annotate("__ESBMC_contract")))
  return func_sym.get_type().get_bool("#annotated_contract");
}

std::string code_contractst::diagnose_contract_target(
  const std::string &function_name,
  bool for_replace)
{
  if (for_replace)
  {
    // Mirror replace_calls' selection below: a body-available function whose
    // goto key matches the pattern, carrying a contract or the annotation.
    bool any_match = false;
    forall_goto_functions (it, goto_functions)
    {
      if (!it->second.body_available)
        continue;
      if (!matches_replace_pattern(id2string(it->first), {function_name}))
        continue;
      any_match = true;
      symbolt *sym = context.find_symbol(it->first);
      if (
        has_contracts(it->second.body) ||
        (sym && is_annotated_contract_function(*sym)))
      {
        return unusable_contract_reason(it->first, it->second.body, true);
      }
    }
    return any_match ? "that function declares no contract clauses"
                     : "no function of that name has a body here";
  }

  // Mirror enforce_contracts' gates.
  if (is_compiler_generated(function_name))
    return "that name is compiler-generated";

  const symbolt *sym = find_function_symbol(function_name);
  if (sym == nullptr)
    return "no function of that name, or the name is ambiguous";

  auto it = goto_functions.function_map.find(sym->id);
  if (it == goto_functions.function_map.end() || !it->second.body_available)
    return "that function is declared but has no body here";

  if (!has_contracts(it->second.body) && !is_annotated_contract_function(*sym))
    return "that function declares no contract clauses";

  return unusable_contract_reason(sym->id, it->second.body, false);
}

goto_programt code_contractst::contract_as_body(
  const symbolt &function_symbol,
  const goto_programt &function_body)
{
  const type2tc type = migrate_symbol_type(function_symbol);
  const code_type2t &code_type = to_code_type(type);
  const std::vector<expr2tc> args = parameters_of(function_symbol);

  goto_programt body;
  auto add = [&](goto_program_instruction_typet kind, const expr2tc &code) {
    goto_programt::targett t = body.add_instruction(kind);
    t->code = code;
    t->location = function_symbol.location;
    return t;
  };

  expr2tc result;
  if (!is_empty_type(code_type.ret_type))
  {
    result = declare_local_symbol(
      "__ESBMC_contract_result$" + id2string(function_symbol.id),
      code_type.ret_type);
    add(DECL, code_decl2tc(code_type.ret_type, to_symbol2t(result).thename));
  }
  goto_programt::targett call = add(
    FUNCTION_CALL,
    code_function_call2tc(result, symbol2tc(type, function_symbol.id), args));
  if (!is_nil_expr(result))
    add(RETURN, code_return2tc(result));
  add(END_FUNCTION, expr2tc());

  generate_replacement_at_call(function_symbol, function_body, call, body);
  return body;
}

void code_contractst::replace_address_taken_bodies(
  const std::set<std::string> &replaceable,
  const symbolt *entry_function,
  std::set<irep_idt> &to_delete)
{
  for (const irep_idt &id : collect_address_taken(goto_functions, context))
  {
    if (
      !replaceable.count(id2string(id)) ||
      (entry_function != nullptr && id == entry_function->id))
      continue;

    goto_programt &body = goto_functions.function_map.at(id).body;
    goto_programt contract =
      contract_as_body(*find_function_symbol(id2string(id)), body);
    body.swap(contract);
    to_delete.erase(id);
  }
}

void code_contractst::replace_calls(
  const std::set<std::string> &to_replace,
  const symbolt *entry_function)
{
  // Build a map of function names to their symbols, bodies, and IDs for quick
  // lookup Key: function name (e.g., "increment") Value: (symbol pointer, body
  // pointer, function ID in goto_functions)
  std::map<std::string, std::tuple<symbolt *, goto_programt *, irep_idt>>
    function_map;

  // Collect all functions that might be called
  Forall_goto_functions (it, goto_functions)
  {
    if (!it->second.body_available)
      continue;

    symbolt *func_sym = find_function_symbol(id2string(it->first));
    if (func_sym != nullptr)
    {
      // Use the goto_functions key (it->first) as the map key, since that's
      // what get_symbol_name() returns in function calls
      std::string func_key = id2string(it->first);
      function_map[func_key] = {func_sym, &it->second.body, it->first};
      log_debug(
        "contracts",
        "Added function to map: {} (name: {}, id: {})",
        func_key,
        id2string(func_sym->name),
        id2string(it->first));
    }
  }

  // Collect all replaceable functions: those that match the replace pattern
  // AND have contracts (either explicit clauses or annotated).
  std::set<std::string> replaceable_funcs;
  for (const auto &kv : function_map)
  {
    const std::string &func_key = kv.first;
    symbolt *sym = std::get<0>(kv.second);
    goto_programt *body = std::get<1>(kv.second);
    if (!matches_replace_pattern(func_key, to_replace))
      continue;
    if (!has_contracts(*body) && !(sym && is_annotated_contract_function(*sym)))
      continue;
    replaceable_funcs.insert(func_key);
  }

  for (const auto &f : replaceable_funcs)
    log_debug("contracts", "  Replaceable: {}", f);

  log_status(
    "Replacing calls with contracts for {} function(s)",
    replaceable_funcs.size());

  // Track functions to delete after replacement
  std::set<irep_idt> functions_to_delete;

  // Replace ALL calls to replaceable functions, regardless of whether
  // the callee itself calls other replaceable functions.
  // This implements true hierarchical contract replacement:
  //   - Every call to a replaceable function is replaced with its contract
  //     (assert requires → havoc assigns → assume ensures)
  //   - The function definition is removed after replacement
  //   - The caller only sees the contract abstraction, not the function body
  Forall_goto_functions (it, goto_functions)
  {
    if (!it->second.body_available)
      continue;

    std::vector<goto_programt::targett> calls_to_replace;
    std::vector<std::tuple<symbolt *, goto_programt *, irep_idt>> function_info;

    Forall_goto_program_instructions (i_it, it->second.body)
    {
      if (i_it->is_function_call() && is_code_function_call2t(i_it->code))
      {
        const code_function_call2t &call = to_code_function_call2t(i_it->code);
        if (is_symbol2t(call.function))
        {
          const symbol2t &func_sym = to_symbol2t(call.function);
          std::string called_func = id2string(func_sym.get_symbol_name());

          // Skip compiler-generated functions
          if (is_compiler_generated(called_func))
            continue;

          // Replace calls to ALL replaceable functions
          if (!replaceable_funcs.contains(called_func))
            continue;

          auto map_it = function_map.find(called_func);
          if (map_it != function_map.end())
          {
            log_debug("contracts", "Found call to replace: {}", called_func);
            calls_to_replace.push_back(i_it);
            function_info.push_back(map_it->second);
            irep_idt func_id = std::get<2>(map_it->second);
            functions_to_delete.insert(func_id);
          }
        }
      }
    }

    // Replace calls
    log_debug(
      "contracts",
      "Found {} calls to replace in function {}",
      calls_to_replace.size(),
      id2string(it->first));
    for (size_t i = 0; i < calls_to_replace.size(); ++i)
    {
      log_debug(
        "contracts", "Replacing call {} of {}", i + 1, calls_to_replace.size());
      symbolt *func_sym = std::get<0>(function_info[i]);
      goto_programt *func_body = std::get<1>(function_info[i]);
      generate_replacement_at_call(
        *func_sym, *func_body, calls_to_replace[i], it->second.body);
    }
  }

  // A call through a pointer runs the body of its target, so that body becomes
  // the contract.
  replace_address_taken_bodies(
    replaceable_funcs, entry_function, functions_to_delete);

  // Delete all replaced function definitions
  for (const auto &func_id : functions_to_delete)
  {
    auto func_it = goto_functions.function_map.find(func_id);
    if (func_it != goto_functions.function_map.end())
    {
      goto_functions.function_map.erase(func_it);
      log_status("Removed function {} (replaced with contract)", func_id);
    }
    else
    {
      log_warning(
        "Function ID {} not found in function_map for deletion", func_id);
    }
  }

  goto_functions.update();
}

void code_contractst::remove_inactive_clauses()
{
  Forall_goto_functions (it, goto_functions)
    if (it->second.body_available)
      remove_clause_assumes(it->second.body, ns);
  goto_functions.update();
}

/// The __ESBMC_is_fresh call at \p it, or nullptr if it is not one.
static const code_function_call2t *
as_is_fresh_call(goto_programt::const_targett it)
{
  if (!it->is_function_call() || !is_code_function_call2t(it->code))
    return nullptr;

  const code_function_call2t &c = to_code_function_call2t(it->code);
  if (
    !is_symbol2t(c.function) ||
    !is_fresh_function(to_symbol2t(c.function).thename.as_string()) ||
    c.operands.size() < 2 || is_nil_expr(c.ret) || !is_symbol2t(c.ret))
    return nullptr;

  return &c;
}

/// Find the __ESBMC_is_fresh(ptr, size) call in \p function_body whose ptr
/// operand (after stripping the frontend's void* typecast) is the bare
/// parameter symbol \p target_param AND which \p requires_clause asserts
/// unconditionally (the same test lower_is_fresh_in_requires applies via
/// asserted_unconditionally, a few lines later in generate_replacement_at_
/// call, for the identical reason: a guarded is_fresh states nothing on the
/// branch that does not take it, so treating it as a hard extent there would
/// be wrong regardless of who reads it). \p requires_clause is the same
/// already-parameter-substituted requires_clause generate_replacement_at_
/// call already has in hand at the call site (substitution never touches
/// an is_fresh temp, only formals, so this is safe to reuse without a
/// fresh un-substituted copy). On a match, returns its size operand with
/// the callee's formal \p params rebound to \p actual_args -- the
/// identical rebinding lower_is_fresh_in_requires applies -- needed here to
/// build a call-site-visible extent for a __ESBMC_old(ptr[j]) region
/// snapshot under --replace-call-with-contract (#7057).
///
/// Returns false, \p out_size untouched, if no qualifying is_fresh call is
/// found (e.g. the only one present is conditional, or the pointer is an
/// indirect lvalue rather than a bare parameter -- both already unsupported
/// by the enforce-mode counterpart, materialize_ptr_region_old_snapshot,
/// for the same reason). Hard-errors if MORE than one qualifying is_fresh
/// call names the same pointer: silently picking one would materialise
/// whichever extent happened to be scanned first, which is exactly the
/// wrong-extent defect this function exists to rule out, not just move
/// elsewhere.
bool code_contractst::find_callsite_is_fresh_extent(
  const goto_programt &function_body,
  const expr2tc &target_param,
  const expr2tc &requires_clause,
  const code_type2t &params,
  const std::vector<expr2tc> &actual_args,
  expr2tc &out_size) const
{
  if (!is_symbol2t(target_param))
    return false;
  const irep_idt &target_name = to_symbol2t(target_param).thename;

  std::vector<expr2tc> matches;
  forall_goto_program_instructions (it, function_body)
  {
    const code_function_call2t *call = as_is_fresh_call(it);
    if (!call)
      continue;

    expr2tc ptr = strip_typecasts(call->operands[0]);

    if (!is_symbol2t(ptr) || to_symbol2t(ptr).thename != target_name)
      continue;

    if (!asserted_unconditionally(
          requires_clause, to_symbol2t(call->ret).thename))
      continue;

    // Only formal parameters are substituted: they are the only names in
    // size that vary per call and need closing over the caller's actuals.
    // Anything else the size expression names (a global, a named constant)
    // is deliberately left as-is -- it is not scoped to the callee, so it
    // resolves identically at the call site without rewriting, the same way
    // it already resolves inside the callee's own is_fresh clause. See
    // github_4219_old_in_forall_array_param_replace_mode_global_extent for
    // this in practice.
    expr2tc size = call->operands[1];
    for (size_t i = 0; i < params.arguments.size() && i < actual_args.size();
         ++i)
    {
      expr2tc param_expr =
        symbol2tc(params.arguments[i], params.argument_names[i]);
      size = replace_symbol_in_expr(size, param_expr, actual_args[i]);
    }
    // A repeated, identically-resolved is_fresh(r, N) clause (redundant but
    // not conflicting) should not trip the ambiguity check below -- only
    // genuinely differing extents make the choice of which one to use
    // undefined.
    if (std::find(matches.begin(), matches.end(), size) == matches.end())
      matches.push_back(size);
  }

  if (matches.empty())
    return false;

  if (matches.size() > 1)
  {
    log_error(
      "__ESBMC_old({}[...]) region snapshot's extent is ambiguous: {} "
      "unconditional __ESBMC_is_fresh({}, N) clauses name this pointer "
      "with different extents; state it once (#7057)",
      id2string(target_name),
      matches.size(),
      id2string(target_name));
    abort();
  }

  out_size = matches.front();
  return true;
}

/// The position of the parameter \p ptr names, or params.arguments.size() if
/// it names none. Recorded before rebinding to actual arguments, which makes
/// two formals bound to one actual indistinguishable from one formal named
/// twice.
static size_t fresh_param_index(const expr2tc &ptr, const code_type2t &params)
{
  if (!is_symbol2t(ptr))
    return params.arguments.size();

  for (size_t i = 0; i < params.arguments.size(); ++i)
    if (params.argument_names[i] == to_symbol2t(ptr).thename)
      return i;

  return params.arguments.size();
}

/// \brief The separations a caller must discharge for the fresh parameters.
///
/// __ESBMC_is_fresh(p, n) says p addresses a *fresh* object, so it is separate
/// from everything else the caller can reach, not merely from the other
/// is_fresh parameters. The enforce harness grants exactly that, by backing p
/// on its own and excluding it from the aliasing introduced for #6551, so
/// every one of those separations has to be discharged at the call. Otherwise
/// a caller passes one object twice, the assumed ensures becomes
/// self-contradictory, and everything after the call is discharged vacuously
/// (the first case in #6542).
/// Static-lifetime objects the contract's clauses name, as addresses. A fresh
/// pointer is separate from everything the caller can reach, so it is separate
/// from these too, and only the ones the contract mentions are worth asserting.
static void collect_clause_globals(
  const expr2tc &e,
  const namespacet &ns,
  std::vector<expr2tc> &out)
{
  if (is_nil_expr(e))
    return;

  if (is_symbol2t(e))
  {
    const symbolt *sym = ns.lookup(to_symbol2t(e).thename);
    if (sym && sym->static_lifetime && !is_code_type(e->type))
    {
      expr2tc addr = address_of2tc(pointer_type2tc(e->type), e);
      if (
        std::find(out.begin(), out.end(), addr) == out.end() &&
        !is_pointer_type(e->type))
        out.push_back(addr);
    }
    return;
  }

  e->foreach_operand(
    [&ns, &out](const expr2tc &op) { collect_clause_globals(op, ns, out); });
}

/// Whether [a, a+na) and [b, b+nb) share no byte, for two pointers into one
/// object. Both extents fit the object, as the lowered is_fresh asserts, so the
/// comparison is made without an addition that could wrap.
static expr2tc byte_ranges_disjoint(
  const expr2tc &a,
  const expr2tc &na,
  const expr2tc &b,
  const expr2tc &nb)
{
  auto offset = [](const expr2tc &p) {
    return typecast2tc(
      size_type2(),
      pointer_offset2tc(get_int_type(config.ansi_c.address_width), p));
  };
  auto ends_before =
    [&](const expr2tc &x, const expr2tc &nx, const expr2tc &y) {
      return and2tc(
        lessthanequal2tc(offset(x), offset(y)),
        lessthanequal2tc(
          typecast2tc(size_type2(), nx),
          sub2tc(size_type2(), offset(y), offset(x))));
    };
  return or2tc(ends_before(a, na, b), ends_before(b, nb, a));
}

static std::vector<expr2tc> is_fresh_separations(
  const code_type2t &params,
  const std::vector<expr2tc> &actual_args,
  const std::map<size_t, expr2tc> &fresh_params,
  const std::vector<expr2tc> &fresh_others,
  const std::vector<expr2tc> &clause_globals,
  const std::vector<expr2tc> &relief)
{
  std::vector<expr2tc> obligations;

  // Every fresh pointer is separate from each global the contract names.
  auto separate_from_globals = [&](const expr2tc &fresh) {
    for (const expr2tc &g : clause_globals)
      obligations.push_back(not2tc(same_object2tc(fresh, g)));
  };

  // Fresh lvalues that are not parameters: a global, `s->p`, `*out`. They owe
  // the same separation, against every pointer argument and against each
  // other, but have no position to key on.
  for (size_t a = 0; a < fresh_others.size(); ++a)
  {
    for (size_t j = 0; j < params.arguments.size() && j < actual_args.size();
         ++j)
      if (is_pointer_type(params.arguments[j]))
        obligations.push_back(
          not2tc(same_object2tc(fresh_others[a], actual_args[j])));

    for (size_t b = a + 1; b < fresh_others.size(); ++b)
      obligations.push_back(
        not2tc(same_object2tc(fresh_others[a], fresh_others[b])));

    separate_from_globals(fresh_others[a]);
  }

  for (const auto &[i, size] : fresh_params)
  {
    if (i >= actual_args.size())
      continue;

    for (size_t j = 0; j < params.arguments.size() && j < actual_args.size();
         ++j)
    {
      if (j == i || !is_pointer_type(params.arguments[j]))
        continue;
      // Emit each unordered pair once when both ends are fresh.
      if (fresh_params.contains(j) && j < i)
        continue;

      expr2tc separate = not2tc(same_object2tc(actual_args[i], actual_args[j]));
      // Two fresh extents within one object, such as two rows of an array,
      // are as separate as the harness's two objects.
      if (fresh_params.contains(j))
        separate = or2tc(
          separate,
          byte_ranges_disjoint(
            actual_args[i], size, actual_args[j], fresh_params.at(j)));
      // A parameter that is fresh only under a condition owes the separation
      // only where the clause needs that freshness (#12148).
      obligations.push_back(or2tc(relief[j], separate));
    }

    separate_from_globals(actual_args[i]);
  }

  return obligations;
}

/// \brief Lower __ESBMC_is_fresh in a requires clause for a replace site.
///
/// On the assume/enforce side is_fresh is realised by allocation; here the
/// precondition is checked against the caller's argument, so the raw intrinsic
/// -- whose return-value temp is never defined in the caller -- would be
/// asserted against an undefined value and pass vacuously (#6380).
///
/// \param separation Output: obligations the caller must discharge.
/// \return The requires clause with is_fresh temps rewritten.
expr2tc code_contractst::lower_is_fresh_in_requires(
  const symbolt &function_symbol,
  const goto_programt &function_body,
  const std::vector<expr2tc> &actual_args,
  expr2tc requires_clause,
  std::vector<expr2tc> &separation)
{
  const type2tc func_type = migrate_symbol_type(function_symbol);
  if (is_nil_expr(requires_clause) || !is_code_type(func_type))
    return requires_clause;

  const code_type2t &params = to_code_type(func_type);

  std::map<size_t, expr2tc> fresh_params;
  std::vector<expr2tc> fresh_others;
  std::vector<is_fresh_mapping_t> req_is_fresh;
  // Temps of the is_fresh calls on a parameter that the clause asks for only
  // under a condition, keyed by that parameter.
  std::map<size_t, std::vector<expr2tc>> conditional_temps;
  const expr2tc original_clause = requires_clause;

  forall_goto_program_instructions (it, function_body)
  {
    const code_function_call2t *call = as_is_fresh_call(it);
    if (!call)
      continue;

    // Recover the guarded pointer, stripping the void* cast the frontend
    // inserts, then rebind the callee's formal parameter to the actual
    // argument passed at this call site.
    expr2tc ptr = strip_typecasts(call->operands[0]);

    const size_t fresh_param = fresh_param_index(ptr, params);

    // The extent is rebound alongside the pointer: __ESBMC_is_fresh(b, n) with
    // n a parameter has to mean the caller's n, not the callee's symbol.
    expr2tc size = call->operands[1];
    for (size_t i = 0; i < params.arguments.size() && i < actual_args.size();
         ++i)
    {
      expr2tc param_expr =
        symbol2tc(params.arguments[i], params.argument_names[i]);
      ptr = replace_symbol_in_expr(ptr, param_expr, actual_args[i]);
      size = replace_symbol_in_expr(size, param_expr, actual_args[i]);
    }
    if (!is_pointer_type(ptr->type))
      continue;

    // The separation obligation is only owed when the requires clause asserts
    // this is_fresh unconditionally. That test also excludes an ensures-side
    // is_fresh, which describes what the callee produces and asks nothing of
    // the caller. It is made here, while the clause still mentions the temp:
    // the positional test the enforce side uses reads the untransformed body,
    // and by this point the clause assumes have been rewritten.
    if (
      asserted_unconditionally(requires_clause, to_symbol2t(call->ret).thename))
    {
      if (fresh_param != params.arguments.size())
        fresh_params.emplace(fresh_param, size);
      else
        // A global, `s->p`, `*out`: the enforce harness allocates that lvalue
        // on its own just as it does a bare parameter, so the separation has
        // to be discharged here too. Keyed on the rebound expression rather
        // than a parameter position, which these have none of.
        fresh_others.push_back(ptr);
    }
    else if (
      fresh_param != params.arguments.size() &&
      mentions_symbol(requires_clause, to_symbol2t(call->ret).thename))
      conditional_temps[fresh_param].push_back(call->ret);

    // valid_object() takes a pointer operand (cf. the canonical
    // valid_object2tc(address_of(obj)) in dereference.cpp), so pass the
    // argument pointer directly -- do not dereference it, which would both
    // add a spurious bounds check and (through the frontend's void* cast)
    // build an ill-typed array-select.
    is_fresh_mapping_t m;
    m.temp_var_name = to_symbol2t(call->ret).thename;
    m.ptr_expr = ptr;
    m.size_expr = size;
    req_is_fresh.push_back(m);
  }

  if (!req_is_fresh.empty())
    requires_clause = replace_is_fresh_temps(
      requires_clause, req_is_fresh, /*require_dynamic=*/false);

  std::vector<expr2tc> clause_globals;
  collect_clause_globals(requires_clause, ns, clause_globals);
  collect_clause_globals(
    extract_ensures_from_body(function_body), ns, clause_globals);

  // Where the clause holds without a conditionally fresh parameter being fresh,
  // that parameter may alias the others.
  std::vector<expr2tc> relief(params.arguments.size(), gen_false_expr());
  for (const auto &[param, temps] : conditional_temps)
  {
    expr2tc without = original_clause;
    for (const expr2tc &temp : temps)
      without = replace_symbol_in_expr(without, temp, gen_zero(temp->type));
    relief[param] = replace_is_fresh_temps(without, req_is_fresh, false);
  }

  separation = is_fresh_separations(
    params, actual_args, fresh_params, fresh_others, clause_globals, relief);
  return requires_clause;
}

// An array frame target reached through a pointer cannot be assigned in one go:
// dereference refuses to build an array-typed lvalue (dereference.cpp:1103).
// Write the elements instead -- same post-state, more instructions. Returns
// whether the target was of that shape and so is now dealt with.
static bool havoc_pointed_to_array(
  const expr2tc &target,
  const locationt &call_location,
  goto_programt &replacement)
{
  if (!is_array_type(target->type) || !reaches_through_pointer(target))
    return false;

  const array_type2t &at = to_array_type(target->type);
  if (
    !is_constant_int2t(at.array_size) ||
    to_constant_int2t(at.array_size).value <= 0)
  {
    // A VLA's extent is symbolic and a flexible array member's is 0, so there
    // is no element count to write out. Havoc the whole object the array lives
    // in instead: it may also havoc the struct's other fields, but the caller
    // never keeps a value the callee may have overwritten.
    const expr2tc first = index2tc(at.subtype, target, gen_ulong(0));
    goto_programt::targett t = replacement.add_instruction(FUNCTION_CALL);
    t->code = code_function_call2tc(
      expr2tc(),
      havoc_object_function(),
      std::vector<expr2tc>{typecast2tc(
        pointer_type2tc(get_empty_type()), address_of2tc(at.subtype, first))});
    t->location = call_location;
    t->location.comment("contract havoc assigns");
    return true;
  }

  const BigInt &n = to_constant_int2t(at.array_size).value;
  for (BigInt k = 0; k < n; k += 1)
  {
    expr2tc elem =
      index2tc(at.subtype, target, constant_int2tc(at.array_size->type, k));
    goto_programt::targett e = replacement.add_instruction(ASSIGN);
    e->code = code_assign2tc(elem, gen_nondet(at.subtype));
    e->location = call_location;
    e->location.comment("contract havoc assigns");
  }
  log_debug(
    "contracts",
    "Havoc'd {} elements of a pointed-to array assigns target",
    integer2string(n));
  return true;
}

// The value the removed body would have returned: a fresh unconstrained one,
// which is what `__ESBMC_return_value` is rewritten to.
//
// The caller's own lvalue cannot play that part. The ensures is instantiated
// with the caller's argument expressions, so for `r = f(r)` it would carry `r`
// on both sides and the ASSUME would read `r == r + 1` -- `assume false`, the
// path dies, and a reachable assertion after the call goes unreported (#7009).
// Naming the result separately keeps the arguments at their pre-call values
// for as long as the clause speaks about them; the caller's place is written
// once, after (§4.b).
//
// A discarded result still needs one. The ensures is assumed either way, and
// with nothing to rewrite `__ESBMC_return_value` to it was assumed over a
// symbol no instruction defines.
expr2tc code_contractst::declare_call_result(
  const symbolt &function_symbol,
  const expr2tc &ret_val,
  const locationt &call_location,
  goto_programt &replacement) const
{
  type2tc result_type;
  if (!is_nil_expr(ret_val))
    result_type = ret_val->type;
  else if (
    const type2tc func_type = migrate_symbol_type(function_symbol);
    is_code_type(func_type))
    result_type = to_code_type(func_type).ret_type;

  // A void function returns nothing for a clause to name.
  if (is_nil_type(result_type) || is_empty_type(result_type))
    return expr2tc();

  // Unlike the three havoc sites, this one does not skip a pointer under
  // --add-symex-value-sets. They leave existing state alone; this one is the
  // result's only definition, and omitting it puts the ensures back over the
  // caller's stale value. A pointer result therefore carries no value set; a
  // write through it reaches an object only when an ensures pins the result to
  // it (github_7009_pointer_result).
  static size_t counter = 0;
  expr2tc result = declare_local_symbol(
    "__ESBMC_return_value$" + std::to_string(counter++), result_type);

  goto_programt::targett decl = replacement.add_instruction(DECL);
  decl->code = code_decl2tc(result_type, to_symbol2t(result).thename);
  decl->location = call_location;
  decl->location.comment("contract call result declaration");

  goto_programt::targett assign = replacement.add_instruction(ASSIGN);
  assign->code = code_assign2tc(result, gen_nondet(result_type));
  assign->location = call_location;
  assign->location.comment("contract call result");

  return result;
}

// The caller's place takes the result only once the ensures has been assumed:
// until then the arguments the clause was instantiated with must still hold
// their pre-call values, and one of them can be that very place.
static void write_back_call_result(
  const expr2tc &ret_val,
  const expr2tc &call_result,
  const locationt &call_location,
  goto_programt &replacement)
{
  if (is_nil_expr(ret_val) || is_nil_expr(call_result))
    return;

  goto_programt::targett t = replacement.add_instruction(ASSIGN);
  t->code = code_assign2tc(ret_val, call_result);
  t->location = call_location;
  t->location.comment("contract call result written back");
}

void code_contractst::drop_unread_region_snapshots(
  std::vector<old_snapshot_t> &snapshots,
  const expr2tc &ensures_clause)
{
  std::erase_if(snapshots, [&ensures_clause](const old_snapshot_t &s) {
    return s.is_ptr_region &&
           !mentions_symbol(
             ensures_clause, to_symbol2t(s.snapshot_var).thename);
  });
}

void code_contractst::generate_replacement_at_call(
  const symbolt &function_symbol,
  const goto_programt &function_body,
  goto_programt::targett call_instruction,
  goto_programt &caller_body)
{
  // Extract contracts from function body (similar to enforce_contracts)
  expr2tc requires_clause = extract_requires_from_body(function_body);
  expr2tc ensures_clause = extract_ensures_from_body(function_body);
  std::vector<expr2tc> assigns_target_exprs =
    extract_assigns_from_body(function_body);

  // Resolve __ESBMC_frame_size to the replaced callee's real frame bits, so a
  // clause scales depth by the same per-frame amount the enforce side charges.
  {
    BigInt frame_bits = callee_frame_bits(function_body, ns);
    requires_clause = substitute_frame_size(requires_clause, frame_bits);
    ensures_clause = substitute_frame_size(ensures_clause, frame_bits);
  }

  // Debug: log extracted clauses
  log_debug(
    "contracts",
    "generate_replacement_at_call: extracted requires clause (nil={})",
    is_nil_expr(requires_clause));
  log_debug(
    "contracts",
    "generate_replacement_at_call: extracted ensures clause (nil={})",
    is_nil_expr(ensures_clause));
  log_debug(
    "contracts",
    "generate_replacement_at_call: extracted {} assigns target expressions",
    assigns_target_exprs.size());

  goto_programt replacement;
  locationt call_location = call_instruction->location;

  // Extract return value and arguments from call instruction
  expr2tc ret_val;
  std::vector<expr2tc> actual_args;
  if (is_code_function_call2t(call_instruction->code))
  {
    const code_function_call2t &call =
      to_code_function_call2t(call_instruction->code);
    ret_val = call.ret;
    actual_args = call.operands;
  }

  // Replace function parameters with actual arguments in contract clauses
  const type2tc func_type = migrate_symbol_type(function_symbol);
  if (is_code_type(func_type))
  {
    const code_type2t &code_type = to_code_type(func_type);

    // Build parameter-to-argument mapping
    for (size_t i = 0; i < code_type.arguments.size() && i < actual_args.size();
         ++i)
    {
      irep_idt param_id = code_type.argument_names[i];
      expr2tc param_expr = symbol2tc(code_type.arguments[i], param_id);
      // Replace parameter symbol with actual argument in requires/ensures
      requires_clause =
        replace_symbol_in_expr(requires_clause, param_expr, actual_args[i]);
      ensures_clause =
        replace_symbol_in_expr(ensures_clause, param_expr, actual_args[i]);

      // Debug: log parameter replacement
      log_debug(
        "contracts",
        "Parameter replacement: {} (arg nil={})",
        id2string(param_id),
        is_nil_expr(actual_args[i]));
    }
  }

  // Debug: log clauses after parameter replacement
  log_debug(
    "contracts",
    "After parameter replacement: requires nil={}, ensures nil={}, function={}",
    is_nil_expr(requires_clause),
    is_nil_expr(ensures_clause),
    id2string(function_symbol.name));

  // 1.b Create call-site snapshots for __ESBMC_old() expressions (if any)
  // This mirrors the snapshot creation in generate_checking_wrapper, but
  // moves the snapshots to the call site instead of a wrapper function.
  std::vector<old_snapshot_t> body_snapshots =
    collect_old_snapshots_from_body(function_body);
  drop_unread_region_snapshots(body_snapshots, ensures_clause);
  std::vector<old_snapshot_t> callsite_snapshots =
    materialize_old_snapshots_at_callsite(
      body_snapshots,
      function_symbol,
      function_body,
      requires_clause,
      actual_args,
      replacement,
      call_location);

  // Lambda function to add contract clause instruction (ASSERT or ASSUME)
  // Used for both requires (ASSERT) and ensures (ASSUME) clauses
  auto add_contract_clause = [&replacement, &call_location](
                               const expr2tc &clause,
                               const goto_program_instruction_typet inst_type,
                               const std::string &comment,
                               const std::string &property) {
    if (!should_add_clause_instruction(clause, inst_type))
      return;

    goto_programt::targett t = replacement.add_instruction(inst_type);
    t->guard = clause;
    t->location = call_location;
    t->location.comment(comment);
    t->location.property(property);
  };

  // 1. Assert requires clause (check precondition at call site)
  //
  // Lower any __ESBMC_is_fresh(p, n) in the requires clause to a concrete,
  // dischargeable predicate before asserting it. On the assume/enforce side
  // is_fresh is realised by allocation (section 0 of
  // generate_checking_wrapper); here the precondition is *checked* against the
  // caller's argument, so the raw is_fresh() intrinsic -- whose return-value
  // temp is never defined in the caller -- would be asserted against an
  // undefined value and fail vacuously
  // (#6380). We build the temp -> pointer mapping from the *actual* argument at
  // this call site (with its real pointee type, so we never dereference through
  // the frontend's void* cast), then replace_is_fresh_temps rewrites the temp
  // to valid_object() on the pointed-to object.
  {
    std::vector<expr2tc> separation;
    requires_clause = lower_is_fresh_in_requires(
      function_symbol, function_body, actual_args, requires_clause, separation);

    for (const expr2tc &obligation : separation)
      add_contract_clause(
        obligation,
        ASSERT,
        "contract requires: __ESBMC_is_fresh argument must not alias another "
        "pointer argument",
        "contract requires");
  }
  add_contract_clause(
    requires_clause, ASSERT, "contract requires", "contract requires");
  emit_clause_functions(
    function_body,
    "contract::requires",
    actual_args,
    expr2tc(),
    ASSERT,
    call_location,
    replacement);

  // 2. Havoc all potentially modified locations
  // In replace_calls mode, we must havoc everything the function might modify,
  // otherwise the effects cannot propagate from the removed function body.

  bool has_empty_assigns =
    has_empty_assigns_marker(function_body) ||
    function_symbol.get_type().get_bool("#writes_nothing");

  if (!assigns_target_exprs.empty())
  {
    // 2.1. Precise havoc: Only havoc expressions in assigns clause
    // This implements the key feature for eliminating false counterexamples
    // Now assigns targets are expression trees that need parameter substitution
    for (const expr2tc &target_expr : assigns_target_exprs)
    {
      bool target_is_pointer_param = false;
      expr2tc instantiated_target = instantiate_assigns_target(
        target_expr, function_symbol, actual_args, target_is_pointer_param);

      // `&x` names the place already, and havoc_place resolves it to x.
      // Following the pointer as well would write through x rather than to it,
      // which for an `int **pp` argument means havocking `*x` -- a dereference
      // of whatever the caller's pointer happens to hold.
      const bool names_place_directly = is_address_of2t(instantiated_target);
      instantiated_target = havoc_place(instantiated_target);

      if (target_is_pointer_param && !names_place_directly)
      {
        instantiated_target =
          havoc_pointees(instantiated_target, ns, call_location, replacement);
        if (is_nil_expr(instantiated_target))
          continue;
      }

      // Skip pointer havoc in value-set mode (consistent with loop invariant).
      // Tested on the place actually written, after widening and after
      // following a pointer parameter: the skip is about assigning a pointer,
      // not about writing through one, and a target the contract named should
      // not vanish because it was reached through a pointer variable.
      if (
        config.options.get_bool_option("add-symex-value-sets") &&
        is_pointer_type(instantiated_target))
        continue;

      if (
        havoc_pointed_to_array(instantiated_target, call_location, replacement))
        continue;

      // One nondet of the target's own type, arrays included. ARRAY_OF ties
      // every element to a single nondet, so a callee that leaves its elements
      // holding different values has no post-state the havoc can express and
      // the ensures ASSUME kills the path (#7010). This is what the loop
      // invariant havoc has always done.
      expr2tc rhs = gen_nondet(instantiated_target->type);

      goto_programt::targett t = replacement.add_instruction(ASSIGN);
      t->code = code_assign2tc(instantiated_target, rhs);
      t->location = call_location;
      t->location.comment("contract havoc assigns");

      log_debug("contracts", "Havoc'd assigns target expression");
    }

    log_debug(
      "contracts",
      "Precise havoc: havoc'd {} expressions from assigns clause",
      assigns_target_exprs.size());
  }
  else if (has_empty_assigns)
  {
    // 2.2. Explicit empty assigns: __ESBMC_assigns(0) was used
    // This means the function is pure (no side effects), so don't havoc
    // anything
    log_debug(
      "contracts",
      "Empty assigns: function is pure (no side effects), no havoc");
  }
  else
  {
    // 2.3. Conservative havoc: No assigns clause, so havoc all globals
    // This is the old behavior - safe but may introduce false positives
    havoc_static_globals(replacement, call_location);
    // Neither this nor 2.4 covers a write through a void pointer, or one passed
    // as an integer or in a struct.
    config.ansi_c.has_hidden_writes = true;

    log_debug(
      "contracts",
      "Conservative havoc: no assigns clause, havoc'd all static globals");
  }

  // 2.4. Havoc memory locations reachable through pointer parameters.
  // When there is no assigns clause (or no empty-assigns marker), we cannot
  // know which locations the function modifies.  Conservatively havoc every
  // non-void, non-function pointer parameter so that the ensures ASSUME does
  // not create a spurious contradiction with the pre-call value.
  //
  // Example:  void increment(int *p) ensures(*p == old(*p)+1)
  //   call site:  int x = 41;  increment(&x);
  // Without this havoc the ASSUME would be  ASSUME(41 == 41+1 = 42), i.e.
  // FALSE, making all subsequent assertions vacuously VERIFICATION SUCCESSFUL.
  if (!has_empty_assigns && is_code_type(func_type))
  {
    const code_type2t &code_type = to_code_type(func_type);

    for (size_t i = 0; i < code_type.arguments.size() && i < actual_args.size();
         ++i)
    {
      const type2tc &param_type = code_type.arguments[i];

      // Only handle pointer-typed parameters
      if (!is_pointer_type(param_type))
        continue;

      const pointer_type2t &ptr_type = to_pointer_type(param_type);
      // Resolve a struct/union "tag" pointee (symbol_type2t) to its concrete
      // type. A pointer to a named struct migrates with an unresolved symbol
      // subtype; leaving it unresolved makes the dereference2tc / gen_nondet
      // below propagate a symbol type all the way to SMT sort conversion, which
      // aborts with "Unexpected type ID symbol reached SMT conversion" (#6356).
      // The other pointer-havoc paths already apply this ns.follow() step; this
      // one was missing it. ns.follow() is a no-op for non-symbol types.
      type2tc pointee_type = ns.follow(ptr_type.subtype);

      if (skip_pointee_havoc(pointee_type))
        continue;

      // If precise assigns clause was provided it already handled this arg
      if (!assigns_target_exprs.empty())
        continue;

      // The callee may write anywhere in the object the argument points
      // into, not only at the element it names: f(a) may write a[1]. Havoc
      // every object the argument may point to, without the write checks of
      // the checked form, since a contract without assigns makes no claim
      // that the callee writes at all.
      goto_programt::targett t = replacement.add_instruction(FUNCTION_CALL);
      t->code = code_function_call2tc(
        expr2tc(),
        symbol2tc(
          to_symbol2t(havoc_object_function()).type,
          "c:@F@__ESBMC_havoc_object_unchecked"),
        std::vector<expr2tc>{actual_args[i]});
      t->location = call_location;
      t->location.comment("contract havoc pointer param");

      log_debug(
        "contracts",
        "Havoc'd pointer parameter {} (*p of type {})",
        i,
        get_type_id(*pointee_type));
    }
  }

  // 2.5. Name the value the removed body would have returned.
  expr2tc call_result =
    declare_call_result(function_symbol, ret_val, call_location, replacement);

  // 3. Normalize ensures guard: replace return_value, fix types, normalize
  // floating-point
  expr2tc ensures_guard =
    normalize_ensures_guard_for_return_value(ensures_clause, call_result);

  // 3.b Replace __ESBMC_old() occurrences in ensures using call-site snapshots
  if (!callsite_snapshots.empty() && !is_nil_expr(ensures_guard))
  {
    log_debug(
      "contracts",
      "generate_replacement_at_call: replacing __ESBMC_old expressions in "
      "ensures (before type={})",
      get_type_id(*ensures_guard->type));
    ensures_guard = replace_old_in_expr(ensures_guard, callsite_snapshots);
    log_debug(
      "contracts",
      "generate_replacement_at_call: replaced __ESBMC_old expressions in "
      "ensures (after type={})",
      ensures_guard ? get_type_id(*ensures_guard->type) : "nil");
  }

  // 3.c When a contract constrains __ESBMC_stack_used, the replaced callee may
  // have grown it by its whole (possibly deep) subtree, which replacement folds
  // into one step. Havoc the ghost here so the ensures ASSUME below is its only
  // constraint and the subtree's peak is admitted (for a safety check the
  // solver then takes the worst case the ensures permits). The per-level growth
  // is charged on the enforce side (generate_checking_wrapper). This is needed
  // even with an assigns clause, which would not otherwise havoc this global.
  // Done after the call-site __ESBMC_old() snapshots (above), so the ensures'
  // old() still reads the pre-call value.
  assign_stack_used(
    replacement,
    ensures_guard,
    requires_clause,
    [](const expr2tc &ghost) { return gen_nondet(ghost->type); },
    call_location,
    "contract stack-used havoc");

  // 4. Assume ensures clause (assume postcondition at call site)
  add_contract_clause(
    ensures_guard, ASSUME, "contract ensures", "contract ensures");

  emit_clause_functions(
    function_body,
    "contract::ensures",
    actual_args,
    call_result,
    ASSUME,
    call_location,
    replacement);

  // 4.b The caller's place takes the result only now.
  write_back_call_result(ret_val, call_result, call_location, replacement);

  // Replace the call with the replacement code.
  //
  // The replacement must take over the call's slot so that any GOTO or label
  // targeting the call lands on the replacement. destructive_insert() splices
  // the replacement *before* the call and leaves the call's iterator identity
  // unchanged, so a call at a branch-target position (e.g. the first
  // instruction of an `else` branch) kept incoming jumps pointing at the
  // post-replacement (now SKIP) call — the whole replacement was skipped on
  // that path, silently dropping the contract (#6364). insert_swap() moves the
  // replacement's first instruction into the call's slot (preserving jumps to
  // it) and relocates the original instruction after it; for a call that is not
  // a jump target the two are equivalent.
  size_t replacement_size = replacement.instructions.size();
  log_debug(
    "contracts",
    "Replacement code generated: {} instructions",
    replacement_size);

  if (!replacement.instructions.empty())
  {
    // Turn the original call into a SKIP first so that, once insert_swap moves
    // it after the replacement, it is inert. call_instruction then points at
    // the replacement's first instruction, which is exactly what incoming
    // jumps should reach.
    call_instruction->make_skip();
    caller_body.insert_swap(call_instruction, replacement);
  }
  else
  {
    log_warning(
      "contracts: no replacement code generated for function {}",
      id2string(function_symbol.name));
    call_instruction->make_skip();
  }
}

// ========== Pointer validity assumptions support ==========

/// Whether \p e reads or writes through \p name rather than merely naming it.
static bool dereferences_symbol(const expr2tc &e, const irep_idt &name)
{
  if (is_nil_expr(e))
    return false;
  if ((is_dereference2t(e) || is_index2t(e)) && mentions_symbol(e, name))
    return true;

  bool found = false;
  e->foreach_operand([&found, &name](const expr2tc &op) {
    if (!found)
      found = dereferences_symbol(op, name);
  });
  return found;
}

/// Whether the extent of \p param can matter here: it is read or written
/// through, or it escapes into a call that could do either. Contract clauses
/// are still calls in the body at this point, so one scan covers the body and
/// the requires/ensures/assigns clauses alike.
///
/// Answers true whenever the body cannot be inspected or the parameter
/// escapes. A wrong "no" silently drops the warning on an underspecified
/// contract, which is worse than the noise it was reported for (#6511).
bool code_contractst::param_extent_is_observable(
  const symbolt &func,
  const irep_idt &param) const
{
  auto entry = goto_functions.function_map.find(func.id);
  if (entry == goto_functions.function_map.end())
    return true;
  if (!entry->second.body_available)
    return true;

  for (const auto &ins : entry->second.body.instructions)
  {
    if (dereferences_symbol(ins.code, param))
      return true;
    if (dereferences_symbol(ins.guard, param))
      return true;

    if (!ins.is_function_call() || !is_code_function_call2t(ins.code))
      continue;

    for (const expr2tc &arg : to_code_function_call2t(ins.code).operands)
      if (mentions_symbol(arg, param))
        return true;
  }
  return false;
}

/// Tell the user why a dereference may fail: the contract states no extent for
/// these parameters, so the harness leaves their extent unconstrained.
static void warn_unstated_extents(
  const symbolt &func,
  const locationt &location,
  const std::vector<std::string> &params)
{
  if (params.empty())
    return;

  log_warning(
    "{}: {}: contract states no extent for pointer parameter(s) {}, so any "
    "dereference will fail its bounds check and the values they point at are "
    "not checked against the assigns clause. State one with "
    "__ESBMC_requires(__ESBMC_is_fresh(<param>, <bytes>)).",
    location,
    func.name,
    fmt::join(params, ", "));
}

void code_contractst::add_pointer_validity_assumptions(
  goto_programt &wrapper,
  const symbolt &func,
  const locationt &location,
  const std::set<irep_idt> &skip_params,
  const std::set<irep_idt> &separated_params,
  std::vector<expr2tc> &allocated_ptrs,
  std::map<irep_idt, param_extentt> &param_extents)
{
  if (!is_code_type(migrate_symbol_type(func)))
    return;

  // Parameters whose extent the contract leaves unstated, collected so the
  // function gets one warning rather than one per parameter.
  std::vector<std::string> nondet_extent;

  // Pointer parameters this function backs itself, paired with their pretty
  // names. Each is given its own storage below, which would hand the callee a
  // separation hypothesis no contract clause states, so they are afterwards
  // allowed to alias (issue #6551). Parameters covered by __ESBMC_is_fresh are
  // absent: is_fresh does state separation, so it is theirs to keep.
  std::vector<aliasable_paramt> aliasable_params;

  const type2tc func_type = migrate_symbol_type(func);
  const code_type2t &code_type = to_code_type(func_type);
  for (size_t i = 0; i < code_type.arguments.size(); ++i)
  {
    const type2tc &param_type = code_type.arguments[i];
    if (!is_pointer_type(param_type))
      continue;

    const irep_idt &param_id = code_type.argument_names[i];
    expr2tc p = symbol2tc(param_type, param_id);

    std::string name = get_pretty_name(id2string(param_id));

    // Skip params already allocated by __ESBMC_is_fresh to avoid overwriting
    // the is_fresh allocation, which has the extent the contract asked for.
    // Only those whose is_fresh is asserted unconditionally are also withheld
    // from aliasing; a guarded one states no separation and must not be
    // granted any.
    if (skip_params.contains(param_id))
    {
      log_debug(
        "contracts",
        "add_pointer_validity_assumptions: skipping {} (allocated by is_fresh)",
        id2string(param_id));
      if (!separated_params.contains(param_id))
      {
        const auto extent = param_extents.find(param_id);
        aliasable_params.push_back(
          {p,
           name,
           extent == param_extents.end() ? gen_zero(size_type2())
                                         : extent->second.bytes,
           false});
      }
      continue;
    }

    // A member function's receiver addresses one object of its class
    // ([class.mfct.non.static]), and a reference is bound to one of its type
    // ([dcl.ref]), so that extent is stated by the language rather than
    // assumed. Solidity also emits its `this` under mode "C++".
    if (
      func.mode == "C++" && (code_type.argument_base_names[i] == "this" ||
                             is_reference_type(param_type)))
    {
      type2tc pointee = ns.follow(to_pointer_type(param_type).subtype);
      emit_receiver_backing(wrapper, p, name, pointee, func, location);
      param_extents[param_id] = {
        type_byte_size_expr(pointee, &ns), true, false};
      aliasable_params.push_back(
        {p, name, param_extents[param_id].bytes, true});
      continue;
    }

    param_extents[param_id] = {
      emit_pointer_param_malloc(wrapper, p, name, func, location),
      false,
      false};

    allocated_ptrs.push_back(
      retain_allocation_for_free(wrapper, p, name, func, location));
    // The storage is allocated either way; only the advice is withheld, and
    // only when nothing here can observe the extent (#6511).
    if (param_extent_is_observable(func, param_id))
      nondet_extent.push_back(name);
    aliasable_params.push_back({p, name, param_extents[param_id].bytes, false});
  }

  emit_pointer_param_aliasing(wrapper, func, location, aliasable_params);

  warn_unstated_extents(func, location, nondet_extent);
}

expr2tc code_contractst::retain_allocation_for_free(
  goto_programt &wrapper,
  const expr2tc &allocated,
  const std::string &name,
  const symbolt &func,
  const locationt &location)
{
  std::string backing_name =
    "__ESBMC_harness_backing_" + id2string(func.name) + "_" + name;

  symbolt backing_sym;
  backing_sym.name = backing_name;
  backing_sym.id = backing_name;
  set_symbol_type(backing_sym, allocated->type);
  backing_sym.lvalue = true;
  backing_sym.static_lifetime = false;
  backing_sym.location = location;
  backing_sym.mode = func.mode;
  const irep_idt backing_id = context.move_symbol_to_context(backing_sym)->id;
  expr2tc backing = symbol2tc(allocated->type, backing_id);

  auto backing_decl = wrapper.add_instruction(DECL);
  backing_decl->code = code_decl2tc(allocated->type, backing_id);
  backing_decl->location = location;
  backing_decl->location.comment("harness: retain allocation for free");

  auto backing_assign = wrapper.add_instruction(ASSIGN);
  backing_assign->code = code_assign2tc(backing, allocated);
  backing_assign->location = location;
  backing_assign->location.comment("harness: retain allocation for free");

  return backing;
}

/// True if an object of type \p outer has one of type \p inner at its start.
static bool
starts_with_object(type2tc outer, const type2tc &inner, const namespacet &ns)
{
  const type2tc wanted = ns.follow(inner);
  for (outer = ns.follow(outer); outer != wanted; outer = ns.follow(outer))
    if (is_array_type(outer))
      outer = to_array_type(outer).subtype;
    else if (is_struct_type(outer) && !to_struct_type(outer).members.empty())
      outer = to_struct_type(outer).members[0];
    else
      return false;
  return true;
}

void code_contractst::emit_pointer_param_aliasing(
  goto_programt &wrapper,
  const symbolt &func,
  const locationt &location,
  std::vector<aliasable_paramt> params)
{
  // Parameters that gained an aliasing choice, so the change of behaviour can
  // be explained once rather than left to be inferred from a flag buried in a
  // counterexample.
  std::vector<std::string> may_alias;

  for (aliasable_paramt &param : params)
    if (param.bytes->type != size_type2())
      param.bytes = typecast2tc(size_type2(), param.bytes);

  for (size_t j = 1; j < params.size(); ++j)
  {
    const expr2tc &target = params[j].ptr;
    const type2tc &pointee = to_pointer_type(target->type).subtype;

    // Each parameter either takes the value of an earlier one or keeps its own
    // backing. Chaining the choices reaches every partition of the parameters
    // into aliasing groups, because the assignments run in order and so a
    // later parameter reads an earlier one's chosen value.
    //
    // Pointee type is not a barrier. Two parameters of different pointer type
    // can address the same storage, and a contract that needs them apart has
    // to say so like any other. Restricting this to identical types would also
    // put the two sides out of step, since a replace site discharges is_fresh
    // separation against every pointer argument regardless of type. A
    // reference is bound to an object of its type, so it only takes the value
    // of a parameter that points at one.
    const expr2tc needed = params[j].bytes;
    expr2tc value = target;
    bool aliased = false;
    for (size_t i = j; i-- > 0;)
    {
      if (
        params[j].names_an_object &&
        !starts_with_object(
          to_pointer_type(params[i].ptr->type).subtype, pointee, ns))
        continue;
      aliased = true;

      // A named flag rather than an inline nondet, so a counterexample says
      // which two parameters the failing trace aliased.
      std::string flag_name = "__ESBMC_harness_alias_" + id2string(func.name) +
                              "_" + params[j].name + "_" + params[i].name;
      symbolt flag_sym;
      flag_sym.name = flag_name;
      flag_sym.id = flag_name;
      set_symbol_type(flag_sym, get_bool_type());
      flag_sym.lvalue = true;
      flag_sym.static_lifetime = false;
      flag_sym.location = location;
      flag_sym.mode = func.mode;
      const irep_idt flag_id = context.move_symbol_to_context(flag_sym)->id;
      expr2tc flag = symbol2tc(get_bool_type(), flag_id);

      auto flag_decl = wrapper.add_instruction(DECL);
      flag_decl->code = code_decl2tc(get_bool_type(), flag_id);
      flag_decl->location = location;
      flag_decl->location.comment("harness: whether two parameters alias");

      auto flag_assign = wrapper.add_instruction(ASSIGN);
      expr2tc may_alias_i = gen_nondet(get_bool_type());
      if (params[j].names_an_object)
        may_alias_i =
          and2tc(may_alias_i, greaterthanequal2tc(params[i].bytes, needed));
      flag_assign->code = code_assign2tc(flag, may_alias_i);
      flag_assign->location = location;
      flag_assign->location.comment("harness: aliasing is unconstrained");

      expr2tc source = params[i].ptr;
      if (source->type != target->type)
        source = typecast2tc(target->type, source);
      value = if2tc(target->type, flag, source, value);
      params[j].bytes =
        if2tc(size_type2(), flag, params[i].bytes, params[j].bytes);
    }

    if (!aliased)
      continue;

    may_alias.push_back(params[j].name);

    auto assign_inst = wrapper.add_instruction(ASSIGN);
    assign_inst->code = code_assign2tc(target, value);
    assign_inst->location = location;
    assign_inst->location.comment(
      "harness: '" + params[j].name +
      "' may alias an earlier parameter, which the contract does not separate");

    log_debug(
      "contracts",
      "emit_pointer_param_aliasing: {} may alias an earlier parameter",
      params[j].name);
  }

  if (may_alias.empty())
    return;

  log_warning(
    "{}: {}: pointer parameter(s) {} may alias another parameter, because the "
    "contract does not state that they are separate. A contract that needs "
    "them separate has to say so, with __ESBMC_requires(<p> != <q>) or "
    "__ESBMC_requires(__ESBMC_is_fresh(<param>, <bytes>)).",
    location,
    func.name,
    fmt::join(may_alias, ", "));
}

void code_contractst::emit_receiver_backing(
  goto_programt &wrapper,
  const expr2tc &p,
  const std::string &param_name,
  const type2tc &pointee,
  const symbolt &func,
  const locationt &location)
{
  std::string harness_var_name =
    "__ESBMC_harness_ptr_" + id2string(func.name) + "_" + param_name;

  symbolt harness_sym;
  harness_sym.name = harness_var_name;
  harness_sym.id = harness_var_name;
  set_symbol_type(harness_sym, pointee);
  harness_sym.lvalue = true;
  harness_sym.static_lifetime = false;
  harness_sym.location = location;
  harness_sym.mode = func.mode;
  const irep_idt harness_id = context.move_symbol_to_context(harness_sym)->id;

  goto_programt::targett decl_inst = wrapper.add_instruction(DECL);
  decl_inst->code = code_decl2tc(pointee, harness_id);
  decl_inst->location = location;
  decl_inst->location.comment("harness: stack backing for pointer parameter");

  // ESSENTIAL: symex needs initial SSA versions of all struct fields before
  // any conditional write can create a new version (ITE phi-node).
  expr2tc harness_expr = symbol2tc(pointee, harness_id);
  auto init_inst = wrapper.add_instruction(ASSIGN);
  init_inst->code = code_assign2tc(harness_expr, gen_nondet(pointee));
  init_inst->location = location;
  init_inst->location.comment("harness: initialize stack backing to nondet");

  // p = &harness_var, which is always non-null so no ASSUME is needed.
  auto assign_inst = wrapper.add_instruction(ASSIGN);
  assign_inst->code =
    code_assign2tc(p, address_of2tc(pointer_type2tc(pointee), harness_expr));
  assign_inst->location = location;
  assign_inst->location.comment(
    "harness: point parameter to stack-backed object");

  log_debug(
    "contracts",
    "emit_receiver_backing: stack backing for parameter {}",
    id2string(to_symbol2t(p).thename));
}

expr2tc code_contractst::emit_pointer_param_malloc(
  goto_programt &wrapper,
  const expr2tc &p,
  const std::string &param_name,
  const symbolt &func,
  const locationt &location)
{
  // The extent is a named symbol rather than an inline nondet so that the
  // returned expression and the malloc size are the same value, and so that a
  // counterexample shows the extent under a readable name.
  std::string extent_name =
    "__ESBMC_harness_extent_" + id2string(func.name) + "_" + param_name;

  symbolt extent_sym;
  extent_sym.name = extent_name;
  extent_sym.id = extent_name;
  set_symbol_type(extent_sym, size_type2());
  extent_sym.lvalue = true;
  extent_sym.static_lifetime = false;
  extent_sym.location = location;
  extent_sym.mode = func.mode;
  const irep_idt extent_id = context.move_symbol_to_context(extent_sym)->id;
  expr2tc alloc_size = symbol2tc(size_type2(), extent_id);

  auto extent_decl = wrapper.add_instruction(DECL);
  extent_decl->code = code_decl2tc(size_type2(), extent_id);
  extent_decl->location = location;
  extent_decl->location.comment("harness: nondet extent for pointer parameter");

  // A zero extent is admissible and is the point: it is the state that makes
  // an unstated extent fail. The non-null assume further down does not exclude
  // it, because symex models malloc failure as an independent nondet rather
  // than as a function of the requested size.
  auto extent_assign = wrapper.add_instruction(ASSIGN);
  extent_assign->code = code_assign2tc(alloc_size, gen_nondet(size_type2()));
  extent_assign->location = location;
  extent_assign->location.comment("harness: extent is unconstrained");

  auto assign_inst = wrapper.add_instruction(ASSIGN);
  assign_inst->code = code_assign2tc(p, byte_malloc(alloc_size));
  assign_inst->location = location;
  assign_inst->location.comment(
    "harness: allocate backing for '" + param_name +
    "', extent unstated by the contract");

  auto assume_inst = wrapper.add_instruction(ASSUME);
  assume_inst->guard = notequal2tc(p, gen_zero(p->type));
  assume_inst->location = location;
  assume_inst->location.comment(
    "harness: pointer is non-null after allocation");

  log_debug(
    "contracts",
    "emit_pointer_param_malloc: nondet-extent malloc for parameter {}",
    id2string(to_symbol2t(p).thename));

  return alloc_size;
}
