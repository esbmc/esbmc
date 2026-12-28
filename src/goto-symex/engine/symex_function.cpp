#include <algorithm>
#include <cassert>
#include <string_view>
#include <unordered_set>
#include <goto-symex/scheduler/execution_state.h>
#include <goto-symex/engine/goto_symex.h>
#include <goto-symex/scheduler/reachability_tree.h>
#include <langapi/language_util.h>
#include <util/arith/arith_tools.h>
#include <util/expr/base_type.h>
#include <util/lang/c_types.h>
#include <util/symtab/cprover_prefix.h>
#include <util/expr/expr_util.h>
#include <util/base/i2string.h>
#include <util/base/prefix.h>
#include <util/symtab/pretty.h>
#include <util/lang/python_types.h>
#include <util/irep/std_expr.h>

bool goto_symex_utils::is_alloca_return_value_name(const std::string &name)
{
  for (std::string_view prefix :
       {"return_value$_alloca$", "return_value$___builtin_alloca$"})
  {
    size_t pos = name.rfind(prefix);
    if (pos == std::string::npos)
      continue;
    size_t rest = pos + prefix.size();
    if (
      rest != name.size() &&
      name.find_first_not_of("0123456789", rest) == std::string::npos)
      return true;
  }
  return false;
}

namespace
{
// The trailing symbol name of a mangled identifier (`c:@F@exit` -> `exit`,
// `c:main.c@F@foo` -> `foo`). Used to spot library terminators by base name
// regardless of the file/scope prefix the frontend attaches.
std::string trailing_symbol_name(const irep_idt &identifier)
{
  const std::string &s = identifier.as_string();
  const std::string::size_type at = s.rfind('@');
  return at == std::string::npos ? s : s.substr(at + 1);
}

// A call to one of these ends the current path without returning normally and
// without recursing further: exit()/abort()/_Exit() and the __assert_fail
// family model this with a trailing `__ESBMC_assume(0)` in their bodies
// (src/c2goto/library/stdlib.c), which the caller-local CFG walk below cannot
// see. Treating such a call as a terminating path keeps a recursion whose base
// case is `exit()`/`abort()` (rather than a normal `return`) from being
// misreported as CWE-674 — the structural dual of reaching END_FUNCTION.
bool is_terminating_call(const irep_idt &identifier)
{
  static const std::unordered_set<std::string> terminators = {
    "exit",
    "_Exit",
    "quick_exit",
    "abort",
    "__assert_fail",
    "__assert_rtn",
    "__assert",
    "_wassert",
    "__builtin_unreachable"};
  return terminators.count(trailing_symbol_name(identifier)) != 0;
}

// Whether symex_assign can assign to \p e. `&x`, a decayed array or `p + 1`
// is held in no variable, so an unknown call cannot invalidate it either.
bool is_assignable(const expr2tc &e)
{
  if (is_typecast2t(e))
    return is_assignable(to_typecast2t(e).from);
  if (is_if2t(e))
    return is_assignable(to_if2t(e).true_value) &&
           is_assignable(to_if2t(e).false_value);
  return is_lvalue(e);
}

// A function declared noreturn does not return to its caller (C11 6.7.4p8),
// so with no body to run, a call to it ends the path. Not so for longjmp and
// the thread exits: control goes on at setjmp or in the other threads, which
// an assume(false) would cut as well.
bool never_returns(const namespacet &ns, const irep_idt &identifier)
{
  static const std::unordered_set<std::string> resume_elsewhere = {
    "longjmp",
    "_longjmp",
    "siglongjmp",
    "__longjmp_chk",
    "__builtin_longjmp",
    "pthread_exit",
    "thrd_exit"};
  const symbolt *s = ns.lookup(identifier);
  return s && s->get_type().get_bool("#noreturn") &&
         resume_elsewhere.count(trailing_symbol_name(identifier)) == 0;
}

// The interval domain never sees a callee's parameter bindings (#8055).
void havoc_parameters(
  std::optional<interval_domaint> &domain,
  const code_type2t &type)
{
  if (!domain)
    return;
  for (std::size_t i = 0; i < type.arguments.size(); ++i)
    domain->havoc_rec(symbol2tc(type.arguments[i], type.argument_names[i]));
}

// A recursive function has a *reachable base case* iff some path from its
// entry leaves the function — reaching END_FUNCTION or a terminating call
// (exit/abort/...) — without going through a direct recursive self-call. If no
// such path exists, the function can never leave without first recursing again
// — the recursion is genuinely unbounded (CWE-674 "Uncontrolled Recursion")
// rather than merely deep.
//
// The analysis is deliberately structural and reachability-only: it walks the
// CFG treating a direct self-call as an impassable edge and otherwise following
// get_successors(), and does *not* reason about branch feasibility. A base case
// guarded by a statically-false condition (`if (0) return 0;`) therefore still
// counts as a reachable base case as long as goto constant-folding leaves the
// branch in the CFG; this keeps the label a pure function of the goto program.
// It is sound but incomplete — it never reports a recursion that has *any*
// non-recursive exit path, so terminating recursion that only exhausts the
// unwinding bound keeps the existing "recursion unwinding assertion" comment.
// Callers consult this solely to relabel a recursion-unwinding claim that has
// already fired (the recursion really did reach the bound on a feasible path),
// so the combination is a sound witness of non-termination.
bool recursion_has_no_base_case(
  const goto_functiont &goto_function,
  const irep_idt &identifier)
{
  const goto_programt &body = goto_function.body;
  if (body.instructions.empty())
    return false;

  std::unordered_set<const goto_programt::instructiont *> visited;
  std::vector<goto_programt::const_targett> work{body.instructions.begin()};
  while (!work.empty())
  {
    goto_programt::const_targett cur = work.back();
    work.pop_back();
    if (!visited.insert(&*cur).second)
      continue;
    if (cur->is_end_function())
      return false; // a normal return path exists: base case reachable
    if (cur->is_function_call())
    {
      const code_function_call2t &c = to_code_function_call2t(cur->code);
      if (is_symbol2t(c.function))
      {
        const irep_idt &callee = to_symbol2t(c.function).thename;
        // A direct recursive self-call is an impassable sink: reaching an exit
        // through it requires the recursion to bottom out first.
        if (callee == identifier)
          continue;
        // A terminating call (exit/abort/...) ends the path without recursing.
        if (is_terminating_call(callee))
          return false;
      }
    }
    goto_programt::const_targetst succs;
    body.get_successors(cur, succs);
    for (const auto &s : succs)
      if (s != body.instructions.end())
        work.push_back(s);
  }

  return true; // every exit path passes through the recursive self-call
}

// Whether parameter @p i of the function @p symbol points to const, which a
// body may not write through (C11 6.7.3p6).
bool points_to_const(const symbolt *symbol, size_t i)
{
  if (!symbol || !symbol->get_type().is_code())
    return false;
  const code_typet::argumentst &params =
    to_code_type(symbol->get_type()).arguments();
  return i < params.size() && params[i].type().subtype().cmt_constant();
}
} // namespace

void goto_symext::havoc_bodyless_call_writes(
  const code_function_call2t &call,
  const irep_idt &identifier)
{
  const std::string name = get_pretty_name(identifier.as_string());
  if (!options.get_bool_option("havoc-undefined-functions"))
  {
    log_warning(
      "no body for function {}, so its writes to memory are not modelled",
      name);
    return;
  }
  log_warning("no body for function {}", name);
  if (cur_state->guard.is_false())
    return;

  // The call is not a dereference: a NULL or invalid argument reaches no
  // object and is not reported.
  const symbolt *symbol = ns.lookup(identifier);
  std::vector<write_targett> targets;
  for (size_t i = 0; i < call.operands.size(); ++i)
  {
    const expr2tc &arg = call.operands[i];
    if (is_nil_expr(arg) || !is_pointer_type(arg) || points_to_const(symbol, i))
      continue;
    internal_deref_items.clear();
    expr2tc deref = dereference2tc(get_empty_type(), arg);
    dereference(deref, dereferencet::INTERNAL, true);
    collect_write_targets(cur_state->guard, targets);
  }

  for (const write_targett &target : targets)
  {
    // A string literal, a function or a const static is not written.
    if (
      !is_symbol2t(target.object) || is_code_type(target.object->type) ||
      is_read_only(target.object))
      continue;
    symex_assign(
      code_assign2tc(target.object, gen_nondet(target.object->type)),
      false,
      target.guard);
    // The online interval domain sees only the call's result.
    if (interval_domain_state)
      interval_domain_state->havoc_rec(
        symbol2tc(get_empty_type(), to_symbol2t(target.object).thename));
  }
}

void goto_symext::havoc_bodyless_targets(
  const code_function_call2t &call,
  const std::list<std::pair<guard2tc, expr2tc>> &targets)
{
  if (!options.get_bool_option("havoc-undefined-functions"))
  {
    for (const auto &target : targets)
    {
      const std::string &id = to_symbol2t(target.second).thename.as_string();
      log_warning(
        "no body for function {}", id.substr(id.find_last_of('@') + 1));
    }
    return;
  }

  // Each target writes under its own guard, so this state stays the one
  // where the pointer reaches none of them.
  const guard2tc entry = cur_state->guard;
  expr2tc reached = gen_false_expr();
  for (const auto &[guard, target] : targets)
  {
    expr2tc g = guard.as_expr();
    cur_state->rename(g);
    do_simplify(g);
    cur_state->guard.add(g);
    code_function_call2t direct = call;
    direct.function = target;
    havoc_bodyless_call_writes(direct, to_symbol2t(target).thename);
    assign_nondet_call_result(call.ret, cur_state->guard);
    cur_state->guard = entry;
    reached = or2tc(reached, g);
  }

  // With no target that has a body, the call goes on in this state.
  if (targets.empty() || cur_state->top().cur_function_ptr_targets.empty())
    return;
  statet::merge_state_listt &merge_state_list =
    cur_state->top().merge_state_map[std::next(cur_state->source.pc)];
  merge_state_list.emplace_back(*cur_state);
  snapshot_interval_domain(merge_state_list.back());
  merge_state_list.back().guard.add(reached);
}

void goto_symext::recursion_bound(
  const goto_functiont &goto_function,
  const irep_idt &identifier)
{
  if (!no_unwinding_assertions)
  {
    // Distinguish a genuine weakness (a recursive function with no
    // reachable base case — CWE-674) from a merely-exhausted k-bound. Only
    // the former gets the "uncontrolled recursion" comment that the CWE
    // mapping recognises; the latter stays intentionally unmapped.
    if (recursion_has_no_base_case(goto_function, identifier))
      claim(
        gen_false_expr(),
        "uncontrolled recursion in " + get_pretty_name(identifier.as_string()));
    else
      claim(gen_false_expr(), "recursion unwinding assertion");

    // The cut path must stay dead after the caller returns (issue #11263).
    // --partial-order without --deadlock-check keeps the old behaviour: its
    // memory model reads a path that ends early as a finished thread.
    if (!options.get_bool_option("partial-order"))
    {
      expr2tc now_guard = cur_state->guard.as_expr();
      expr2tc not_now = not2tc(now_guard);
      guard_by_interleaving(not_now);
      target->assumption(now_guard, not_now, cur_state->source, first_loop);
      cur_state->guard.make_false();
    }
    else if (
      options.get_bool_option("deadlock-check") &&
      halt_thread_at_bound(gen_true_expr()))
      cur_state->guard.make_false();
  }
  else if (halt_thread_at_bound(gen_true_expr()))
    cur_state->guard.make_false();
  else
  {
    // Add an unwinding assumption.
    expr2tc now_guard = cur_state->guard.as_expr();
    expr2tc not_now = not2tc(now_guard);
    guard_by_interleaving(not_now);
    target->assumption(now_guard, not_now, cur_state->source, first_loop);
  }
}

bool goto_symext::get_unwind_recursion(
  const irep_idt &identifier,
  BigInt unwind)
{
  BigInt this_loop_max_unwind = max_unwind;

  if (unwind != 0)
  {
    if (options.get_bool_option("abort-on-recursion"))
      abort();

    if (
      (k_induction || inductive_step) &&
      !options.get_bool_option("disable-inductive-step"))
    {
      log_warning(
        "k-induction does not support recursion yet. Disabling inductive step");

      // Disable inductive step on recursion
      options.set_option("disable-inductive-step", true);

      // If we're actually running the inductive step right now, abort
      // symex: the IS encoding would be unsound, and finishing it just
      // wastes time and risks producing a contradictory verdict before
      // the strategy layer can downgrade the result to UNKNOWN.
      if (inductive_step)
        throw inductive_step_disabled_exceptiont("recursion");
    }

    const symbolt &symbol = *ns.lookup(identifier);

    std::string msg = "Unwinding recursion " + id2string(symbol.name) +
                      " iteration " + integer2string(unwind);

    if (this_loop_max_unwind != 0)
      msg += " (" + integer2string(this_loop_max_unwind) + " max)";

    log_status("{}", msg);
  }

  return this_loop_max_unwind != 0 && unwind >= this_loop_max_unwind;
}

expr2tc goto_symext::argument_value(
  const type2tc &arg_type,
  const expr2tc &rhs,
  const irep_idt &identifier)
{
  if (base_type_eq(arg_type, rhs->type, ns))
    return rhs;

  // we are willing to do some limited conversion
  if (
    (is_number_type(arg_type) || is_pointer_type(arg_type)) &&
    (is_number_type(rhs->type) || is_pointer_type(rhs->type)))
    return typecast2tc(arg_type, rhs);

  // Special handling for Python object semantics:
  // Allow pointer types to match struct parameter types since Python
  // objects are always passed by reference (pointer), but type
  // annotations declare parameters with struct types (e.g., def
  // __init__(self, f: Foo))
  if (is_pointer_type(rhs->type) && is_struct_type(arg_type))
  {
    type2tc ptr_subtype = to_pointer_type(rhs->type).subtype;

    // Resolve symbol types
    while (is_symbol_type(ptr_subtype))
    {
      const symbol_type2t &sym_type = to_symbol_type(ptr_subtype);
      symbolt const *sym = ns.lookup(sym_type.symbol_name);
      if (sym)
        ptr_subtype = migrate_symbol_type(*sym);
      else
        break;
    }

    // Type is compatible (pointer to struct), dereference pointer for
    // assignment
    if (base_type_eq(arg_type, ptr_subtype, ns))
      return dereference2tc(arg_type, rhs);
  }

  // Python has no such undefined behaviour; the mismatch is a frontend defect.
  if (config.language.lid == language_idt::PYTHON)
  {
    log_error(
      "function call: argument \"{}\" type mismatch: got {}, expected {}",
      id2string(identifier),
      get_type_id(rhs->type),
      get_type_id(arg_type));
    abort();
  }

  // C11 6.3.2.3p8: calling through an incompatible type is undefined.
  claim(gen_false_expr(), "function called through an incompatible type");
  return symbol2tc(
    arg_type, "nondet$symex::nondet" + i2string(get_nondet_counter()++));
}

unsigned goto_symext::argument_assignments(
  const irep_idt &function_identifier,
  const code_type2t &function_type,
  const std::vector<expr2tc> &arguments)
{
  // iterates over the operands
  std::vector<expr2tc>::const_iterator it1 = arguments.begin();

  // iterates over the types of the arguments
  for (unsigned int name_idx = 0; name_idx < function_type.arguments.size();
       ++name_idx)
  {
    const irep_idt &identifier = function_type.argument_names[name_idx];

    // If we run out of actual arguments before the formal parameter list is
    // exhausted, the call site disagrees with the function definition.  In
    // practice this occurs when a function pointer with an unprototyped type
    // (e.g. void (*g)()) is used to call a function with a different
    // signature.  Model the missing argument as a nondeterministic value,
    // mirroring the symmetric "too many arguments" branch below which
    // silently drops extras.
    if (it1 == arguments.end())
    {
      log_warning(
        "function call to '{}': missing argument for parameter '{}'; "
        "modelled as nondet",
        id2string(function_identifier),
        id2string(identifier));

      if (identifier != "")
      {
        const type2tc &arg_type = function_type.arguments[name_idx];
        expr2tc lhs = symbol2tc(arg_type, identifier);
        symex_decl(code_decl2tc(arg_type, identifier));

        unsigned int &nondet_count = get_nondet_counter();
        expr2tc rhs = symbol2tc(
          arg_type, "nondet$symex::nondet" + i2string(nondet_count++));

        symex_assign(
          code_assign2tc(lhs, rhs),
          !options.get_bool_option("generate-html-report"));
      }
      continue;
    }

    // Don't assign arguments if they have no name, see regression spec21
    if (identifier == "")
    {
      ++it1;
      continue;
    }

    if (is_nil_expr(*it1))
    {
      ; // XXX jmorse, is this valid?
    }
    else if (is_constant_string2t(*it1))
    {
      // ignore
    }
    else
    {
      expr2tc rhs = *it1;

      auto const &arg_type = function_type.arguments[name_idx];
      rhs = argument_value(arg_type, rhs, identifier);

      // 'Declare' the argument before assigning a value to it
      expr2tc lhs = symbol2tc(function_type.arguments[name_idx], identifier);
      symex_decl(code_decl2tc(lhs->type, identifier));

      // Assign value to function argument
      // TODO: Should we hide it (true means hidden)?
      symex_assign(
        code_assign2tc(lhs, rhs),
        !options.get_bool_option("generate-html-report"));
    }

    ++it1;
  }

  unsigned va_index = UINT_MAX;
  if (function_type.ellipsis)
  {
    // These are va_arg arguments; their types may differ from call to call.
    // Build the `<fn>::va_arg` prefix once; each iteration only appends the
    // counter, rather than rebuilding the whole prefix string every probe.
    const std::string va_prefix = id2string(function_identifier) + "::va_arg";
    auto va_name = [&va_prefix](unsigned n) {
      return va_prefix + std::to_string(n);
    };

    unsigned va_count = 0;
    while (new_context.find_symbol(va_name(va_count)) != nullptr)
      ++va_count;

    va_index = va_count;
    for (; it1 != arguments.end(); ++it1, va_count++)
    {
      irep_idt identifier = va_name(va_count);

      // add to symbol table
      symbolt symbol;
      symbol.id = identifier;
      symbol.name = "va_arg" + std::to_string(va_count);
      set_symbol_type(symbol, (*it1)->type);

      if (new_context.move(symbol))
      {
        log_error("Couldn't add new va_arg symbol");
        abort();
      }
      // 'Declare' the argument before assigning a value to it
      symex_decl(code_decl2tc((*it1)->type, identifier));

      expr2tc sym = symbol2tc((*it1)->type, identifier);
      cur_state->top().level1.get_ident_name(sym);

      // Assign value to function argument
      // TODO: Should we hide it (true means hidden)?
      symex_assign(code_assign2tc(sym, *it1), true);
    }
  }
  else if (it1 != arguments.end())
  {
    // we got too many arguments, but we will just ignore them
  }

  return va_index;
}

void goto_symext::symex_function_call(const expr2tc &code)
{
  const code_function_call2t &call = to_code_function_call2t(code);

  if (is_symbol2t(call.function))
    symex_function_call_code(code);
  else
    symex_function_call_deref(code);
}

/// Ackermannise rather than drop congruence outright: for every earlier
/// application of this callee, assume equal arguments imply an equal result.
/// That is the defining property of an uninterpreted function, and stating it
/// here keeps the tuple-sorted symbol out of the solver (GitHub #6965). Sound:
/// it rules out only non-functional behaviour. It needs operands the encoding
/// can compare, so aggregates still fall through uncongruent.
void goto_symext::assume_uf_congruence(
  const irep_idt &identifier,
  const irep_idt &name,
  const std::vector<expr2tc> &arguments,
  const expr2tc &result,
  const type2tc &ret_type)
{
  auto comparable = [](const type2tc &t) {
    return is_number_type(t) || is_pointer_type(t);
  };
  bool congruent = comparable(ret_type);
  for (const expr2tc &argument : arguments)
    congruent = congruent && comparable(argument->type);

  if (!congruent)
  {
    log_debug(
      "symex",
      "uninterpreted function '{}' has an incomparable signature; modelling "
      "its result as unconstrained nondet (no functional congruence)",
      name);
    return;
  }

  for (const auto &previous : uf_applications[identifier])
  {
    if (previous.first.size() != arguments.size())
      continue;
    expr2tc same_args = gen_true_expr();
    for (size_t i = 0; i < arguments.size(); i++)
      same_args =
        and2tc(same_args, equality2tc(arguments[i], previous.first[i]));
    assume(implies2tc(same_args, equality2tc(result, previous.second)));
  }
  uf_applications[identifier].emplace_back(arguments, result);
}

bool goto_symext::symex_uninterpreted_function(
  const code_function_call2t &call,
  const irep_idt &identifier)
{
  // A function whose name begins "__ESBMC_uninterpreted_" (ESBMC's native
  // namespace) or "__CPROVER_uninterpreted_" (CBMC compatibility) is modelled
  // as an uninterpreted function: its value is an arbitrary but *fixed*
  // function of its arguments (functional congruence). Any concrete body,
  // including its side effects, is deliberately discarded. The mangled
  // identifier looks like "c:@F@__ESBMC_uninterpreted_equals"; the C-level name
  // (used only for the prefix test) is the suffix after the last '@'.
  //
  // Both prefixes are always recognised: the "__CPROVER_uninterpreted_" alias
  // maps onto the native semantics, matching CBMC (which likewise ignores any
  // body). Both namespaces are reserved, so no legitimate program relies on
  // such a body executing.
  const std::string &mangled = identifier.as_string();
  std::string name = mangled.substr(mangled.rfind('@') + 1);
  if (
    !has_prefix(name, "__ESBMC_uninterpreted_") &&
    !has_prefix(name, "__CPROVER_uninterpreted_"))
    return false;

  // On a dead branch the call is still "handled" (its body stays
  // uninterpreted), but it must contribute no fresh result or congruence
  // history: those would be vacuous here yet pollute every later live call to
  // the same function. This matters because the native prefix reaches us via
  // run_intrinsic, which runs even under a false guard, and a function-pointer
  // call can reach the CPROVER path the same way.
  if (cur_state->guard.is_false())
    return true;

  // A void uninterpreted function has no observable result to constrain; the
  // body is still skipped so it stays uninterpreted.
  if (is_nil_expr(call.ret))
    return true;

  // Read and rename the arguments to their current SSA terms.
  std::vector<expr2tc> arguments = call.operands;
  for (auto &argument : arguments)
  {
    cur_state->rename(argument);
    do_simplify(argument);
  }

  // A native uninterpreted-function symbol can only be declared over scalar
  // (number/bool) argument and result sorts. A pointer or aggregate operand
  // lowers to a tuple sort, which mk_smt_uninterpreted_function cannot encode
  // and which aborts the solver backend (GitHub #5369; the CBMC aws-c-common
  // harnesses hit this with a `const void *` hasher/equals argument). When any
  // argument or the result is non-scalar, fall back to a fresh nondeterministic
  // result, and recover congruence explicitly where the operands are still
  // comparable (below).
  bool uf_encodable = is_number_type(call.ret->type);
  for (const expr2tc &argument : arguments)
    uf_encodable = uf_encodable && is_number_type(argument->type);

  expr2tc result;
  if (uf_encodable)
  {
    // Emit an uninterpreted-function application and assign it to the return.
    // Functional congruence (equal arguments imply an equal result) is enforced
    // downstream by the SMT backend's native uninterpreted-function support
    // (with a generic Ackermannisation fallback for solvers that lack it), so
    // no congruence history is tracked here. Key the function on the full
    // mangled identifier so two genuinely distinct symbols that share a C-level
    // name are never tied together by congruence.
    result = uninterpreted_func2tc(call.ret->type, mangled, arguments);
  }
  else
  {
    result = sideeffect2tc(
      call.ret->type,
      expr2tc(),
      expr2tc(),
      std::vector<expr2tc>(),
      type2tc(),
      sideeffect2t::allockind::nondet);
    replace_nondet(result);

    assume_uf_congruence(identifier, name, arguments, result, call.ret->type);
  }

  symex_assign(code_assign2tc(call.ret, result));
  return true;
}

// A local lives from entry to its block (C11 6.2.4p6), and a jump past its
// declaration must not leave it naming the caller's instance or a global.
// Its DECL may be gone as unreachable, as in `switch (k) { int y; ... }`.
void goto_symext::give_locals_fresh_instances(
  const goto_functiont &goto_function,
  goto_symex_statet::framet &frame) const
{
  std::set<irep_idt> locals;
  get_local_identifiers(goto_function, locals);
  for (const auto &instruction : goto_function.body.instructions)
    if (instruction.type == DEAD)
      locals.insert(to_code_dead2t(instruction.code).value);
  for (const irep_idt &id : locals)
  {
    const unsigned n = ++cur_state->variable_instance_nums[id];
    frame.level1.rename(symbol2tc(get_empty_type(), id), n);
    if (const std::vector<expr2tc> *fields = split_fields(id))
      for (const expr2tc &field : *fields)
        frame.level1.rename(field, n);
  }
}

void goto_symext::symex_function_call_code(const expr2tc &expr)
{
  const code_function_call2t &call = to_code_function_call2t(expr);
  const irep_idt &identifier = to_symbol2t(call.function).thename;

  // Intercept "__ESBMC_uninterpreted_*" / "__CPROVER_uninterpreted_*" calls
  // before inlining any body.
  if (symex_uninterpreted_function(call, identifier))
  {
    cur_state->source.pc++;
    return;
  }

  // find code in function map
  goto_functionst::function_mapt::const_iterator it =
    goto_functions.function_map.find(identifier);

  if (it == goto_functions.function_map.end())
  {
    if (has_prefix(identifier.as_string(), "symex::invalid_object"))
    {
      log_warning("function ptr call with no target, ");
      cur_state->source.pc++;
      return;
    }

    log_error(
      "failed to find `{}' in function_map",
      get_pretty_name(identifier.as_string()));
    abort();
  }

  const goto_functiont &goto_function = it->second;

  BigInt &unwinding_counter = cur_state->function_unwind[identifier];

  // NOTE: for k-way recursive functions (e.g. doubly-recursive fibonacci),
  // each of the k recursive call sites can independently recurse to depth N,
  // producing O(k^N) total inlinings for --unwind N.  Use --unwind D+1 where
  // D is the maximum recursion depth reachable under the input constraints.
  if (get_unwind_recursion(identifier, unwinding_counter))
  {
    recursion_bound(goto_function, identifier);
    cur_state->source.pc++;
    return;
  }

  if (!goto_function.body_available)
  {
    havoc_bodyless_call_writes(call, identifier);

    if (never_returns(ns, identifier))
    {
      assume(gen_false_expr());
      cur_state->source.pc++;
      return;
    }

    /*
     * For unknown functions, iterate over its arguments and check the pointers
     * Improve the behavior logic of ESBMC to make it more realistic：
     * 1. All pointers are invalid after calling unknown function -- too strict.
     * 2. Only pointers given by (or reachable via) arguments are invalid.
     * 3. CHERI guarantee: only memory within the capability permission may be
     * modified.
     */
    if (options.get_bool_option("unknown-method-args-check"))
    {
      for (const expr2tc &argument : call.operands)
      {
        if (is_pointer_type(argument->type) && is_assignable(argument))
        {
          // Create an invalid pointer
          type2tc ptr_type = pointer_type2tc(get_empty_type());
          expr2tc invalid_object = symbol2tc(ptr_type, "INVALID");

          // There should be a difference here, we assign all pointer type
          // arguments as invalid pointers, and CHERI's capabilities should
          // prevent that here.
          symex_assign(code_assign2tc(argument, invalid_object));
        }
      }
    }

    /* TODO: if it is a C function with no prototype, assert/claim that all
     *       calls to this function have the same number of parameters and that
     *       they - after type promotion - are compatible. */

    assign_nondet_call_result(call.ret);
    cur_state->source.pc++;
    return;
  }

  // read the arguments -- before the locality renaming
  std::vector<expr2tc> arguments = call.operands;
  for (auto &argument : arguments)
  {
    analyze_args(argument);
    cur_state->rename(argument);
  }

  // Rename the return value to level1, identifying the data object / storage
  // to which the return value should be written. This is important in the case
  // of recursion, in which case the lexical variable (level0) has multiple
  // live instances.
  expr2tc ret_value = call.ret;
  if (!is_nil_expr(ret_value) && !is_empty_type(ret_value->type))
    cur_state->rename_address(ret_value);

  // increase unwinding counter
  ++unwinding_counter;

  // produce a new frame
  assert(!cur_state->call_stack.empty());
  goto_symex_statet::framet &frame =
    cur_state->new_frame(cur_state->source.thread_nr);

  // copy L1 renaming from previous frame
  frame.level1 = cur_state->previous_frame().level1;
  frame.level1.thread_id = cur_state->source.thread_nr;

  give_locals_fresh_instances(goto_function, frame);

  frame.calling_location = cur_state->source;
  frame.entry_guard = cur_state->guard;

  frame.end_of_function = --goto_function.body.instructions.end();
  frame.return_value = ret_value;
  frame.function_identifier = identifier;
  frame.hidden = goto_function.body.hide;

  // Switch source into the callee before assigning arguments so that formal
  // parameter assignments are attributed to the callee, not the call site.
  cur_state->source.is_set = true;
  cur_state->source.pc = goto_function.body.instructions.begin();
  cur_state->source.prog = &goto_function.body;

  // assign arguments (goto_function.type is already IREP2)
  const code_type2t &function_type = to_code_type(goto_function.type);
  frame.va_index = argument_assignments(identifier, function_type, arguments);
  frame.va_cursor = frame.va_index;
  const size_t params = function_type.arguments.size();
  if (frame.va_index != UINT_MAX)
    frame.va_limit =
      frame.va_index + std::max(arguments.size(), params) - params;

  havoc_parameters(interval_domain_state, function_type);
}

// Whether calls through @p type must pass exactly its parameters. A C
// prototype fixes them even when there are none, as in `int (*)(void)`; an
// unprototyped `int (*)()` or a variadic type does not (#40).
static bool fixes_arity(const code_type2t &type)
{
  if (type.ellipsis)
    return false;
  return !type.arguments.empty() ||
         (type.prototyped && config.language.lid == language_idt::C);
}

// Whether one return type is floating-point and the other an integer, so the
// caller would read the value in the wrong format. Pointer and integer returns
// keep the interchange the arguments allow (#40).
static bool returns_differ_in_kind(const type2tc &a, const type2tc &b)
{
  auto is_float = [](const type2tc &t) {
    return is_floatbv_type(t) || is_fixedbv_type(t);
  };
  return is_number_type(a) && is_number_type(b) && is_float(a) != is_float(b);
}

// True if a function of type `candidate` may be called through a function
// pointer whose declared pointed-to type is `declared_type`. Mirrors CBMC's
// remove_function_pointers signature check. An unprototyped `void (*)()`
// matches any target, preserving ESBMC's permissive K&R dispatch
// (regression/esbmc/function_deref_{2,3,4}); in C a prototyped
// `void (*)(void)` does not. Return types are compared in C only where one is
// an integer and the other floating-point, so the common void*/typed-pointer
// casts still match.
static bool function_is_type_compatible(
  const code_type2t &declared_type,
  const code_type2t &candidate,
  const namespacet &ns)
{
  if (
    config.language.lid == language_idt::C &&
    returns_differ_in_kind(declared_type.ret_type, candidate.ret_type))
    return false;

  // A pointer that does not fix the argument count admits any target.
  if (!fixes_arity(declared_type))
    return true;

  // A variadic or unprototyped target accepts the declared arguments.
  if (candidate.arguments.empty() || candidate.ellipsis)
    return true;

  // Both have fixed arity: the counts must match (the #5296 case rejects a
  // 1-argument pointer against a 2-argument target here).
  if (candidate.arguments.size() != declared_type.arguments.size())
    return false;

  // Each declared parameter must match the target's, allowing the same
  // number<->pointer interchange the call site performs in
  // argument_assignments.
  for (std::size_t i = 0; i < declared_type.arguments.size(); ++i)
  {
    const type2tc &a = declared_type.arguments[i];
    const type2tc &b = candidate.arguments[i];
    if (base_type_eq(a, b, ns))
      continue;
    if (!((is_number_type(a) || is_pointer_type(a)) &&
          (is_number_type(b) || is_pointer_type(b))))
      return false;
  }
  return true;
}

// Whether a dereferenced function pointer designates anything callable: the
// two failed-symbol spellings mean the value-set had nothing to offer.
static bool has_call_target(const expr2tc &expr)
{
  if (!is_symbol2t(expr))
    return true;

  const std::string &name = to_symbol2t(expr).thename.as_string();
  return !has_prefix(name, "symex::invalid_object") &&
         name.find("$object") == std::string::npos;
}

static std::list<std::pair<guard2tc, expr2tc>>
get_function_list(const expr2tc &expr)
{
  std::list<std::pair<guard2tc, expr2tc>> l;

  if (is_if2t(expr))
  {
    std::list<std::pair<guard2tc, expr2tc>> l1, l2;
    const if2t &ifexpr = to_if2t(expr);
    expr2tc guardexpr = ifexpr.cond;
    expr2tc notguardexpr = not2tc(guardexpr);

    // Get sub items, them iterate over adding the relevant guard
    l1 = get_function_list(ifexpr.true_value);
    for (auto &it : l1)
      it.first.add(guardexpr);

    l2 = get_function_list(ifexpr.false_value);
    for (auto &it : l2)
      it.first.add(notguardexpr);

    l1.splice(l1.begin(), l2);
    return l1;
  }

  if (is_symbol2t(expr))
  {
    guard2tc guard;
    guard.make_true();
    l.emplace_back(guard, expr);
    return l;
  }

  if (is_typecast2t(expr))
    return get_function_list(to_typecast2t(expr).from);

  log_error(
    "Unexpected irep id {} in function ptr dereference", get_expr_id(expr));
  // So, the function may point at something invalid. If that's the case,
  // wait for a solve-time pointer validity assertion to detect that. Return
  // nothing to call right now.
  return l;
}

void goto_symext::assign_nondet_call_result(
  const expr2tc &ret,
  const guard2tc &guard)
{
  if (is_nil_expr(ret))
    return;
  symex_assign(
    code_assign2tc(
      ret,
      symbol2tc(
        ret->type, "nondet$symex::" + i2string(get_nondet_counter()++))),
    false,
    guard);
}

void goto_symext::claim_compatible_target(const guard2tc &guard)
{
  // C11 6.3.2.3p8: a call through an incompatible type is undefined, so a
  // dropped target must not be the one the pointer holds (#40). The guard is
  // the target's value-set condition: a target the pointer cannot hold, as
  // in #5296, gives a claim that holds. C only, where the types are exact.
  if (
    config.language.lid != language_idt::C ||
    options.get_bool_option("no-pointer-check"))
    return;
  claim(
    not2tc(guard.as_expr()), "function called through an incompatible type");
}

void goto_symext::symex_function_call_deref(const expr2tc &expr)
{
  const code_function_call2t &call = to_code_function_call2t(expr);
  assert(cur_state->top().cur_function_ptr_targets.size() == 0);

  // Indirect function call. The value is dereferenced, so we'll get either an
  // address_of a symbol, or a set of if ireps. For symbols we'll invoke
  // symex_function_call_symbol, when dealing with if's we need to fork and
  // merge.
  if (is_nil_expr(call.function))
  {
    log_error(
      "Function pointer call with no targets; irep: {}", call.pretty(0));
    abort();
  }

  // Generate a list of functions to call. We'll then proceed to call them,
  // and will later on merge them.
  // Closed world: the program we were given is all there is, so a call with no
  // compatible target cannot happen and its path is dead. Decide that on a
  // throwaway copy with the pointer-safety claims suppressed -- the real
  // dereference below records an invalid-pointer claim before we would
  // otherwise learn there is no target, condemning the path first
  // (esbmc/esbmc#604). When a target does exist nothing is skipped: we fall
  // through to the unmodified path and its claims.
  if (options.get_bool_option("closed-world-fnptr"))
  {
    expr2tc probe = call.function;
    dereference(probe, dereferencet::READ, true);
    if (!has_call_target(probe))
    {
      log_status(
        "No target candidate for function call {}; assuming unreachable "
        "(--closed-world-fnptr)",
        from_expr(ns, "", call.function));
      assume(gen_false_expr());
      cur_state->source.pc++;
      return;
    }
  }

  expr2tc func_ptr = call.function;
  dereference(func_ptr, dereferencet::READ);

  // Match the two varieties of failed symbol we can encounter,
  if (
    is_symbol2t(func_ptr) &&
    (has_prefix(
       to_symbol2t(func_ptr).thename.as_string(), "symex::invalid_object") ||
     to_symbol2t(func_ptr).thename.as_string().find("$object") !=
       std::string::npos))
  {
    // Emit warning; perform no function call behavior. Increment PC
    // XXX jmorse - no location information any more.
    log_status(
      "No target candidate for function call {}",
      from_expr(ns, "", call.function));
    // Open world by default: the definition may live in a translation unit we
    // were not given, so the call is skipped and its result left havoc'd.
    // Under --closed-world-fnptr the whole program is assumed present, so no
    // such call can happen and the path is dead (esbmc/esbmc#604).
    if (options.get_bool_option("closed-world-fnptr"))
      assume(gen_false_expr());
    else
      assign_nondet_call_result(call.ret);
    cur_state->source.pc++;
    return;
  }

  // A call with a target is not modelled by the inductive step; a call with
  // none is skipped the same way in both steps and costs the proof nothing.
  if (
    (k_induction || inductive_step) &&
    !options.get_bool_option("disable-inductive-step"))
  {
    log_warning(
      "k-induction does not support function pointer calls yet. "
      "Disabling inductive step");
    options.set_option("disable-inductive-step", true);

    // See the recursion site for the rationale.
    if (inductive_step)
      throw inductive_step_disabled_exceptiont("function pointer call");
  }

  std::list<std::pair<guard2tc, expr2tc>> l = get_function_list(func_ptr);

  // Drop candidates whose signature is incompatible with the declared
  // function-pointer type (#5296). An over-approximated value-set can list
  // address-taken functions of unrelated arity; dispatching a call to such a
  // wrong-arity target silently nondet-fills the missing arguments
  // (argument_assignments), which the solver can turn into a spurious
  // VERIFICATION FAILED. The declared signature is the function operand's type:
  // a code type for the usual dereferenced-pointer call, or a pointer-to-code
  // when the operand is the bare pointer. If the filter would remove every
  // candidate, keep the full list so a frontend type quirk on the real target
  // can never silently skip the call.
  const type2tc &func_type = is_pointer_type(call.function->type)
                               ? to_pointer_type(call.function->type).subtype
                               : call.function->type;
  if (is_code_type(func_type))
  {
    const code_type2t &declared_type = to_code_type(func_type);
    std::list<std::pair<guard2tc, expr2tc>> compatible;
    for (auto &it : l)
      if (
        !is_code_type(it.second->type) ||
        function_is_type_compatible(
          declared_type, to_code_type(it.second->type), ns))
        compatible.push_back(it);
      else
      {
        log_debug(
          "function-pointer",
          "dropping incompatible call target '{}'",
          to_symbol2t(it.second).thename.as_string());
        claim_compatible_target(it.first);
      }

    if (!compatible.empty())
      l = std::move(compatible);
  }

  /* Internal check that all symbols are actually of 'code' type (modulo the
   * guard) */
  auto maybe_called_symbol_is_code [[maybe_unused]] = [this](const auto &elem) {
    const guard2tc &guard = elem.first;
    const symbol2t &sym = to_symbol2t(elem.second);
    if (!guard.is_false() && !is_code_type(sym.type))
    {
      if (guard.is_true())
      {
        log_error(
          "non-code call target '{}' generated at {}",
          sym.thename.as_string(),
          cur_state->source.pc->location);
        return false;
      }

      log_status(
        "non-code call target '{}' generated at {}",
        sym.thename.as_string(),
        cur_state->source.pc->location);
    }
    return true;
  };
  assert(std::all_of(l.begin(), l.end(), maybe_called_symbol_is_code));

  // Store.
  std::list<std::pair<guard2tc, expr2tc>> bodiless;
  for (auto &it : l)
  {
    const symbol2t &sym = to_symbol2t(it.second);
    goto_functionst::function_mapt::const_iterator fit =
      goto_functions.function_map.find(sym.thename);

    if (fit == goto_functions.function_map.end() || !fit->second.body_available)
    {
      bodiless.push_back(it);

      continue; // XXX, find out why this fires on SV-COMP 14 benchmark
      // 32_7a_cilled_true_linux-3.8-rc1-drivers--ata--pata_legacy.ko-main.cil.out.c
      // Where it probably shouldn't, as that var is defined. Module name
      // difference?
    }

    // Set up a merge of the current state into the target function.
    statet::merge_state_listt &merge_state_list =
      cur_state->top().merge_state_map[fit->second.body.instructions.begin()];

    cur_state->top().cur_function_ptr_targets.emplace_back(
      fit->second.body.instructions.begin(), it.second);

    merge_state_list.emplace_back(*cur_state);
    statet::merge_statet &new_state = merge_state_list.back();
    snapshot_interval_domain(new_state);
    expr2tc guardexpr = it.first.as_expr();
    cur_state->rename(guardexpr);
    do_simplify(guardexpr);
    new_state.guard.add(guardexpr);
  }
  havoc_bodyless_targets(call, bodiless);

  cur_state->top().function_ptr_call_loc = cur_state->source.pc;
  cur_state->top().function_ptr_combine_target = cur_state->source.pc;
  cur_state->top().function_ptr_combine_target++;
  cur_state->top().orig_func_ptr_call = expr;

  if (!run_next_function_ptr_target(true))
  {
    // Same rationale as the failed-symbol case above: an empty target list
    // means no compatible definition was found in what we were given.
    if (options.get_bool_option("closed-world-fnptr"))
      assume(gen_false_expr());
    cur_state->source.pc++;
  }
}

bool goto_symext::run_next_function_ptr_target(bool first)
{
  if (cur_state->call_stack.empty())
    return false;

  if (cur_state->top().cur_function_ptr_targets.size() == 0)
    return false;

  // Record a merge - when all function ptr target runs are completed, they'll
  // be merged into the state when the instruction after the func call is run.
  // But, don't do it the first time, or we'll have a merge that's effectively
  // unconditional.
  if (!first)
  {
    statet::merge_state_listt &merge_state_list =
      cur_state->top()
        .merge_state_map[cur_state->top().function_ptr_combine_target];
    merge_state_list.emplace_back(*cur_state);
    snapshot_interval_domain(merge_state_list.back());
  }

  // Take one function ptr target out of the list and jump to it. A previously
  // recorded merge will ensure it gets the right state.
  std::pair<goto_programt::const_targett, expr2tc> p =
    cur_state->top().cur_function_ptr_targets.front();
  cur_state->top().cur_function_ptr_targets.pop_front();

  goto_programt::const_targett target = p.first;
  expr2tc target_symbol = p.second;

  cur_state->guard.make_false();
  cur_state->source.pc = target;

  // Merge pre-function-ptr-call state in immediately.
  merge_gotos();

  // Now switch back to the original call location so that the call appears
  // to originate from there...
  cur_state->source.pc = cur_state->top().function_ptr_call_loc;

  // And setup the function call.
  expr2tc state_call = cur_state->top().orig_func_ptr_call;
  to_code_function_call2t(state_call).function = target_symbol;
  goto_symex_statet::framet &cur_frame = cur_state->top();

  if (cur_state->top().cur_function_ptr_targets.size() == 0)
    cur_frame.orig_func_ptr_call = expr2tc();

  const size_t depth = cur_state->call_stack.size();
  symex_function_call_code(state_call);

  // A target whose body is not entered (e.g. at the recursion bound) never
  // reaches the END_FUNCTION that runs the next target, so run it here.
  // Otherwise the remaining targets are dropped and their merge snapshots
  // stay in this frame.
  if (cur_state->call_stack.size() == depth)
    run_next_function_ptr_target(false);

  return true;
}

bool goto_symext::is_python_gc_object(const symbolt *base) const
{
  if (!base || base->mode != "Python")
    return false;

  const typet &bt = ns.follow(base->get_type());

  // A Python `str` local is modelled as a fixed-size char array (see
  // tuple_handler::get_tuple_type_from_annotation and string_builder). Like
  // user-class instances below, a Python string is an immutable,
  // reference-counted object that is never manually freed and -- per CPython
  // semantics -- stays valid for as long as any reference to it is reachable,
  // including a reference returned from (or otherwise escaping) its defining
  // function. Without this, a string local that isn't eliminated by
  // frontend-level constant folding (e.g. one reassigned under a loop or
  // branch before being returned) is torn down by pop_frame() like a C stack
  // array, and the caller's read through the returned pointer is flagged as
  // an expired-pointer dereference -- a false positive, since CPython would
  // never invalidate that memory (#5571).
  if (bt.is_array() && bt.subtype() == char_type())
    return true;

  if (!bt.is_struct())
    return false;

  // Only user-defined class instances get GC lifetime. Internal Python model
  // aggregates (tuples, dicts, Optional unions) manage their own
  // representation/lifetime and must not have frame teardown skipped. The
  // frontend stamps those aggregates with an explicit kind attribute at
  // type-creation time; see util/python_types.h.
  return !is_python_internal_aggregate(bt);
}

void goto_symext::pop_frame()
{
  assert(!cur_state->call_stack.empty());

  statet::framet &frame = cur_state->top();

  // restore state
  cur_state->source.pc = frame.calling_location.pc;
  cur_state->source.prog = frame.calling_location.prog;

  const bool halted = frame.halted;
  if (!cur_state->guard.is_false() && !halted)
    cur_state->guard = frame.entry_guard;

  // retire locals from L2 renaming
  for (auto const &it : frame.local_variables)
  {
    // The interval domain is keyed by L0 name, so a recursive callee's
    // locals would otherwise overwrite its caller's instances (#8055).
    if (interval_domain_state)
      interval_domain_state->havoc_rec(
        symbol2tc(get_empty_type(), it.base_name));

    // Python objects are garbage-collected (issue #4773): keep user class
    // instances alive past their defining frame so references captured into a
    // returned/escaping aggregate stay valid. Skip tearing down their L2 and
    // value-set bindings; is_live_variable() reports them live to match.
    if (is_python_gc_object(ns.lookup(it.base_name)))
      continue;

    if (art1 && art1->split_structs.is_untracked_field(it.base_name))
    {
      cur_state->level2.retire(it);
      continue;
    }

    type2tc ptr = pointer_type2tc(pointer_type2());
    expr2tc l1_sym = symbol2tc(ptr, it.base_name);
    frame.level1.get_ident_name(l1_sym);

    // Erase from level 1 propagation, with the member and element entries an
    // aggregate local keeps (#9060)
    if (const symbolt *local = ns.lookup(it.base_name))
      cur_state->value_set.erase_object(
        to_symbol2t(l1_sym).get_symbol_name(), local->get_type2());
    else
      cur_state->value_set.erase(to_symbol2t(l1_sym).get_symbol_name());

    cur_state->level2.retire(it);

    // Construct an l1 name on the fly - this is a temporary hack for when
    // the value set is storing things in a not-an-irep-idt form.
    expr2tc tmp_expr = symbol2tc(
      get_empty_type(), it.base_name, it.lev, it.l1_num, 0, it.t_num, 0);
    cur_state->value_set.erase(to_symbol2t(tmp_expr).get_symbol_name());
  }

  for (const expr2tc &ptr : frame.alloca_objects)
    invalidate_object(ptr);

  // decrease recursion unwinding counter
  if (!frame.function_identifier.empty())
    --cur_state->function_unwind[frame.function_identifier];

  cur_state->pop_frame();
  if (halted && !cur_state->call_stack.empty())
    cur_state->top().halted = true;
}

void goto_symext::symex_end_of_function()
{
  pop_frame();
}

bool goto_symext::make_return_assignment(expr2tc &assign, const expr2tc &code)
{
  statet::framet &frame = cur_state->top();
  const code_return2t &ret = to_code_return2t(code);

  if (!is_nil_expr(ret.operand))
  {
    expr2tc value = split_read(ret.operand);

    dereference(value, dereferencet::READ);

    if (!is_nil_expr(frame.return_value))
    {
      assign = code_assign2tc(frame.return_value, value);

      if (frame.return_value->type != value->type)
      {
        expr2tc cast = typecast2tc(frame.return_value->type, value);
        assign = code_assign2tc(frame.return_value, cast);
      }

      return true;
    }
  }
  else if (!is_nil_expr(frame.return_value))
  {
    log_error("return with unexpected value");
    abort();
  }

  return false;
}

void goto_symext::symex_return(const expr2tc &code)
{
  if (validate_witness && memory_leak_check && !no_reachable_memleak)
    symex_witness_main_return();

  // we treat this like an unconditional
  // goto to the end of the function

  // put into state-queue
  statet::merge_state_listt &merge_state_list =
    cur_state->top().merge_state_map[cur_state->top().end_of_function];

  // The interval domain does not see the write to the caller's lhs (#8055).
  if (interval_domain_state && !is_nil_expr(cur_state->top().return_value))
    interval_domain_state->havoc_rec(cur_state->top().return_value);

  merge_state_list.emplace_back(*cur_state);
  record_parked_path(
    cur_state->top().end_of_function, std::prev(merge_state_list.end()));
  snapshot_interval_domain(merge_state_list.back());

  // check whether the stack limit and return
  // value optimization have been activated.
  if (stack_checks_enabled() && no_return_value_opt)
    code->foreach_operand([this](const expr2tc &e) { check_stack_size(e); });

  // kill this one
  cur_state->guard.make_false();
}
