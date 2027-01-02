#include <algorithm>
#include <cassert>
#include <set>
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
// The name at the end of a mangled identifier: `exit` for `c:@F@exit`, `foo`
// for `c:main.c@F@foo`.
std::string trailing_symbol_name(const irep_idt &identifier)
{
  const std::string &s = identifier.as_string();
  const std::string::size_type at = s.rfind('@');
  return at == std::string::npos ? s : s.substr(at + 1);
}

// Whether a call to this function ends the path. The models of exit(), abort()
// and the like do so with `__ESBMC_assume(0)` (src/c2goto/library/stdlib.c),
// which the walk below, limited to the caller's body, does not see. Without
// this, a recursion whose base case calls one of them would be reported as
// CWE-674.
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
  return terminators.contains(trailing_symbol_name(identifier));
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

bool declared_noreturn(const namespacet &ns, const irep_idt &identifier)
{
  const symbolt *s = ns.lookup(identifier);
  return s && s->get_type().get_bool("#noreturn");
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
  return declared_noreturn(ns, identifier) &&
         !resume_elsewhere.contains(trailing_symbol_name(identifier));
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

// Looks for the base case of a recursion: a path that leaves the function, by
// END_FUNCTION or a call that ends the path, without a direct call of the
// function itself first. A recursion with none never ends (CWE-674
// "Uncontrolled Recursion") rather than being merely deep. The walk follows
// get_successors() and ignores whether a branch is feasible, so the base case
// in `if (0) return 0;` counts as long as constant folding keeps the branch. A
// call ends the path if its name is in is_terminating_call, if its function is
// declared noreturn, or if the body of its function reaches such a call. The
// result only chooses the comment of a claim that is made at the recursion
// bound in either case.
class base_case_findert
{
public:
  base_case_findert(
    const goto_functionst &functions,
    const namespacet &ns,
    const irep_idt &recursive)
    : functions(functions), ns(ns), recursive(recursive)
  {
  }

  bool has_base_case()
  {
    return leaves(recursive, true);
  }

private:
  // Whether a path from the entry of \p function ends, or with \p by_return
  // returns, before it calls the recursive function.
  bool leaves(const irep_idt &function, bool by_return)
  {
    const auto it = functions.function_map.find(function);
    if (it == functions.function_map.end() || !walked.insert(function).second)
      return false;
    const goto_programt &body = it->second.body;
    if (body.instructions.empty())
      return by_return;

    std::unordered_set<const goto_programt::instructiont *> visited;
    std::vector<goto_programt::const_targett> work{body.instructions.begin()};
    while (!work.empty())
    {
      const goto_programt::const_targett cur = work.back();
      work.pop_back();
      if (!visited.insert(&*cur).second)
        continue;
      if (cur->is_end_function() && by_return)
        return true;
      const irep_idt callee = called_function(*cur);
      // An exit behind a self-call needs that call to return first.
      if (callee == recursive)
        continue;
      if (!callee.empty() && ends_path(callee))
        return true;
      goto_programt::const_targetst succs;
      body.get_successors(cur, succs);
      for (const auto &s : succs)
        if (s != body.instructions.end())
          work.push_back(s);
    }
    return false;
  }

  bool ends_path(const irep_idt &callee)
  {
    return is_terminating_call(callee) || declared_noreturn(ns, callee) ||
           leaves(callee, false);
  }

  // The function a call names, or "" for any other instruction.
  static irep_idt called_function(const goto_programt::instructiont &i)
  {
    if (!i.is_function_call())
      return irep_idt();
    const expr2tc &function = to_code_function_call2t(i.code).function;
    return is_symbol2t(function) ? to_symbol2t(function).thename : irep_idt();
  }

  const goto_functionst &functions;
  const namespacet &ns;
  const irep_idt &recursive;
  std::unordered_set<irep_idt, irep_id_hash> walked;
};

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

// Whether a function defined in another translation unit can name the object
// @p s. clang puts the file name after "c:" in the USR of a declaration with
// internal or no linkage (C11 6.2.2), so "c:@" marks external linkage, also for
// a C++ static data member, which file_local does not tell from a file static.
// The objects of the standard library, such as std::cout, are left out.
bool is_external_object(const symbolt &s)
{
  return s.static_lifetime && s.lvalue && !s.is_type &&
         !s.get_type().is_code() && !is_reference(s.get_type()) &&
         has_prefix(s.id.as_string(), "c:@") &&
         !has_prefix(s.id.as_string(), "c:@N@std@") &&
         !s.id.as_string().contains("__ESBMC_");
}

// A nondet value for @p object that keeps its vtable pointers: they are set
// when it is constructed, and no write to a member changes them.
expr2tc nondet_object(const namespacet &ns, const expr2tc &object)
{
  const type2tc type = ns.follow(object->type);
  if (!is_struct_type(type))
    return gen_nondet(object->type);
  const struct_type2t &s = to_struct_type(type);
  std::vector<expr2tc> members;
  for (size_t i = 0; i < s.members.size(); ++i)
  {
    const expr2tc member = member2tc(s.members[i], object, s.member_names[i]);
    members.push_back(
      id2string(s.member_names[i]).ends_with("::@vtable_pointer")
        ? member
        : nondet_object(ns, member));
  }
  return constant_struct2tc(type, members);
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
  const auto add_pointees = [&](const expr2tc &pointer) {
    if (!is_pointer_type(pointer))
      return;
    internal_deref_items.clear();
    expr2tc deref = dereference2tc(get_empty_type(), pointer);
    dereference(deref, dereferencet::INTERNAL_HAVOC, true);
    collect_write_targets(cur_state->guard, targets);
  };
  for (size_t i = 0; i < call.operands.size(); ++i)
  {
    const expr2tc &arg = call.operands[i];
    if (!is_nil_expr(arg) && !points_to_const(symbol, i))
      add_pointees(arg);
  }

  // A compiler builtin writes only through its arguments.
  if (!has_prefix(name, "__builtin_"))
    ns.get_context().foreach_operand_in_order([&](const symbolt &s) {
      if (!is_external_object(s))
        return;
      const expr2tc global = symbol2tc(migrate_symbol_type(s), s.id);
      if (!s.get_type().subtype().cmt_constant())
        add_pointees(global);
      targets.push_back({global, cur_state->guard});
    });

  for (const write_targett &target : targets)
  {
    // A string literal, a function or a const static is not written.
    if (
      !is_symbol2t(target.object) || is_code_type(target.object->type) ||
      is_read_only(target.object))
      continue;
    symex_assign(
      code_assign2tc(target.object, nondet_object(ns, target.object)),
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

void goto_symext::recursion_bound(const irep_idt &identifier)
{
  if (!no_unwinding_assertions)
  {
    // Only a recursion with no reachable base case gets the comment that maps
    // to CWE-674; one that reached the bound stays unmapped.
    if (!base_case_findert(goto_functions, ns, identifier).has_base_case())
      claim(
        gen_false_expr(),
        "uncontrolled recursion in " + get_pretty_name(identifier.as_string()));
    else
      claim(gen_false_expr(), "recursion unwinding assertion");

    // The cut path must stay dead after the caller returns (#11263). Not so
    // under --partial-order without --deadlock-check: its memory model reads a
    // path that ends early as a finished thread.
    if (!options.get_bool_option("partial-order"))
    {
      expr2tc now_guard = cur_state->guard.as_expr();
      expr2tc not_now = not2tc(now_guard);
      target->assumption(now_guard, not_now, cur_state->source, first_loop);
      cur_state->guard.make_false();
    }
    else if (
      options.get_bool_option("deadlock-check") &&
      halt_thread_at_bound(gen_true_expr()))
      cur_state->guard.make_false();
  }
  else
  {
    note_bounded_loop_truncation();
    if (halt_thread_at_bound(gen_true_expr()))
      cur_state->guard.make_false();
    else
    {
      expr2tc now_guard = cur_state->guard.as_expr();
      expr2tc not_now = not2tc(now_guard);
      target->assumption(now_guard, not_now, cur_state->source, first_loop);
    }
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

      options.set_option("disable-inductive-step", true);

      // The encoding of a running inductive step would be unsound, so stop now.
      // The strategy layer then reports UNKNOWN rather than a contradictory
      // verdict.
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

  if (
    (is_number_type(arg_type) || is_pointer_type(arg_type)) &&
    (is_number_type(rhs->type) || is_pointer_type(rhs->type)))
    return typecast2tc(arg_type, rhs);

  // Python passes objects by reference, but an annotation such as
  // `def __init__(self, f: Foo)` declares a struct parameter.
  if (is_pointer_type(rhs->type) && is_struct_type(arg_type))
  {
    type2tc ptr_subtype = to_pointer_type(rhs->type).subtype;

    while (is_symbol_type(ptr_subtype))
    {
      const symbol_type2t &sym_type = to_symbol_type(ptr_subtype);
      symbolt const *sym = ns.lookup(sym_type.symbol_name);
      if (sym)
        ptr_subtype = migrate_symbol_type(*sym);
      else
        break;
    }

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
  std::vector<expr2tc>::const_iterator it1 = arguments.begin();

  for (unsigned int name_idx = 0; name_idx < function_type.arguments.size();
       ++name_idx)
  {
    const irep_idt &identifier = function_type.argument_names[name_idx];

    // The call passes too few arguments, as through a function pointer without
    // a prototype, `void (*g)()`. The missing ones are nondeterministic; extra
    // ones are dropped below.
    if (it1 == arguments.end())
    {
      log_warning(
        "function call to '{}': missing argument for parameter '{}'; "
        "modelled as nondet",
        id2string(function_identifier),
        id2string(identifier));

      if (!identifier.empty())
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
    if (identifier.empty())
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

      expr2tc lhs = symbol2tc(function_type.arguments[name_idx], identifier);
      symex_decl(code_decl2tc(lhs->type, identifier));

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
    // The types of the variadic arguments may differ from call to call. Build
    // the prefix once, not at every probe.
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

      symbolt symbol;
      symbol.id = identifier;
      symbol.name = "va_arg" + std::to_string(va_count);
      set_symbol_type(symbol, (*it1)->type);

      if (new_context.move(symbol))
      {
        log_error("Couldn't add new va_arg symbol");
        abort();
      }
      symex_decl(code_decl2tc((*it1)->type, identifier));

      expr2tc sym = symbol2tc((*it1)->type, identifier);
      cur_state->top().level1.get_ident_name(sym);

      // TODO: Should we hide it (true means hidden)?
      symex_assign(code_assign2tc(sym, *it1), true);
    }
  }
  else if (it1 != arguments.end())
  {
    // Extra arguments are ignored.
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

/// For every earlier application of this callee, assume that equal arguments
/// give an equal result (Ackermann's reduction). This is the defining property
/// of an uninterpreted function, so it is sound, and stating it here keeps a
/// symbol over tuples out of the solver (#6965). The operands must be
/// comparable, so aggregates get no congruence.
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
  // The value is an arbitrary but fixed function of the arguments. The
  // "__CPROVER_" prefix is CBMC's. As in CBMC, a body is ignored with its side
  // effects; both prefixes are reserved, so no valid program relies on one. In
  // a mangled identifier such as "c:@F@__ESBMC_uninterpreted_equals" the C name
  // follows the last '@'.
  const std::string &mangled = identifier.as_string();
  std::string name = mangled.substr(mangled.rfind('@') + 1);
  if (
    !has_prefix(name, "__ESBMC_uninterpreted_") &&
    !has_prefix(name, "__CPROVER_uninterpreted_"))
    return false;

  // The call is still handled on a dead path, but must add no result or
  // congruence history, which would burden every later live call. The native
  // prefix gets here under a false guard because run_intrinsic does; a call
  // through a function pointer can as well.
  if (cur_state->guard.is_false())
    return true;

  // A void function has no result to constrain; its body is still skipped.
  if (is_nil_expr(call.ret))
    return true;

  std::vector<expr2tc> arguments = call.operands;
  for (auto &argument : arguments)
  {
    cur_state->rename(argument);
    do_simplify(argument);
  }

  // A solver can declare an uninterpreted function only over scalar sorts. A
  // pointer or an aggregate becomes a tuple, which
  // mk_smt_uninterpreted_function cannot encode and which aborts the backend
  // (#5369), as with a `const void *` argument of a hash function. For those,
  // use a nondeterministic result and state congruence below where the operands
  // are comparable.
  bool uf_encodable = is_number_type(call.ret->type);
  for (const expr2tc &argument : arguments)
    uf_encodable = uf_encodable && is_number_type(argument->type);

  expr2tc result;
  if (uf_encodable)
  {
    // The SMT backend enforces congruence, natively or by Ackermann's
    // reduction, so no history is kept here. The full mangled identifier is the
    // key, so that two symbols with the same C name are not tied together.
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

  if (symex_uninterpreted_function(call, identifier))
  {
    cur_state->source.pc++;
    return;
  }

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

  // Each of the k self-calls of a k-way recursion (e.g. Fibonacci) can recurse
  // to depth N, so --unwind N gives O(k^N) inlinings. A bound of D+1 suffices,
  // where D is the largest depth the inputs allow.
  if (get_unwind_recursion(identifier, unwinding_counter))
  {
    recursion_bound(identifier);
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

    /* --unknown-method-args-check: a call of an unknown function invalidates
     * the pointers passed to it; invalidating every pointer would be too
     * strict. Two refinements are missing: pointers reachable through the
     * arguments should be invalid as well, and CHERI lets the function change
     * only memory within a capability's permissions. */
    if (options.get_bool_option("unknown-method-args-check"))
    {
      for (const expr2tc &argument : call.operands)
      {
        if (is_pointer_type(argument->type) && is_assignable(argument))
        {
          type2tc ptr_type = pointer_type2tc(get_empty_type());
          expr2tc invalid_object = symbol2tc(ptr_type, "INVALID");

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

  // Read the arguments before the locals of the callee get their names.
  std::vector<expr2tc> arguments = call.operands;
  for (auto &argument : arguments)
  {
    analyze_args(argument);
    cur_state->rename(argument);
  }

  // Fix the L1 instance the result is written to: in a recursion the variable
  // has several live instances.
  expr2tc ret_value = call.ret;
  if (!is_nil_expr(ret_value) && !is_empty_type(ret_value->type))
    cur_state->rename_address(ret_value);

  ++unwinding_counter;

  assert(!cur_state->call_stack.empty());
  goto_symex_statet::framet &frame =
    cur_state->new_frame(cur_state->source.thread_nr);

  frame.level1 = cur_state->previous_frame().level1;
  frame.level1.thread_id = cur_state->source.thread_nr;

  give_locals_fresh_instances(goto_function, frame);

  frame.calling_location = cur_state->source;
  frame.entry_guard = cur_state->guard;

  frame.end_of_function = --goto_function.body.instructions.end();
  frame.return_value = ret_value;
  frame.function_identifier = identifier;
  frame.hidden = goto_function.body.hide;

  // Enter the callee first, so that the assignments of its parameters are
  // attributed to it and not to the call.
  cur_state->source.is_set = true;
  cur_state->source.pc = goto_function.body.instructions.begin();
  cur_state->source.prog = &goto_function.body;

  // goto_function.type is already IREP2.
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

// Whether a function of type `candidate` may be called through a pointer to
// `declared_type`; follows CBMC's remove_function_pointers. An unprototyped
// `void (*)()` matches any target (regression/esbmc/function_deref_{2,3,4}); in
// C, a prototyped `void (*)(void)` does not. Return types are compared only in
// C, and only an integer against a floating-point type, so the common casts
// between void* and typed pointers still match.
static bool function_is_type_compatible(
  const code_type2t &declared_type,
  const code_type2t &candidate,
  const namespacet &ns)
{
  if (
    config.language.lid == language_idt::C &&
    returns_differ_in_kind(declared_type.ret_type, candidate.ret_type))
    return false;

  if (!fixes_arity(declared_type))
    return true;

  // A target that is variadic or lists no parameters accepts any arguments.
  if (candidate.arguments.empty() || candidate.ellipsis)
    return true;

  // The counts must match (#5296).
  if (candidate.arguments.size() != declared_type.arguments.size())
    return false;

  // Allow the conversions between numbers and pointers that
  // argument_assignments makes.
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
         !name.contains("$object");
}

static std::list<std::pair<guard2tc, expr2tc>>
get_function_list(const expr2tc &expr)
{
  std::list<std::pair<guard2tc, expr2tc>> l;

  if (is_if2t(expr))
  {
    std::list<std::pair<guard2tc, expr2tc>> l1;
    std::list<std::pair<guard2tc, expr2tc>> l2;
    const if2t &ifexpr = to_if2t(expr);
    expr2tc guardexpr = ifexpr.cond;
    expr2tc notguardexpr = not2tc(guardexpr);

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
  // The pointer may be invalid here. A pointer-validity claim reports that, so
  // there is nothing to call.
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

std::list<std::pair<guard2tc, expr2tc>>
goto_symext::targets_named_on_path(const expr2tc &function)
{
  std::list<std::pair<guard2tc, expr2tc>> targets;
  expr2tc pointer =
    is_dereference2t(function) ? to_dereference2t(function).value : function;
  if (!is_pointer_type(pointer))
    return targets;
  // The call has claimed that the pointer itself can be read.
  dereference(pointer, dereferencet::READ, true);
  pointer = split_rewrite(pointer);

  std::set<irep_idt> seen;
  const std::function<void(const expr2tc &)> collect = [&](const expr2tc &e) {
    if (is_nil_expr(e))
      return;
    if (!is_address_of2t(e) || !is_symbol2t(to_address_of2t(e).ptr_obj))
    {
      e->foreach_operand(collect);
      return;
    }
    const expr2tc &object = to_address_of2t(e).ptr_obj;
    const irep_idt &name = to_symbol2t(object).thename;
    const auto it = goto_functions.function_map.find(name);
    if (
      !is_code_type(object) || it == goto_functions.function_map.end() ||
      !it->second.body_available || !seen.insert(name).second)
      return;
    guard2tc guard;
    guard.make_true();
    guard.add(equality2tc(pointer, typecast2tc(pointer->type, e)));
    targets.emplace_back(guard, object);
  };
  path_conditions()(collect);
  return targets;
}

std::list<std::pair<guard2tc, expr2tc>>
goto_symext::call_targets(const expr2tc &function, bool &known)
{
  // --closed-world-fnptr: the whole program is given, so a call with no
  // compatible target cannot happen and its path is dead. Decide that without
  // the pointer-safety claims: they would first claim that the pointer is
  // invalid (#604). If there is a target, nothing is skipped.
  const bool closed_world = options.get_bool_option("closed-world-fnptr");
  expr2tc func_ptr = function;
  dereference(func_ptr, dereferencet::READ, closed_world);
  known = has_call_target(func_ptr);
  // What the pointer holds is unknown, but a condition on the path may compare
  // it with a function, as `if (p == f) p();` does (#14511).
  std::list<std::pair<guard2tc, expr2tc>> named;
  if (!known)
    named = targets_named_on_path(function);
  if (closed_world && (known || !named.empty()))
  {
    func_ptr = function;
    dereference(func_ptr, dereferencet::READ);
  }
  return known ? get_function_list(func_ptr) : named;
}

void goto_symext::skip_call_without_target(const code_function_call2t &call)
{
  // XXX jmorse - no location information any more.
  const std::string call_expr = from_expr(ns, "", call.function);
  if (options.get_bool_option("closed-world-fnptr"))
  {
    log_status(
      "No target candidate for function call {}; assuming unreachable "
      "(--closed-world-fnptr)",
      call_expr);
    assume(gen_false_expr());
  }
  else
  {
    // The definition may be in a translation unit we were not given, so skip
    // the call and leave its result nondeterministic.
    log_status("No target candidate for function call {}", call_expr);
    assign_nondet_call_result(call.ret);
  }
  cur_state->source.pc++;
}

void goto_symext::pass_unknown_target(
  const expr2tc &ret,
  const std::list<std::pair<guard2tc, expr2tc>> &targets)
{
  if (options.get_bool_option("closed-world-fnptr"))
    return;
  const guard2tc entry = cur_state->guard;
  for (const auto &target : targets)
  {
    expr2tc other = not2tc(target.first.as_expr());
    cur_state->rename(other);
    do_simplify(other);
    cur_state->guard.add(other);
  }
  assign_nondet_call_result(ret, cur_state->guard);
  statet::merge_state_listt &merge_state_list =
    cur_state->top().merge_state_map[std::next(cur_state->source.pc)];
  merge_state_list.emplace_back(*cur_state);
  snapshot_interval_domain(merge_state_list.back());
  cur_state->guard = entry;
}

void goto_symext::symex_function_call_deref(const expr2tc &expr)
{
  const code_function_call2t &call = to_code_function_call2t(expr);
  assert(cur_state->top().cur_function_ptr_targets.empty());

  if (is_nil_expr(call.function))
  {
    log_error(
      "Function pointer call with no targets; irep: {}", call.pretty(0));
    abort();
  }

  bool known_target = false;
  std::list<std::pair<guard2tc, expr2tc>> l =
    call_targets(call.function, known_target);
  const bool has_target = known_target || !l.empty();

  // A call with a target is not modelled by the inductive step. One that never
  // has a target is skipped the same way in both steps and costs the proof
  // nothing. For any other, the step may have lost the target to a havoc.
  if (
    (k_induction || inductive_step) &&
    (has_target || !cur_state->source.pc->may_stay_unresolved) &&
    !options.get_bool_option("disable-inductive-step"))
  {
    log_warning(
      "k-induction does not support function pointer calls yet. "
      "Disabling inductive step");
    options.set_option("disable-inductive-step", true);

    // See get_unwind_recursion for the reason.
    if (inductive_step)
      throw inductive_step_disabled_exceptiont("function pointer call");
  }

  if (!has_target)
  {
    skip_call_without_target(call);
    return;
  }

  const std::list<std::pair<guard2tc, expr2tc>> named = l;

  // Drop the targets whose signature is incompatible with the pointer's
  // (#5296). The value set can list functions of another arity, whose missing
  // arguments would be nondeterministic and could give a false alarm. The
  // operand has a code type, or a pointer to one if it is the bare pointer. If
  // no target is left keep them all, so that a quirk in the frontend's types
  // cannot skip the call.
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

  /* Every target the guard allows must have a code type. */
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

    // Park the current state at the entry of the target.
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
  if (!known_target)
    pass_unknown_target(call.ret, named);

  cur_state->top().function_ptr_call_loc = cur_state->source.pc;
  cur_state->top().function_ptr_combine_target = cur_state->source.pc;
  cur_state->top().function_ptr_combine_target++;
  cur_state->top().orig_func_ptr_call = expr;

  if (!run_next_function_ptr_target(true))
  {
    // As for a failed symbol above.
    if (options.get_bool_option("closed-world-fnptr"))
      assume(gen_false_expr());
    cur_state->source.pc++;
  }
}

bool goto_symext::run_next_function_ptr_target(bool first)
{
  if (cur_state->call_stack.empty())
    return false;

  if (cur_state->top().cur_function_ptr_targets.empty())
    return false;

  // Merge the state after each target at the instruction that follows the call.
  // Not before the first target: that merge would be unconditional.
  if (!first)
  {
    statet::merge_state_listt &merge_state_list =
      cur_state->top()
        .merge_state_map[cur_state->top().function_ptr_combine_target];
    merge_state_list.emplace_back(*cur_state);
    snapshot_interval_domain(merge_state_list.back());
  }

  // Take the next target. The state parked at its entry gives it the state
  // before the call.
  std::pair<goto_programt::const_targett, expr2tc> p =
    cur_state->top().cur_function_ptr_targets.front();
  cur_state->top().cur_function_ptr_targets.pop_front();

  goto_programt::const_targett target = p.first;
  expr2tc target_symbol = p.second;

  cur_state->guard.make_false();
  cur_state->source.pc = target;

  merge_gotos();

  // The call must appear to come from its original location.
  cur_state->source.pc = cur_state->top().function_ptr_call_loc;

  expr2tc state_call = cur_state->top().orig_func_ptr_call;
  to_code_function_call2t(state_call).function = target_symbol;
  goto_symex_statet::framet &cur_frame = cur_state->top();

  if (cur_state->top().cur_function_ptr_targets.empty())
    cur_frame.orig_func_ptr_call = expr2tc();

  const size_t depth = cur_state->call_stack.size();
  symex_function_call_code(state_call);

  // A target whose body is not entered, e.g. at the recursion bound, does not
  // reach the END_FUNCTION that runs the next one, so run it here.
  if (cur_state->call_stack.size() == depth)
    run_next_function_ptr_target(false);

  return true;
}

bool goto_symext::is_python_gc_object(const symbolt *base) const
{
  if (!base || base->mode != "Python")
    return false;

  const typet &bt = ns.follow(base->get_type());

  // A Python `str` local is a char array (see get_tuple_type_from_annotation in
  // tuple_handler, and string_builder). Python keeps a string valid while a
  // reference to it is reachable, also one returned from the function. Tearing
  // the array down like a C one would report a false expired-pointer
  // dereference (#5571).
  if (bt.is_array() && bt.subtype() == char_type())
    return true;

  if (!bt.is_struct())
    return false;

  // Only instances of user classes. The internal aggregates (tuples, dicts,
  // Optional unions) manage their own lifetime; the frontend marks them, see
  // util/lang/python_types.h.
  return !is_python_internal_aggregate(bt);
}

void goto_symext::pop_frame()
{
  assert(!cur_state->call_stack.empty());

  statet::framet &frame = cur_state->top();

  cur_state->source.pc = frame.calling_location.pc;
  cur_state->source.prog = frame.calling_location.prog;

  const bool halted = frame.halted;
  if (!cur_state->guard.is_false() && !halted)
    cur_state->guard = frame.entry_guard;

  for (auto const &it : frame.local_variables)
  {
    // The interval domain is keyed by L0 name, so a recursive callee's
    // locals would otherwise overwrite its caller's instances (#8055).
    if (interval_domain_state)
      interval_domain_state->havoc_rec(
        symbol2tc(get_empty_type(), it.base_name));

    // Python objects are garbage-collected (#4773): keep the bindings of one
    // that may have escaped. is_live_variable() reports it live to match.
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

    // Also erase the member and element entries an aggregate keeps (#9060).
    if (const symbolt *local = ns.lookup(it.base_name))
      cur_state->value_set.erase_object(
        to_symbol2t(l1_sym).get_symbol_name(), local->get_type2());
    else
      cur_state->value_set.erase(to_symbol2t(l1_sym).get_symbol_name());

    cur_state->level2.retire(it);

    // Temporary hack: build the L1 name here, since the value set does not key
    // its entries by irep_idt.
    expr2tc tmp_expr = symbol2tc(
      get_empty_type(), it.base_name, it.lev, it.l1_num, 0, it.t_num, 0);
    cur_state->value_set.erase(to_symbol2t(tmp_expr).get_symbol_name());
  }

  for (const expr2tc &ptr : frame.alloca_objects)
    invalidate_object(ptr);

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

  // A return is a goto to the end of the function.
  statet::merge_state_listt &merge_state_list =
    cur_state->top().merge_state_map[cur_state->top().end_of_function];

  // The interval domain does not see the write to the caller's lhs (#8055).
  if (interval_domain_state && !is_nil_expr(cur_state->top().return_value))
    interval_domain_state->havoc_rec(cur_state->top().return_value);

  merge_state_list.emplace_back(*cur_state);
  record_parked_path(
    cur_state->top().end_of_function, std::prev(merge_state_list.end()));
  snapshot_interval_domain(merge_state_list.back());

  if (stack_checks_enabled() && no_return_value_opt)
    code->foreach_operand([this](const expr2tc &e) { check_stack_size(e); });

  cur_state->guard.make_false();
}
