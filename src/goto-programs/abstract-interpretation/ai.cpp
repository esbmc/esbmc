/// \file
/// Abstract Interpretation

#include "ai.h"

#include <algorithm>
#include <cassert>
#include <functional>
#include <memory>
#include <sstream>
#include <goto-programs/call_compatibility.h>
#include <irep2/irep2_utils.h>
#include <unordered_set>

#include <util/irep/std_code.h>
#include <util/irep/std_expr.h>
#include <util/base/prefix.h>
#include <util/config/config.h>
#include <string_view>

void ai_baset::output(const goto_functionst &goto_functions, std::ostream &out)
  const
{
  forall_goto_functions (f_it, goto_functions)
  {
    if (f_it->second.body_available)
    {
      out << "////\n";
      out << "//// Function: " << f_it->first << "\n";
      out << "////\n";
      out << "\n";

      forall_goto_program_instructions (i_it, f_it->second.body)
      {
        out << i_it->location_number << " " << i_it->location << "\n";

        abstract_state_before(i_it)->output(out);
        out << "\n";
        i_it->output_instruction(*migrate_namespace_lookup, "", out);
        out << "\n";
      }
    }
  }
}

void ai_baset::entry_state(const goto_functionst &goto_functions)
{
  // find the 'entry function'

  goto_functionst::function_mapt::const_iterator f_it =
    goto_functions.function_map.find(goto_functions.main_id());

  if (f_it != goto_functions.function_map.end())
    entry_state(f_it->second.body);
}

void ai_baset::entry_state(const goto_programt &goto_program)
{
  // The first instruction of 'goto_program' is the entry point
  get_state(goto_program.instructions.begin()).make_entry();
}

void ai_baset::initialize(const goto_functiont &goto_function)
{
  initialize(goto_function.body);
}

void ai_baset::initialize(const goto_programt &goto_program)
{
  // we mark everything as unreachable as starting point

  forall_goto_program_instructions (i_it, goto_program)
    get_state(i_it).make_bottom();
}

void ai_baset::initialize(
  const goto_functionst &goto_functions,
  const namespacet &ns)
{
  forall_goto_functions (it, goto_functions)
    initialize(it->second);
  build_pointer_calls(goto_functions, ns);
  pointer_call_reached = false;
  find_call_cycles(goto_functions);
  taken.emplace();
  forall_goto_functions (f_it, goto_functions)
    forall_goto_program_instructions (i_it, f_it->second.body)
    {
      get_address_taken(i_it->code, *taken);
      get_address_taken(i_it->guard, *taken);
    }
  find_writes(goto_functions);
}

std::set<irep_idt> address_taken_functions(const goto_functionst &functions)
{
  std::unordered_set<irep_idt, irep_id_hash> taken;
  const auto reachable = reachable_functions(functions);
  forall_goto_functions (f, functions)
    if (reachable.count(f->first))
      forall_goto_program_instructions (it, f->second.body)
      {
        get_address_taken(it->code, taken);
        get_address_taken(it->guard, taken);
      }
  std::erase_if(taken, [&functions](const irep_idt &id) {
    return !functions.function_map.count(id);
  });
  return {taken.begin(), taken.end()};
}

const irep_idt ai_baset::pointer_call_id = "ai::pointer_call";

const irep_idt &ai_baset::callee_of(const code_function_call2t &call) const
{
  if (is_symbol2t(call.function))
    return to_symbol2t(call.function).thename;
  return enter_pointer_calls ? pointer_call_of.at(call.function->type)
                             : pointer_call_id;
}

/// The type of the functions that an expression of type @p type designates, or
/// nullptr.
static const code_type2t *called_type(const type2tc &type)
{
  const type2tc &t =
    is_pointer_type(type) ? to_pointer_type(type).subtype : type;
  return is_code_type(t) ? &to_code_type(t) : nullptr;
}

/// Adds to @p recast the functions whose address @p expr casts to a type that
/// does not tell how they are called.
static void get_recast_functions(
  const expr2tc &expr,
  const namespacet &ns,
  std::set<irep_idt> &recast)
{
  if (is_nil_expr(expr))
    return;
  if (is_typecast2t(expr))
  {
    expr2tc from = to_typecast2t(expr).from;
    while (is_typecast2t(from))
      from = to_typecast2t(from).from;
    if (is_address_of2t(from) && is_symbol2t(to_address_of2t(from).ptr_obj))
    {
      const symbol2t &f = to_symbol2t(to_address_of2t(from).ptr_obj);
      const code_type2t *to = called_type(expr->type);
      if (
        is_code_type(f.type) &&
        (!to || !fixes_arity(*to) ||
         !function_is_type_compatible(*to, to_code_type(f.type), ns)))
        recast.insert(f.thename);
    }
  }
  expr->foreach_operand(
    [&](const expr2tc &op) { get_recast_functions(op, ns, recast); });
}

/// A call through a pointer enters the functions that symex would call: those
/// whose type fits the pointer's, or all if none does. A function whose address
/// is cast to a type that it does not fit is one more target of every call, as
/// symex enters it if the pointer can hold nothing else.
void ai_baset::build_pointer_calls(
  const goto_functionst &goto_functions,
  const namespacet &ns)
{
  pointer_calls.clear();
  pointer_call_of.clear();
  if (!enter_pointer_calls)
    return;

  const std::set<irep_idt> taken_functions =
    address_taken_functions(goto_functions);
  std::set<irep_idt> recast;
  forall_goto_functions (f_it, goto_functions)
    forall_goto_program_instructions (i_it, f_it->second.body)
    {
      get_recast_functions(i_it->code, ns, recast);
      get_recast_functions(i_it->guard, ns, recast);
    }

  std::map<std::vector<irep_idt>, irep_idt> body_of;
  forall_goto_functions (f_it, goto_functions)
    forall_goto_program_instructions (i_it, f_it->second.body)
    {
      if (!i_it->is_function_call())
        continue;
      const expr2tc &function = to_code_function_call2t(i_it->code).function;
      if (is_symbol2t(function) || pointer_call_of.count(function->type))
        continue;

      const code_type2t *type = called_type(function->type);
      bool one_fits = false;
      std::vector<irep_idt> targets;
      for (const irep_idt &id : taken_functions)
      {
        const bool fits =
          !type ||
          function_is_type_compatible(
            *type, to_code_type(goto_functions.function_map.at(id).type), ns);
        one_fits |= fits;
        if (fits || recast.count(id))
          targets.push_back(id);
      }
      if (!one_fits)
        targets.assign(taken_functions.begin(), taken_functions.end());

      const auto [it, added] = body_of.emplace(
        targets, fmt::format("{}::{}", pointer_call_id, body_of.size()));
      pointer_call_of.emplace(function->type, it->second);
      if (added)
        build_pointer_call(pointer_calls[it->second], targets, goto_functions);
    }
}

void ai_baset::build_pointer_call(
  goto_functiont &pointer_call,
  const std::vector<irep_idt> &targets,
  const goto_functionst &goto_functions)
{
  goto_programt &body = pointer_call.body;
  pointer_call.body_available = true;
  const goto_programt::targett end = body.add_instruction(END_FUNCTION);
  for (const irep_idt &id : targets)
  {
    const goto_functiont &target = goto_functions.function_map.at(id);
    if (!target.body_available)
      continue;
    const goto_programt::targett skip_target = body.insert(end);
    const goto_programt::targett call = body.insert(end);
    // Nil arguments leave the parameters unknown.
    call->make_function_call(code_function_call2tc(
      expr2tc(),
      symbol2tc(target.type, id),
      std::vector<expr2tc>(to_code_type(target.type).arguments.size())));
    body.insert(end)->make_goto(end, gen_true_expr());
    const goto_programt::targett next = body.insert(end);
    next->make_skip();
    skip_target->make_goto(next, gen_nondet(get_bool_type()));
  }
  body.update();
  initialize(body);
}

/* The first argument a body-less call that symex models may write through,
 * or none: the input functions write past their format, its intrinsics and
 * builtins anywhere. An intrinsic missing from read_only is assumed to write,
 * which costs precision, never soundness. */
std::optional<size_t> first_written_argument(const irep_idt &callee)
{
  static const std::unordered_set<std::string_view> read_only = {
    "c:@F@__ESBMC_memcmp",
    "c:@F@__ESBMC_memchr",
    "c:@F@__ESBMC_r_ok",
    "c:@F@__ESBMC_is_fresh",
    "c:@F@__ESBMC_get_object_size",
    "c:@F@__ESBMC_builtin_object_size"};
  const std::string &id = callee.as_string();
  if (id == "c:@F@scanf")
    return 1;
  if (id == "c:@F@sscanf" || id == "c:@F@fscanf")
    return 2;
  if (
    read_only.count(id) ||
    !(has_prefix(id, "c:@F@__ESBMC") || has_prefix(id, "c:@F@__builtin")))
    return std::nullopt;
  return 0;
}

static bool contains_printf(const expr2tc &expr)
{
  if (is_nil_expr(expr))
    return false;
  bool found = is_code_printf2t(expr);
  expr->foreach_operand(
    [&found](const expr2tc &op) { found = found || contains_printf(op); });
  return found;
}

bool contains_printf(const goto_programt::instructiont &instruction)
{
  return contains_printf(instruction.code) ||
         contains_printf(instruction.guard);
}

/// Whether symex lets a call to a function with no body write memory (#12005).
static bool bodyless_call_writes()
{
  return config.options.get_bool_option("havoc-undefined-functions");
}

/// Adds to @p w what assigning to @p target writes, nothing if it is nil.
static void add_target(const expr2tc &target, ai_baset::writest &w)
{
  if (is_nil_expr(target))
    return;
  if (is_if2t(target))
  {
    add_target(to_if2t(target).true_value, w);
    add_target(to_if2t(target).false_value, w);
    return;
  }
  expr2tc base = target;
  while (is_member2t(base) || is_typecast2t(base) ||
         (is_index2t(base) && !is_pointer_type(to_index2t(base).source_value)))
    base = is_member2t(base)     ? to_member2t(base).source_value
           : is_typecast2t(base) ? to_typecast2t(base).from
                                 : to_index2t(base).source_value;
  if (is_symbol2t(base))
    w.symbols.insert(to_symbol2t(base).thename);
  else
    w.through_pointer = true;
}

void ai_baset::find_writes(const goto_functionst &goto_functions)
{
  function_writes.clear();
  function_writes[pointer_call_id].anything = !enter_pointer_calls;
  forall_goto_functions (f_it, goto_functions)
  {
    writest &w = function_writes[f_it->first];
    // Symex runs its own model of these whatever their body; the domain
    // havocs what their arguments point to on the way in.
    w.through_pointer = first_written_argument(f_it->first).has_value();
    forall_goto_program_instructions (i_it, f_it->second.body)
    {
      w.through_pointer |= contains_printf(*i_it);
      switch (i_it->type)
      {
      case ASSIGN:
        add_target(to_code_assign2t(i_it->code).target, w);
        break;
      case DECL:
        w.symbols.insert(to_code_decl2t(i_it->code).value);
        break;
      case RETURN:
      {
        // The domain assigns the return value and havocs the parameters of
        // the function the instruction names, which inlining keeps.
        w.symbols.insert(fmt::format("c:{}:ret", i_it->function));
        const auto f = goto_functions.function_map.find(i_it->function);
        if (f != goto_functions.function_map.end())
          for (const irep_idt &name :
               to_code_type(f->second.type).argument_names)
            w.symbols.insert(name);
        break;
      }
      case FUNCTION_CALL:
      {
        const code_function_call2t &call = to_code_function_call2t(i_it->code);
        add_target(call.ret, w);
        if (!is_symbol2t(call.function))
          break;
        const irep_idt &name = to_symbol2t(call.function).thename;
        // A body-less callee may write what its pointer arguments reach.
        const auto f = goto_functions.function_map.find(name);
        if (f == goto_functions.function_map.end() || !f->second.body_available)
        {
          w.anything |= bodyless_call_writes();
          for (const expr2tc &arg : call.operands)
            w.through_pointer |= !is_nil_expr(arg) && is_pointer_type(arg);
        }
        break;
      }
      case GOTO:
      case ASSUME:
      case ASSERT:
      case SKIP:
      case LOCATION:
      case DEAD:
      case END_FUNCTION:
      case ATOMIC_BEGIN:
      case ATOMIC_END:
      case LOOP_INVARIANT:
      case NO_INSTRUCTION_TYPE:
        break;
      default:
        w.through_pointer = true;
      }
    }
  }

  // A local another function writes by name, as a Python nonlocal does, is
  // not private to its frame.
  std::unordered_map<irep_idt, irep_idt, irep_id_hash> writer;
  std::unordered_set<irep_idt, irep_id_hash> shared;
  for (const auto &[f, w] : function_writes)
    for (const irep_idt &symbol : w.symbols)
    {
      const auto [it, first] = writer.emplace(symbol, f);
      if (!first && it->second != f)
        shared.insert(symbol);
    }
  private_locals.clear();
  forall_goto_functions (f_it, goto_functions)
  {
    std::vector<irep_idt> &ids = private_locals[f_it->first];
    for (const expr2tc &decl : function_locals[f_it->first])
      ids.push_back(to_code_decl2t(decl).value);
    std::erase_if(ids, [&](const irep_idt &id) {
      return taken->count(id) || shared.count(id);
    });
  }

  for (bool changed = true; changed;)
  {
    changed = false;
    for (const auto &[f, called] : callees)
    {
      writest &w = function_writes[f];
      for (const irep_idt &g : called)
      {
        const auto it = function_writes.find(g);
        if (g == f || it == function_writes.end())
          continue;
        const writest &c = it->second;
        const size_t size = w.symbols.size();
        w.symbols.insert(c.symbols.begin(), c.symbols.end());
        changed |= w.symbols.size() != size ||
                   (c.through_pointer && !w.through_pointer) ||
                   (c.anything && !w.anything);
        w.through_pointer |= c.through_pointer;
        w.anything |= c.anything;
      }
    }
  }
}

/// Tarjan's strongly connected components over the calls that enter a body.
void ai_baset::find_call_cycles(const goto_functionst &goto_functions)
{
  call_site_function.clear();
  call_cycle.clear();
  function_locals.clear();
  callees.clear();

  const auto add_calls = [this](const irep_idt &f, const goto_programt &body) {
    function_locals[f];
    std::set<irep_idt> &called = callees[f];
    forall_goto_program_instructions (i_it, body)
      if (i_it->is_function_call())
      {
        call_site_function[&*i_it] = f;
        called.insert(callee_of(to_code_function_call2t(i_it->code)));
      }
  };
  forall_goto_functions (f_it, goto_functions)
    add_calls(f_it->first, f_it->second.body);
  for (const auto &[id, pointer_call] : pointer_calls)
    add_calls(id, pointer_call.body);

  struct numbert
  {
    unsigned index, lowlink;
  };
  std::unordered_map<irep_idt, numbert, irep_id_hash> number;
  std::vector<irep_idt> stack;
  std::unordered_set<irep_idt, irep_id_hash> on_stack;
  unsigned cycles = 0;
  std::function<void(const irep_idt &)> visit = [&](const irep_idt &f) {
    const unsigned index = number.size();
    number[f] = {index, index};
    stack.push_back(f);
    on_stack.insert(f);
    const std::set<irep_idt> &called = callees[f];
    for (const irep_idt &g : called)
    {
      if (!number.count(g))
      {
        visit(g);
        number[f].lowlink = std::min(number[f].lowlink, number[g].lowlink);
      }
      else if (on_stack.count(g))
        number[f].lowlink = std::min(number[f].lowlink, number[g].index);
    }
    if (number[f].lowlink != index)
      return;
    std::vector<irep_idt> component;
    do
    {
      component.push_back(stack.back());
      on_stack.erase(stack.back());
      stack.pop_back();
    } while (component.back() != f);
    if (component.size() == 1 && !called.count(f))
      return;
    for (const irep_idt &g : component)
      call_cycle[g] = cycles;
    ++cycles;
  };
  forall_goto_functions (f_it, goto_functions)
    if (!number.count(f_it->first))
      visit(f_it->first);

  forall_goto_functions (f_it, goto_functions)
  {
    std::vector<expr2tc> &locals = function_locals[f_it->first];
    if (!is_nil_type(f_it->second.type))
    {
      const code_type2t &type = to_code_type(f_it->second.type);
      for (size_t i = 0; i < type.arguments.size(); i++)
        locals.push_back(
          code_decl2tc(type.arguments[i], type.argument_names[i]));
    }
    forall_goto_program_instructions (i_it, f_it->second.body)
      if (i_it->is_decl())
        locals.push_back(i_it->code);
  }
}

const std::vector<expr2tc> *
ai_baset::reentered_locals(const irep_idt &caller, const irep_idt &callee) const
{
  auto caller_cycle = call_cycle.find(caller);
  auto callee_cycle = call_cycle.find(callee);
  if (
    caller_cycle == call_cycle.end() || callee_cycle == call_cycle.end() ||
    caller_cycle->second != callee_cycle->second)
    return nullptr;
  return &function_locals.at(caller);
}

void ai_baset::finalize()
{
  // Nothing to do per default
}

goto_programt::const_targett ai_baset::get_next(working_sett &working_set)
{
  assert(!working_set.empty());

  working_sett::iterator i = working_set.begin();
  goto_programt::const_targett l = i->second;
  working_set.erase(i);

  return l;
}

bool ai_baset::fixedpoint(
  const goto_programt &goto_program,
  const goto_functionst &goto_functions,
  const namespacet &ns)
{
  working_sett working_set;

  // Put the first location in the working set
  if (!goto_program.empty())
    put_in_working_set(working_set, goto_program.instructions.begin());

  bool new_data = false;

  while (!working_set.empty())
  {
    goto_programt::const_targett l = get_next(working_set);

    // goto_program is really only needed for iterator manipulation
    if (visit(l, working_set, goto_program, goto_functions, ns))
      new_data = true;
  }

  return new_data;
}

bool ai_baset::visit(
  goto_programt::const_targett l,
  working_sett &working_set,
  const goto_programt &goto_program,
  const goto_functionst &goto_functions,
  const namespacet &ns)
{
  bool new_data = false;

  statet &current = get_state(l);

  goto_programt::const_targetst successors;
  goto_program.get_successors(l, successors);
  if (continue_past_failed_assertions && l->is_assert() && successors.empty())
    successors.push_back(std::next(l));

  for (const auto &to_l : successors)
  {
    if (to_l == goto_program.instructions.end())
      continue;

    std::unique_ptr<statet> tmp_state(make_temporary_state(current));

    statet &new_values = *tmp_state;

    bool have_new_values = false;

    if (l->is_function_call() && !goto_functions.function_map.empty())
    {
      // this is a big special case
      const code_function_call2t &code = to_code_function_call2t(l->code);

      if (do_function_call_rec(l, to_l, code.function, goto_functions, ns))
        have_new_values = true;
    }
    else
    {
      // initialize state, if necessary
      get_state(to_l);

      new_values.transform(l, to_l, *this, ns);

      if (merge(new_values, l, to_l))
        have_new_values = true;
    }

    if (have_new_values)
    {
      new_data = true;
      put_in_working_set(working_set, to_l);

      // A recursive call site read the exit state before this change; revisit
      // it so the new state reaches the code after the call.
      if (to_l->is_end_function())
        forall_goto_program_instructions (c, goto_program)
          if (c->is_function_call())
          {
            const expr2tc &callee = to_code_function_call2t(c->code).function;
            if (
              is_symbol2t(callee) &&
              reentered_locals(function_of(c), to_symbol2t(callee).thename))
              put_in_working_set(working_set, c);
          }
    }
  }

  return new_data;
}

bool ai_baset::do_function_call(
  goto_programt::const_targett l_call,
  goto_programt::const_targett l_return,
  const goto_functionst &goto_functions,
  const goto_functiont &goto_function,
  const namespacet &ns)
{
  // initialize state, if necessary
  get_state(l_return);

  assert(l_call->is_function_call());

  if (!goto_function.body_available)
  {
    // if we don't have a body, we just do an edge call -> return
    std::unique_ptr<statet> tmp_state(make_temporary_state(get_state(l_call)));
    if (bodyless_call_writes())
      tmp_state->make_entry();
    else
      tmp_state->transform(l_call, l_return, *this, ns);

    return merge(*tmp_state, l_call, l_return);
  }

  assert(!goto_function.body.instructions.empty());

  // This is the edge from call site to function head.

  {
    // get the state at the beginning of the function
    goto_programt::const_targett l_begin =
      goto_function.body.instructions.begin();
    // initialize state, if necessary
    get_state(l_begin);

    // do the edge from the call site to the beginning of the function
    std::unique_ptr<statet> tmp_state(make_temporary_state(get_state(l_call)));
    tmp_state->transform(l_call, l_begin, *this, ns);

    bool new_data = false;

    // merge the new stuff
    if (merge(*tmp_state, l_call, l_begin))
      new_data = true;

    // do we need to do/re-do the fixedpoint of the body?
    if (new_data)
      fixedpoint(goto_function.body, goto_functions, ns);
  }

  // This is the edge from function end to return site.

  {
    // get location at end of the procedure we have called
    goto_programt::const_targett l_end =
      --goto_function.body.instructions.end();
    assert(l_end->is_end_function());

    // do edge from end of function to instruction after call
    const statet &end_state = get_state(l_end);

    if (end_state.is_bottom())
      return false; // function exit point not reachable

    std::unique_ptr<statet> tmp_state(make_temporary_state(end_state));
    tmp_state->transform(l_end, l_return, *this, ns);

    // Propagate those
    return merge(*tmp_state, l_end, l_return);
  }
}

bool ai_baset::do_function_call_rec(
  goto_programt::const_targett l_call,
  goto_programt::const_targett l_return,
  const expr2tc &function,
  const goto_functionst &goto_functions,
  const namespacet &ns)
{
  assert(!goto_functions.function_map.empty());

  if (is_symbol2t(function))
  {
    const irep_idt &identifier = to_symbol2t(function).thename;

    goto_functionst::function_mapt::const_iterator it =
      goto_functions.function_map.find(identifier);

    assert(it != goto_functions.function_map.end());

    return do_function_call(l_call, l_return, goto_functions, it->second, ns);
  }
  if (enter_pointer_calls)
    return do_function_call(
      l_call,
      l_return,
      goto_functions,
      pointer_calls.at(callee_of(to_code_function_call2t(l_call->code))),
      ns);

  /* As we do not have a points-to analysis, we can't know where a function
     pointer will point-to. For now we will assume that it always points to a
     valid place. However we will assume that the function will result the state
     (as we don't know) what it does. */

  // TODO: We really should have a points-to for the AI.
  get_state(l_return);
  std::unique_ptr<statet> tmp_state(make_temporary_state(get_state(l_call)));

  /* NOTE: Ideally we could let the domains deal with this with a more grained
     level. For example, a function pointer that has no parameters can only
     affect global state. However, I do not think its a good idea to optimize
     for a hacky behavior. Let's first fix the AI. */
  tmp_state->make_entry();
  pointer_call_reached = true;
  return merge(*tmp_state, l_call, l_return);
}

void ai_baset::sequential_fixedpoint(
  const goto_functionst &goto_functions,
  const namespacet &ns)
{
  goto_functionst::function_mapt::const_iterator f_it =
    goto_functions.function_map.find(goto_functions.main_id());

  if (f_it != goto_functions.function_map.end())
    fixedpoint(f_it->second.body, goto_functions, ns);

  bool targets_entered = false;
  bool changed;
  const auto repeat = [&](const goto_programt &body) {
    forall_goto_program_instructions (l, body)
      if (!get_state(l).is_bottom())
      {
        working_sett successors;
        changed |= visit(l, successors, body, goto_functions, ns);
      }
  };
  do
  {
    changed = false;
    // Any function whose address is taken may be the callee, in any state.
    // Enter them only now: during the fixedpoint of another function, a target
    // that calls it would read its unfinished exit state.
    if (pointer_call_reached && !targets_entered)
    {
      targets_entered = true;
      for (const irep_idt &id : *taken)
      {
        const auto target = goto_functions.function_map.find(id);
        if (
          target == goto_functions.function_map.end() ||
          !target->second.body_available)
          continue;
        entry_state(target->second.body);
        fixedpoint(target->second.body, goto_functions, ns);
      }
    }

    // A call inside a call cycle may have read the exit state of its callee
    // before it settled, and visit() only repeats the calls of one body. Repeat
    // every reached edge until no state changes, which may be what reaches the
    // first call through a pointer.
    if (!call_cycle.empty())
    {
      forall_goto_functions (it, goto_functions)
        repeat(it->second.body);
      for (const auto &[_, pointer_call] : pointer_calls)
        repeat(pointer_call.body);
    }
  } while (changed || pointer_call_reached != targets_entered);
}
