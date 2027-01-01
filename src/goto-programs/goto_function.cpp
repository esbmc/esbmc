#include <algorithm>
#include <cassert>
#include <goto-programs/goto_convert_class.h>
#include <goto-programs/goto_functions.h>
#include <util/lang/c_types.h>
#include <util/symtab/cprover_prefix.h>
#include <util/expr/expr_util.h>
#include <util/base/i2string.h>
#include <util/irep/location.h>
#include <util/base/prefix.h>

// Defined here rather than beside the other goto_functionst statics in
// bmc.cpp: symex writes this set, and not every symex client links bmc.cpp.
std::set<std::string> goto_functionst::truncated_loops;
std::mutex goto_functionst::truncated_loops_mutex;

void goto_convertt::convert_function_call(
  const code_function_callt &function_call,
  goto_programt &dest)
{
  do_function_call(
    function_call.lhs(),
    function_call.function(),
    function_call.arguments(),
    function_call.location(),
    dest);
}

void goto_convertt::do_function_call(
  const exprt &lhs,
  const exprt &function,
  const exprt::operandst &arguments,
  const locationt &location,
  goto_programt &dest)
{
  // make it all side effect free
  exprt new_lhs = lhs;
  exprt new_function = function;

  exprt::operandst new_arguments = arguments;
  new_function.location() = location;

  if (!new_lhs.is_nil())
  {
    remove_sideeffects(new_lhs, dest);
  }

  const std::size_t stack_size = targets.destructor_stack.size();
  remove_sideeffects(new_function, dest);

  Forall_expr (it, new_arguments)
  {
    remove_sideeffects(*it, dest);
  }
  note_call_temporaries(stack_size);

  const std::size_t size_before = dest.instructions.size();

  // split on the function
  if (
    new_function.id() == "dereference" ||
    new_function.id() == "implicit_dereference")
  {
    do_function_call_dereference(new_lhs, new_function, new_arguments, dest);
  }
  else if (new_function.id() == "if")
  {
    do_function_call_if(new_lhs, new_function, new_arguments, dest);
  }
  else if (new_function.id() == "symbol")
  {
    do_function_call_symbol(new_lhs, new_function, new_arguments, dest);
  }
  else if (new_function.id() == "NULL-object")
  {
  }
  else if (new_function.id() == "typecast")
  {
    // A pointer-to-function value used directly as a callee. This shows up
    // when an indirect call through a function-pointer variable/parameter is
    // nested directly as an argument to another call, before the frontend has
    // inserted the implicit dereference (e.g. Python's `outer(fp())`). Mirror
    // clang_c_adjust_expr's handling of a pointer-typed callee: dereference the
    // pointer-to-code value and dispatch through the dereference path.
    if (
      new_function.type().is_pointer() &&
      new_function.type().subtype().is_code())
    {
      // dereference_exprt(op, tp) types the result as tp.subtype(), so passing
      // the pointer type yields the pointed-to code type.
      dereference_exprt deref(new_function, new_function.type());
      deref.location() = new_function.location();
      do_function_call_dereference(new_lhs, deref, new_arguments, dest);
    }
    else
    {
      throw "do_function_call: typecast callee is not a pointer-to-code "
            "value (type id: " +
        new_function.type().id_string() + ")";
    }
  }
  else
  {
    throw "do_function_call: unexpected callee expression (id: " +
      new_function.id_string() + ")";
  }

  if (
    dest.instructions.size() > size_before &&
    dest.instructions.back().is_function_call())
    record_exception_unwind(dest.instructions.back());
}

void goto_convertt::do_function_call_if(
  const exprt &lhs,
  const exprt &function,
  const exprt::operandst &arguments,
  goto_programt &dest)
{
  if (function.operands().size() != 3)
  {
    log_error("if expects three operands");
    abort();
  }

  // case split

  //    c?f():g()
  //--------------------
  // v: if(!c) goto y;
  // w: f();
  // x: goto z;
  // y: g();
  // z: ;

  // do the v label
  goto_programt tmp_v;
  goto_programt::targett v = tmp_v.add_instruction();

  // do the x label
  goto_programt tmp_x;
  goto_programt::targett x = tmp_x.add_instruction();

  // do the z label
  goto_programt tmp_z;
  goto_programt::targett z = tmp_z.add_instruction();
  z->make_skip();

  // y: g();
  goto_programt tmp_y;
  goto_programt::targett y;

  do_function_call(lhs, function.op2(), arguments, locationt(), tmp_y);

  if (tmp_y.instructions.empty())
    y = tmp_y.add_instruction(SKIP);
  else
    y = tmp_y.instructions.begin();

  // v: if(!c) goto y;
  v->make_goto(y);
  migrate_expr(function.op0(), v->guard);
  v->guard = not2tc(v->guard);
  v->location = function.op0().location();

  // w: f();
  goto_programt tmp_w;

  do_function_call(lhs, function.op1(), arguments, locationt(), tmp_w);

  if (tmp_w.instructions.empty())
    tmp_w.add_instruction(SKIP);

  // x: goto z;
  x->make_goto(z);

  dest.destructive_append(tmp_v);
  dest.destructive_append(tmp_w);
  dest.destructive_append(tmp_x);
  dest.destructive_append(tmp_y);
  dest.destructive_append(tmp_z);
}

void goto_convertt::do_function_call_dereference(
  const exprt &lhs,
  const exprt &function,
  const exprt::operandst &arguments,
  goto_programt &dest)
{
  goto_programt::targett t = dest.add_instruction(FUNCTION_CALL);

  code_function_callt function_call;
  function_call.location() = function.location();
  function_call.lhs() = lhs;
  function_call.function() = function;
  function_call.arguments() = arguments;

  t->location = function.location();
  migrate_expr(function_call, t->code);
}

void goto_functionst::dump() const
{
  std::ostringstream oss;
  output(*migrate_namespace_lookup, oss);
  log_status("{}", oss.str());
}

void goto_functionst::output(const namespacet &ns, std::ostream &out) const
{
  for (const auto &it : function_map)
  {
    if (it.second.body_available)
    {
      out << "^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^"
          << "\n";
      out << "\n";

      const symbolt *symbol = ns.lookup(it.first);
      assert(symbol);
      out << symbol->name << " (" << symbol->id << "):"
          << "\n";
      it.second.body.output(ns, symbol->id, out);
    }
  }
}

void goto_functionst::compute_location_numbers()
{
  unsigned nr = 0;
  for (auto &it : function_map)
    it.second.body.compute_location_numbers(nr);
}

void goto_functionst::compute_target_numbers()
{
  for (auto &it : function_map)
    it.second.body.compute_target_numbers();
}

void goto_functionst::compute_loop_numbers()
{
  unsigned nr = 1;
  for (auto &it : function_map)
    it.second.body.compute_loop_numbers(nr);
}

void get_local_identifiers(
  const goto_functiont &goto_function,
  std::set<irep_idt> &dest)
{
  goto_function.body.get_decl_identifiers(dest);

  // add parameters
  for (const irep_idt &identifier :
       to_code_type(goto_function.type).argument_names)
    if (!identifier.empty())
      dest.insert(identifier);
}

/// Every function whose address `e` takes, restricted to names that are
/// functions. A thread's start routine is reached no other way.
static void collect_taken_functions(
  const expr2tc &e,
  const goto_functionst &goto_functions,
  std::vector<irep_idt> &out)
{
  if (!e)
    return;

  if (is_address_of2t(e))
  {
    const expr2tc &obj = to_address_of2t(e).ptr_obj;
    if (
      is_symbol2t(obj) &&
      goto_functions.function_map.contains(to_symbol2t(obj).thename))
      out.push_back(to_symbol2t(obj).thename);
  }

  e->foreach_operand([&goto_functions, &out](const expr2tc &sub) {
    collect_taken_functions(sub, goto_functions, out);
  });
}

/// Whether the program can create a thread. Every route -- pthread_create,
/// std::thread, a CUDA kernel launch, threading.Thread -- lowers to the
/// __ESBMC_spawn_thread intrinsic, so reaching it is the creation point.
/// Reachability and not presence: pthread_lib.c is linked into every program.
/// An indirect call needs no special case: symex resolves one through the value
/// set into a list of concrete symbols (get_function_list in
/// symex_function.cpp), so it can only reach a function whose address is taken
/// somewhere -- which is exactly what collect_taken_functions seeds the
/// worklist with.
bool spawns_threads(const goto_functionst &goto_functions)
{
  const irep_idt spawn_intrinsic("c:@F@__ESBMC_spawn_thread");

  std::set<irep_idt> seen;
  std::vector<irep_idt> work{goto_functions.main_id()};
  while (!work.empty())
  {
    const irep_idt fn = work.back();
    work.pop_back();
    if (fn == spawn_intrinsic)
      return true;
    if (!seen.insert(fn).second)
      continue;

    const auto f = goto_functions.function_map.find(fn);
    if (f == goto_functions.function_map.end() || !f->second.body_available)
      continue;

    forall_goto_program_instructions (it, f->second.body)
    {
      if (it->is_function_call())
      {
        const expr2tc &callee = to_code_function_call2t(it->code).function;
        if (!is_nil_expr(callee) && is_symbol2t(callee))
          work.push_back(to_symbol2t(callee).thename);
      }
      collect_taken_functions(it->code, goto_functions, work);
      collect_taken_functions(it->guard, goto_functions, work);
    }
  }
  return false;
}

static bool has_effect(const goto_programt::instructiont &ins)
{
  return ins.is_assign() || (ins.is_other() && !is_code_printf2t(ins.code) &&
                             !is_code_expression2t(ins.code));
}

static bool ends_program(const irep_idt &function)
{
  return function == "c:@F@abort" || function == "c:@F@exit" ||
         function == "c:@F@_Exit" || function == "c:@F@__assert_fail";
}

/// Whether a call of \p function ends, or ends the program, and assigns
/// nothing.
static bool ends_without_effect(
  const expr2tc &function,
  const goto_functionst &goto_functions,
  unsigned depth = 0)
{
  if (!is_symbol2t(function))
    return false;
  const irep_idt &name = to_symbol2t(function).thename;
  if (ends_program(name))
    return true;
  auto it = goto_functions.function_map.find(name);
  if (
    depth > 4 || it == goto_functions.function_map.end() ||
    !it->second.body_available)
    return false;
  const auto &body = it->second.body.instructions;
  return std::all_of(body.begin(), body.end(), [&](const auto &ins) {
    if (ins.is_function_call())
      return ends_without_effect(
        to_code_function_call2t(ins.code).function, goto_functions, depth + 1);
    return !ins.is_backwards_goto() && !ins.is_throw() && !has_effect(ins);
  });
}

/// Whether some instruction in [it, end), or in a function it calls, ends the
/// program.
static bool may_end_program(
  goto_programt::const_targett it,
  goto_programt::const_targett end,
  const goto_functionst &goto_functions,
  unsigned depth = 0)
{
  return std::any_of(it, end, [&](const auto &ins) {
    // abort() may already be lowered to ASSUME(false).
    if (ins.is_assume())
      return is_false(ins.guard);
    if (!ins.is_function_call())
      return false;
    const expr2tc &callee = to_code_function_call2t(ins.code).function;
    if (!is_symbol2t(callee))
      return false;
    if (ends_program(to_symbol2t(callee).thename))
      return true;
    auto f = goto_functions.function_map.find(to_symbol2t(callee).thename);
    if (
      depth > 4 || f == goto_functions.function_map.end() ||
      !f->second.body_available)
      return false;
    const auto &body = f->second.body.instructions;
    return may_end_program(body.begin(), body.end(), goto_functions, depth + 1);
  });
}

/// Whether \p guard holds exactly when \p parameter is non-zero.
static bool is_nonzero_test(expr2tc guard, const irep_idt &parameter)
{
  bool negated = false;
  while (!is_symbol2t(guard))
  {
    if (is_not2t(guard))
    {
      negated = !negated;
      guard = to_not2t(guard).value;
    }
    else if (
      is_typecast2t(guard) &&
      (is_bool_type(guard) || is_bool_type(to_typecast2t(guard).from)))
      guard = to_typecast2t(guard).from;
    else if (
      is_notequal2t(guard) && to_notequal2t(guard).side_2 ==
                                gen_zero(to_notequal2t(guard).side_2->type))
      guard = to_notequal2t(guard).side_1;
    else if (
      is_equality2t(guard) && to_equality2t(guard).side_2 ==
                                gen_zero(to_equality2t(guard).side_2->type))
    {
      negated = !negated;
      guard = to_equality2t(guard).side_1;
    }
    else
      return false;
  }
  return !negated && to_symbol2t(guard).thename == parameter;
}

static bool does_nothing(const goto_programt::instructiont &ins)
{
  return ins.is_skip() || ins.is_location();
}

/// Whether the instructions in [it, end) always end the program, and assign
/// nothing before.
static bool only_ends_program(
  goto_programt::const_targett it,
  goto_programt::const_targett end,
  const goto_functionst &goto_functions)
{
  bool ends = false;
  for (; it != end; ++it)
  {
    if (
      it->is_goto() || it->is_return() || it->is_throw() || has_effect(*it) ||
      (it->is_assume() && !is_false(it->guard)))
      return false;
    ends = ends || it->is_assume();
    if (!it->is_function_call())
      continue;
    const expr2tc &callee = to_code_function_call2t(it->code).function;
    if (!ends_without_effect(callee, goto_functions))
      return false;
    ends = ends || ends_program(to_symbol2t(callee).thename);
  }
  return ends;
}

/// Whether the instructions in [it, end) always fail an assertion.
static bool always_fails(
  goto_programt::const_targett it,
  goto_programt::const_targett end,
  const goto_functionst &goto_functions,
  unsigned depth = 0)
{
  for (; it != end && !it->is_goto() && !it->is_return() && !it->is_assume();
       ++it)
  {
    if (it->is_assert() && is_false(it->guard))
      return true;
    if (!it->is_function_call() || depth > 4)
      continue;
    const expr2tc &callee = to_code_function_call2t(it->code).function;
    if (!is_symbol2t(callee) || ends_program(to_symbol2t(callee).thename))
      return false;
    auto f = goto_functions.function_map.find(to_symbol2t(callee).thename);
    if (f == goto_functions.function_map.end() || !f->second.body_available)
      continue;
    const auto &body = f->second.body.instructions;
    if (always_fails(body.begin(), body.end(), goto_functions, depth + 1))
      return true;
    if (may_end_program(body.begin(), body.end(), goto_functions))
      return false;
  }
  return false;
}

/// The body of the function \p call runs, if it takes one argument and returns
/// nothing to the caller; its parameter goes to \p parameter.
static const goto_programt *one_argument_body(
  const expr2tc &call,
  const goto_functionst &goto_functions,
  irep_idt &parameter)
{
  const code_function_call2t &c = to_code_function_call2t(call);
  if (!is_nil_expr(c.ret) || !is_symbol2t(c.function) || c.operands.size() != 1)
    return nullptr;
  auto f = goto_functions.function_map.find(to_symbol2t(c.function).thename);
  if (f == goto_functions.function_map.end() || !f->second.body_available)
    return nullptr;
  const code_type2t &type = to_code_type(f->second.type);
  // An unprototyped call may pass a type the parameter narrows.
  if (
    type.argument_names.size() != 1 || type.arguments[0] != c.operands[0]->type)
    return nullptr;
  parameter = type.argument_names[0];
  return &f->second.body;
}

static bool does_nothing_but_return(
  goto_programt::const_targett it,
  goto_programt::const_targett end)
{
  return std::all_of(it, end, [](const auto &ins) {
    return does_nothing(ins) || ins.is_return() || ins.is_end_function();
  });
}

/// The instructions [begin, end) \p body runs only when \p parameter is zero,
/// if it does nothing else: IF parameter GOTO end; ...; end: RETURN
static bool zero_branch(
  const goto_programt &body,
  const irep_idt &parameter,
  goto_programt::const_targett &begin,
  goto_programt::const_targett &end)
{
  const auto &ins = body.instructions;
  const auto it = std::find_if_not(ins.begin(), ins.end(), does_nothing);
  if (
    it == ins.end() || !it->is_goto() || it->is_backwards_goto() ||
    it->targets.size() != 1 || !is_nonzero_test(it->guard, parameter))
    return false;
  begin = std::next(it);
  end = it->targets.front();
  return does_nothing_but_return(end, ins.end());
}

bool aborts_unless_argument(
  const expr2tc &call,
  const goto_functionst &goto_functions,
  bool may_do_more)
{
  irep_idt parameter;
  goto_programt::const_targett begin, end;
  const goto_programt *body =
    one_argument_body(call, goto_functions, parameter);
  return body && zero_branch(*body, parameter, begin, end) &&
         (may_do_more ? may_end_program(begin, end, goto_functions)
                      : only_ends_program(begin, end, goto_functions));
}

bool asserts_argument(
  const expr2tc &call,
  const goto_functionst &goto_functions)
{
  irep_idt parameter;
  goto_programt::const_targett begin, end;
  const goto_programt *body =
    one_argument_body(call, goto_functions, parameter);
  if (!body)
    return false;
  if (zero_branch(*body, parameter, begin, end))
    return only_ends_program(begin, end, goto_functions) &&
           always_fails(begin, end, goto_functions);

  const auto &ins = body->instructions;
  const auto it = std::find_if_not(ins.begin(), ins.end(), does_nothing);
  return it != ins.end() && it->is_assert() &&
         is_nonzero_test(it->guard, parameter) &&
         does_nothing_but_return(std::next(it), ins.end());
}
