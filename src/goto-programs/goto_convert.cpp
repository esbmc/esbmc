#include <algorithm>
#include <cassert>
#include <map>
#include <goto-programs/destructor.h>
#include <goto-programs/exception_globals.h>
#include <goto-programs/rw_set.h>
#include <goto-programs/goto_convert_class.h>
#include <goto-programs/lower_longjmp.h>
#include <goto-programs/remove_no_op.h>
#include <util/arith/arith_tools.h>
#include <util/config/config.h>
#include <util/lang/c_types.h>
#include <util/symtab/cprover_prefix.h>
#include <util/base/i2string.h>
#include <irep2/irep2_utils.h>
#include <util/irep/migrate.h>
#include <util/message/message.h>
#include <util/message/format.h>
#include <util/base/prefix.h>
#include <util/symtab/replace_symbol.h>
#include <util/irep/std_expr.h>
#include <util/expr/type_byte_size.h>

void goto_convertt::finish_gotos(goto_programt &dest)
{
  for (const auto &it : targets.gotos)
  {
    goto_programt::instructiont &i = *it.first;

    if (is_code_goto2t(i.code))
    {
      const irep_idt &goto_label = to_code_goto2t(i.code).target;

      labelst::const_iterator l_it = targets.labels.find(goto_label);

      if (l_it == targets.labels.end())
      {
        log_error("goto label {} not found\n{}", goto_label, *i.code);
        abort();
      }

      i.targets.clear();
      i.targets.push_back(l_it->second.first);

      auto goto_stack = it.second;
      const auto &label_stack = l_it->second.second;
      std::size_t common = 0;
      while (common < goto_stack.size() && common < label_stack.size() &&
             goto_stack[common] == label_stack[common])
        ++common;

      goto_programt edge_code;
      unwind_destructor_stack(i.location, common, edge_code, goto_stack);
      declare_skipped_locals(label_stack, common, i.location, edge_code);
      // A jump to a label on the goto itself must run the edge code too
      dest.insert_swap(it.first, edge_code);
    }
    else
    {
      log_error("finish_gotos: unexpected goto");
      abort();
    }
  }

  targets.gotos.clear();
}

void goto_convertt::declare_skipped_locals(
  const destructor_stackt &stack,
  std::size_t from,
  const locationt &location,
  goto_programt &dest)
{
  // A jump into a block starts the lifetime of the locals whose declarations
  // it skips, with indeterminate values (C11 6.2.4p6), so none may keep a
  // previous lifetime's value.
  for (std::size_t k = from; k < stack.size(); ++k)
    if (stack[k].get_statement() == "dead")
    {
      code_declt decl(stack[k].op0());
      decl.location() = location;
      // mark_decl_as_non_det must give it a nondet value even when the
      // symbol has an initializer: the jump bypasses that initializer.
      decl.location().set("#skipped_init", true);
      copy(decl, DECL, dest);
    }
}

goto_programt::targett goto_convertt::case_entry(
  goto_programt::targett target,
  std::size_t switch_stack_size,
  const locationt &location,
  goto_programt &stubs)
{
  const auto it = targets.case_stacks.find(target);
  if (it == targets.case_stacks.end() || it->second.size() <= switch_stack_size)
    return target;

  goto_programt stub;
  declare_skipped_locals(it->second, switch_stack_size, location, stub);
  if (stub.instructions.empty())
    return target;
  goto_programt::targett jump = stub.add_instruction();
  jump->make_goto(target);
  jump->location = location;
  const goto_programt::targett entry = stub.instructions.begin();
  stubs.destructive_append(stub);
  return entry;
}

/// Rewrite "if(x) goto z; goto y; z:" into "if(!x) goto y;"
/// This only works if the "goto y" is not a branch target.
/// \par parameters: Destination goto program
void goto_convertt::optimize_guarded_gotos(goto_programt &dest)
{
  // We cannot use a set of targets, as target iterators
  // cannot be compared at this stage.

  // collect targets: reset marking
  for (auto &i : dest.instructions)
    i.target_number = -1;

  // mark the goto targets
  unsigned cnt = 0;
  for (const auto &i : dest.instructions)
    if (i.is_goto())
      i.get_target()->target_number = (++cnt);

  for (auto it = dest.instructions.begin(); it != dest.instructions.end(); it++)
  {
    if (!it->is_goto())
      continue;

    auto it_goto_y = std::next(it);

    if (
      it_goto_y == dest.instructions.end() || !it_goto_y->is_goto() ||
      !is_true(it_goto_y->guard) || it_goto_y->is_target())
      continue;

    auto it_z = std::next(it_goto_y);

    if (it_z == dest.instructions.end())
      continue;

    // cannot compare iterators, so compare target number instead
    if (it->get_target()->target_number == it_z->target_number)
    {
      it->set_target(it_goto_y->get_target());
      make_not(it->guard);
      it->flipped_guard = true;
      it_goto_y->make_skip();
    }
  }
}

void goto_convertt::goto_convert(const codet &code, goto_programt &dest)
{
  goto_convert_rec(code, dest);
}

void goto_convertt::goto_convert_rec(const codet &code, goto_programt &dest)
{
  convert(code, dest);

  finish_gotos(dest);
  optimize_guarded_gotos(dest);
}

void goto_convertt::copy(
  const codet &code,
  goto_program_instruction_typet type,
  goto_programt &dest)
{
  goto_programt::targett t = dest.add_instruction(type);
  migrate_expr(code, t->code);
  t->location = code.location();
}

void goto_convertt::convert_label(const code_labelt &code, goto_programt &dest)
{
  if (code.operands().size() != 1)
  {
    log_error("label statement expected to have one operand");
  }

  // grab the label
  const irep_idt &label = code.get_label();
  goto_programt tmp;

  convert_full_expression(to_code(code.op0()), tmp);

  // magic ERROR label?

  const std::string &error_label = options.get_option("error-label");

  goto_programt::targett target;

  if (!error_label.empty() && label == error_label)
  {
    goto_programt::targett t = dest.add_instruction(ASSERT);
    t->guard = gen_false_expr();
    t->location = code.location();
    t->location.property("error label");
    t->location.comment("error label");
    t->location.user_provided(true);

    target = t;
    dest.destructive_append(tmp);
  }
  else
  {
    target = tmp.instructions.begin();
    dest.destructive_append(tmp);
  }

  targets.labels.insert({label, {target, targets.destructor_stack}});
  target->labels.push_front(label);
}

void goto_convertt::convert_switch_case(
  const code_switch_caset &code,
  goto_programt &dest)
{
  if (code.operands().size() != 2)
  {
    log_error("switch-case statement expected to have two operands");
    abort();
  }

  const destructor_stackt stack = targets.destructor_stack;
  goto_programt tmp;
  convert_full_expression(code.code(), tmp);

  goto_programt::targett target = tmp.insert(tmp.instructions.begin());
  target->make_skip();
  target->location = code.code().location();
  dest.destructive_append(tmp);
  targets.case_stacks[target] = stack;

  // default?

  if (code.is_default())
    targets.set_default(target);
  else
  {
    // cases?
    cases_mapt::iterator cases_entry = targets.cases_map.find(target);
    if (cases_entry == targets.cases_map.end())
    {
      targets.cases.emplace_back(target, caset());
      cases_entry =
        targets.cases_map.insert(std::make_pair(target, --targets.cases.end()))
          .first;
    }

    cases_entry->second->second.push_back(
      case_label(code.case_op(), code.case_range_hi()));
  }
}

void goto_convertt::convert(const codet &code, goto_programt &dest)
{
  const irep_idt &statement = code.get_statement();

  if (statement == "block")
    convert_block(code, dest);
  else if (statement == "decl")
    convert_decl(code, dest);
  else if (statement == "decl-block")
    convert_decl_block(code, dest);
  else if (statement == "expression")
    convert_expression(code, dest);
  else if (statement == "assign")
    convert_assign(to_code_assign(code), dest);
  else if (statement == "init")
    convert_init(code, dest);
  else if (statement == "assert")
    convert_assert(code, dest);
  else if (statement == "assume")
    convert_assume(code, dest);
  else if (statement == "function_call")
    convert_function_call(to_code_function_call(code), dest);
  else if (statement == "label")
    convert_label(to_code_label(code), dest);
  else if (statement == "switch_case")
    convert_switch_case(to_code_switch_case(code), dest);
  else if (statement == "for")
    convert_for(code, dest);
  else if (statement == "while")
    convert_while(code, dest);
  else if (statement == "dowhile")
    convert_dowhile(code, dest);
  else if (statement == "switch")
    convert_switch(code, dest);
  else if (statement == "break")
    convert_break(to_code_break(code), dest);
  else if (statement == "return")
    convert_return(to_code_return(code), dest);
  else if (statement == "continue")
    convert_continue(to_code_continue(code), dest);
  else if (statement == "goto")
    convert_goto(code, dest);
  else if (statement == "skip")
    convert_skip(code, dest);
  else if (statement == "non-deterministic-goto")
    convert_non_deterministic_goto(code, dest);
  else if (statement == "ifthenelse")
    convert_ifthenelse(code, dest);
  else if (statement == "atomic_begin")
    convert_atomic_begin(code, dest);
  else if (statement == "atomic_end")
    convert_atomic_end(code, dest);
  else if (statement == "cpp_delete" || statement == "cpp_delete[]")
    convert_cpp_delete(code, dest);
  else if (statement == "cpp-catch")
    convert_catch(code, dest);
  else if (statement == "cpp-throw")
    convert_throw(code, dest);
  else if (statement == "dead")
    copy(code, DEAD, dest);
  else
  {
    copy(code, OTHER, dest);
  }

  // if there is no instruction in the program, add skip to it
  if (dest.instructions.empty())
  {
    dest.add_instruction(SKIP);
    dest.instructions.back().code = expr2tc();
    dest.instructions.back().location = code.location();
  }
}

/// The automatic object a destructor-stack entry cleans up: the symbol of a
/// `dead` entry, or the `this` argument of a destructor call. Empty if neither.
static irep_idt destructor_entry_symbol(const codet &entry)
{
  if (entry.get_statement() == "dead" && entry.operands().size() == 1)
  {
    if (entry.op0().id() == "symbol")
      return entry.op0().identifier();
  }
  else if (entry.get_statement() == "function_call")
  {
    const code_function_callt &call = to_code_function_call(entry);
    if (!call.arguments().empty() && call.arguments()[0].id() == "address_of")
    {
      const exprt &obj = call.arguments()[0].op0();
      if (obj.id() == "symbol")
        return obj.identifier();
    }
  }
  return irep_idt();
}

bool goto_convertt::runs_at_exit(const codet &entry)
{
  return is_destructor_entry(entry) ||
         exception_globals::is_caught_marker(destructor_entry_symbol(entry));
}

/// The symbols \p e reads as whole objects: a member, an element or an address
/// of one copies a part or none of it, so its temporary is still destroyed.
static void collect_whole_reads(const expr2tc &e, std::set<irep_idt> &sources)
{
  if (is_nil_expr(e) || is_address_of2t(e) || is_member2t(e) || is_index2t(e))
    return;
  if (is_symbol2t(e))
  {
    sources.insert(to_symbol2t(e).thename);
    return;
  }
  e->foreach_operand(
    [&sources](const expr2tc &op) { collect_whole_reads(op, sources); });
}

/// Whether \p e reads a local whose `dead` entry sits on \p stack above
/// \p from, i.e. one that unwinding to \p from ends.
static bool reads_unwound_local(
  const exprt &e,
  const std::vector<codet> &stack,
  std::size_t from)
{
  std::set<irep_idt> dead;
  for (std::size_t i = from; i < stack.size(); ++i)
    if (stack[i].get_statement() == "dead")
      dead.insert(destructor_entry_symbol(stack[i]));
  dead.erase(irep_idt());
  return !dead.empty() && mentions_symbol(e, dead);
}

/// The objects \p value is a bitwise copy of: the symbols it names and,
/// transitively, those \p sideeffects assigns into them or into their parts
/// (`H{C(1)}` lowers to `tmp$2 = { .c=tmp$1 }`).
static std::set<irep_idt>
value_sources(const exprt &value, const goto_programt &sideeffects)
{
  expr2tc value2;
  migrate_expr(value, value2);
  std::set<irep_idt> sources;
  collect_whole_reads(value2, sources);

  for (auto it = sideeffects.instructions.rbegin();
       it != sideeffects.instructions.rend();
       ++it)
  {
    if (!it->is_assign())
      continue;
    const code_assign2t &assign = to_code_assign2t(it->code);
    const expr2tc &target = get_base_object(assign.target);
    if (!is_symbol2t(target) || !sources.contains(to_symbol2t(target).thename))
      continue;
    collect_whole_reads(assign.source, sources);
  }
  return sources;
}

/// The object a call creates: the temporary that takes the result, or the
/// symbol the `this` argument of a constructor points to. Empty if none.
static irep_idt constructed_symbol(const expr2tc &code, const namespacet &ns)
{
  const code_function_call2t &call = to_code_function_call2t(code);
  if (!is_nil_expr(call.ret) && is_symbol2t(call.ret))
  {
    const symbolt *result = ns.lookup(to_symbol2t(call.ret).thename);
    if (result && has_prefix(result->name, "return_value$"))
      return result->id;
  }
  if (
    !is_symbol2t(call.function) || call.operands.empty() ||
    is_nil_expr(call.operands[0]) || !is_address_of2t(call.operands[0]))
    return irep_idt();
  const symbolt *callee = ns.lookup(to_symbol2t(call.function).thename);
  const expr2tc &obj = to_address_of2t(call.operands[0]).ptr_obj;
  if (
    !callee || !is_code_type(migrate_symbol_type(*callee)) ||
    to_code_type(callee->get_type()).return_type().id() != "constructor" ||
    !is_symbol2t(obj))
    return irep_idt();
  return to_symbol2t(obj).thename;
}

/// An object passed by value belongs to the function that \p code calls. It
/// destroys its parameter, which it may have moved out of, so the original
/// must not be destroyed as well. A function without a body destroys nothing.
void goto_convertt::transfer_arguments(const expr2tc &code)
{
  const code_function_call2t &call = to_code_function_call2t(code);
  if (is_symbol2t(call.function))
  {
    const symbolt *callee = ns.lookup(to_symbol2t(call.function).thename);
    if (!callee || callee->get_value().is_nil())
      return;
  }

  // Leave out what an ellipsis takes, as that is no parameter.
  std::size_t left = is_code_type(call.function->type)
                       ? to_code_type(call.function->type).arguments.size()
                       : 0;
  for (const expr2tc &argument : call.operands)
  {
    if (left-- == 0)
      return;
    if (!is_nil_expr(argument) && is_symbol2t(argument))
      for (codet &entry : targets.destructor_stack)
        if (
          is_destructor_entry(entry) &&
          destructor_entry_symbol(entry) == to_symbol2t(argument).thename)
          entry = code_skipt();
  }
}

/// Attach to \p call the cleanup an exception leaving it runs: the automatic
/// objects constructed since the nearest enclosing try, newest first
/// ([except.ctor]/1), as convert_throw unwinds for a throw in this function.
/// remove_exceptions emits it on the call's exceptional edge. The object the
/// call creates is left out: it was never constructed.
void goto_convertt::record_exception_unwind(goto_programt::instructiont &call)
{
  transfer_arguments(call.code);
  const destructor_stackt &stack = targets.destructor_stack;
  const irep_idt constructed = constructed_symbol(call.code, ns);
  irept unwind;
  bool has_destructor = false;
  for (std::size_t i = stack.size(); i > targets.throw_stack_size; --i)
  {
    const codet &entry = stack[i - 1];
    if (!constructed.empty() && destructor_entry_symbol(entry) == constructed)
      continue;
    const irep_idt &statement = entry.get_statement();
    if (statement == "skip")
      continue;
    if (statement != "dead" && statement != "function_call")
      return;
    has_destructor |= runs_at_exit(entry);
    unwind.get_sub().push_back(entry);
  }
  if (has_destructor)
    call.location.add("#exception_unwind").swap(unwind);
}

/// Whether a side effect sits under `?:`, `&&` or `||`, so the temporaries it
/// creates exist on one path only.
static bool
has_conditional_sideeffect(const exprt &expr, bool conditional = false)
{
  if (conditional && expr.id() == "sideeffect")
    return true;
  conditional |= expr.id() == "if" || expr.is_and() || expr.is_or();
  forall_operands (it, expr)
    if (has_conditional_sideeffect(*it, conditional))
      return true;
  return false;
}

void goto_convertt::convert_throw(const exprt &expr_in, goto_programt &dest)
{
  // The thrown operand may still carry side effects — most importantly a
  // `temporary_object` that constructs the thrown value — when convert_throw is
  // reached through the code-statement path (a codet("cpp-throw"), as produced
  // by the --irep2-bodies body round-trip) instead of the side_effect_exprt
  // path in remove_sideeffects, which lowers operands before dispatching here.
  // Lower them now so the thrown value is a plain symbol, matching the legacy
  // flag-off GOTO; otherwise the constructor never runs and the handler reads
  // an unconstructed object. A no-op when the operand is already
  // side-effect-free.
  exprt expr = expr_in;
  Forall_operands (it, expr)
    remove_sideeffects(*it, dest);

  // C++ stack unwinding: before the throw, run the destructors of the automatic
  // objects constructed since the nearest enclosing try block, in reverse
  // construction order ([except.ctor]). throw_stack_size is the
  // destructor-stack level at that try's entry — or 0 when the throw is not in
  // any try, so an exception propagating out of the function destroys all of
  // its locals.
  //
  // The thrown object itself must NOT be unwound: its lifetime is owned by the
  // exception machinery and it has to survive the throw. It is the
  // most-recently constructed full-expression temporary, so its destructor
  // entries sit above the enclosing try's locals. Detach them, run the
  // (non-destructive) unwind of the try-block locals, then restore them so the
  // normal fall-through cleanup after the throw is unchanged.
  destructor_stackt &stack = targets.destructor_stack;
  const irep_idt thrown_id =
    expr.operands().empty() || expr.op0().id() != "symbol"
      ? irep_idt()
      : expr.op0().identifier();

  // The entries of the temporaries in its initializer can sit between its own.
  const destructor_stackt old_stack = stack;
  if (
    !thrown_id.empty() && stack.size() > targets.throw_stack_size &&
    destructor_entry_symbol(stack.back()) == thrown_id)
    stack.erase(
      std::remove_if(
        stack.begin() + targets.throw_stack_size,
        stack.end(),
        [&](const codet &entry) {
          return destructor_entry_symbol(entry) == thrown_id;
        }),
      stack.end());
  const bool owns_operand = stack.size() != old_stack.size();

  // The exception object is initialised from the operand before any local is
  // destroyed ([except.throw]p3), so `throw t.v` must not read t after ~T,
  // nor a Python `raise e` read `*e` after `DEAD e` (#9185).
  if (
    !owns_operand && !expr.operands().empty() &&
    (std::any_of(
       stack.begin() + targets.throw_stack_size,
       stack.end(),
       is_destructor_entry) ||
     reads_unwound_local(expr.op0(), stack, targets.throw_stack_size)))
  {
    const exprt operand = expr.op0();
    symbol_exprt value(new_tmp_symbol(operand.type()).id, operand.type());
    code_assignt init(value, operand);
    init.location() = expr.location();
    copy(init, ASSIGN, dest);
    expr.op0() = value;
  }

  // A rethrow propagates the exception in flight, which remove_exceptions
  // must not destroy at the DEADs unwound here.
  locationt unwind_location = expr.location();
  if (expr.operands().empty())
    unwind_location.set("#rethrow", true);
  goto_programt unwind;
  unwind_destructor_stack(unwind_location, targets.throw_stack_size, unwind);
  for (auto &instruction : unwind.instructions)
    if (instruction.is_function_call())
      instruction.location.set("#during_unwind", true);
  dest.destructive_append(unwind);

  stack = old_stack;

  // add the THROW instruction to 'dest'
  goto_programt::targett throw_instruction = dest.add_instruction();

  throw_instruction->make_throw();
  throw_instruction->location = expr.location();
  // Only a detached operand ends its life at the throw, so the exception
  // object, a bitwise copy of it, is the one to destroy after the handler.
  throw_instruction->location.set("#owns_operand", owns_operand);
  migrate_expr(expr, throw_instruction->code);
}

void goto_convertt::convert_cpp_handler(
  const codet &block,
  const irep_idt &exception_id,
  goto_programt &dest)
{
  // This local spans the handler: remove_exceptions binds it to the exception
  // object and, at its DEADs, destroys the object once no handler is active
  // for it ([except.throw]/4).
  const symbolt &caught = tmp_symbol.new_symbol(
    context,
    pointer_typet(empty_typet()),
    exception_globals::caught_marker_prefix);
  targets.destructor_stack.push_back(
    code_deadt(symbol_exprt(caught.id, caught.get_type())));

  convert(block, dest);

  // Right after the parameter's DECL; first in a catch-all, which has none.
  auto decl_pos = dest.instructions.begin();
  if (exception_id != "ellipsis")
    ++decl_pos;
  goto_programt::targett decl = dest.insert(decl_pos);
  decl->make_decl();
  decl->code = code_decl2tc(migrate_type(caught.get_type()), caught.id);
  decl->location = block.location();

  unwind_destructor_stack(
    static_cast<const locationt &>(block.end_location()),
    targets.destructor_stack.size() - 1,
    dest);
  targets.destructor_stack.pop_back();
}

void goto_convertt::convert_catch(const codet &code, goto_programt &dest)
{
  assert(code.operands().size() >= 2);

  // add the CATCH-push instruction to 'dest'
  goto_programt::targett catch_push_instruction = dest.add_instruction();
  catch_push_instruction->make_catch();
  catch_push_instruction->location = code.location();

  // the CATCH-push instruction is annotated with a list of IDs,
  // one per target.
  std::vector<irep_idt> exception_list;

  // add a SKIP target for the end of everything
  goto_programt end;
  goto_programt::targett end_target = end.add_instruction();
  end_target->make_skip();

  // Record the destructor-stack level at try-block entry so a throw inside the
  // body unwinds exactly the body's locals (not the enclosing scope's objects,
  // which outlive the handler). Restore afterwards so the catch handlers — and
  // any enclosing try — use the outer level. Save/restore handles nesting.
  const std::size_t old_throw_stack_size = targets.throw_stack_size;
  targets.throw_stack_size = targets.destructor_stack.size();

  // the first operand is the 'try' block
  goto_programt tmp;
  convert(to_code(code.op0()), tmp);
  dest.destructive_append(tmp);

  targets.throw_stack_size = old_throw_stack_size;

  // add the CATCH-pop to the end of the 'try' block
  goto_programt::targett catch_pop_instruction = dest.add_instruction();
  catch_pop_instruction->make_catch();
  std::vector<irep_idt> empty_excp_list;
  catch_pop_instruction->code = code_cpp_catch2tc(empty_excp_list);

  // add a goto to the end of the 'try' block
  dest.add_instruction()->make_goto(end_target);

  for (unsigned i = 1; i < code.operands().size(); i++)
  {
    const codet &block = to_code(code.operands()[i]);

    // grab the ID and add to CATCH instruction
    exception_list.push_back(block.get("exception_id"));

    if (config.language.lid == language_idt::CPP)
      convert_cpp_handler(block, exception_list.back(), tmp);
    else
      convert(block, tmp);

    catch_push_instruction->targets.push_back(tmp.instructions.begin());
    dest.destructive_append(tmp);

    // add a goto to the end of the 'catch' block
    dest.add_instruction()->make_goto(end_target);
  }

  // An exception no handler takes leaves the try, and the objects between the
  // enclosing try and this one are not on the throw's unwind
  // ([except.ctor]/1). Destroy them and rethrow.
  const destructor_stackt &stack = targets.destructor_stack;
  if (
    std::none_of(
      exception_list.begin(),
      exception_list.end(),
      [](const irep_idt &id) { return id == "ellipsis"; }) &&
    std::any_of(
      stack.begin() + old_throw_stack_size, stack.end(), runs_at_exit))
  {
    exception_list.emplace_back("ellipsis");
    convert_throw(side_effect_exprt("cpp-throw", empty_typet()), tmp);
    catch_push_instruction->targets.push_back(tmp.instructions.begin());
    dest.destructive_append(tmp);
  }

  // add end-target
  dest.destructive_append(end);

  catch_push_instruction->code = code_cpp_catch2tc(exception_list);
}

void goto_convertt::convert_block(const codet &code, goto_programt &dest)
{
  const locationt &end_location =
    static_cast<const locationt &>(code.end_location());

  // this saves the size of the destructor stack
  destructor_stackt old_stack = targets.destructor_stack;
  const size_t before = dest.instructions.size();

  // Convert each expression
  for (auto const &it : code.operands())
  {
    if (!it.is_code())
    {
      log_error(
        "goto_convert: non-code operand in this block:\n{}\n", code.pretty());
      abort();
    }

    convert_full_expression(to_code(it), dest);
  }

  // see if we need to do any destructors -- may have been processed
  // in a prior break/continue/return already, don't create dead code
  if (
    !dest.empty() && dest.instructions.back().is_goto() &&
    is_true(dest.instructions.back().guard))
  {
    // don't do destructors when we are unreachable
  }
  else
    unwind_destructor_stack(end_location, old_stack.size(), dest);

  // remove those destructors
  targets.destructor_stack = old_stack;
  mark_longjmp_block(context, dest, before, ++block_count);
}

void goto_convertt::convert_controlled(const codet &code, goto_programt &dest)
{
  // A braced block gets its own destructor scope via convert_block; a bare
  // controlled substatement (e.g. `if (c) throw std::bad_alloc();`) does not,
  // so full-expression temporaries created in it would leak their destructors
  // onto the enclosing block's stack and run on sibling paths where the object
  // was never constructed -> spurious use-after-free (#5950). Wrap a non-block
  // substatement so it is scoped identically to a braced one.
  if (code.get_statement() == "block")
  {
    convert(code, dest); // convert_block already scopes the destructor stack
    return;
  }

  code_blockt block;
  block.copy_to_operands(code);
  block.location() = code.location();
  block.end_location(code.location());
  convert(block, dest); // dispatches to convert_block, which scopes + unwinds
}

void goto_convertt::convert_expression(const codet &code, goto_programt &dest)
{
  if (code.operands().size() != 1)
  {
    log_error("expression statement takes one operand\n");
    abort();
  }

  exprt expr = code.op0();

  // An IREP2 body round-trip (--irep2-bodies, esbmc/esbmc#4715) strips the
  // source location from a side_effect_exprt: sideeffect2t carries no location
  // field, unlike the enclosing code_expression statement (whose location does
  // survive). remove_function_call copies expr.location() into the lowered
  // call, so for the function_call side effect that backs the void builtins
  // (__ESBMC_assert / assert, __ESBMC_assume / __VERIFIER_assume, the
  // loop-invariant / requires / ensures contracts) this yields a location-less
  // ASSERT/ASSUME — which in turn makes --assertion-coverage's filename-gated
  // counter ignore it ("Total Asserts: 0", spurious SUCCESSFUL). Restore the
  // statement location onto the side effect when the round-trip has dropped it;
  // a no-op on the legacy path (the side effect keeps its own location there).
  if (expr.id() == "sideeffect" && expr.location().get_file().empty())
    expr.location() = code.location();

  // An IREP2 body round-trip (--irep2-bodies, esbmc/esbmc#4715) lowers a
  // nested side_effect_exprt("cpp-throw") to its code form codet("cpp-throw"):
  // migrate_expr_back has no way to know the throw sat in expression position
  // (block statements need is_code(), so the back-arm cannot universally emit
  // the side-effect form). A code operand here is therefore a statement that
  // must be converted as such; otherwise remove_sideeffects below does not
  // recognize it as a side effect and the throw is silently dropped.
  if (expr.is_code())
  {
    convert(to_code(expr), dest);
    return;
  }

  if (expr.id() == "if")
  {
    const if_exprt &if_expr = to_if_expr(expr);
    code_ifthenelset tmp_code;
    tmp_code.location() = expr.location();
    tmp_code.cond() = if_expr.cond();
    tmp_code.then_case() = code_expressiont(if_expr.true_case());
    tmp_code.then_case().location() = expr.location();
    tmp_code.else_case() = code_expressiont(if_expr.false_case());
    tmp_code.else_case().location() = expr.location();
    convert_ifthenelse(tmp_code, dest);
  }
  else
  {
    remove_sideeffects(expr, dest, false);

    if (expr.is_not_nil())
    {
      codet tmp(code);
      tmp.op0() = expr;
      tmp.location() = expr.location();
      copy(tmp, OTHER, dest);
    }
  }
}

void goto_convertt::convert_full_expression(
  const codet &code,
  goto_programt &dest)
{
  const std::size_t stack_size = targets.destructor_stack.size();
  convert(code, dest);
  if (code.get_statement() == "expression")
    destroy_full_expression_temporaries(stack_size, code.location(), dest);
}

bool goto_convertt::rewrite_vla_decl_size(exprt &size, goto_programt &dest)
{
  // Remove side effect
  if (has_side_effect(size))
  {
    goto_programt sideeffects;
    remove_sideeffects(size, sideeffects);
    dest.destructive_append(sideeffects);
    return true;
  }

  // Constant size is not a VLA
  if (size.is_constant())
    return false;

  // Infinite size (e.g. Solidity mappings) is not a VLA
  if (size.id() == "infinity")
    return false;

  // We have to replace the symbol by a temporary, because it might
  // change its value in the future
  // Don't create a symbol for temporary symbols
  if (!size.identifier().as_string().contains("__ESBMC_tmp_"))
  {
    // Old size symbol
    exprt old_size = size;

    // Replace the size by a new variable, to avoid wrong results
    // when the symbol used to create the VLA is changed
    symbolt size_sym = new_tmp_symbol(size.type());
    size = symbol_expr(size_sym);

    // declare this symbol first
    code_declt decl(symbol_expr(size_sym));
    decl.location() = old_size.location();
    convert_decl(decl, dest);

    codet assignment("assign");
    assignment.reserve_operands(2);
    assignment.copy_to_operands(size);
    assignment.copy_to_operands(old_size);
    assignment.location() = old_size.location();
    copy(assignment, ASSIGN, dest);
  }
  return true;
}

bool goto_convertt::rewrite_vla_decl(typet &var_type, goto_programt &dest)
{
  // Not an array, don't care
  if (!var_type.is_array())
    return false;

  array_typet &arr_type = to_array_type(var_type);

  // Rewrite size
  bool res = rewrite_vla_decl_size(arr_type.size(), dest);

  // It's a multidimensional array, apply the transformations recursively.
  // res is the second operand because it can be short-circuited and the
  // side-effect will not be evaluated
  if (arr_type.subtype().is_array())
    return rewrite_vla_decl(to_array_type(arr_type.subtype()), dest) || res;

  // Now rewrite the size expression
  return res;
}

void goto_convertt::check_vla_pointee_bounds(
  const typet &ptr_type,
  const locationt &loc,
  goto_programt &dest)
{
  if (!ptr_type.is_pointer() || options.get_bool_option("no-vla-size-check"))
    return;

  const typet *t = &ptr_type;
  while (t->is_pointer())
    t = &t->subtype();

  // C11 6.7.6.2p5: a VLA bound must evaluate to a value greater than zero
  while (t->is_array())
  {
    const exprt &size = to_array_type(*t).size();
    if (size.is_symbol())
    {
      expr2tc dim;
      migrate_expr(size, dim);
      goto_programt::targett tgt = dest.add_instruction(ASSERT);
      tgt->guard = greaterthan2tc(dim, gen_zero(dim->type));
      tgt->location = loc;
      tgt->location.comment("VLA array dimension must be greater than zero");
    }
    t = &t->subtype();
  }
}

void goto_convertt::generate_dynamic_size_vla(
  exprt &var,
  const locationt &loc,
  goto_programt &dest,
  bool allow_zero_size)
{
  assert(var.type().is_array());

  bool disable_check = options.get_bool_option("no-vla-size-check");
  /* these constraints are pointless with --ir as they'll be thrown away during
   * smt-conv anyway, but let's keep the "int-encoding" option for the backends
   * only */
  auto assert_not = [&](irep_idt op_id, const exprt &e) {
    if (disable_check)
      return;

    exprt ovfl(op_id, bool_type());
    ovfl.operands() = e.operands();

    expr2tc ovfl2;
    migrate_expr(ovfl, ovfl2);

    if (is_overflow_cast2t(ovfl2))
    {
      const overflow_cast2t &oc = to_overflow_cast2t(ovfl2);

      /* smt_conv doesn't like contradictory overflow_cast2t expressions */
      if (oc.bits >= oc.operand->type->get_width())
        return;
    }

    goto_programt::targett ovfl_tgt = dest.add_instruction(ASSERT);
    ovfl_tgt->guard = not2tc(ovfl2);
    ovfl_tgt->location = loc;
    ovfl_tgt->location.comment(
      "VLA array size in bytes overflows address space size");
  };

  array_typet arr_type = to_array_type(var.type());
  // Use arr_type.size() directly -- rewrite_vla_decl_size has already run and
  // materialised any side-effecting size expression into an __ESBMC_tmp_
  // symbol, so arr_type.size() is a plain symbol (no side effects).  We keep a
  // copy of the pre-cast expression so the zero-size check operates on the
  // original (possibly signed) type and correctly catches both zero and
  // negative dimensions.
  exprt dim_expr = arr_type.size();
  exprt size = typecast_exprt(dim_expr, size_type());

  irep_idt ovfl_cast_id =
    "overflow-typecast-" + size.type().width().as_string();
  assert_not(ovfl_cast_id, size);

  // Zero-size and negative-size VLAs are undefined behaviour (C11 §6.7.6.2p1).
  // Python arrays may be empty (e.g. a slice with symbolic bounds), so only
  // negative sizes are rejected there.
  if (!disable_check)
  {
    expr2tc dim2;
    migrate_expr(dim_expr, dim2);
    goto_programt::targett gt_tgt = dest.add_instruction(ASSERT);
    gt_tgt->guard = allow_zero_size
                      ? greaterthanequal2tc(dim2, gen_zero(dim2->type))
                      : greaterthan2tc(dim2, gen_zero(dim2->type));
    gt_tgt->location = loc;
    gt_tgt->location.comment(
      allow_zero_size ? "VLA array dimension must not be negative"
                      : "VLA array dimension must be greater than zero");
  }

  // First, if it's a multidimensional vla, the size will be the
  // multiplication of the dimensions
  while (arr_type.subtype().is_array())
  {
    array_typet arr_subtype = to_array_type(arr_type.subtype());

    exprt cast = typecast_exprt(arr_subtype.size(), size.type());
    assert_not(ovfl_cast_id, cast);

    exprt mult(exprt::mult, size.type());
    mult.copy_to_operands(size, cast);
    assert_not("overflow-*", mult);

    size.swap(mult);

    arr_type = arr_subtype;
  }

  // Now, calculate the array size, which are the dimensions times the
  // elements' size
  const typet &subtype = arr_type.subtype();

  type2tc tmp = migrate_type(subtype);
  auto st_size = type_byte_size(tmp);

  exprt st_size_expr = from_integer(st_size, size.type());
  exprt mult(exprt::mult, size.type());
  mult.copy_to_operands(size, st_size_expr);
  assert_not("overflow-*", mult);
  expr2tc mult2;
  migrate_expr(mult, mult2);

  // Set the array to have a dynamic size
  address_of_exprt addrof(var);
  expr2tc addrof2;
  migrate_expr(addrof, addrof2);
  expr2tc dynamic_size = dynamic_size2tc(addrof2);

  goto_programt::targett t_s_s = dest.add_instruction(ASSIGN);
  t_s_s->code = code_assign2tc(dynamic_size, mult2);
  t_s_s->location = loc;
}

/// The frontend gives an array of a class one constructor call; every element
/// is constructed by it, in increasing index order ([dcl.init]/7).
void goto_convertt::construct_array_elements(
  const exprt &base,
  const typet &type,
  const side_effect_expr_function_callt &ctor,
  goto_programt &dest)
{
  const typet &elem = ns.follow(type.subtype());
  BigInt count;
  if (to_integer(to_array_type(type).size(), count))
  {
    log_error("cannot determine array size for static ctor init");
    abort();
  }

  for (BigInt i = 0; i < count; i = i + 1)
  {
    index_exprt element(base, from_integer(i, index_type()), type.subtype());
    if (elem.is_array())
      construct_array_elements(element, elem, ctor, dest);
    else
    {
      code_function_callt call;
      call.location() = ctor.location();
      call.function() = ctor.function();
      call.arguments() = ctor.arguments();
      call.arguments()[0] = address_of_exprt(element);
      convert_function_call(call, dest);
    }
  }
}

/// A C++ function-local static with a dynamic initializer is initialized the
/// first time control passes its declaration, and concurrent callers wait for
/// it ([stmt.dcl]/3): `atomic { if (!guard) { init; guard = 1; } }`. The guard
/// is set after the initializer, so one that exits by an exception is retried.
/// The frontend creates @p guard only for such a static.
void goto_convertt::convert_dynamic_static_init(
  const codet &decl,
  const symbolt &s,
  const symbolt &guard,
  goto_programt &dest)
{
  const exprt flag = symbol_exprt(guard.id, guard.get_type());
  expr2tc flag2;
  migrate_expr(flag, flag2);

  dest.add_instruction(ATOMIC_BEGIN)->location = decl.location();
  goto_programt::targett skip = dest.add_instruction();
  skip->location = decl.location();

  const exprt var = decl.op0();
  exprt initializer = decl.op1();
  const exprt *ctor =
    initializer.id() == "sideeffect" && ns.follow(var.type()).is_array()
      ? find_constructor_call(initializer)
      : nullptr;
  if (ctor)
    construct_array_elements(
      var,
      ns.follow(var.type()),
      to_side_effect_expr_function_call(*ctor),
      dest);
  else
  {
    codet new_code(decl);
    convert_decl_initializer(var, initializer, new_code, s, dest);
  }

  code_assignt set(flag, true_exprt());
  set.location() = decl.location();
  copy(set, ASSIGN, dest);

  goto_programt::targett end = dest.add_instruction(ATOMIC_END);
  end->location = decl.location();
  skip->make_goto(end, flag2);
}

/// Construct @p object from @p initializer directly when it is a class
/// temporary: a constructor call retargeted at @p object, or a call returning
/// by value made with @p object as its lhs. Constructing the temporary and
/// copying it would leave it with its own scope-exit destructor, a second
/// destructor for what is semantically one object (github #2306). Returns
/// false, emitting nothing, for any other initializer.
bool goto_convertt::construct_in_place(
  const exprt &object,
  const exprt &initializer,
  goto_programt &dest)
{
  if (
    initializer.id() != "sideeffect" ||
    initializer.statement() != "temporary_object")
    return false;

  const exprt &ctor = static_cast<const exprt &>(initializer.initializer());
  if (ctor.is_not_nil())
  {
    exprt code = ctor;
    replace_new_object(object, code);
    convert(to_code(code), dest);
    return true;
  }

  if (
    initializer.operands().size() != 1 ||
    initializer.op0().id() != "sideeffect" ||
    initializer.op0().statement() != "function_call")
    return false;

  const exprt &call_expr = initializer.op0();
  code_function_callt call;
  call.location() = call_expr.location();
  call.lhs() = object;
  call.function() = call_expr.op0();
  call.arguments() = call_expr.op1().operands();
  convert_function_call(call, dest);
  return true;
}

/// Remove the side effects of @p initializer, the value of @p object. A class
/// element of a braced list is a subobject of @p object and is initialised in
/// place ([dcl.init.aggr]/4, [dcl.init]/17.6.1).
void goto_convertt::remove_initializer_sideeffects(
  const exprt &object,
  exprt &initializer,
  goto_programt &dest)
{
  if (!has_side_effect(initializer))
    return;

  const typet &type = ns.follow(initializer.type());
  const bool is_list =
    (initializer.id() == "struct" || initializer.id() == "array" ||
     initializer.id() == "constant") &&
    (type.is_array() ||
     (type.is_struct() && to_struct_type(type).components().size() ==
                            initializer.operands().size()));
  if (!is_list)
  {
    remove_sideeffects(initializer, dest);
    return;
  }

  for (std::size_t i = 0; i < initializer.operands().size(); ++i)
  {
    exprt element;
    if (type.is_array())
      element =
        index_exprt(object, from_integer(i, index_type()), type.subtype());
    else
    {
      const auto &c = to_struct_type(type).components()[i];
      element = member_exprt(object, c.name(), c.type());
    }

    exprt &op = initializer.operands()[i];
    if (construct_in_place(element, op, dest))
      op = element;
    else
      remove_initializer_sideeffects(element, op, dest);
  }
}

/// A braced aggregate or a lambda's closure of the declared class initialises
/// the variable itself ([dcl.init]/17.6.1): the temporary clang binds it to
/// never exists, and copying out of it destroyed the value twice.
static void elide_prvalue_temporary(exprt &initializer)
{
  if (
    initializer.id() == "sideeffect" &&
    initializer.statement() == "temporary_object" &&
    static_cast<const exprt &>(initializer.initializer()).is_nil() &&
    initializer.operands().size() == 1 &&
    initializer.op0().id() != "sideeffect")
  {
    exprt value = initializer.op0();
    initializer.swap(value);
  }
}

/// A comma's left operands are discarded-value expressions and its right
/// operand is its result ([expr.comma]/1), so that operand initialises the
/// variable: a class prvalue there is the variable, not a copied temporary.
void goto_convertt::discard_comma_operands(
  exprt &initializer,
  goto_programt &dest)
{
  while (initializer.id() == "comma")
  {
    exprt::operandst &operands = initializer.operands();
    for (auto it = operands.begin(); std::next(it) != operands.end(); ++it)
      remove_comma_operand(*it, dest);
    exprt result = operands.back();
    initializer.swap(result);
  }
}

/// A comma's operand is a discarded-value expression ([expr.comma]/1), but a
/// temporary object it creates lives until the end of the enclosing
/// full-expression ([class.temporary]/4). Lowering it as a used value leaves
/// its scope-exit entries for the full-expression to emit.
void goto_convertt::remove_comma_operand(exprt &operand, goto_programt &dest)
{
  const exprt *value = &operand;
  while (value->id() == "typecast")
    value = &value->op0();
  const bool is_temporary =
    value->id() == "sideeffect" && value->statement() == "temporary_object";
  const auto &stack = targets.destructor_stack;
  const std::size_t stack_size = stack.size();
  remove_sideeffects(operand, dest, is_temporary);
  for (auto it = stack.begin() + stack_size; it != stack.end(); ++it)
    if (const irep_idt id = destructor_entry_symbol(*it); !id.empty())
      comma_operand_temporaries.insert(id);

  // remember as expression statement for later checks
  if (operand.is_not_nil())
  {
    code_expressiont discarded(operand);
    discarded.location() = operand.location();
    convert(discarded, dest);
  }
}

/// Lower the initializer of a declaration into @p dest. Kept out of
/// convert_decl so that neither exceeds the complexity gate.
void goto_convertt::convert_decl_initializer(
  const exprt &var,
  exprt &initializer,
  const codet &new_code,
  const symbolt &s,
  goto_programt &dest)
{
  const std::size_t stack_size = targets.destructor_stack.size();
  discard_comma_operands(initializer, dest);
  elide_prvalue_temporary(initializer);

  // `T t;`, `T t = T(...)` and `T t = f(...)` construct `t` itself.
  // convert_decl schedules `t`'s destructor either way; if it appears to not
  // fire for a function ending in an explicit `return <expr>;`, look at
  // convert_return's handling of its local unwind program instead of here --
  // that path is a separate, pre-existing gap.
  if (!construct_in_place(var, initializer, dest))
  {
    goto_programt sideeffects;
    // the side effect is not just removed. Actually, it's converted and
    // removed.
    remove_initializer_sideeffects(var, initializer, sideeffects);
    dest.destructive_append(sideeffects);

    code_assignt assign(var, initializer);
    assign.location() = new_code.location();
    copy(assign, ASSIGN, dest);
  }

  // Temporaries materialized while lowering the initializer, including a
  // constructor's or a call's arguments, die at the end of the full
  // expression (C++ [class.temporary]/4, github #6075): emit their pending
  // scope-exit entries (destructor then DEAD) right after the
  // initialization. A reference declaration extends its temporary's
  // lifetime to the scope ([class.temporary]/6) and a destructor-free tail
  // (plain DEADs of C-style temps) keeps block-level scope, so both retain
  // the old shape.
  if (!is_lvalue_or_rvalue_reference(s.get_type()))
    destroy_full_expression_temporaries(
      keep_reference_member_temporaries(initializer, stack_size),
      new_code.location(),
      dest);
  else
    destroy_unextended_temporaries(stack_size, new_code.location(), dest);
}

/// A reference declaration keeps its initializer's temporaries to the end of
/// the scope, but those of a discarded comma operand still die with it, and
/// so do those created for a call: the reference binds to the call's result,
/// and a temporary bound to a reference parameter dies with the
/// full-expression ([class.temporary]/6). These end here even without a
/// destructor, so a read through a reference into one finds it dead. A C++23
/// range-for's range declaration extends them all, as the frontend marks.
void goto_convertt::destroy_unextended_temporaries(
  std::size_t stack_size,
  const locationt &location,
  goto_programt &dest)
{
  auto &stack = targets.destructor_stack;
  const bool extends_all = location.get_bool("#extends_all_temporaries");
  const auto kept = std::stable_partition(
    stack.begin() + stack_size, stack.end(), [&](const codet &entry) {
      const irep_idt id = destructor_entry_symbol(entry);
      return !comma_operand_temporaries.contains(id) &&
             (extends_all || !call_temporaries.contains(id));
    });
  const bool ends_call_temporary =
    std::any_of(kept, stack.end(), [&](const codet &entry) {
      return call_temporaries.contains(destructor_entry_symbol(entry));
    });
  const std::size_t size = kept - stack.begin();
  if (
    !destroy_full_expression_temporaries(size, location, dest) &&
    ends_call_temporary)
  {
    unwind_destructor_stack(location, size, dest);
    stack.resize(size);
  }
}

/// Record the temporaries pushed since the stack held \p stack_size entries
/// as created for a function call.
void goto_convertt::note_call_temporaries(std::size_t stack_size)
{
  const auto &stack = targets.destructor_stack;
  for (std::size_t i = stack_size; i < stack.size(); ++i)
    if (const irep_idt id = destructor_entry_symbol(stack[i]); !id.empty())
      call_temporaries.insert(id);
}

/// The temporaries a braced aggregate initialiser binds to reference members,
/// at any depth of nested aggregates.
static void collect_reference_member_temporaries(
  const exprt &init,
  std::set<irep_idt> &temporaries)
{
  if (init.id() != "struct" && !(init.is_constant() && init.type().is_array()))
    return;

  forall_operands (it, init)
  {
    if (it->id() == "address_of" && it->op0().is_symbol())
      temporaries.insert(it->op0().identifier());
    else
      collect_reference_member_temporaries(*it, temporaries);
  }
}

/// A temporary bound to a reference member of a declared aggregate lives as
/// long as the aggregate ([class.temporary]/6). Moves its scope-exit entries
/// to the bottom of those pushed above \p stack_size and returns the stack
/// size the full-expression's other temporaries are destroyed down to.
std::size_t goto_convertt::keep_reference_member_temporaries(
  const exprt &initializer,
  std::size_t stack_size)
{
  std::set<irep_idt> temporaries;
  collect_reference_member_temporaries(initializer, temporaries);
  auto &stack = targets.destructor_stack;
  const auto kept = std::stable_partition(
    stack.begin() + stack_size, stack.end(), [&](const codet &entry) {
      return temporaries.contains(destructor_entry_symbol(entry));
    });
  return kept - stack.begin();
}

void goto_convertt::end_lifetime_with_scope(
  const symbol_exprt &symbol,
  const locationt &decl_location)
{
  if (!decl_location.get_bool("#unscoped"))
    targets.destructor_stack.push_back(code_deadt(symbol));

  if (
    const symbolt *cleanup =
      context.find_symbol(id2string(symbol.get_identifier()) + "$cleanup"))
    targets.destructor_stack.push_back(to_code(cleanup->get_value()));
}

void goto_convertt::convert_decl(const codet &code, goto_programt &dest)
{
  if (code.operands().size() != 1 && code.operands().size() != 2)
  {
    log_error("decl statement takes one or two operands");
    abort();
  }

  // We might change the symbol
  codet new_code(code);

  exprt &var = new_code.op0();
  if (!var.is_symbol())
  {
    log_error("decl statement expects symbol as first operand");
    abort();
  }

  const irep_idt &identifier = var.identifier();

  symbolt *s = context.find_symbol(identifier);
  assert(s != nullptr);

  // A static variable will be declared in the global scope and
  // a code type means a function declaration, we ignore both
  if (s->static_lifetime || is_code_type(migrate_symbol_type(*s)))
  {
    if (new_code.operands().size() == 2)
      if (
        const symbolt *guard =
          context.find_symbol(s->id.as_string() + "$init_guard"))
        convert_dynamic_static_init(new_code, *s, *guard, dest);
    return; // this is a SKIP!
  }

  // Check if is an VLA declaration and rewrite the declaration
  bool is_vla = rewrite_vla_decl(var.type(), dest);
  if (is_vla)
  {
    // This means that it was a VLA declaration and we need to
    // to rewrite the symbol as well
    s->set_type(var.type());
  }

  exprt initializer = nil_exprt();
  if (new_code.operands().size() == 2)
  {
    // Example of an codet decl statement with 2 operands is:
    // "t2 *p = new t2;" where the op0 refers to the RHS pointer symbol
    // and op1 refers to the LHS side effect (initializer)
    initializer = new_code.op1();

    // just resize the vector, this will get rid of op1
    new_code.operands().pop_back();
  }

  // break up into decl and assignment
  copy(new_code, DECL, dest);

  if (is_vla)
    generate_dynamic_size_vla(
      var, new_code.location(), dest, s->mode == "Python");

  check_vla_pointee_bounds(var.type(), new_code.location(), dest);

  if (!initializer.is_nil())
    convert_decl_initializer(var, initializer, new_code, *s, dest);

  // now create a 'dead' instruction -- will be added after the
  // destructor created below as unwind_destructor_stack pops off the
  // top of the destructor stack
  const symbol_exprt symbol_expr(s->id, s->get_type());

  end_lifetime_with_scope(symbol_expr, new_code.location());

  // do destructor
  //
  // The C++ frontend's `array_init$` is a construction helper: it builds an
  // aggregate/array member, then copies its contents into the object under
  // construction (`*this = array_init$`).  Giving it an automatic scope-exit
  // destructor would run the copied members' destructors a second time (and
  // double-free any resource-owning member), so skip it -- its members are
  // owned and destroyed through `*this`.  `array_init$` is a reserved
  // synthetic name (`$` cannot appear in a user identifier), so this cannot
  // match a user variable.
  code_function_callt destructor;
  if (s->name != "array_init$" && get_destructor(ns, s->get_type(), destructor))
  {
    // add "this"
    address_of_exprt this_expr(symbol_expr);
    destructor.arguments().push_back(this_expr);

    targets.destructor_stack.push_back(destructor);
  }
  else if (s->name != "array_init$")
  {
    // An array of class objects: get_destructor matches a class type, not an
    // array of one, so no element destructor was ever scheduled and RAII held
    // in an array never released. Schedule one call per element, recursing so
    // a multi-dimensional array reaches its leaves. [class.dtor] destroys
    // elements in reverse order of construction, which is what pushing them
    // in index order gives once the stack unwinds LIFO.
    schedule_array_element_destructors(symbol_expr, ns.follow(s->get_type()));
  }
}

/// Push a destructor call for every element of an array of class objects,
/// recursing through nested array types so a multi-dimensional array reaches
/// its leaves. Does nothing for a non-array, an element type without a
/// destructor, or an extent that is not a constant.
void goto_convertt::schedule_array_element_destructors(
  const exprt &base,
  const typet &type)
{
  if (!type.is_array())
    return;

  const typet &elem = ns.follow(type.subtype());
  BigInt count;
  if (to_integer(to_array_type(type).size(), count) || count <= 0)
    return;

  code_function_callt elem_destructor;
  const bool leaf_has_destructor = get_destructor(ns, elem, elem_destructor);
  if (!leaf_has_destructor && !elem.is_array())
    return;

  for (BigInt i = 0; i < count; i = i + 1)
  {
    index_exprt element(base, from_integer(i, index_type()), type.subtype());
    if (elem.is_array())
      schedule_array_element_destructors(element, elem);
    else
    {
      code_function_callt d = elem_destructor;
      d.arguments().push_back(address_of_exprt(element));
      targets.destructor_stack.push_back(d);
    }
  }
}

void goto_convertt::convert_decl_block(const codet &code, goto_programt &dest)
{
  for (auto const &it : code.operands())
    convert(to_code(it), dest);
}

/// Returns true if @p expr is a direct reference to a C11 _Atomic-qualified
/// variable (symbol with the "#atomic" flag set on its type).
bool goto_convertt::is_atomic_symbol(const exprt &expr, const namespacet &ns)
{
  if (expr.id() != "symbol")
    return false;
  const symbolt *sym = ns.lookup(expr.identifier());
  return sym && sym->get_type().get_bool("#atomic");
}

bool goto_convertt::is_atomic_lvalue(const exprt &expr, const namespacet &ns)
{
  expr2tc lvalue;
  migrate_expr(expr, lvalue);
  return accesses_atomic_object(lvalue, ns);
}

/// Returns true if @p expr contains a direct read of any C11 _Atomic variable
/// (stops early at the first match; does not recurse into address_of).
bool goto_convertt::has_atomic_read(const exprt &expr, const namespacet &ns)
{
  if (expr.is_address_of())
    return false;
  if (goto_convertt::is_atomic_symbol(expr, ns))
    return true;
  forall_operands (it, expr)
    if (has_atomic_read(*it, ns))
      return true;
  return false;
}

bool goto_convertt::is_atomic_symbol(const expr2tc &expr, const namespacet &ns)
{
  if (!is_symbol2t(expr))
    return false;
  const symbolt *sym = ns.lookup(to_symbol2t(expr).thename);
  return sym && sym->get_type().get_bool("#atomic");
}

bool goto_convertt::has_atomic_read(const expr2tc &expr, const namespacet &ns)
{
  if (is_nil_expr(expr) || is_address_of2t(expr))
    return false;
  if (is_atomic_symbol(expr, ns))
    return true;
  bool found = false;
  expr->foreach_operand(
    [&](const expr2tc &op) { found = found || has_atomic_read(op, ns); });
  return found;
}

/// Walks @p expr depth-first and inserts into @p out one entry per distinct
/// _Atomic symbol that is actually *read* (i.e. not under address_of).
/// The map key is the symbol identifier; the value is its type.
static void collect_atomic_reads(
  const exprt &expr,
  const namespacet &ns,
  std::map<irep_idt, typet> &out)
{
  if (expr.is_address_of())
    return;
  if (goto_convertt::is_atomic_symbol(expr, ns))
  {
    out.emplace(expr.identifier(), expr.type());
    return;
  }
  forall_operands (it, expr)
    collect_atomic_reads(*it, ns, out);
}

void goto_convertt::convert_assign_atomic(
  const exprt &lhs,
  const exprt &rhs,
  const locationt &location,
  goto_programt &dest)
{
  exprt working_rhs = rhs;

  // Phase 1: for each distinct _Atomic symbol read in rhs, emit an atomic load
  // into a fresh temporary and substitute it throughout working_rhs.
  // collect_atomic_reads deduplicates by identifier, so a + a produces one tmp.
  std::map<irep_idt, typet> atomic_reads;
  collect_atomic_reads(working_rhs, ns, atomic_reads);

  replace_symbolt subst;
  for (const auto &[atom_id, atom_type] : atomic_reads)
  {
    symbolt &tmp = new_tmp_symbol(atom_type);
    code_declt decl(symbol_expr(tmp));
    decl.location() = location;
    convert_decl(decl, dest);

    dest.add_instruction(ATOMIC_BEGIN);
    code_assignt load(symbol_expr(tmp), symbol_exprt(atom_id, atom_type));
    load.location() = location;
    copy(load, ASSIGN, dest);
    dest.add_instruction(ATOMIC_END);

    subst.insert(atom_id, symbol_expr(tmp));
  }
  subst.replace(working_rhs);

  // Phase 2: emit the store, wrapped in ATOMIC_BEGIN/END only when lhs is
  // _Atomic. A context switch is allowed between Phase 1 and Phase 2 (between
  // the ATOMIC_END above and the ATOMIC_BEGIN below), which is exactly the C11
  // requirement that atomic load and atomic store are separate operations.
  bool lhs_atomic = is_atomic_symbol(lhs, ns);
  if (lhs_atomic)
    dest.add_instruction(ATOMIC_BEGIN);

  code_assignt store(lhs, working_rhs);
  store.location() = location;
  copy(store, ASSIGN, dest);

  if (lhs_atomic)
    dest.add_instruction(ATOMIC_END);
}

void goto_convertt::convert_assign_rmw_atomic(
  const exprt &lhs,
  const exprt &rhs,
  const locationt &location,
  goto_programt &dest)
{
  // RMW semantics: the entire load-modify-write is one indivisible atomic op.
  // Unlike convert_assign_atomic, which splits into a separate atomic load and
  // a separate atomic store (allowing a context switch between them), here the
  // whole assignment is wrapped in a single ATOMIC_BEGIN/END.  This models
  // C11 compound-assignment operators (+=, -=, ...) and pre/post-increment
  // on _Atomic variables, which are sequentially-consistent RMW operations.
  dest.add_instruction(ATOMIC_BEGIN);
  code_assignt assign(lhs, rhs);
  assign.location() = location;
  copy(assign, ASSIGN, dest);
  dest.add_instruction(ATOMIC_END);
}

void goto_convertt::convert_assign(
  const code_assignt &code,
  goto_programt &dest)
{
  if (code.operands().size() != 2)
  {
    log_error("assignment statement takes two operands");
    abort();
  }

  exprt lhs = code.lhs();
  exprt rhs = code.rhs();

  remove_sideeffects(lhs, dest);

  if (rhs.id() == "sideeffect" && rhs.statement() == "function_call")
  {
    if (rhs.operands().size() != 2)
    {
      log_error("function_call sideeffect takes two operands");
      abort();
    }

    if (options.get_bool_option("validate-violation-witness"))
    {
      // Witness return waypoints are applied to the call's return temporary.
      remove_function_call(rhs, dest, true);
      code_assignt assignment(lhs, rhs);
      assignment.location() = code.location();
      convert_assign(assignment, dest);
      return;
    }

    Forall_operands (it, rhs)
      remove_sideeffects(*it, dest);

    do_function_call(
      lhs, rhs.op0(), rhs.op1().operands(), rhs.location(), dest);
  }
  else if (
    rhs.id() == "sideeffect" &&
    (rhs.statement() == "cpp_new" || rhs.statement() == "cpp_new[]"))
  {
    Forall_operands (it, rhs)
      remove_sideeffects(*it, dest);

    do_cpp_new(lhs, rhs, dest);
  }
  else
  {
    if (lhs.get_bool("#member_init"))
    {
      if (construct_in_place(lhs, rhs, dest))
        return;
      remove_initializer_sideeffects(lhs, rhs, dest);
    }
    else
      remove_sideeffects(rhs, dest);

    // to_code() asserts on the expression id, so test that rather than the
    // type: a dereferenced function pointer is code-*typed* but is not a
    // statement, and a member callee reaches here in that shape.
    if (rhs.is_code())
    {
      convert(to_code(rhs), dest);
      return;
    }

    // C11 _Atomic semantics: each access to an _Atomic object is an
    // indivisible atomic operation.  Dispatch before atomicity-check so
    // the two mechanisms remain independent.
    if (is_atomic_symbol(lhs, ns) || has_atomic_read(rhs, ns))
    {
      convert_assign_atomic(lhs, rhs, code.location(), dest);
      return;
    }

    code_assignt new_assign(code);
    new_assign.lhs() = std::move(lhs);
    new_assign.rhs() = std::move(rhs);
    copy(new_assign, ASSIGN, dest);
  }
}

void goto_convertt::convert_init(const codet &code, goto_programt &dest)
{
  if (code.operands().size() != 2)
  {
    log_error("init statement takes two operands");
    abort();
  }

  // make it an assignment
  codet assignment = code;
  assignment.set_statement("assign");

  convert(to_code_assign(assignment), dest);
}

void goto_convertt::convert_cpp_delete(const codet &code, goto_programt &dest)
{
  if (code.operands().size() != 1)
  {
    log_error("cpp_delete statement takes one operand");
  }

  exprt tmp_op = code.op0();

  // we call the destructor, and then free
  const exprt &destructor = static_cast<const exprt &>(code.find("destructor"));

  if (destructor.is_not_nil())
  {
    if (code.statement() == "cpp_delete[]")
    {
      // Destroy every element, pairing the construction loop do_cpp_new emits
      // for `new T[n]` (github #6584). Leaving this empty while construction
      // runs would be worse than leaving both empty: elements would be built
      // and never torn down, so a T that acquires a resource in its
      // constructor reports a spurious leak under --memory-leak-check.
      //
      // delete[] does not carry the element count, so recover it from the
      // allocation -- dynamic_size is the object's size in bytes.
      exprt byte_size("dynamic_size", size_type());
      byte_size.copy_to_operands(tmp_op);

      // An empty class models as zero bytes here, while C++ gives it a
      // nonzero size ([class]/4). Clamp so the division below is well defined;
      // the allocation for such a class is itself zero bytes, so its element
      // count comes out as zero and no destructor runs -- see the limitation
      // noted on #6584.
      // `new T[n][m]` built n * m class elements: step through them with a
      // pointer to the class, not to a row.
      typet leaf = tmp_op.type().subtype();
      while (ns.follow(leaf).is_array())
        leaf = ns.follow(leaf).subtype();
      exprt base = tmp_op;
      if (leaf != tmp_op.type().subtype())
        base = typecast_exprt(tmp_op, pointer_typet(leaf));

      BigInt esz = type_byte_size(migrate_type(ns.follow(leaf)), &ns);
      if (esz == 0)
        esz = 1;
      exprt elem_size = from_integer(esz, size_type());

      exprt count("/", size_type());
      count.copy_to_operands(byte_size, elem_size);

      symbol_exprt index(new_tmp_symbol(size_type()).id, size_type());
      exprt prev("-", size_type());
      prev.copy_to_operands(index, from_integer(1, size_type()));

      // *(p + i - 1), from the last element down: [expr.delete]/6 destroys
      // the elements in decreasing order of address. As in the scalar arm the
      // destructor is retargeted at the pointee, since a virtually-bound
      // destructor reads the vtable pointer out of that dereference.
      exprt element_addr("+", base.type());
      element_addr.copy_to_operands(base, prev);
      exprt element("dereference", ns.follow(leaf));
      element.copy_to_operands(element_addr);

      codet tmp_code = to_code(destructor);
      replace_new_object(element, tmp_code);

      code_fort loop;
      loop.init() = code_assignt(index, count);
      loop.cond() =
        binary_relation_exprt(index, "notequal", from_integer(0, size_type()));
      loop.iter() = code_assignt(index, prev);
      loop.body() = std::move(tmp_code);
      loop.location() = code.location();

      // C++ [expr.delete]/7: deleting a null pointer invokes no destructor.
      goto_programt dtor_prog;
      convert(loop, dtor_prog);

      goto_programt::targett t_skip = dtor_prog.add_instruction(SKIP);
      t_skip->location = code.location();

      goto_programt::targett t_null = dest.add_instruction();
      t_null->make_goto(t_skip);
      exprt is_null("not", typet("bool"));
      exprt non_null("typecast", typet("bool"));
      non_null.copy_to_operands(tmp_op);
      is_null.move_to_operands(non_null);
      migrate_expr(is_null, t_null->guard);
      t_null->location = code.location();

      dest.destructive_append(dtor_prog);
    }
    else if (code.statement() == "cpp_delete")
    {
      // Follow the pointee: a virtually-bound destructor reads the vtable
      // pointer out of this dereference, and member2t needs a resolved struct
      // source. This cannot move to the C++ adjuster, because the
      // replace_new_object below substitutes the placeholder node wholesale,
      // type included. Only the C++ frontend emits cpp_delete.
      exprt deref_op("dereference", ns.follow(tmp_op.type().subtype()));
      deref_op.copy_to_operands(tmp_op);

      codet tmp_code = to_code(destructor);
      replace_new_object(deref_op, tmp_code);

      // C++ [expr.delete]/7: deleting a null pointer invokes no destructor.
      goto_programt dtor_prog;
      convert(tmp_code, dtor_prog);

      goto_programt::targett t_skip = dtor_prog.add_instruction(SKIP);
      t_skip->location = code.location();

      goto_programt::targett t_null = dest.add_instruction();
      t_null->make_goto(t_skip);
      exprt is_null("not", typet("bool"));
      exprt non_null("typecast", typet("bool"));
      non_null.copy_to_operands(tmp_op);
      is_null.move_to_operands(non_null);
      migrate_expr(is_null, t_null->guard);
      t_null->location = code.location();

      dest.destructive_append(dtor_prog);
    }
    else
      assert(0);
  }

  // A replaced operator delete owns the storage the matching operator new
  // handed out, so call it instead of the built-in deallocation -- which
  // would otherwise free memory the program never obtained from us, and skip
  // whatever bookkeeping the replacement does (github #6494).
  const exprt &dealloc_function =
    static_cast<const exprt &>(code.find("dealloc_function"));

  if (dealloc_function.is_not_nil())
  {
    const code_typet::argumentst &params =
      to_code_type(dealloc_function.type()).arguments();

    code_function_callt call;
    call.function() = dealloc_function;
    call.arguments().push_back(tmp_op);
    call.arguments().back().make_typecast(params[0].type());

    // The C++14 sized form takes the object's byte count as its second
    // argument ([basic.stc.dynamic.deallocation]), before any alignment.
    const exprt &alignment =
      static_cast<const exprt &>(code.find("dealloc_alignment"));
    if (params.size() == (alignment.is_nil() ? 2 : 3))
      call.arguments().push_back(from_integer(
        type_byte_size(migrate_type(ns.follow(tmp_op.type().subtype()))),
        params[1].type()));
    if (alignment.is_not_nil())
      call.arguments().push_back(alignment);

    call.location() = code.location();

    goto_programt::targett t_d = dest.add_instruction(FUNCTION_CALL);
    migrate_expr(call, t_d->code);
    t_d->location = code.location();
    return;
  }

  expr2tc tmp_op2;
  migrate_expr(tmp_op, tmp_op2);

  // preserve the call
  goto_programt::targett t_f = dest.add_instruction(OTHER);
  t_f->location = code.location();
  t_f->code = code.statement() == "cpp_delete" ? code_cpp_delete2tc(tmp_op2)
                                               : code_cpp_del_array2tc(tmp_op2);
}

void goto_convertt::convert_assert(const codet &code, goto_programt &dest)
{
  if (code.operands().size() != 1)
  {
    log_error("assert statement takes one operand");
    abort();
  }

  exprt cond = code.op0();

  remove_sideeffects(cond, dest);

  expr2tc tmp_cond;
  migrate_expr(cond, tmp_cond);

  if (emits_assert(code.location()))
  {
    goto_programt::targett t = dest.add_instruction(ASSERT);
    t->guard = tmp_cond;
    t->location = code.location();
    t->location.property("assertion");
    t->location.user_provided(true);
  }

  assume_if_ends_path(tmp_cond, code.location(), dest);
}

// --no-assertions drops every assert. --python-ignore-assertions drops only a
// Python program's own, which still end the path through the assume below.
bool goto_convertt::emits_assert(const locationt &location) const
{
  if (options.get_bool_option("no-assertions"))
    return false;
  return !location.get_bool("ends_path") ||
         !options.get_bool_option("python-ignore-assertions");
}

// A Python assert raises AssertionError, which ends the program, so nothing
// after a failing assert runs. Assume the already evaluated guard, so the
// condition's calls run once.
void goto_convertt::assume_if_ends_path(
  const expr2tc &guard,
  const locationt &location,
  goto_programt &dest)
{
  if (!location.get_bool("ends_path"))
    return;
  goto_programt::targett t = dest.add_instruction(ASSUME);
  t->guard = guard;
  t->location = location;
  // With no assert to check the guard first, this is a plain assume.
  if (!emits_assert(location))
    t->location.remove("ends_path");
}

void goto_convertt::convert_skip(const codet &code, goto_programt &dest)
{
  goto_programt::targett t = dest.add_instruction(SKIP);
  t->location = code.location();
  expr2tc tmp_code;
  migrate_expr(code, tmp_code);
  t->code = tmp_code;
}

void goto_convertt::convert_assume(const codet &code, goto_programt &dest)
{
  if (code.operands().size() != 1)
  {
    log_error("assume statement takes one operand");
    abort();
  }

  exprt op = code.op0();

  remove_sideeffects(op, dest);

  goto_programt::targett t = dest.add_instruction(ASSUME);
  expr2tc tmp_op;
  migrate_expr(op, tmp_op);
  t->guard.swap(tmp_op);
  t->location = code.location();
}

void goto_convertt::convert_for(const codet &code, goto_programt &dest)
{
  if (code.operands().size() != 4)
  {
    log_error("for takes four operands");
    abort();
  }

  // turn for(A; c; B) { P } into
  //  A; while(c) { P; B; }
  //-----------------------------
  //    A;
  // u: sideeffects in c
  // v: if(!c) goto z0;
  //    DEADs of c's temporaries
  // w: P;
  // x: B;               <-- continue target
  // y: goto u;
  // z0: DEADs of c's temporaries
  // z: ;                <-- break target

  // A;
  if (code.op0().is_not_nil())
    convert(to_code(code.op0()), dest);

  exprt tmp = code.op1();

  exprt cond = tmp;
  goto_programt sideeffects;

  const std::size_t stack_size = targets.destructor_stack.size();
  remove_condition_sideeffects(cond, sideeffects);

  // save break/continue targets
  break_continue_targetst old_targets(targets);

  // do the u label
  goto_programt::targett u = sideeffects.instructions.begin();

  // do the v label
  goto_programt tmp_v;
  goto_programt::targett v = tmp_v.add_instruction();

  // do the z label
  goto_programt tmp_z;
  goto_programt::targett z = tmp_z.add_instruction(SKIP);
  z->location = code.location();

  // before B is converted, which pushes its own temporaries
  v->make_goto(z);
  kill_condition_temporaries(stack_size, code.location(), tmp_v, tmp_z);

  // do the x label
  goto_programt tmp_x;
  if (code.op2().is_nil())
  {
    tmp_x.add_instruction(SKIP);
    tmp_x.instructions.back().location = code.location();
  }
  else
  {
    exprt tmp_B = code.op2();
    convert_full_expression(to_code(code.op2()), tmp_x);
  }

  // optimize the v label
  if (sideeffects.instructions.empty())
    u = v;

  // set the targets
  targets.set_break(z);
  targets.set_continue(tmp_x.instructions.begin());

  expr2tc tmp_cond;
  migrate_expr(cond, tmp_cond);
  tmp_cond = not2tc(tmp_cond);
  v->guard = tmp_cond;
  v->location = code.location();

  // do the w label
  goto_programt tmp_w;
  convert_controlled(to_code(code.op3()), tmp_w);

  // y: goto u;
  goto_programt tmp_y;
  goto_programt::targett y = tmp_y.add_instruction();
  y->make_goto(u);
  y->guard = gen_true_expr();
  y->location = code.location();

  // Propagate pragma unroll count
  if (!code.get("#pragma_unroll").empty())
    y->pragma_unroll_count = std::stoul(code.get("#pragma_unroll").as_string());

  dest.destructive_append(sideeffects);
  dest.destructive_append(tmp_v);
  dest.destructive_append(tmp_w);
  dest.destructive_append(tmp_x);
  dest.destructive_append(tmp_y);
  dest.destructive_append(tmp_z);

  // restore break/continue
  old_targets.restore(targets);
}

void goto_convertt::convert_while(const codet &code, goto_programt &dest)
{
  if (code.operands().size() != 2)
  {
    log_error("while takes two operands");
    abort();
  }

  exprt tmp = code.op0();
  const exprt *cond = &tmp;
  const locationt &location = code.location();

  //    while(c) P;
  //--------------------
  // v: if(!c) goto z0;
  //    DEADs of c's temporaries
  // x: P;
  // y: goto v;          <-- continue target
  // z0: DEADs of c's temporaries
  // z: ;                <-- break target

  // save break/continue targets
  break_continue_targetst old_targets(targets);

  // do the z label
  goto_programt tmp_z;
  goto_programt::targett z = tmp_z.add_instruction();
  z->make_skip();
  z->location = code.location();

  goto_programt tmp_branch;
  const std::size_t stack_size = targets.destructor_stack.size();
  generate_conditional_branch(boolean_negate(*cond), z, location, tmp_branch);

  kill_condition_temporaries(stack_size, location, tmp_branch, tmp_z);

  // do the v label
  goto_programt::targett v = tmp_branch.instructions.begin();
  const bool operand = v->location.is_short_circuit_operand();
  v->location = code.location();
  v->location.set_short_circuit_operand(operand);

  // do the y label
  goto_programt tmp_y;
  goto_programt::targett y = tmp_y.add_instruction();

  // set the targets
  targets.set_break(z);
  targets.set_continue(y);

  // do the x label
  goto_programt tmp_x;
  convert_controlled(to_code(code.op1()), tmp_x);

  // y: if(c) goto v;
  y->make_goto(v);
  y->guard = gen_true_expr();
  y->location = code.location();

  // Propagate pragma unroll count
  if (!code.get("#pragma_unroll").empty())
    y->pragma_unroll_count = std::stoul(code.get("#pragma_unroll").as_string());

  dest.destructive_append(tmp_branch);
  dest.destructive_append(tmp_x);
  dest.destructive_append(tmp_y);
  dest.destructive_append(tmp_z);

  // restore break/continue
  old_targets.restore(targets);
}

void goto_convertt::convert_dowhile(const codet &code, goto_programt &dest)
{
  if (code.operands().size() != 2)
  {
    log_error("dowhile takes two operands");
    abort();
  }

  // save location
  locationt condition_location = code.op0().find_location();

  exprt cond = code.op0();

  goto_programt sideeffects;
  remove_condition_sideeffects(cond, sideeffects);

  //    do P while(c);
  //--------------------
  // w: P;
  // x: sideeffects in c   <-- continue target
  // y: if(c) goto w;
  // z: ;                  <-- break target

  // save break/continue targets
  break_continue_targetst old_targets(targets);

  // do the y label
  goto_programt tmp_y;
  goto_programt::targett y = tmp_y.add_instruction();

  // do the z label
  goto_programt tmp_z;
  goto_programt::targett z = tmp_z.add_instruction();
  z->make_skip();
  z->location = code.location();

  // do the x label
  goto_programt::targett x;
  if (sideeffects.instructions.empty())
    x = y;
  else
    x = sideeffects.instructions.begin();

  // set the targets
  targets.set_break(z);
  targets.set_continue(x);

  // do the w label
  goto_programt tmp_w;
  convert_controlled(to_code(code.op1()), tmp_w);
  goto_programt::targett w = tmp_w.instructions.begin();

  // y: if(c) goto w;
  y->make_goto(w);
  migrate_expr(cond, y->guard);
  y->location = std::move(condition_location);

  // Propagate pragma unroll count
  if (!code.get("#pragma_unroll").empty())
    y->pragma_unroll_count = std::stoul(code.get("#pragma_unroll").as_string());

  dest.destructive_append(tmp_w);
  dest.destructive_append(sideeffects);
  dest.destructive_append(tmp_y);
  dest.destructive_append(tmp_z);

  // restore break/continue targets
  old_targets.restore(targets);
}

exprt goto_convertt::case_label(const exprt &lo, const exprt &hi)
{
  if (hi.is_nil())
    return lo;
  exprt range("case_range");
  range.copy_to_operands(lo, hi);
  return range;
}

void goto_convertt::case_guard(
  const exprt &value,
  const exprt::operandst &case_op,
  exprt &dest)
{
  dest = exprt("or", typet("bool"));
  dest.reserve_operands(case_op.size());

  forall_expr (it, case_op)
  {
    if (it->id() == "case_range")
    {
      dest.copy_to_operands(and_exprt(
        binary_relation_exprt(value, ">=", it->op0()),
        binary_relation_exprt(value, "<=", it->op1())));
      continue;
    }

    equality_exprt eq_expr;
    eq_expr.lhs() = value;
    eq_expr.rhs() = *it;
    dest.move_to_operands(eq_expr);
  }

  assert(!dest.operands().empty());

  if (dest.operands().size() == 1)
  {
    exprt tmp;
    tmp.swap(dest.op0());
    dest.swap(tmp);
  }
}

void goto_convertt::convert_switch(const codet &code, goto_programt &dest)
{
  // switch(v) {
  //   case x: Px;
  //   case y: Py;
  //   ...
  //   default: Pd;
  // }
  // --------------------
  // x: if(v==x) goto X;
  // y: if(v==y) goto Y;
  //    goto d;
  // X: Px;
  // Y: Py;
  // d: Pd;
  // z: ;

  // we first add a 'location' node for the switch statement,
  // which would otherwise not be recorded
  dest.add_instruction()->make_location(code.location());

  // get the location of the end of the body, but
  // default to location of switch, if none
  locationt body_end_location =
    to_code_switch(code).body().get_statement() == "block"
      ? static_cast<const locationt &>(
          to_code_block(to_code_switch(code).body()).end_location())
      : code.location();

  exprt argument = code.op0();

  goto_programt sideeffects;
  remove_condition_sideeffects(argument, sideeffects);

  // save break/default/cases targets
  break_switch_targetst old_targets(targets);

  // do the z label
  goto_programt tmp_z;
  goto_programt::targett z = tmp_z.add_instruction();
  z->make_skip();
  z->location = code.location();

  // set the new targets -- continue stays as is
  targets.set_break(z);
  targets.set_default(z);
  targets.cases.clear();
  targets.case_stacks.clear();

  const std::size_t stack_size = targets.destructor_stack.size();
  goto_programt tmp;
  convert(to_code_switch(code).body(), tmp);

  goto_programt tmp_cases;
  goto_programt stubs;

  for (auto &it : targets.cases)
  {
    const caset &case_ops = it.second;

    assert(!case_ops.empty());

    exprt guard_expr;
    case_guard(argument, case_ops, guard_expr);

    goto_programt::targett x = tmp_cases.add_instruction();
    x->make_goto(case_entry(it.first, stack_size, code.location(), stubs));
    migrate_expr(guard_expr, x->guard);
    x->location = code.location();
    if (
      options.get_bool_option("validate-violation-witness") ||
      !options.get_option("witness-output-yaml").empty())
      for (const auto &op : case_ops)
      {
        // A GNU case range is named by its low bound.
        BigInt val;
        if (!to_integer(op.id() == "case_range" ? op.op0() : op, val))
          x->switch_case_ids.push_back(integer2string(val));
      }
  }

  evaluate_unguarded_switch_value(argument, code.location(), tmp_cases);

  {
    goto_programt::targett d_jump = tmp_cases.add_instruction();
    d_jump->make_goto(
      case_entry(targets.default_target, stack_size, code.location(), stubs));
    d_jump->location = targets.default_target->location;
  }

  dest.destructive_append(sideeffects);
  dest.destructive_append(tmp_cases);
  dest.destructive_append(stubs);
  dest.destructive_append(tmp);
  dest.destructive_append(tmp_z);

  // restore old targets
  old_targets.restore(targets);
}

// C11 6.8.4.2: the controlling expression is evaluated even when no case guard
// reads it, so its checks (e.g. a NULL dereference) must still fire.
void goto_convertt::evaluate_unguarded_switch_value(
  const exprt &value,
  const locationt &location,
  goto_programt &dest)
{
  if (!targets.cases.empty())
    return;

  code_expressiont eval(value);
  eval.location() = location;
  copy(eval, OTHER, dest);
}

void goto_convertt::convert_break(const code_breakt &code, goto_programt &dest)
{
  if (!targets.break_set)
  {
    log_error("break without target");
    abort();
  }

  // need to process destructor stack
  unwind_destructor_stack(code.location(), targets.break_stack_size, dest);

  goto_programt::targett t = dest.add_instruction();
  t->make_goto(targets.break_target);
  t->location = code.location();
}

void goto_convertt::remove_return_value_sideeffects(
  exprt &value,
  goto_programt &dest)
{
  // A class-type value drops the entries of its sources, the temporaries it is
  // copied bitwise from (`return A(n);`, `return H{q};`), and every entry if it
  // branches: value_sources misses the source of an elidable copy in an arm of
  // `?:`. A conditional inside a temporary's initializer escapes
  // has_conditional_sideeffect, so look for branches too.
  const typet &type = ns.follow(value.type());
  const bool is_class = type.id() == "struct" || type.id() == "union";
  const bool conditional = has_conditional_sideeffect(value);
  destructor_stackt &stack = targets.destructor_stack;
  const std::size_t stack_size = stack.size();
  goto_programt sideeffects;
  remove_sideeffects(value, sideeffects);
  const bool branches = std::any_of(
    sideeffects.instructions.begin(),
    sideeffects.instructions.end(),
    [](const goto_programt::instructiont &i) { return i.is_goto(); });
  if (is_class && (conditional || branches))
    stack.resize(stack_size);
  else if (is_class)
  {
    const std::set<irep_idt> sources = value_sources(value, sideeffects);
    stack.erase(
      std::remove_if(
        stack.begin() + stack_size,
        stack.end(),
        [&sources](const codet &entry) {
          const irep_idt id = destructor_entry_symbol(entry);
          return id.empty() || sources.contains(id);
        }),
      stack.end());
  }
  dest.destructive_append(sideeffects);
}

void goto_convertt::convert_return(
  const code_returnt &code,
  goto_programt &dest)
{
  if (!targets.return_set)
  {
    log_error("return without target");
    abort();
  }

  // Entries pushed while lowering the return value belong to its
  // full-expression temporaries; they are unwound below with the locals and
  // then dropped, so the enclosing block's fall-through unwind skips them.
  const std::size_t value_stack_size = targets.destructor_stack.size();
  code_returnt new_code(code);
  if (new_code.has_return_value())
  {
    // An IREP2 body round-trip (--irep2-bodies, esbmc/esbmc#4715) lowers a
    // sideeffect_exprt("cpp-throw") that appears as the return value to its
    // code form codet("cpp-throw"). A throw has void type and cannot be used
    // as a return value; convert it as a statement and return early (the throw
    // is unconditional, so no RETURN instruction is needed).
    // Mirrors the `expr.is_code()` guard in convert_expression.
    if (
      new_code.return_value().is_code() &&
      to_code(new_code.return_value()).get_statement() == "cpp-throw")
    {
      convert(to_code(new_code.return_value()), dest);
      return;
    }
    remove_return_value_sideeffects(new_code.return_value(), dest);
  }

  // C++ [stmt.return]: the return value is computed before the local
  // objects' destructors run. When the scope holds an object with a
  // non-trivial destructor, capture the value into a temporary, emit the
  // unwind program, and return the temporary (a destructor may modify state
  // the return expression reads, and symex treats RETURN as a jump, so the
  // unwind cannot go after it). A destructor-free stack (plain C) keeps the
  // old shape: scope exit is handled at block level (github #6077).
  if (
    std::any_of(
      targets.destructor_stack.begin(),
      targets.destructor_stack.end(),
      runs_at_exit))
  {
    if (
      targets.has_return_value && new_code.has_return_value() &&
      !new_code.return_value().is_constant())
    {
      std::size_t stack_size = targets.destructor_stack.size();
      make_temp_symbol(new_code.return_value(), dest);
      // The temporary is the return slot: it outlives the unwind, so drop
      // the scope-exit entries convert_decl pushed for it.
      targets.destructor_stack.resize(stack_size);
    }
    unwind_destructor_stack(code.location(), 0, dest);
  }
  targets.destructor_stack.resize(value_stack_size);

  if (targets.has_return_value)
  {
    if (!new_code.has_return_value())
    {
      log_warning(
        "The return of the function {} is missing",
        id2string(code.location().function()));
      // This might be because the remove_sideeffect removed the undefined
      // function We replaced it with nondet
      exprt ret = exprt("sideeffect", code.op0().type());
      ret.statement("nondet");
      new_code.return_value() = std::move(ret);
    }

    // Now add a return node to set the return value.
    goto_programt::targett t = dest.add_instruction();
    t->make_return();
    migrate_expr(new_code, t->code);
    t->location = new_code.location();
  }
  else if (
    new_code.has_return_value() &&
    new_code.return_value().type().id() != "empty")
  {
    log_warning("function should not return value");
    code.location().dump();
  }

  // add goto to end-of-function
  goto_programt::targett t = dest.add_instruction();
  t->make_goto(targets.return_target, gen_true_expr());
  t->location = new_code.location();
}

void goto_convertt::convert_continue(
  const code_continuet &code,
  goto_programt &dest)
{
  if (!targets.continue_set)
  {
    log_error("continue without target");
    abort();
  }

  // need to process destructor stack
  unwind_destructor_stack(code.location(), targets.continue_stack_size, dest);

  // add goto
  goto_programt::targett t = dest.add_instruction();
  t->make_goto(targets.continue_target);
  t->location = code.location();
}

void goto_convertt::convert_goto(const codet &code, goto_programt &dest)
{
  goto_programt::targett t = dest.add_instruction();
  t->make_goto();
  t->location = code.location();
  migrate_expr(code, t->code);

  // remember it to do the target later
  targets.gotos.emplace_back(t, targets.destructor_stack);
}

void goto_convertt::convert_non_deterministic_goto(
  const codet &code,
  goto_programt &dest)
{
  convert_goto(code, dest);
}

void goto_convertt::convert_atomic_begin(const codet &code, goto_programt &dest)
{
  if (!code.operands().empty())
  {
    log_error("atomic_begin expects no operands");
    abort();
  }

  // ATOMIC_BEGIN/END are pure type markers; the instruction's code field
  // is irrelevant. Emit directly to avoid the migrate_expr round-trip that
  // copy() would do for the empty codet.
  goto_programt::targett t = dest.add_instruction(ATOMIC_BEGIN);
  t->location = code.location();
}

void goto_convertt::convert_atomic_end(const codet &code, goto_programt &dest)
{
  if (!code.operands().empty())
  {
    log_error("atomic_end expects no operands");
    abort();
  }

  goto_programt::targett t = dest.add_instruction(ATOMIC_END);
  t->location = code.location();
}

/// if(guard) true_case; else false_case;
void goto_convertt::generate_ifthenelse(
  const exprt &guard,
  goto_programt &true_case,
  goto_programt &false_case,
  const locationt &location,
  goto_programt &dest)
{
  if (true_case.instructions.empty() && false_case.instructions.empty())
  {
    // hmpf. Useless branch.
    goto_programt tmp_z;
    goto_programt::targett z = tmp_z.add_instruction();
    z->make_skip();
    z->location = location;
    goto_programt::targett v = dest.add_instruction();
    expr2tc g;
    migrate_expr(guard, g);
    v->make_goto(z, g);
    v->location = location;
    dest.destructive_append(tmp_z);
    return;
  }

  // do guarded assertions directly
  // Disabled under --validate-violation-witness: the folding eliminates the
  // conditional GOTO that witness branching waypoints need to steer the path.
  if (
    !options.get_bool_option("validate-violation-witness") &&
    true_case.instructions.size() == 1 &&
    true_case.instructions.back().is_assert() &&
    is_false(true_case.instructions.back().guard) &&
    true_case.instructions.back().labels.empty())
  {
    // The above conjunction deliberately excludes the instance
    // if(some) { label: assert(false); }
    expr2tc g;
    migrate_expr(boolean_negate(guard), g);
    true_case.instructions.back().guard = g;
    dest.destructive_append(true_case);
    true_case.instructions.clear();
    if (
      is_no_op_program(false_case) ||
      (false_case.instructions.size() == 1 &&
       is_no_op(false_case, false_case.instructions.begin())))
      return;
  }

  // similarly, do guarded assertions directly
  // Disabled under --validate-violation-witness for the same reason.
  if (
    !options.get_bool_option("validate-violation-witness") &&
    false_case.instructions.size() == 1 &&
    false_case.instructions.back().is_assert() &&
    is_false(false_case.instructions.back().guard) &&
    false_case.instructions.back().labels.empty())
  {
    // The above conjunction deliberately excludes the instance
    // if(some) ... else { label: assert(false); }
    expr2tc g;
    migrate_expr(guard, g);
    false_case.instructions.back().guard = g;
    dest.destructive_append(false_case);
    false_case.instructions.clear();
    if (
      is_no_op_program(true_case) ||
      (true_case.instructions.size() == 1 &&
       is_no_op(true_case, true_case.instructions.begin())))
      return;
  }

  // a special case for C libraries that use
  // (void)((cond) || (assert(0),0))
  // Disabled under --validate-violation-witness for the same reason.
  if (
    !options.get_bool_option("validate-violation-witness") &&
    is_no_op_program(false_case) && true_case.instructions.size() == 2 &&
    true_case.instructions.front().is_assert() &&
    is_false(true_case.instructions.front().guard) &&
    true_case.instructions.front().labels.empty() &&
    is_no_op(true_case, std::prev(true_case.instructions.end())))
  {
    expr2tc g;
    migrate_expr(boolean_negate(guard), g);
    true_case.instructions.front().guard = g;
    true_case.instructions.erase(--true_case.instructions.end());
    dest.destructive_append(true_case);
    true_case.instructions.clear();
    return;
  }

  // Flip around if no 'true' case code.
  if (true_case.instructions.empty())
  {
    generate_ifthenelse(
      boolean_negate(guard), false_case, true_case, location, dest);
    return;
  }

  bool has_else = !false_case.instructions.empty();

  //    if(c) P;
  //--------------------
  // v: if(!c) goto z;
  // w: P;
  // z: ;

  //    if(c) P; else Q;
  //--------------------
  // v: if(!c) goto y;
  // w: P;
  // x: goto z;
  // y: Q;
  // z: ;

  // do the x label
  goto_programt tmp_x;
  goto_programt::targett x = tmp_x.add_instruction();
  x->location = location;

  // do the z label
  goto_programt tmp_z;
  goto_programt::targett z = tmp_z.add_instruction();
  z->make_skip();
  z->location = location;

  // y: Q;
  goto_programt tmp_y;
  goto_programt::targett y;
  if (has_else)
  {
    tmp_y.swap(false_case);
    y = tmp_y.instructions.begin();
  }

  // v: if(!c) goto z/y;
  goto_programt tmp_v;
  generate_conditional_branch(
    boolean_negate(guard), has_else ? y : z, location, tmp_v);

  // w: P;
  goto_programt tmp_w;
  tmp_w.swap(true_case);

  // x: goto z;
  x->make_goto(z);
  assert(!tmp_w.instructions.empty());
  x->location = tmp_w.instructions.back().location;

  dest.destructive_append(tmp_v);
  dest.destructive_append(tmp_w);

  if (has_else)
  {
    dest.destructive_append(tmp_x);
    dest.destructive_append(tmp_y);
  }

  dest.destructive_append(tmp_z);
}

bool goto_convertt::splits_and_condition(const exprt &cond)
{
  return cond.is_and() && cond.operands().size() == 2 &&
         (has_side_effect(cond.op0()) || has_side_effect(cond.op1())) &&
         !has_destructible_sideeffect(cond);
}

void goto_convertt::convert_ifthenelse(const codet &c, goto_programt &dest)
{
  const code_ifthenelset &code = to_code_ifthenelse(c);

  if (code.operands().size() != 2 && code.operands().size() != 3)
  {
    log_error("ifthenelse takes two or three operands");
    abort();
  }

  bool has_else = code.operands().size() == 3 && !code.op2().is_nil();

  const locationt &location = code.location();

  // We do a bit of special treatment for && in the condition
  // in case cleaning would be needed otherwise.
  if (!has_else && splits_and_condition(code.cond()))
  {
    // if(a && b) XX --> if(a) if(b) XX
    code_ifthenelset new_if0;
    code_ifthenelset new_if1;
    new_if0.op0() = code.cond().op0();
    new_if1.op0() = code.cond().op1();
    new_if0.location() = new_if1.location() = short_circuit_operand(location);
    new_if0.set("#short_circuit", true);
    new_if1.set("#short_circuit", true);
    new_if1.op1() = code.then_case();
    new_if0.op1() = std::move(new_if1);
    convert_ifthenelse(to_code(new_if0), dest);
    return;
  }

  exprt tmp_guard = code.op0();

  // for condition coverage
  // to keep the guard format
  // The condition's temporaries go on the destructor stack before the
  // branches convert, so a break or continue out of a branch ends them.
  if (
    !(options.get_bool_option("condition-coverage") ||
      options.get_bool_option("condition-coverage-claims") ||
      options.get_bool_option("condition-coverage-rm") ||
      options.get_bool_option("condition-coverage-claims-rm")) ||
    options.get_bool_option("goto-instrumented"))
  {
    const bool outer_short_circuit = in_short_circuit;
    in_short_circuit = code.get_bool("#short_circuit");
    remove_condition_sideeffects(tmp_guard, dest);
    in_short_circuit = outer_short_circuit;
  }

  // convert 'then'-branch
  goto_programt tmp_op1;
  convert_controlled(to_code(code.op1()), tmp_op1);

  goto_programt tmp_op2;

  if (has_else)
    convert_controlled(to_code(code.op2()), tmp_op2);

  generate_ifthenelse(tmp_guard, tmp_op1, tmp_op2, location, dest);
}

void goto_convertt::collect_operands(
  const exprt &expr,
  const irep_idt &id,
  std::list<exprt> &dest)
{
  if (expr.id() != id)
  {
    dest.push_back(expr);
  }
  else
  {
    // left-to-right is important
    forall_operands (it, expr)
      collect_operands(*it, id, dest);
  }
}

void goto_convertt::generate_conditional_branch(
  const exprt &guard,
  goto_programt::targett target_true,
  const locationt &location,
  goto_programt &dest)
{
  if (!has_side_effect(guard))
  {
    // this is trivial
    goto_programt::targett t = dest.add_instruction();
    t->make_goto(target_true);
    migrate_expr(guard, t->guard);
    t->location = location;
    return;
  }

  // if(guard) goto target;
  //   becomes
  // if(guard) goto target; else goto next;
  // next: skip;

  goto_programt tmp;
  goto_programt::targett target_false = tmp.add_instruction();
  target_false->make_skip();
  target_false->location = location;

  generate_conditional_branch(guard, target_true, target_false, location, dest);

  dest.destructive_append(tmp);
}

void goto_convertt::generate_conditional_branch(
  const exprt &guard,
  goto_programt::targett target_true,
  goto_programt::targett target_false,
  const locationt &location,
  goto_programt &dest)
{
  // Swap targets only for && or ||, which split below. Around any other
  // condition, optimize_guarded_gotos refolds the swap into a goto marked
  // flipped_guard, and witnesses then read its branch inverted (#9965).
  if (guard.id() == "not" && (guard.op0().is_and() || guard.op0().is_or()))
  {
    generate_conditional_branch(
      guard.op0(), target_false, target_true, location, dest);
    return;
  }

  if (!has_side_effect(guard))
  {
    // this is trivial
    goto_programt::targett t_true = dest.add_instruction();
    t_true->make_goto(target_true);
    migrate_expr(guard, t_true->guard);
    t_true->location = location;

    goto_programt::targett t_false = dest.add_instruction();
    t_false->make_goto(target_false);
    t_false->guard = gen_true_expr();
    t_false->location = location;
    return;
  }

  // Splitting would leave the temporaries of a short-circuit operand alive
  // past the condition, which is one full-expression ([class.temporary]/4).
  const bool split = !has_destructible_sideeffect(guard);
  const locationt operand = short_circuit_operand(location);

  if (split && guard.is_and())
  {
    // turn
    //   if(a && b) goto target_true; else goto target_false;
    // into
    //    if(!a) goto target_false;
    //    if(!b) goto target_false;
    //    goto target_true;

    std::list<exprt> op;
    collect_operands(guard, guard.id(), op);

    const bool outer_short_circuit = in_short_circuit;
    in_short_circuit = true;
    forall_expr_list (it, op)
      generate_conditional_branch(
        boolean_negate(*it), target_false, operand, dest);
    in_short_circuit = outer_short_circuit;

    goto_programt::targett t_true = dest.add_instruction();
    t_true->make_goto(target_true);
    t_true->guard = gen_true_expr();
    t_true->location = location;

    return;
  }
  if (split && guard.id() == "or")
  {
    // turn
    //   if(a || b) goto target_true; else goto target_false;
    // into
    //   if(a) goto target_true;
    //   if(b) goto target_true;
    //   goto target_false;

    std::list<exprt> op;
    collect_operands(guard, guard.id(), op);

    const bool outer_short_circuit = in_short_circuit;
    in_short_circuit = true;
    forall_expr_list (it, op)
      generate_conditional_branch(*it, target_true, operand, dest);
    in_short_circuit = outer_short_circuit;

    goto_programt::targett t_false = dest.add_instruction();
    t_false->make_goto(target_false);
    t_false->guard = gen_true_expr();
    t_false->location = location;

    return;
  }

  exprt cond = guard;
  remove_condition_sideeffects(cond, dest);

  goto_programt::targett t_true = dest.add_instruction();
  t_true->make_goto(target_true);
  migrate_expr(cond, t_true->guard);
  t_true->location = location;

  goto_programt::targett t_false = dest.add_instruction();
  t_false->make_goto(target_false);
  t_false->guard = gen_true_expr();
  t_false->location = location;
}

symbolt &goto_convertt::new_tmp_symbol(const typet &type)
{
  return tmp_symbol.new_symbol(context, type, "tmp$");
}

bool goto_convertt::destroy_full_expression_temporaries(
  std::size_t stack_size,
  const locationt &location,
  goto_programt &dest)
{
  const destructor_stackt &stack = targets.destructor_stack;
  if (
    std::none_of(stack.begin() + stack_size, stack.end(), is_destructor_entry))
    return false;

  unwind_destructor_stack(location, stack_size, dest);
  targets.destructor_stack.resize(stack_size);
  return true;
}

void goto_convertt::kill_condition_temporaries(
  std::size_t stack_size,
  const locationt &location,
  goto_programt &branch,
  goto_programt &exit)
{
  destructor_stackt &stack = targets.destructor_stack;
  if (
    stack.size() == stack_size ||
    std::any_of(stack.begin() + stack_size, stack.end(), is_destructor_entry))
    return;

  goto_programt body_dead;
  goto_programt exit_dead;
  unwind_destructor_stack(location, stack_size, body_dead);
  unwind_destructor_stack(location, stack_size, exit_dead);
  stack.resize(stack_size);

  // A user goto in the condition (a GNU statement expression) has no target
  // until finish_gotos, and z lives in another list: compare instructions.
  const goto_programt::instructiont *z = &exit.instructions.front();
  for (auto &i : branch.instructions)
    if (i.is_goto() && i.has_target() && &*i.targets.front() == z)
      i.targets.front() = exit_dead.instructions.begin();
  branch.destructive_append(body_dead);
  exit.destructive_insert(exit.instructions.begin(), exit_dead);
}

void goto_convertt::unwind_destructor_stack(
  const locationt &location,
  std::size_t final_stack_size,
  goto_programt &dest)
{
  unwind_destructor_stack(
    location, final_stack_size, dest, targets.destructor_stack);
}

void goto_convertt::unwind_destructor_stack(
  const locationt &location,
  std::size_t final_stack_size,
  goto_programt &dest,
  destructor_stackt &destructor_stack)
{
  // There might be exceptions happening in the exception
  // handler. We thus pop off the stack, and then later
  // one restore the original stack.
  destructor_stackt old_stack = destructor_stack;

  while (destructor_stack.size() > final_stack_size)
  {
    codet d_code = destructor_stack.back();
    d_code.location() = location;

    // pop now to avoid doing this again
    destructor_stack.pop_back();

    // the function that got this object has destroyed it
    if (d_code.get_statement() == "skip")
      continue;

    convert(d_code, dest);
  }

  // Now restore old stack.
  old_stack.swap(destructor_stack);
}
