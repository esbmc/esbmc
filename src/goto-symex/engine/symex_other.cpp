#include <stdexcept>
#include <cassert>
#include <goto-symex/engine/goto_symex.h>
#include <goto-symex/scheduler/reachability_tree.h>
#include <util/expr/expr_util.h>
#include <irep2/irep2.h>
#include <irep2/irep2_utils.h>
#include <util/symtab/pretty.h>

void goto_symext::symex_other(const expr2tc &code)
{
  expr2tc code2 = split_rewrite(code);
  if (is_code_expression2t(code2))
  {
    // Represents an expression that gets evaluated, but does not have any
    // other effect on execution, i.e. doesn't contain a call or assignment.
    // This can, however, cause the program to fail if it dereferences an
    // invalid pointer. Therefore, dereference it.
    const code_expression2t &expr = to_code_expression2t(code2);
    expr2tc operand = expr.operand;
    dereference(operand, dereferencet::READ);
  }
  else if (is_code_cpp_del_array2t(code2) || is_code_cpp_delete2t(code2))
  {
    replace_dynamic_allocation(code2);
    replace_nondet(code2);

    symex_cpp_delete(code2);
  }
  else if (is_code_free2t(code2))
  {
    symex_free(code2);
  }
  else if (is_code_printf2t(code2))
  {
    replace_dynamic_allocation(code2);
    replace_nondet(code2);
    dereference(code2, dereferencet::READ);
    symex_printf(expr2tc(), code2);
  }
  else if (is_code_asm2t(code2))
  {
    // Assembly statement -> do nothing.
    return;
  }
  else
    throw std::runtime_error(
      "goto_symext: unexpected statement: " + get_expr_id(code2));
}

/// Numbers, or fixed-size aggregates of them. A pointer is left out: a
/// reused one would carry every iteration's targets into its value set. So
/// is a variable-length array, which may get another size each time.
static bool reusable_type(const type2tc &type)
{
  if (is_number_type(type))
    return true;
  if (is_array_type(type))
  {
    const array_type2t &arr = to_array_type(type);
    return !arr.size_is_infinite && is_constant_int2t(arr.array_size) &&
           reusable_type(arr.subtype);
  }
  if (is_struct_type(type) || is_union_type(type))
  {
    for (const type2tc &member : struct_union_members(type))
      if (!reusable_type(member))
        return false;
    return true;
  }
  return false;
}

void goto_symext::symex_decl(const expr2tc &code)
{
  assert(is_code_decl2t(code));

  expr2tc code2 = code;
  replace_dynamic_allocation(code2);
  replace_nondet(code2);
  dereference(code2, dereferencet::READ);

  // check whether either stack limit check has been activated.
  if (stack_checks_enabled())
    check_stack_size(
      code2,
      " when declaring " +
        get_pretty_name(to_code_decl2t(code).value.as_string()));

  const code_decl2t &decl_code = to_code_decl2t(code2);

  const irep_idt &identifier = decl_code.value;
  forget_unresolved_reads(identifier);

  // Generate dummy symbol as a vehicle for renaming.
  expr2tc l1_sym = symbol2tc(get_empty_type(), identifier);

  // Keep the instance the frame gave this local on entry; a re-declaration
  // gets a fresh level-1 instance to preserve locality, unless its address
  // is never taken (array decay included, which ESBMC lowers to an explicit
  // address_of). No pointer can tell two instances of that apart, reaching a
  // declaration again re-initialises the same object (C11 6.2.4p6), and one
  // instance per loop iteration makes every later merge diff the stale ones
  // (#9150).
  statet::framet &frame = cur_state->top();
  frame.level1.get_ident_name(l1_sym);
  const renaming::level2t::name_record rec(to_symbol2t(l1_sym));
  const bool redeclared = frame.declaration_history.count(rec) != 0;
  const bool reused = redeclared && reusable_type(decl_code.type) &&
                      !art1->is_address_taken_local(identifier);
  if (
    to_symbol2t(l1_sym).rlevel != symbol_renaming_level::level1 ||
    (redeclared && !reused))
  {
    unsigned &index = cur_state->variable_instance_nums[identifier];
    frame.level1.rename(l1_sym, ++index);
    frame.level1.get_ident_name(l1_sym);
  }
  frame.declaration_history.insert(
    renaming::level2t::name_record(to_symbol2t(l1_sym)));

  // A split object lives in its fields, which share its L1 activation.
  const std::vector<expr2tc> *fields = split_fields(identifier);
  if (!fields)
  {
    declare_l1(l1_sym, decl_code.type, reused);
    return;
  }
  for (const expr2tc &field : *fields)
  {
    frame.level1.rename(field, to_symbol2t(l1_sym).level1_num);
    expr2tc l1_field = field;
    frame.level1.get_ident_name(l1_field);
    declare_l1(l1_field, field->type, reused);
  }
  // is_live_variable looks up the object a pointer names, not its fields.
  if (art1->is_address_taken_local(identifier))
    frame.local_variables.insert(
      renaming::level2t::name_record(to_symbol2t(l1_sym)));
}

void goto_symext::declare_l1(expr2tc l1_sym, const type2tc &type, bool reused)
{
  if (reused)
    cur_state->value_set.erase_object(
      to_symbol2t(l1_sym).get_symbol_name(), type);

  renaming::level2t::name_record l(to_symbol2t(l1_sym));
  cur_state->top().local_variables.insert(l);

  // seen it before?
  // it should get a fresh value, even a reused instance its previous
  // lifetime never assigned (a call's result whose call was cut off)
  if (reused || cur_state->level2.current_number(l1_sym) != 0)
  {
    // Dummy assignment - blank constant value isn't considered for const
    // propagation, variable number will be bumped to result in a new free
    // variable.
    cur_state->level2.make_assignment(l1_sym, expr2tc(), expr2tc());
  }
}

void goto_symext::symex_dead(const expr2tc &code)
{
  assert(is_code_dead2t(code));

  expr2tc code2 = code;
  replace_dynamic_allocation(code2);
  replace_nondet(code2);
  dereference(code2, dereferencet::INTERNAL);

  const code_dead2t &dead_code = to_code_dead2t(code2);

  // drop the variable's L1 identity from value-set tracking and the
  // live-locals map
  const irep_idt &identifier = dead_code.value;
  forget_unresolved_reads(identifier);

  // Generate dummy symbol as a vehicle for renaming.
  expr2tc l1_sym = symbol2tc(dead_code.type, identifier);

  // Rename it to level 1
  cur_state->top().level1.get_ident_name(l1_sym);
  const renaming::level2t::name_record rec(to_symbol2t(l1_sym));

  // A DEAD can run where its local is not live: on a short-circuit path that
  // never declared a loop condition's temporary, or twice on one path. Only
  // a live local still occupies stack.
  const bool live = cur_state->top().local_variables.erase(rec);
  if (live && stack_checks_enabled())
    cur_state->top().decrease_stack_frame_size(code2);

  // One 'dead' of a flow graph may end the instances of several loop
  // iterations, whose exits merge before it. A path has one live instance.
  if (cur_state->source.pc->location.get_bool("#unscoped"))
  {
    auto &locals = cur_state->top().local_variables;
    std::vector<renaming::level2t::name_record> merged;
    for (const auto &local : locals)
      if (local.base_name == identifier)
        merged.push_back(local);
    for (const auto &local : merged)
      locals.erase(local);
  }

  // A Python local outlives its DEAD: readers reach its members through a
  // stored reference (#9169).
  if (config.language.lid == language_idt::PYTHON)
    cur_state->value_set.erase(to_symbol2t(l1_sym).get_symbol_name());
  else
    cur_state->value_set.erase_object(
      to_symbol2t(l1_sym).get_symbol_name(), dead_code.type);

  if (const std::vector<expr2tc> *fields = split_fields(identifier))
    for (const expr2tc &field : *fields)
    {
      expr2tc l1_field = field;
      cur_state->top().level1.get_ident_name(l1_field);
      cur_state->top().local_variables.erase(
        renaming::level2t::name_record(to_symbol2t(l1_field)));
      if (!art1->split_structs.is_untracked_field(to_symbol2t(field).thename))
        cur_state->value_set.erase(to_symbol2t(l1_field).get_symbol_name());
    }
}
