#include <goto-programs/add_restrict_assertions.h>

#include <irep2/irep2_utils.h>
#include <util/lang/c_types.h>
#include <util/config/config.h>
#include <util/irep/migrate.h>
#include <util/message/message.h>
#include <util/symtab/namespace.h>
#include <util/irep/std_types.h>
#include <util/expr/type_byte_size.h>

// A restrict-qualified pointer parameter, reduced to the data the entry
// assertion needs: the pointer value (as a level-0 symbol) and the number of
// bytes it accesses, at least those of one pointed-to element.
namespace
{
struct restrict_paramt
{
  expr2tc pointer;
  expr2tc footprint;
};
} // namespace

// Byte size of one pointed-to element. Incomplete/opaque (symbolic), function,
// and dynamically/infinitely sized subtypes have no concrete size computable
// here — sizing them would abort or throw — so fall back to one byte. That
// keeps the overlap test a sound under-approximation (it may miss some
// overlaps, never invent one).
static BigInt element_size(const type2tc &pointer_type, const namespacet &ns)
{
  const type2tc &subtype = to_pointer_type(pointer_type).subtype;
  if (is_symbol_type(subtype) || is_code_type(subtype))
    return 1;

  try
  {
    BigInt size = type_byte_size(subtype, &ns);
    return size <= 0 ? BigInt(1) : size;
  }
  catch (...)
  {
    return 1;
  }
}

// The type of a pointer's offset and footprint. Entry-point parameters have
// unconstrained offsets, so forming offset+footprint at the address width lets
// a solver pick an offset near the signed maximum and wrap the sum negative.
// That makes the ranges look disjoint, which is harmless when this is asserted
// (a violating model still exists and is found) but satisfies it vacuously when
// it is assumed. Widen so no offset can wrap.
static type2tc wide_offset_type()
{
  return get_int_type(config.ansi_c.address_width * 2);
}

// memcpy(dst, src, n) accesses n bytes through both of its restrict pointers
// (C11 7.24.2.1), but its model declares neither the qualifier nor the length.
static std::vector<restrict_paramt> memcpy_params(const code_typet &code_type)
{
  const code_typet::argumentst &args = code_type.arguments();
  if (args.size() != 3 || args[2].get_identifier().empty())
    return {};

  const type2tc size = migrate_type(args[2].type());
  const expr2tc n =
    typecast2tc(wide_offset_type(), symbol2tc(size, args[2].get_identifier()));
  std::vector<restrict_paramt> params;
  for (std::size_t i = 0; i < 2; i++)
    params.push_back(
      {symbol2tc(migrate_type(args[i].type()), args[i].get_identifier()), n});
  return params;
}

// strncpy and strncat read their source up to its terminator, which takes a
// loop to find, so the models come with a function that checks the two ranges.
static void call_string_copy_check(
  const symbolt &func_symbol,
  const contextt &context,
  goto_programt &body)
{
  if (func_symbol.id != "c:@F@strncpy" && func_symbol.id != "c:@F@strncat")
    return;

  const symbolt *check = context.find_symbol(
    "c:@F@__" + func_symbol.name.as_string() + "_restrict_check");
  if (check == nullptr)
  {
    log_warning(
      "--restrict-check does not check {}: no check was linked for it",
      func_symbol.name);
    return;
  }

  std::vector<expr2tc> args;
  for (const code_typet::argumentt &arg :
       to_code_type(func_symbol.get_type()).arguments())
    args.push_back(symbol2tc(migrate_type(arg.type()), arg.get_identifier()));

  const goto_programt::targett first = body.instructions.begin();
  const goto_programt::targett call = body.insert(first);
  call->make_function_call(code_function_call2tc(
    expr2tc(), symbol2tc(migrate_symbol_type(*check), check->id), args));
  call->location = first->location;
}

// Collect the restrict-qualified pointer parameters of a function. The
// `#restricted` qualifier is only preserved on the legacy code_typet, so the
// parameters are read from the function symbol's type.
static std::vector<restrict_paramt>
collect_restrict_params(const symbolt &func_symbol, const namespacet &ns)
{
  std::vector<restrict_paramt> params;
  const code_typet &code_type = to_code_type(func_symbol.get_type());
  if (func_symbol.id == "c:@F@memcpy")
    return memcpy_params(code_type);

  for (const code_typet::argumentt &arg : code_type.arguments())
  {
    const typet &arg_type = arg.type();
    if (!arg_type.is_pointer() || !arg_type.restricted())
      continue;

    // A named parameter is required to reference its value in the body.
    const irep_idt &ident = arg.get_identifier();
    if (ident.empty())
      continue;

    const type2tc pointer_type = migrate_type(arg_type);
    params.push_back(
      {symbol2tc(pointer_type, ident),
       constant_int2tc(wide_offset_type(), element_size(pointer_type, ns))});
  }

  return params;
}

// Build the disjointness assertion for a pair of restrict pointers. The
// pointers alias illegally when both designate an object (are non-null), point
// into the same object, and their footprints overlap:
//   !(a != NULL && b != NULL && same_object(a,b) &&
//     [oa, oa+sa) overlaps [ob, ob+sb))
// The non-null guard avoids a false alarm on unused/null parameters, which
// designate no object and so cannot violate the restrict contract.
static expr2tc
disjoint_assertion(const restrict_paramt &a, const restrict_paramt &b)
{
  const type2tc offset_type = get_int_type(config.ansi_c.address_width);
  const type2tc wide_type = wide_offset_type();
  expr2tc off_a =
    typecast2tc(wide_type, pointer_offset2tc(offset_type, a.pointer));
  expr2tc off_b =
    typecast2tc(wide_type, pointer_offset2tc(offset_type, b.pointer));
  expr2tc end_a = add2tc(wide_type, off_a, a.footprint);
  expr2tc end_b = add2tc(wide_type, off_b, b.footprint);

  expr2tc both_non_null = and2tc(
    notequal2tc(a.pointer, gen_zero(a.pointer->type)),
    notequal2tc(b.pointer, gen_zero(b.pointer->type)));
  expr2tc ranges_overlap =
    and2tc(lessthan2tc(off_a, end_b), lessthan2tc(off_b, end_a));

  expr2tc overlap = and2tc(
    both_non_null,
    and2tc(same_object2tc(a.pointer, b.pointer), ranges_overlap));

  return not2tc(overlap);
}

// Shared walker. `entry` empty means "every function" (the checking pass);
// otherwise only the named function is instrumented, which is what the assuming
// pass needs -- see the header for why it must not be applied program-wide.
static void add_restrict_constraints(
  contextt &context,
  goto_functionst &goto_functions,
  bool assume,
  const std::string &entry)
{
  const namespacet ns(context);

  Forall_goto_functions (f_it, goto_functions)
  {
    goto_programt &body = f_it->second.body;
    if (body.instructions.empty())
      continue;

    const symbolt *func_symbol = context.find_symbol(f_it->first);
    if (
      func_symbol == nullptr ||
      !is_code_type(migrate_symbol_type(*func_symbol)))
      continue;

    if (!entry.empty() && func_symbol->name.as_string() != entry)
      continue;

    if (!assume)
      call_string_copy_check(*func_symbol, context, body);

    std::vector<restrict_paramt> params =
      collect_restrict_params(*func_symbol, ns);
    if (params.size() < 2)
      continue;

    goto_programt::targett first = body.instructions.begin();
    for (std::size_t i = 0; i < params.size(); i++)
      for (std::size_t j = i + 1; j < params.size(); j++)
      {
        goto_programt::targett t = body.insert(first);
        expr2tc disjoint = disjoint_assertion(params[i], params[j]);
        if (assume)
          t->make_assumption(disjoint);
        else
          t->make_assertion(disjoint);
        t->location = first->location;
        t->location.user_provided(false);
        t->location.comment("restrict pointer aliasing");
      }
  }

  goto_functions.update();
}

void add_restrict_assertions(contextt &context, goto_functionst &goto_functions)
{
  add_restrict_constraints(context, goto_functions, false, "");
}

void add_restrict_assumptions(
  contextt &context,
  goto_functionst &goto_functions,
  const std::string &entry)
{
  add_restrict_constraints(context, goto_functions, true, entry);
}
