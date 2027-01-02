#include "recast_functions.h"

#include <algorithm>
#include <goto-programs/call_compatibility.h>
#include <irep2/irep2_utils.h>
#include <unordered_map>
#include <unordered_set>
#include <util/expr/base_type.h>

namespace
{
using typest = std::unordered_set<type2tc, type2_hash>;

class castst
{
public:
  explicit castst(const namespacet &ns) : ns(ns)
  {
  }

  /// Notes the casts in @p expr.
  void find(const expr2tc &expr);

  /// Notes the arguments that @p call passes without a cast.
  void find_arguments(const code_function_call2t &call);

  /// Pairs the objects that are read under another type. Call it last.
  void join_objects();

  /// Whether a pointer that @p function, of type @p type, does not fit may
  /// hold it.
  bool recasts(const irep_idt &function, const code_type2t &type) const
  {
    return functions.count(function) ||
           std::any_of(types.begin(), types.end(), [&](const type2tc &t) {
             return function_is_type_compatible(to_code_type(t), type, ns);
           });
  }

private:
  const namespacet &ns;
  /// The functions whose address is itself cast to a type they do not fit.
  std::unordered_set<irep_idt, irep_id_hash> functions;
  /// The types of the pointers to functions that are.
  typest types;
  /// The objects that a pointer is cast from and to, other than functions. What
  /// links them may be a `void *` or an integer, so any may become any other.
  typest cast_from, cast_to;
  std::unordered_map<type2tc, typest, type2_hash> held_by;

  bool fits(const type2tc &function, const type2tc &pointee) const
  {
    return is_code_type(pointee) && fixes_arity(to_code_type(pointee)) &&
           function_is_type_compatible(
             to_code_type(pointee), to_code_type(function), ns);
  }

  void cast_value(const expr2tc &from, const type2tc &to);
  void cast(const type2tc &from, const type2tc &to);
  void cast_function(const type2tc &from, const type2tc &to);
  void read_as(const typest &written, const typest &read);
  const typest &held(const type2tc &type);
  void find_held(const type2tc &type, typest &seen, typest &result) const;
};

const expr2tc &strip_casts(const expr2tc &expr)
{
  return is_typecast2t(expr) ? strip_casts(to_typecast2t(expr).from) : expr;
}

type2tc pointee(const type2tc &type)
{
  return is_pointer_type(type) ? to_pointer_type(type).subtype
                               : get_empty_type();
}

/// Collects in @p result the types of the functions that an object of type
/// @p type holds pointers to, itself or in an object it points to.
void castst::find_held(const type2tc &type, typest &seen, typest &result) const
{
  const type2tc &t = ns.follow(type);
  if (is_code_type(t))
    result.insert(t);
  if (is_code_type(t) || !seen.insert(type).second)
    return;
  if (is_pointer_type(t))
    find_held(to_pointer_type(t).subtype, seen, result);
  else if (is_array_type(t))
    find_held(to_array_type(t).subtype, seen, result);
  else if (is_struct_type(t) || is_union_type(t))
    for (const type2tc &member : struct_union_members(t))
      find_held(member, seen, result);
}

const typest &castst::held(const type2tc &type)
{
  const auto [it, added] = held_by.try_emplace(type);
  if (added)
  {
    typest seen;
    find_held(type, seen, it->second);
  }
  return it->second;
}

/// Pointers to functions of the types @p written are read as ones to the types
/// @p read.
void castst::read_as(const typest &written, const typest &read)
{
  for (const type2tc &w : written)
    if (
      !types.count(w) &&
      std::any_of(read.begin(), read.end(), [&](const type2tc &r) {
        return !fits(w, r);
      }))
      types.insert(w);
}

/// A pointer to a function of type @p from becomes one to @p to. A call through
/// it passes its arguments to the function's parameters, and takes its result.
void castst::cast_function(const type2tc &from, const type2tc &to)
{
  if (!fits(from, to))
  {
    types.insert(from);
    return;
  }
  const code_type2t &callee = to_code_type(from), &called = to_code_type(to);
  const size_t n = std::min(callee.arguments.size(), called.arguments.size());
  for (size_t i = 0; i < n; ++i)
    cast(called.arguments[i], callee.arguments[i]);
  cast(callee.ret_type, called.ret_type);
}

/// A value of type @p from is taken for one of type @p to.
void castst::cast(const type2tc &from, const type2tc &to)
{
  if (base_type_eq(from, to, ns))
    return;
  const type2tc source = pointee(from), target = pointee(to);
  if (is_code_type(source))
  {
    cast_function(source, target);
    return;
  }
  if (!held(source).empty())
    cast_from.insert(source);
  if (!is_code_type(target) && !held(target).empty())
    cast_to.insert(target);
}

void castst::join_objects()
{
  for (const type2tc &from : cast_from)
    for (const type2tc &to : cast_to)
      if (!base_type_eq(from, to, ns))
        read_as(held(from), held(to));
}

void castst::find_arguments(const code_function_call2t &call)
{
  const type2tc &type = is_pointer_type(call.function)
                          ? to_pointer_type(call.function->type).subtype
                          : call.function->type;
  if (!is_code_type(type))
    return;
  const size_t fixed = to_code_type(type).arguments.size();
  for (size_t i = 0; i < call.operands.size(); ++i)
    cast(
      call.operands[i]->type,
      i < fixed ? to_code_type(type).arguments[i] : get_empty_type());
}

void castst::cast_value(const expr2tc &from, const type2tc &to)
{
  const expr2tc object =
    is_address_of2t(from) ? to_address_of2t(from).ptr_obj : expr2tc();
  if (!is_nil_expr(object) && is_symbol2t(object) && is_code_type(object->type))
  {
    if (!fits(object->type, pointee(to)))
      functions.insert(to_symbol2t(object).thename);
  }
  else if (!is_constant_expr(from))
    cast(from->type, to);
}

void castst::find(const expr2tc &expr)
{
  if (is_nil_expr(expr))
    return;
  // A comparison or a test for null passes no pointer on.
  if (is_typecast2t(expr) && !is_bool_type(expr))
    cast_value(strip_casts(expr), expr->type);
  if (
    is_member2t(expr) &&
    is_union_type(ns.follow(to_member2t(expr).source_value->type)))
  {
    const typest &members = held(to_member2t(expr).source_value->type);
    read_as(members, members);
  }
  const bool compares = is_comp_expr(expr);
  expr->foreach_operand(
    [&](const expr2tc &op) { find(compares ? strip_casts(op) : op); });
}
} // namespace

std::set<irep_idt> recast_functions(
  const goto_functionst &goto_functions,
  const std::set<irep_idt> &taken,
  const namespacet &ns)
{
  castst casts(ns);
  forall_goto_functions (f_it, goto_functions)
    forall_goto_program_instructions (i_it, f_it->second.body)
    {
      casts.find(i_it->code);
      casts.find(i_it->guard);
      if (i_it->is_function_call())
        casts.find_arguments(to_code_function_call2t(i_it->code));
    }
  casts.join_objects();

  std::set<irep_idt> recast;
  for (const irep_idt &id : taken)
    if (
      casts.recasts(id, to_code_type(goto_functions.function_map.at(id).type)))
      recast.insert(id);
  return recast;
}
