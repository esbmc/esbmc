#include <util/lang/python_types.h>
#include <irep2/irep2_utils.h>
#include <util/irep/std_types.h>
#include <util/symtab/namespace.h>

typet none_type()
{
  // Pointer to bool: represents "None"
  return pointer_typet(bool_typet()); // Distinct from any_type
}

typet any_type()
{
  // Pointer to void: represents "Any"
  return pointer_typet(empty_typet()); // void*
}

bool is_optional_struct(const type2tc &type)
{
  return is_struct_type(type) &&
         to_struct_type(type).name.as_string().starts_with("tag-Optional_");
}

const type2tc &optional_value_type(const type2tc &optional)
{
  return to_struct_type(optional)
    .members[*struct_union_get_component_number(optional, "value")];
}

expr2tc python_optional_struct(const expr2tc &value, const namespacet &ns)
{
  const type2tc type = ns.follow(value->type);
  if (is_optional_struct(type))
    return value;
  if (!is_pointer_type(type))
    return expr2tc();
  const type2tc pointee = ns.follow(to_pointer_type(type).subtype);
  return is_optional_struct(pointee) ? dereference2tc(pointee, value)
                                     : expr2tc();
}

expr2tc python_none_check(const expr2tc &value, const namespacet &ns)
{
  const expr2tc optional = python_optional_struct(value, ns);
  if (!is_nil_expr(optional))
    return member2tc(get_bool_type(), optional, "is_none");
  return is_pointer_type(ns.follow(value->type))
           ? equality2tc(value, gen_zero(value->type))
           : expr2tc();
}

bool should_skip_type_assertion(const type2tc &annotated_type)
{
  // migrate_type gives an empty type for a missing or unresolved annotation;
  // gen_zero has no value of one.
  return is_nil_type(annotated_type) || is_empty_type(annotated_type) ||
         (is_pointer_type(annotated_type) &&
          is_empty_type(to_pointer_type(annotated_type).subtype)) ||
         is_optional_struct(annotated_type);
}

void set_python_aggregate_kind(typet &type, const irep_idt &kind)
{
  type.set(PYTHON_AGGREGATE_ATTR, kind);
}

irep_idt python_aggregate_kind(const typet &type)
{
  return type.get(PYTHON_AGGREGATE_ATTR);
}

bool is_python_internal_aggregate(const typet &type)
{
  return !python_aggregate_kind(type).empty();
}
