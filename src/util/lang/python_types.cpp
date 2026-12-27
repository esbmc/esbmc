#include <util/lang/python_types.h>
#include <util/irep/std_types.h>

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
