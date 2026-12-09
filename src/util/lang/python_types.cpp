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

bool returns_no_value(const typet &t)
{
  return t.is_nil() || t == none_type() || t.id() == "empty";
}

bool should_skip_type_assertion(const typet &annotated_type)
{
  if (annotated_type.is_nil() || annotated_type.id().empty())
    return true;

  // Empty type represents unknown/unsupported annotation (e.g., Any, invalid or
  // unresolved types). We cannot sensibly build an isinstance check for this,
  // and attempting to do so leads to gen_zero on an empty type, which fails.
  if (annotated_type.id() == "empty")
    return true;

  if (
    annotated_type.id() == "pointer" &&
    annotated_type.subtype().id() == "empty")
    return true;

  if (annotated_type.id() == "struct")
  {
    const struct_typet &struct_type = to_struct_type(annotated_type);
    const std::string &tag = struct_type.tag().as_string();
    if (tag.rfind("tag-Optional_", 0) == 0)
      return true;
  }

  return false;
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
