#include <goto-programs/call_compatibility.h>

#include <irep2/irep2_utils.h>
#include <util/config/config.h>
#include <util/expr/base_type.h>

bool fixes_arity(const code_type2t &type)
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

bool function_is_type_compatible(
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
