#include "char_utils.h"

#include <python-frontend/python_expr_builder.h>
#include <python-frontend/type/type_utils.h>
#include <util/arith/arith_tools.h>
#include <util/lang/c_types.h>
#include <util/irep/std_types.h>
#include <util/irep/std_expr.h>

using namespace python_expr;

namespace python_char_utils
{
namespace
{
bool is_char_array_of_length(const typet &type, std::size_t expected_length)
{
  if (!type.is_array())
    return false;

  const auto &array_type = to_array_type(type);
  if (!type_utils::is_char_integer(array_type.subtype()))
    return false;

  if (!array_type.size().is_constant())
    return false;

  BigInt size_int;
  if (to_integer(to_constant_expr(array_type.size()), size_int))
    return false;

  return size_int == BigInt(expected_length);
}
} // namespace

bool try_get_single_char_expr(
  const exprt &expr,
  exprt &char_expr,
  bool allow_void_pointer)
{
  if (type_utils::is_char_integer(expr.type()))
  {
    char_expr = expr;
    return true;
  }

  if (is_char_array_of_length(expr.type(), 2))
  {
    // Source is a 2-char array (checked above) -> index2t source ok.
    exprt zero_index = from_integer(0, index_type());
    char_expr = build_index(expr, zero_index, char_type());
    return true;
  }

  if (
    allow_void_pointer &&
    (python_expr::is_void_pointer(expr.type()) ||
     (expr.type().is_pointer() && expr.type().subtype().is_nil())))
  {
    exprt char_ptr = build_typecast(expr, pointer_typet(char_type()));
    char_expr = build_dereference(char_ptr, char_type());
    return true;
  }

  return false;
}

exprt get_char_value_as_int(const exprt &expr, bool allow_void_pointer)
{
  exprt char_expr;
  if (!try_get_single_char_expr(expr, char_expr, allow_void_pointer))
    return nil_exprt();

  return build_typecast(char_expr, signedbv_typet(8));
}

} // namespace python_char_utils
