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

// The non-ASCII characters for which str.isspace() is true, in UTF-8.
static const std::string non_ascii_spaces[] = {
  "\xc2\x85",
  "\xc2\xa0",
  "\xe1\x9a\x80",
  "\xe2\x80\x80",
  "\xe2\x80\x81",
  "\xe2\x80\x82",
  "\xe2\x80\x83",
  "\xe2\x80\x84",
  "\xe2\x80\x85",
  "\xe2\x80\x86",
  "\xe2\x80\x87",
  "\xe2\x80\x88",
  "\xe2\x80\x89",
  "\xe2\x80\x8a",
  "\xe2\x80\xa8",
  "\xe2\x80\xa9",
  "\xe2\x80\xaf",
  "\xe2\x81\x9f",
  "\xe3\x80\x80"};

size_t space_length_at(const std::string &s, size_t pos, bool str_ws)
{
  if (is_space(s[pos], str_ws))
    return 1;
  if (str_ws)
    for (const std::string &space : non_ascii_spaces)
      if (s.compare(pos, space.size(), space) == 0)
        return space.size();
  return 0;
}

size_t skip_spaces(const std::string &s, size_t pos, bool str_ws)
{
  while (pos < s.size())
  {
    const size_t length = space_length_at(s, pos, str_ws);
    if (length == 0)
      break;
    pos += length;
  }
  return pos;
}

size_t skip_spaces_back(const std::string &s, size_t pos, bool str_ws)
{
  while (pos > 0)
  {
    // A continuation byte belongs to the character that starts before it.
    size_t start = pos - 1;
    while (start > 0 && (s[start] & 0xc0) == 0x80)
      --start;
    if (space_length_at(s, start, str_ws) != pos - start)
      break;
    pos = start;
  }
  return pos;
}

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
