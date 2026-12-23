#pragma once

#include <util/irep/expr.h>
#include <cctype>

namespace python_char_utils
{
// Whether `c` is whitespace: for a str method (`str_ws`) the C set and
// \x1c-\x1f, for a bytes method the C set only.
inline bool is_space(unsigned char c, bool str_ws = true)
{
  return std::isspace(c) != 0 || (str_ws && c >= 0x1c && c <= 0x1f);
}

// Attempt to extract a single character expression from `expr`.
// When allow_void_pointer is true, treat void* values (empty subtype pointers)
// as pointers to a single-character buffer.
bool try_get_single_char_expr(
  const exprt &expr,
  exprt &char_expr,
  bool allow_void_pointer = false);

// Returns the character value converted to signed 8-bit integer.
// If the expression is not a single character, returns nil_exprt.
exprt get_char_value_as_int(const exprt &expr, bool allow_void_pointer = false);

} // namespace python_char_utils
