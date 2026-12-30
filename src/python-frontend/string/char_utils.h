#pragma once

#include <util/irep/expr.h>
#include <cctype>
#include <string>

namespace python_char_utils
{
// Whether `c` is whitespace: for a str method (`str_ws`) the C set and
// \x1c-\x1f, for a bytes method the C set only.
inline bool is_space(unsigned char c, bool str_ws = true)
{
  return std::isspace(c) != 0 || (str_ws && c >= 0x1c && c <= 0x1f);
}

// The length in bytes of the whitespace character that starts at `s[pos]`, or
// 0 when none does. A str method (`str_ws`) also takes the non-ASCII ones,
// such as the no-break space.
size_t space_length_at(const std::string &s, size_t pos, bool str_ws);

// The end of the run of whitespace that starts at `s[pos]`.
size_t skip_spaces(const std::string &s, size_t pos, bool str_ws);

// The start of the run of whitespace that ends just before `s[pos]`.
size_t skip_spaces_back(const std::string &s, size_t pos, bool str_ws);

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
