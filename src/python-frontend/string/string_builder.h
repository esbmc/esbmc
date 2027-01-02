#pragma once

#include <irep2/irep2.h>
#include <util/irep/expr.h>
#include <util/irep/type.h>
#include <nlohmann/json.hpp>
#include <vector>
#include <string>
#include <cstdint>

// Forward declaration
class python_converter;
class type_handler;
class contextt;
class symbolt;
class string_handler;

/// Helper class for building and manipulating string expressions in Python
/// frontend Handles null-termination, character extraction, and string
/// concatenation
class string_builder
{
public:
  explicit string_builder(python_converter &converter, string_handler *handler);

  /// Create a null terminator character constant
  exprt make_null_terminator();

  /// Create a character constant from a byte value
  exprt make_char_constant(unsigned char ch);

  /// Extract characters from an expression, stopping at null terminator
  /// Returns a vector of character expressions (without null terminator)
  std::vector<exprt> extract_string_chars(
    const exprt &expr,
    const nlohmann::json &json_node = nlohmann::json());

  /// Create a null-terminated string array from a vector of character
  /// expressions
  exprt build_null_terminated_string(const std::vector<exprt> &chars);

  /// Create a null-terminated string from a std::string
  exprt build_string_literal(const std::string &str);

  /// Ensure an expression is a null-terminated string
  /// Converts single characters or promotes to proper string arrays
  exprt ensure_null_terminated_string(exprt &e);

  /// Concatenate two string expressions with proper null-termination
  exprt concatenate_strings(
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &left = nlohmann::json(),
    const nlohmann::json &right = nlohmann::json());

  exprt handle_string_repetition(exprt &lhs, exprt &rhs);

  /// Create a raw byte array without null termination (for Python bytes
  /// literals)
  exprt build_raw_byte_array(const std::vector<uint8_t> &bytes);

  exprt concatenate_strings_via_c_function(
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &left);

  /// Build a side-effect call to a `char *fn(arg_type)` operational model.
  ///
  /// Looks up (or lazily creates) the function symbol for `fn_name` with the
  /// signature `char *fn_name(arg_type)` and returns a
  /// side_effect_expr_function_callt invoking it with `arg`. Used to dispatch
  /// `str(int_var)`, `str(float_var)`, `str(bool_var)` to the matching
  /// `__python_*_to_str` model at runtime.
  exprt build_runtime_str_conversion_call(
    const std::string &fn_name,
    const typet &arg_type,
    const exprt &arg);

  /// Build a side-effect call to the runtime `__python_str_join` operational
  /// model. `separator` is decayed to `const char *` and `list_expr` is passed
  /// as `__ESBMC_PyListObj *` (taking the address if needed). Used by
  /// `handle_str_join` when compile-time folding of the iterable fails. A
  /// str `list_expr` goes to the `__python_str_join_chars` model instead.
  exprt
  build_runtime_str_join_call(const exprt &separator, const exprt &list_expr);

  /// Whether @p value is a str, not bytes.
  static bool is_str_value(const exprt &value);

  /// A call to the `__python_str_join_chars` model: `separator.join(str)`.
  exprt build_str_join_chars_call(const exprt &separator, const exprt &str);

  /// A call to the `__python_list_repr` model: repr() of the list
  /// `list_expr`, which is also its str(). For a set, @p model is
  /// `__python_set_repr`.
  exprt build_runtime_list_repr_call(
    const exprt &list_expr,
    const std::string &model = "__python_list_repr");

private:
  python_converter &converter_;
  string_handler *str_handler_;
  /// The model function `fn_name` returning a char *, declared with
  /// `arg_types` when the symbol table does not hold it yet.
  const symbolt &char_ptr_model_function(
    const std::string &fn_name,
    const std::vector<type2tc> &arg_types);
  /// `list_expr` as the `__ESBMC_PyListObj *` a list model takes.
  exprt list_model_argument(const exprt &list_expr);
  contextt &get_symbol_table() const;
  type_handler &get_type_handler();
};
