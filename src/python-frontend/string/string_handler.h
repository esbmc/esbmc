#ifndef PYTHON_FRONTEND_STRING_HANDLER_H
#define PYTHON_FRONTEND_STRING_HANDLER_H

#include <util/irep/expr.h>
#include <util/irep/std_types.h>
#include <util/arith/arith_tools.h>
#include <util/lang/c_types.h>
#include <util/symtab/context.h>
#include <util/message/message.h>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

// Forward declarations
class python_converter;
class type_handler;
class string_builder;

/**
 * @brief Handles all string-related operations for Python-to-C conversion
 *
 * This class extracts string manipulation functionality from python_converter
 * to improve modularity and maintainability. It handles:
 * - String size calculations
 * - String-to-expression conversions
 * - String formatting and f-string processing
 * - String comparison operations
 * - String method operations (startswith, endswith, isdigit, isalpha, etc.)
 * - String concatenation and membership testing
 * - String joining operations (str.join)
 * - Character-level comparisons
 */
class string_handler
{
public:
  /**
   * @brief Constructs a string_handler
   * @param converter Reference to the parent python_converter
   * @param symbol_table Reference to the symbol table (contextt)
   * @param type_handler Reference to the type handler
   * @param str_builder Pointer to the string builder
   */
  string_handler(
    python_converter &converter,
    contextt &symbol_table,
    type_handler &type_handler,
    string_builder *str_builder);

  void set_string_builder(string_builder *sb)
  {
    string_builder_ = sb;
  }

  // String size and conversion operations

  /**
   * @brief Calculate the size of a string expression
   * @param expr Expression to measure
   * @return Size of string including null terminator
   */
  BigInt get_string_size(const exprt &expr);

  /**
   * @brief Convert an expression to a string representation
   * @param expr Expression to convert
   * @return String array expression
   */
  exprt convert_to_string(const exprt &expr);

  /**
   * @brief Build a sound symbolic fallback for a `char *` string value when
   *        a string handler cannot compile-time-fold its argument.
   *
   * Replaces the historical `throw "X() requires constant string"` aborts so
   * that GOTO conversion can proceed. Returns a `side_effect_expr_nondett`
   * of pointer-to-char type; subsequent string ops see arbitrary content,
   * which is sound over-approximation for safety properties (we cannot
   * conclude a specific functional result, but we cannot wrongly conclude
   * SAFE either).
   */
  /// repr() of a constant f-string operand under !r / !a, or empty when the
  /// spelling is one this does not fold. Only an int's digits and a string
  /// needing no escape are folded: reproducing CPython's quote choice and
  /// escaping here would be easy to get subtly wrong (#7559).
  static std::string fstring_repr_of_constant(const nlohmann::json &operand);

  /// The rendered part for an f-string replacement field carrying a !r / !a
  /// conversion: the folded repr where possible, else a sound nondet string.
  exprt build_fstring_conversion(
    const nlohmann::json &value,
    int conversion,
    const exprt &operand,
    const locationt &location);

  /// repr() of a runtime value, or nil when its type has no model: a number
  /// or bool renders as str() does, a str through __python_str_repr. For an
  /// ASCII value this is also ascii().
  exprt build_repr(const exprt &value, const locationt &location);

  /// Copy a string array into a fresh temporary and return the temporary.
  /// Symex bounds a string model's loops only over a named object: a
  /// literal's address does not constant-propagate into the callee (#7559).
  exprt bind_string_to_tmp(
    const exprt &str,
    const std::string &name,
    const locationt &location);

  /// The rendered text of one f-string replacement field.
  exprt format_fstring_part(const nlohmann::json &value);

  exprt build_nondet_string_fallback(const locationt &location);
  exprt untyped_to_string(
    const exprt &value,
    const locationt &location,
    bool repr = false);

  /// A bounded, NUL-terminated str of nondet content, as nondet_str() gives.
  exprt build_nondet_string(const locationt &location);

  /// CPython's default object repr, @p prefix followed by the address as 1 to
  /// 16 nondet lowercase hex digits and ">".
  exprt build_default_object_repr(
    const std::string &prefix,
    const locationt &location);

  /// The nondet str buffer size: --nondet-str-length plus the NUL.
  static int nondet_str_buffer_size();
  void assume_length_in_buffer(
    const exprt &length,
    int buffer_size,
    const locationt &location);
  void assume_nul_at(
    const exprt &array,
    const exprt &length,
    int buffer_size,
    const locationt &location);
  void assume_no_nul_before(
    const exprt &array,
    const exprt &length,
    int buffer_size,
    const locationt &location);
  void assume_printable_before(
    const exprt &array,
    const exprt &length,
    int buffer_size,
    const locationt &location);

  /**
   * @brief Extract string content from array operands
   * @param array_expr Array expression containing characters
   * @return Extracted string
   */
  std::string extract_string_from_array_operands(const exprt &array_expr) const;

  /**
   * @brief Ensure an expression is a null-terminated string array
   * @param expr Expression to convert
   */
  void ensure_string_array(exprt &expr);

  /**
   * @brief Ensure string is null-terminated
   * @param e String expression
   * @return Null-terminated string expression
   */
  exprt ensure_null_terminated_string(exprt &e);

  // Format string operations

  /**
   * @brief Process format specification for f-strings
   * @param format_spec JSON format specification
   * @return Format string
   */
  std::string process_format_spec(const nlohmann::json &format_spec);

  /**
   * @brief Apply format specification to an expression
   * @param expr Expression to format
   * @param format Format string
   * @return Formatted expression
   */
  exprt
  apply_format_specification(const exprt &expr, const std::string &format);

  /// A spec on a value not folded at conversion time: a fixed-point float
  /// through its model, anything else as a nondet string.
  exprt format_runtime_value(const exprt &expr, const std::string &format);

  /// The text of an int in base 10, or 2^shift when shift is not 0, through
  /// __python_wide_int_to_base when --ir types it wider than 64 bits; nil for
  /// any other operand.
  exprt wide_int_to_text(
    const exprt &expr,
    int shift,
    char prefix = 0,
    bool upper = false,
    int width = 0,
    char fill = ' ');

  /**
   * @brief Convert f-string JSON to expression
   * @param element JSON element representing f-string
   * @return Concatenated f-string expression
   */
  exprt get_fstring_expr(const nlohmann::json &element);

  // String concatenation operations

  /**
   * @brief Handle string concatenation
   * @param lhs Left operand
   * @param rhs Right operand
   * @param left JSON node for left operand
   * @param right JSON node for right operand
   * @return Concatenated string expression
   */
  exprt handle_string_concatenation(
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right);

  /**
   * @brief Handle string concatenation with type promotion
   * @param lhs Left operand
   * @param rhs Right operand
   * @param left JSON node for left operand
   * @param right JSON node for right operand
   * @return Concatenated string expression
   */
  exprt handle_string_concatenation_with_promotion(
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right);

  // String comparison operations

  /**
   * @brief Handle string comparison operations
   * @param op Comparison operator (Eq, NotEq, etc.)
   * @param lhs Left operand
   * @param rhs Right operand
   * @param element JSON element with location info
   * @return Comparison expression or nil_exprt to continue with standard
   * comparison
   */
  exprt handle_string_comparison(
    const std::string &op,
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &element);

  /**
   * @brief Handle single character comparisons
   * @param op Comparison operator
   * @param lhs Left operand
   * @param rhs Right operand
   * @return Comparison expression or nil_exprt if not a char comparison
   */
  exprt
  handle_single_char_comparison(const std::string &op, exprt &lhs, exprt &rhs);

  /**
   * @brief Create a character comparison expression
   * @param op Comparison operator
   * @param lhs_char_value Left character value (as integer)
   * @param rhs_char_value Right character value (as integer)
   * @param lhs_source Original left source expression
   * @param rhs_source Original right source expression
   * @return Comparison expression with proper location info
   */
  exprt create_char_comparison_expr(
    const std::string &op,
    const exprt &lhs_char_value,
    const exprt &rhs_char_value,
    const exprt &lhs_source,
    const exprt &rhs_source) const;

  /**
   * @brief Handle string repetition
   * @param lhs Left operand
   * @param rhs Right operand
   * @return Repetition expression
   */
  exprt handle_string_repetition(exprt &lhs, exprt &rhs);

  /**
   * @brief Handle general string operations
   * @param op Operation type
   * @param lhs Left operand
   * @param rhs Right operand
   * @param left JSON node for left operand
   * @param right JSON node for right operand
   * @param element JSON element with location info
   * @return Operation result expression
   */
  exprt handle_string_operations(
    const std::string &op,
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right,
    const nlohmann::json &element);

  // String joining operations

  /**
   * @brief Handle str.join() method
   * @param call_json JSON node representing the join call
   * @return Expression representing the joined string
   *
   * Handles Python's str.join(iterable) method, e.g.:
   * - " ".join(["a", "b", "c"]) -> "a b c"
   * - "-".join(list_var) -> joined string
   */
  exprt handle_str_join(const nlohmann::json &call_json);
  exprt join_unfoldable_iterable(
    const exprt &separator,
    const nlohmann::json &call_json);

  /// Join the converted elements of a join() literal with `separator`.
  exprt join_items(const exprt &separator, const std::vector<exprt> &items);

  /// Convert a join() literal's elements into `elem_exprs`. Returns a TypeError
  /// raise for an element that is known not to be a str, nil otherwise.
  exprt convert_join_items(
    const nlohmann::json &elements,
    std::vector<exprt> &elem_exprs);

  /**
   * @brief Dispatch and handle string attribute method calls.
   *
   * Returns a non-nil expression when the attribute method is recognized as a
   * supported string operation. Returns nil_exprt for non-string methods so
   * callers can continue normal dispatch.
   */
  exprt handle_string_attribute_call(const nlohmann::json &call_json);

  /**
   * @brief The str a tagged receiver of str-only method `method` holds,
   * after raising AttributeError on the paths where it holds another type.
   * Any other receiver is returned unchanged.
   */
  exprt read_tagged_str_receiver(
    const exprt &receiver,
    const std::string &method,
    const nlohmann::json &call_json);

  /**
   * @brief The str a tagged argument of str method `method` holds, after
   * raising TypeError on the paths where it holds another type. Any other
   * argument is returned unchanged.
   */
  exprt read_tagged_str_argument(
    const exprt &argument,
    const std::string &method,
    const locationt &location);

  /// @p receiver, held in a temporary when it is not a symbol, so that it can
  /// be read more than once; @p refusal stops the conversion where it cannot.
  exprt held_tagged_receiver(
    const exprt &receiver,
    const nlohmann::json &call_json,
    const std::string &refusal);

  /// The char pointer of the str @p tagged holds, behind a guard raising
  /// @p exception with @p message where it holds another type. @p refusal
  /// stops the conversion where no guard can be planted.
  exprt read_tagged_str(
    const exprt &tagged,
    const std::string &exception,
    const std::string &message,
    const std::string &refusal,
    const locationt &location);

  /**
   * @brief Try fast-path folding for len() when argument is string-like.
   *
   * Returns non-nil when a compile-time or cheap symbolic shortcut is
   * available. Returns nil_exprt when caller should fall back to the generic
   * len() handling path.
   */
  exprt try_handle_len_string_fast_path(
    const nlohmann::json &call_json,
    const exprt &arg_expr);
  exprt char_array_type_length(const exprt &arg_expr) const;
  /// The code points of the str @p str points to, counted at run time.
  exprt codepoint_length(const exprt &str);

  // String method operations

  /**
   * @brief Handle str.startswith() method
   * @param string_obj String object
   * @param prefix_arg Prefix to check
   * @param location Source location
   * @return Boolean expression result
   */
  exprt handle_string_startswith(
    const exprt &string_obj,
    const exprt &prefix_arg,
    const locationt &location);

  /**
   * @brief Handle str.endswith() method
   * @param string_obj String object
   * @param suffix_arg Suffix to check
   * @param location Source location
   * @return Boolean expression result
   */
  exprt handle_string_endswith(
    const exprt &string_obj,
    const exprt &suffix_arg,
    const locationt &location);

  /**
   * @brief Handle str.startswith/endswith with optional start/end position
   *        arguments: s.startswith(prefix, start[, end]) is evaluated as
   *        s[start:end].startswith(prefix). @p is_suffix selects endswith.
   *        Constant receiver and constant start/end only.
   */
  exprt handle_startswith_endswith_with_pos(
    const exprt &string_obj,
    const nlohmann::json &args,
    python_converter &converter,
    const locationt &location,
    bool is_suffix);

  /**
   * @brief Shared implementation for startswith()/endswith() with a tuple of
   *        affixes: True iff the string matches any element. @p is_suffix
   *        selects endswith (true) vs startswith (false).
   */
  exprt build_affix_tuple_match(
    const exprt &string_obj,
    const exprt &affix_tuple,
    const locationt &location,
    bool is_suffix);

  /**
   * @brief Handle str.isdigit() method
   * @param string_obj String object
   * @param location Source location
   * @return Boolean expression result
   */
  exprt
  handle_string_isdigit(const exprt &string_obj, const locationt &location);

  exprt
  handle_string_isascii(const exprt &string_obj, const locationt &location);

  /**
   * @brief Handle str.isalpha() method
   * @param string_obj String object (can be string or single char)
   * @param location Source location
   * @return Boolean expression result
   */
  exprt
  handle_string_isalpha(const exprt &string_obj, const locationt &location);

  /**
   * @brief Handle str.isspace() method for strings
   * @param str_expr String expression
   * @param location Source location
   * @return Boolean expression result
   */
  exprt handle_string_isspace(const exprt &str_expr, const locationt &location);

  /**
   * @brief Handle char.isspace() method for single characters
   * @param char_expr Character expression
   * @param location Source location
   * @return Boolean expression result
   */
  exprt handle_char_isspace(const exprt &char_expr, const locationt &location);

  /**
   * @brief Handle str.lstrip() method
   * @param str_expr String expression
   * @param chars_arg Optional characters to strip (empty for whitespace)
   * @param location Source location
   * @return Pointer to stripped string
   */
  exprt handle_string_lstrip(
    const exprt &str_expr,
    const exprt &chars_arg,
    const locationt &location);

  /**
   * @brief Handle str.strip() method
   * @param str_expr String expression
   * @param chars_arg Optional characters to strip (empty for whitespace)
   * @param location Source location
   * @return Pointer to stripped string
   */
  exprt handle_string_strip(
    const exprt &str_expr,
    const exprt &chars_arg,
    const locationt &location);

  /**
   * @brief Handle str.rstrip() method
   * @param str_expr String expression
   * @param chars_arg Optional characters to strip (empty for whitespace)
   * @param location Source location
   * @return Pointer to stripped string
   */
  exprt handle_string_rstrip(
    const exprt &str_expr,
    const exprt &chars_arg,
    const locationt &location);

  /**
   * @brief Handle 'in' operator for strings
   * @param lhs Substring to find
   * @param rhs String to search in
   * @param element JSON element with location info
   * @return Boolean expression result
   */
  exprt handle_string_membership(
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &element);

  /**
   * @brief Handle Python's str.islower() method
   * @param string_obj Expression representing the string or character to check
   * @param location Source location for error reporting
   * @return Boolean expression: true if all cased chars are lowercase, false
   * otherwise
   */
  exprt
  handle_string_islower(const exprt &string_obj, const locationt &location);

  /**
   * @brief Handle str.lower() method
   * @param string_obj String object
   * @param location Source location
   * @return Pointer to lowercase string
   */
  exprt handle_string_lower(const exprt &string_obj, const locationt &location);

  /**
   * @brief Handle str.upper() method
   * @param string_obj String object
   * @param location Source location
   * @return Pointer to uppercase string
   */
  exprt handle_string_upper(const exprt &string_obj, const locationt &location);
  /**
   * @brief Handle str.find() method
   * @param string_obj String object
   * @param find_arg String to check
   * @param location Source location
   * @return returns the index of the first occurrence of the substring.
   * If not found, it returns -1.
   */
  exprt handle_string_find(
    const exprt &string_obj,
    const exprt &find_arg,
    const locationt &location);

  /**
   * @brief Handle str.find() with start/end
   * @param string_obj String object
   * @param find_arg String to check
   * @param start_arg Start index
   * @param end_arg End index (INT_MIN means default)
   * @param location Source location
   * @return index of the first occurrence within range, or -1 if not found
   */
  exprt handle_string_find_range(
    const exprt &string_obj,
    const exprt &find_arg,
    const exprt &start_arg,
    const exprt &end_arg,
    const locationt &location);

  /**
   * @brief Handle str.index() method
   * @param string_obj String object
   * @param find_arg String to check
   * @param location Source location
   * @return returns the index of the first occurrence of the substring.
   * @throws ValueError if substring is not found.
   */
  exprt handle_string_index(
    const nlohmann::json &call,
    const exprt &string_obj,
    const exprt &find_arg,
    const locationt &location);

  /**
   * @brief Handle str.index() with start/end
   * @param string_obj String object
   * @param find_arg String to check
   * @param start_arg Start index
   * @param end_arg End index (INT_MIN means default)
   * @param location Source location
   * @return index of the first occurrence within range.
   * @throws ValueError if substring is not found.
   */
  exprt handle_string_index_range(
    const nlohmann::json &call,
    const exprt &string_obj,
    const exprt &find_arg,
    const exprt &start_arg,
    const exprt &end_arg,
    const locationt &location);

  /**
   * @brief Handle str.rfind() method
   * @param string_obj String object
   * @param find_arg String to check
   * @param location Source location
   * @return returns the index of the last occurrence of the substring.
   * If not found, it returns -1.
   */
  exprt handle_string_rfind(
    const exprt &string_obj,
    const exprt &find_arg,
    const locationt &location);

  /**
   * @brief Handle str.rfind() with start/end
   * @param string_obj String object
   * @param find_arg String to check
   * @param start_arg Start index
   * @param end_arg End index (INT_MIN means default)
   * @param location Source location
   * @return index of the last occurrence within range, or -1 if not found
   */
  exprt handle_string_rfind_range(
    const exprt &string_obj,
    const exprt &find_arg,
    const exprt &start_arg,
    const exprt &end_arg,
    const locationt &location);

  /**
   * @brief Handle str.rindex() method (rfind that raises on not-found)
   * @param call Call AST node (for the temp/exception location)
   * @param string_obj String object
   * @param find_arg Substring to locate
   * @param location Source location
   * @return index of the last occurrence of the substring.
   * @throws ValueError if substring is not found.
   */
  exprt handle_string_rindex(
    const nlohmann::json &call,
    const exprt &string_obj,
    const exprt &find_arg,
    const locationt &location);

  /**
   * @brief Handle str.rindex() with start/end
   * @param call Call AST node (for the temp/exception location)
   * @param string_obj String object
   * @param find_arg Substring to locate
   * @param start_arg Start index
   * @param end_arg End index (INT_MIN means default)
   * @param location Source location
   * @return index of the last occurrence within range.
   * @throws ValueError if substring is not found.
   */
  exprt handle_string_rindex_range(
    const nlohmann::json &call,
    const exprt &string_obj,
    const exprt &find_arg,
    const exprt &start_arg,
    const exprt &end_arg,
    const locationt &location);

  /**
   * @brief Handle str.replace() method
   * @param string_obj String object
   * @param old_arg Substring to replace
   * @param new_arg Replacement substring
   * @param count_arg Maximum replacements (-1 for all)
   * @param location Source location
   * @return Pointer to replaced string
   */
  exprt handle_string_replace(
    const exprt &string_obj,
    const exprt &old_arg,
    const exprt &new_arg,
    const exprt &count_arg,
    const locationt &location);

  /**
   * @brief Handle str.capitalize() method
   */
  exprt
  handle_string_capitalize(const exprt &string_obj, const locationt &location);

  /**
   * @brief Handle str.title() method
   */
  exprt handle_string_title(const exprt &string_obj, const locationt &location);

  /**
   * @brief Handle str.swapcase() method
   */
  exprt
  handle_string_swapcase(const exprt &string_obj, const locationt &location);

  /**
   * @brief Handle str.casefold() method
   */
  exprt
  handle_string_casefold(const exprt &string_obj, const locationt &location);

  /**
   * @brief Handle str.count() method (constant fold, else runtime model)
   */
  exprt handle_string_count(
    const exprt &string_obj,
    const exprt &sub_arg,
    const exprt &start_arg,
    const exprt &end_arg,
    const locationt &location);

  /**
   * @brief Handle str.removeprefix() method
   */
  exprt handle_string_removeprefix(
    const exprt &string_obj,
    const exprt &prefix_arg,
    const locationt &location);

  /**
   * @brief Handle str.removesuffix() method
   */
  exprt handle_string_removesuffix(
    const exprt &string_obj,
    const exprt &suffix_arg,
    const locationt &location);

  /**
   * @brief Handle str.splitlines() method (constant-only support)
   */
  exprt handle_string_splitlines(
    const nlohmann::json &call,
    const exprt &string_obj,
    const locationt &location,
    bool keepends = false);

  exprt unfolded_format_field(
    const nlohmann::json &value,
    const std::string &spec,
    const std::string &reason,
    const locationt &location);

  /**
   * @brief Handle str.format() method (minimal support, constant-only)
   */
  exprt handle_string_format(
    const nlohmann::json &call,
    const exprt &string_obj,
    const locationt &location);

  /// Runs the arguments of str.format() for their effects: the text of the
  /// result is folded or arbitrary, which drops an exception they raise
  /// (#13732).
  void evaluate_format_arguments(const nlohmann::json &call);

  /**
   * @brief Handle str.partition() method (constant-only support)
   */
  exprt handle_string_partition(
    const exprt &string_obj,
    const exprt &sep_arg,
    const locationt &location);

  /**
   * @brief Handle str.rpartition() method (constant-only support).
   *
   * Like partition() but splits at the last occurrence of the separator.
   */
  exprt handle_string_rpartition(
    const exprt &string_obj,
    const exprt &sep_arg,
    const locationt &location);

  /**
   * @brief Shared implementation of partition()/rpartition(): builds the
   *        3-tuple (before, sep, after), searching from the left when
   *        @p from_right is false and from the right when true.
   */
  exprt build_partition_tuple(
    const exprt &string_obj,
    const exprt &sep_arg,
    const locationt &location,
    bool from_right);

  /**
   * @brief Handle str.isalnum() method
   */
  exprt handle_string_isalnum(
    const exprt &string_obj,
    [[maybe_unused]] const locationt &location);

  /**
   * @brief Handle str.isupper() method
   */
  exprt handle_string_isupper(
    const exprt &string_obj,
    [[maybe_unused]] const locationt &location);

  /**
   * @brief Handle str.isnumeric() method
   */
  exprt handle_string_isnumeric(
    const exprt &string_obj,
    [[maybe_unused]] const locationt &location);

  exprt
  handle_string_isdecimal(const exprt &string_obj, const locationt &location);

  exprt
  handle_string_istitle(const exprt &string_obj, const locationt &location);

  exprt
  handle_string_isprintable(const exprt &string_obj, const locationt &location);

  exprt call_str_predicate_model(
    const std::string &name,
    const exprt &string_obj,
    const locationt &location);

  /**
   * @brief Handle str.isidentifier() method
   */
  exprt handle_string_isidentifier(
    const exprt &string_obj,
    [[maybe_unused]] const locationt &location);

  std::string fill_character(const exprt &fill_arg, const std::string &method);

  /**
   * @brief Handle str.center() method (constant-only support)
   */
  exprt handle_string_center(
    const exprt &string_obj,
    const exprt &width_arg,
    const exprt &fill_arg,
    const locationt &location);

  /**
   * @brief Handle str.ljust() method (constant-only support)
   */
  exprt handle_string_ljust(
    const exprt &string_obj,
    const exprt &width_arg,
    const exprt &fill_arg,
    const locationt &location);

  /**
   * @brief Handle str.rjust() method (constant-only support)
   */
  exprt handle_string_rjust(
    const exprt &string_obj,
    const exprt &width_arg,
    const exprt &fill_arg,
    const locationt &location);

  /**
   * @brief Handle str.zfill() method (constant-only support)
   */
  exprt handle_string_zfill(
    const exprt &string_obj,
    const exprt &width_arg,
    const locationt &location);

  /**
   * @brief Handle str.expandtabs() method (constant-only support)
   */
  exprt handle_string_expandtabs(
    const exprt &string_obj,
    const exprt &tabsize_arg,
    const locationt &location);

  /**
   * @brief Handle str.format_map() method (minimal support, constant-only)
   */
  exprt handle_string_format_map(
    const nlohmann::json &call,
    const exprt &string_obj,
    const locationt &location);

  /**
   * @brief Extract a constant string from the AST node (literal or const var)
   * @param node JSON node to inspect
   * @param converter Converter used to resolve Name references
   * @param out Output string
   * @return True if a constant string was resolved
   */
  static bool extract_constant_string(
    const nlohmann::json &node,
    python_converter &converter,
    std::string &out);

  // Utility methods

  /**
   * @brief Check if an expression is a zero-length array
   * @param expr Expression to check
   * @return True if zero-length array
   */
  bool is_zero_length_array(const exprt &expr);

  /**
   * @brief Get base address of array (first element)
   * @param arr Array expression
   * @return Address expression
   */
  exprt get_array_base_address(const exprt &arr);

  /**
   * Convert a string to an integer using Python's int() function
   * @param string_obj The string expression to convert
   * @param base_arg The base for conversion (2-36, or 0 for auto-detect)
   * @param location Source location for error reporting
   * @return Expression representing the integer result
   */
  exprt handle_string_to_int(
    const exprt &string_obj,
    const exprt &base_arg,
    const locationt &location);

  /**
   * Convert a string to an integer using base 10 (convenience method)
   * @param string_obj The string expression to convert
   * @param location Source location for error reporting
   * @return Expression representing the integer result
   */
  exprt handle_string_to_int_base10(
    const exprt &string_obj,
    const locationt &location);

  /**
   * Handle int() builtin with automatic type detection
   * Supports int(x) where x can be: int, float, bool, or string
   * @param arg The argument to convert
   * @param location Source location for error reporting
   * @return Expression representing the integer result
   */
  exprt handle_int_conversion(const exprt &arg, const locationt &location);

  /**
   * Handle int() builtin with explicit base
   * Supports int(x, base) where x is a string
   * @param arg The string argument to convert
   * @param base The base for conversion
   * @param location Source location for error reporting
   * @return Expression representing the integer result
   */
  exprt handle_int_conversion_with_base(
    const exprt &arg,
    const exprt &base,
    const locationt &location);

  /**
   * Convert a runtime string expression to a double via the
   * __python_str_to_float operational model. Handles both char arrays and char
   * pointers (function parameters). The caller is responsible for gating the
   * conversion on handle_string_is_float() and raising ValueError on the
   * invalid path.
   * @param string_obj The string argument to convert
   * @param location Source location for error reporting
   * @return Expression representing the float (double) result
   */
  exprt
  handle_string_to_float(const exprt &string_obj, const locationt &location);

  /**
   * Build a call to the __python_str_is_float operational model, returning a
   * bool that is true iff the runtime string is a valid Python float literal.
   * @param string_obj The string argument to validate
   * @param location Source location for error reporting
   * @return Boolean expression (the validity predicate)
   */
  exprt
  handle_string_is_float(const exprt &string_obj, const locationt &location);

  /**
   * Handle chr() builtin function
   * Converts a Unicode code point to its string representation
   * Supports chr(i) where i is an integer in range [0, 0x10FFFF]
   * @param codepoint_arg The integer code point to convert
   * @param location Source location for error reporting
   * @return Expression representing the resulting string (char array pointer)
   */
  exprt
  handle_chr_conversion(const exprt &codepoint_arg, const locationt &location);

  /**
   * Handle ord() of a runtime string whose value is not known at compile time.
   * Returns the integer code point of the string's first character,
   * (int) *base. A length-1 precondition is not enforced because a runtime
   * guard cannot be short-circuited inside an and/or operand; constant strings
   * (including multi-byte) are folded by the caller instead.
   * @param string_obj The runtime string argument
   * @param location Source location for error reporting
   * @return Expression representing the integer code point
   */
  exprt
  handle_ord_conversion(const exprt &string_obj, const locationt &location);

private:
  exprt compare_str_or_none(
    const std::string &op,
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &element);

  python_converter &converter_;
  contextt &symbol_table_;
  type_handler &type_handler_;
  string_builder *string_builder_;
  std::unordered_map<std::string, symbolt *> symbol_cache_;
  std::unordered_map<std::string, int> assignment_count_cache_;
  std::unordered_map<std::string, bool> assignment_has_augassign_cache_;
  std::unordered_map<std::string, nlohmann::json> var_value_cache_;
  std::string len_cache_scope_id_;

  // Helper methods for internal use
  bool try_extract_const_string_expr(const exprt &expr, std::string &out);
  exprt format_runtime_padding(
    const exprt &expr,
    const std::string &format,
    const std::string &presentation,
    int width,
    char align,
    char fill);

  /**
   * @brief Create a character array expression
   * @param chars Character data
   * @param type Array type
   * @return Character array expression
   */
  exprt make_char_array_expr(
    const std::vector<unsigned char> &chars,
    const typet &type);

  exprt constant_to_string(const exprt &expr);

  exprt list_to_string(const exprt &expr);
  exprt pointer_to_string(const exprt &expr);

  exprt build_string_index_result(
    const nlohmann::json &call,
    const exprt &find_expr,
    const locationt &location);

  /**
   * @brief Resolve an operational-model function symbol, or fail loudly.
   *
   * Returns the fully-qualified symbol id (e.g. `c:@F@name`) of a runtime
   * operational-model function that must already be linked from the model
   * library. Throws std::runtime_error if the model is not registered, so a
   * missing model fails loudly instead of decaying to an unconstrained nondet
   * value.
   *
   * @param function_name Bare model name, e.g. "__python_str_replace"
   * @return Function identifier
   */
  std::string ensure_string_function_symbol(const std::string &function_name);

  symbolt *find_cached_symbol(const std::string &symbol_id);
  const symbolt *find_foldable_symbol(const std::string &symbol_id);
  exprt symbol_to_string(const exprt &expr);
  symbolt *find_cached_c_function_symbol(const std::string &symbol_id);
  symbolt *find_search_model(const std::string &name);
  exprt try_len_fast_path_from_constant_arg(
    const nlohmann::json &arg_json,
    const exprt &arg_expr);
  exprt try_len_fast_path_from_name_arg(const nlohmann::json &arg_json);
  bool is_single_binding(const std::string &var_name);
  exprt recorded_length(const nlohmann::json &arg_json, const exprt &arg_expr);
  exprt type_or_parameter_length(
    const nlohmann::json &call_json,
    const exprt &arg_expr);

  /**
   * @brief Convert float bits to string representation
   * @param float_bits Binary representation of float
   * @param width Bit width (32 or 64)
   * @param precision Number of decimal places
   * @return String representation
   */
  std::string float_to_string(
    const std::string &float_bits,
    std::size_t width,
    int precision);

public:
  /// A one-character str holding the char `expr`.
  exprt char_to_string(const exprt &expr);

  /**
   * @brief Render a constant double as CPython's str()/repr() would: the
   *        shortest decimal string that reads back as the same double.
   *
   * A whole value below 1e16 gets the "N.0" spelling; every other finite value
   * (and nan/inf) uses the fewest %g significant digits that round-trip, which
   * reproduces CPython's shortest repr and its fixed/exponential cut-over. This
   * is total: it renders every double, so str()/repr() and f-string
   * interpolation fold to the exact CPython string for inexact values too
   * (str(0.1 + 0.2) == "0.30000000000000004", str(1e-5) == "1e-05"). The caller
   * still emits a nondet string for a 32-bit float or a nondet value.
   */
  static std::string cpython_float_str(double d);
};

#endif // PYTHON_FRONTEND_STRING_HANDLER_H
