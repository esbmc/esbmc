#pragma once

#include <util/irep/type.h>
#include <util/irep/expr.h>
#include <util/irep/std_code.h>
#include <util/irep/location.h>
#include <util/symtab/symbol.h>
#include <python-frontend/symbol_id.h>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

class python_converter;
class type_handler;

class dynamic_type_handler
{
public:
  dynamic_type_handler(python_converter &converter, type_handler &type_handler);

  /**
   * @brief Names assigned genuinely incompatible literal types across the
   * branches of `if_node`, following nested if/else (including elif)
   * on either side. A branch that does not assign a name, such as the
   * missing else of an elif chain, keeps the value the name holds before the
   * `if`, and a name `C.v` stands for class C's own attribute v
   */
  std::unordered_set<std::string>
  detect_dynamic_type_names(const nlohmann::json &if_node) const;

  /**
   * @brief Attribute names of `class_name` assigned incompatible literal
   * kinds anywhere in the program.
   */
  std::unordered_set<std::string>
  detect_dynamic_type_attributes(const std::string &class_name) const;

  /**
   * @brief Declares (or aliases) each name's tagged-object symbol before
   * either branch converts, so goto-symex's struct-merge resolves the join
   * for free
   */
  void declare_dynamic_type_names(
    const std::unordered_set<std::string> &dynamic_type_names,
    const nlohmann::json &ast_node,
    bool copy_existing = true);

  /**
   * @brief True if `name` currently resolves to a tagged-object symbol,
   * either because it is one of the current if/else's dynamic-type names, or
   * because an earlier branch join already flagged it
   */
  bool is_tagged(const std::string &name) const;

  /**
   * @brief The id of the symbol that currently holds `name`'s tagged object,
   * following the alias created for a pre-existing variable
   */
  std::string tagged_symbol_id(const std::string &name) const;

  /**
   * @brief The id of the symbol `name` binds in the scope being converted:
   * a variable, or class C's own attribute v for a name `C.v`
   */
  symbol_id bound_symbol_id(const std::string &name) const;

  /**
   * @brief True if `op` on two tagged operands can produce either scalar
   * type at runtime (only '+' today); an untagged assignment target then
   * needs to become tagged too
   */
  bool tagged_binop_result_may_be_tagged(const std::string &op) const;

  /**
   * @brief Fills in the tagged-object fields for `name` from an
   * already-converted value; `value_node` is the source `rhs` came from
   */
  void assign(
    const exprt &rhs,
    const locationt &location,
    const std::string &name,
    codet &target_block,
    const nlohmann::json &value_node);

  /**
   * @brief Redirects `symbol` to its tagged-object alias, if a pre-existing
   * variable was aliased for it; no-op otherwise
   */
  void resolve_read(symbolt *&symbol) const;

  /**
   * @brief Fills in a tagged-object lvalue's fields from a plain RHS value.
   */
  void assign_to_lvalue(
    const exprt &rhs,
    const locationt &location,
    const exprt &tagged_lvalue,
    codet &target_block);

  /**
   * @brief Dispatches Eq/NotEq/Lt/LtE/Gt/GtE between a tagged-scalar
   * operand and the other side
   */
  exprt
  handle_comparison(const std::string &op, const exprt &lhs, const exprt &rhs);

  /**
   * @brief Dispatches Add/Sub/Div between a tagged-scalar operand and a
   * literal
   */
  /// Whether handle_arithmetic implements binary operator @p op.
  static bool is_tagged_arithmetic(const std::string &op);
  exprt handle_arithmetic(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const locationt &location);

  /**
   * @brief Inside a try body, raises a catchable TypeError ahead of an
   * Add/Sub/Div or ordered comparison on the path where the operands' runtime
   * types do not support it. Elsewhere the scalar helper's assert reports it.
   */
  void guard_type_error(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const locationt &location);

  /**
   * @brief Builds unary minus on a tagged-scalar operand, as `0 - tagged`,
   * after guard_type_error for that subtraction
   */
  exprt build_neg_tagged(const exprt &tagged, const locationt &location);

  /**
   * @brief Builds isinstance(tagged, type_name). `type_is_user_class` says
   * whether `type_name` names a class defined in the program, which a tag can
   * never hold
   */
  exprt build_isinstance_check(
    const exprt &tagged,
    const std::string &type_name,
    bool type_is_user_class) const;

  /// len(@p tagged): the length of the str it holds, else a TypeError.
  exprt build_len(const exprt &tagged, const locationt &location);

  /// Python truthiness of a tagged value, decided by its runtime type.
  exprt build_truthiness(const exprt &tagged);

  /**
   * @brief True if a function's top-level if/elif/else chain -- including
   * an early return with no else, falling through to the next statement --
   * can return genuinely incompatible kinds (num vs str) of literals or
   * scalar-annotated parameters
   */
  bool detect_dynamic_return_type(const nlohmann::json &function_node) const;

  /// Some return of @p function_node yields a value already known to be
  /// tagged: an attribute stored tagged (#8974), a call of a def with a
  /// tagged return type, or an element of a list mixing strs and numbers
  /// (#8921).
  bool returns_tagged_value(const nlohmann::json &function_node) const;
  bool
  returns_divergent_self_attribute(const nlohmann::json &function_node) const;
  /// `n.attr`, `n` bound once in @p function_node to an instance of a module
  /// class whose `attr` holds a str or a number by path.
  bool reads_tagged_attribute(
    const nlohmann::json &value,
    const nlohmann::json &function_node) const;
  /// A call of a module-level def already converted with a tagged return.
  bool calls_tagged_def(const nlohmann::json &value) const;

  /// `call` goes through a parameter of the current function, and every call
  /// of that function passes a def returning a dynamic value (#9030).
  bool parameter_call_returns_tagged(const nlohmann::json &call) const;

  /**
   * @brief True if some top-level `If` in `scope_body` (a function body or
   * the module body) assigns `name` genuinely incompatible literal kinds
   * across every branch
   */
  bool scope_assigns_divergent_literal_types(
    const std::string &name,
    const nlohmann::json &scope_body,
    const nlohmann::json &module_body = nlohmann::json()) const;

  /**
   * @brief Builds a tagged-object temporary from an already-converted
   * value, for use as either a RETURN value or a function-call ARGUMENT
   */
  exprt build_tagged_value(
    const exprt &value,
    const locationt &location,
    codet &target_block);

  /**
   * @brief int(@p tagged) or float(@p tagged), as @p result_type says: a str
   * is parsed at runtime and raises ValueError when it does not parse, a
   * number converts by value
   */
  exprt build_numeric_conversion(
    const exprt &tagged,
    const typet &result_type,
    const locationt &location);

  /// When a tag may hold a float and `lhs op rhs` is not a str operation,
  /// reports a tagged operand holding a float as unsupported at runtime, or
  /// throws where no runtime check can be planted.
  void refuse_float_tag_operation(
    const exprt &lhs,
    const exprt &rhs,
    const locationt &location) const;

  /// Throws the shared "tagged argument, no known parameter type" refusal.
  [[noreturn]] void refuse_tagged_argument() const;

  /**
   * @brief Whole-struct copy: fills `name`'s tagged-object symbol from a
   * value that is already tagged-object-typed
   */
  void assign_tagged_object(
    const exprt &rhs,
    const locationt &location,
    const std::string &name,
    codet &target_block);

  /**
   * @brief RAII: adds `dynamic_type_names` to the transient tagged-name set
   * for the duration of converting one if/else's branches; removes on exit
   * only what it added, keeping nested invocations independent
   */
  class scope_guard
  {
  public:
    scope_guard(
      dynamic_type_handler &handler,
      const std::unordered_set<std::string> &dynamic_type_names);
    ~scope_guard();

  private:
    dynamic_type_handler &handler_;
    std::unordered_set<std::string> added_;
  };

private:
  bool attribute_kinds_diverge(const std::string &attr) const;

  /**
   * @brief Builds the instructions that fill a tagged-object symbol's four
   * fields (value/type_id/size/float_idx) from an already-converted value.
   * Shared by assign() (literal or non-literal reassignment) and
   * declare_dynamic_type_names() (initializing a pre-existing alias from
   * its prior value). `interned_text` is set when `rhs` is an interned str
   * literal, whose tags then share one payload
   */
  std::vector<codet> build_tag_field_assigns(
    const exprt &tag_expr,
    const exprt &rhs,
    const locationt &location,
    const std::optional<std::string> &interned_text = std::nullopt);

  /// The static object of a module name @p rhs bound once, nil for any other
  /// value; sets @p elem_size.
  exprt module_name_payload(
    const exprt &rhs,
    const locationt &location,
    std::vector<codet> &instructions,
    exprt &elem_size);

  /// A fresh, int-typed copy of the int @p value as a tag's `.value`.
  exprt int_payload(const exprt &value) const;

  /// A fresh, double-typed copy of the float @p value as a tag's `.value`.
  exprt double_payload(const exprt &value) const;

  /// A fresh copy of @p rhs as a tag's `.value`; sets @p elem_size.
  exprt build_scalar_payload(
    const exprt &rhs,
    const locationt &location,
    std::vector<codet> &instructions,
    exprt &elem_size);

  /// The one static object holding the interned str @p text; sets
  /// @p elem_size.
  exprt interned_str_payload(
    const std::string &text,
    const exprt &rhs,
    exprt &elem_size);

  /**
   * @brief Resolves `name` to its tagged-object symbol, following `aliases_`
   * if it was aliased from a pre-existing variable. Shared by assign() and
   * assign_tagged_object(); asserts if the symbol isn't declared yet
   */
  symbolt *find_tag_symbol(const std::string &name) const;

  /**
   * @brief Whether `name`, bound to `existing` before an `if` and assigned
   * `kinds` on its branches, holds a num on one path and a str on another
   * after it; `keeps_value` says some branch keeps `existing`
   */
  bool joins_divergent_kinds(
    const std::string &name,
    const symbolt *existing,
    std::unordered_set<std::string> &kinds,
    bool keeps_value) const;

  /**
   * @brief Calls the num/str helper matching `literal`'s type (dispatch and
   * argument-building shared by every tagged-vs-literal Eq/ordered compare)
   * and returns its raw int result, undecoded
   */
  exprt build_literal_compare_call(
    const std::string &num_func_name,
    const std::string &float_func_name,
    const std::string &str_func_name,
    const exprt &tagged,
    const exprt &literal);

  exprt float_type_id() const;
  // Whether `tagged` holds an int, a bool or a float, as a C int argument.
  exprt is_number_arg(const exprt &tagged) const;
  // Whether `tagged`, which holds a number, is zero, read as a float or int.
  expr2tc tagged_is_zero(const exprt &tagged) const;

  exprt build_eq_literal(const exprt &tagged, const exprt &literal);
  exprt build_ordered_literal(
    const std::string &op,
    const exprt &tagged,
    const exprt &literal);
  exprt
  build_ordered_obj(const std::string &op, const exprt &lhs, const exprt &rhs);
  exprt build_add_literal(
    const exprt &tagged,
    const exprt &literal,
    bool tagged_is_left);
  exprt build_sub_literal(
    const exprt &tagged,
    const exprt &literal,
    bool tagged_is_left);
  expr2tc unmodelled_str_operand(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs) const;
  void claim_numeric_operands(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const locationt &location);
  exprt build_div_literal(
    const std::string &op,
    const exprt &tagged,
    const exprt &literal,
    bool tagged_is_left,
    const locationt &location);
  exprt build_add_tagged(const exprt &lhs, const exprt &rhs);
  exprt build_sub_tagged(const exprt &lhs, const exprt &rhs);

  /// `lhs - rhs` on two tags as a tagged number, which holds a float when
  /// either operand does.
  exprt build_sub_obj_tagged(const exprt &lhs, const exprt &rhs);

  /// `+` or `-` of a tag and an int, bool or float operand as a tagged number.
  exprt build_addsub_literal(
    const std::string &op,
    const exprt &tagged,
    const exprt &literal,
    bool tagged_is_left);

  /// Whether `+` or `-` on these operands is a tagged number: a float is
  /// possible, from a tag that may hold one or a native float operand.
  bool yields_tagged_number(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs) const;
  exprt build_div_tagged(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const locationt &location);

  /**
   * @brief Whether `op` on `lhs` and `rhs` raises no TypeError, as the
   * matching helper in scalar.c decides it
   */
  expr2tc operands_type_ok(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs) const;

  /**
   * @brief Emits a catchable ZeroDivisionError raise, guarded so it only
   * fires when `type_ok` and `is_zero` hold
   */
  void guard_zero_division(
    const expr2tc &is_zero,
    const expr2tc &type_ok,
    const locationt &location);

  python_converter &converter_;
  type_handler &type_handler_;

  // Names of variables flagged as needing the tagged-object representation
  // for the duration of converting one if/else's branches.
  std::unordered_set<std::string> tagged_names_;

  // Original symbol id -> tagged-object symbol id, for a variable that
  // already had a native-typed symbol when it was flagged. Unlike the
  // straight-line retype heuristic's alias, never reverted: the whole
  // point is surviving the join.
  std::unordered_map<std::string, std::string> aliases_;
};
