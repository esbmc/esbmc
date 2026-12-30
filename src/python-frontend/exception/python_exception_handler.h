#pragma once

#include <util/irep/std_code.h>
#include <util/irep/expr.h>
#include <util/message/message.h>

#include <nlohmann/json.hpp>
#include <functional>
#include <string>
#include <vector>

class python_converter;
class type_handler;

/**
 * @brief Handles Python exception-related statement conversion.
 *
 * Centralises all try/except/raise statement conversion and exception
 * expression helpers that were previously scattered across python_converter
 * and function_call_expr.  Keeping exception logic here makes python_converter
 * easier to read and makes it straightforward to extend exception support in
 * one place.
 */
class python_exception_handler
{
public:
  explicit python_exception_handler(
    python_converter &converter,
    type_handler &type_handler);

  // -----------------------------------------------------------------------
  // Statement converters (called from python_converter::get_block)
  // -----------------------------------------------------------------------

  /**
   * Convert a Python try/except block.
   *
   * Handles the special case where the try body contains a failed import
   * (module_not_found flag set by the pre-processor) and statically selects
   * only the ImportError handler body.  For all other cases the full
   * cpp-catch IR node is produced.
   *
   * @param element  The AST node with _type == "Try".
   * @param block    The target code block to receive the converted statement.
   */
  void get_try_statement(const nlohmann::json &element, codet &block);

  /// True if `node` contains a return/break/continue that would transfer
  /// control out of an enclosing try (used to refuse try/finally shapes whose
  /// appended finally would be skipped). `in_loop` tracks loop nesting so that
  /// break/continue captured by a nested loop are not counted.
  static bool
  body_has_escaping_control_flow(const nlohmann::json &node, bool in_loop);

  /// True if an escaping return/break/continue sits inside a nested try or
  /// with, whose own cleanup must run before this finally. Duplicating this
  /// finally there would order the two wrongly, so such shapes are refused.
  static bool
  escape_in_nested_cleanup_scope(const nlohmann::json &node, bool in_loop);

  /// escape_in_nested_cleanup_scope's walk over a statement's child bodies.
  static bool
  escape_in_nested_cleanup_children(const nlohmann::json &node, bool in_loop);

  /**
   * Convert a Python raise statement.
   *
   * Raises are lowered to side-effect cpp-throw expressions.  AssertionError
   * is special-cased to a code_assertt(false) for cleaner verification output.
   *
   * @param element  The AST node with _type == "Raise".
   * @param block    The target code block to receive the converted statement.
   */
  void get_raise_statement(const nlohmann::json &element, codet &block);

  /**
   * Convert a Python except-handler clause.
   *
   * Creates a symbol for the bound exception variable (if any), processes the
   * handler body and prepends the declaration.
   *
   * @param element  The AST node with _type == "ExceptHandler".
   * @param block    The target code block to receive the converted statement.
   */
  void
  get_except_handler_statement(const nlohmann::json &element, codet &block);

  // Emit one catch block for a single exception-type node (or null for a bare
  // `except:`); used per type when `except (A, B):` lists a tuple of types.
  void emit_catch_block(
    const nlohmann::json &element,
    const nlohmann::json &type_node,
    codet &block);

  // The symbol a handler binds its exception to, of @p exception_type.
  symbolt *bind_handler_target(
    const nlohmann::json &element,
    const typet &exception_type);

  // Class named by a raise's exception expression read at @p use, or "" when
  // unknown.
  std::string
  raised_class_name(const nlohmann::json &exc, const nlohmann::json &use) const;

  /// type(@p operand) when @p operand is the variable of an enclosing except
  /// clause whose class has subclasses: the class of the exception it caught,
  /// chosen at run time. Nil otherwise.
  exprt caught_class(const exprt &operand) const;

  /// Whether @p value is a class caught_class chose.
  bool is_caught_class(const exprt &value) const;

  /// @p text of the class caught_class chooses, as a str. Nil when it chooses
  /// none.
  exprt caught_class_text(
    const exprt &operand,
    const std::function<std::string(const std::string &)> &text) const;

  // -----------------------------------------------------------------------
  // Assertion helpers (previously python_converter private methods)
  // -----------------------------------------------------------------------

  /**
   * Emit a truthiness assertion on a list value.
   *
   * Materialises the list (handling function-call RHS), calls
   * __ESBMC_list_size and asserts size > 0.
   *
   * @param element              AST node used for location information.
   * @param test                 Expression representing the list.
   * @param block                Target block.
   * @param attach_assert_message Callback that sets the comment on the
   *                             produced code_assertt.
   */
  void handle_list_assertion(
    const nlohmann::json &element,
    const exprt &test,
    code_blockt &block,
    const std::function<void(code_assertt &)> &attach_assert_message);

  /**
   * Emit an assertion whose condition depends on a function-call result.
   *
   * Creates a temporary boolean variable, executes the call and asserts the
   * result (or its negation when @p is_negated is true).  For functions that
   * return None the call is executed and then False is asserted.
   *
   * @param element              AST node used for location information.
   * @param func_call_expr       The function-call expression.
   * @param is_negated           True when the test was wrapped in a UnaryOp
   * Not.
   * @param block                Target block.
   * @param attach_assert_message Callback to set the assertion comment.
   */
  void handle_function_call_assertion(
    const nlohmann::json &element,
    const exprt &func_call_expr,
    bool is_negated,
    code_blockt &block,
    const std::function<void(code_assertt &)> &attach_assert_message);

  // -----------------------------------------------------------------------
  // Expression helpers (previously function_call_expr / exception_utils)
  // -----------------------------------------------------------------------

  /**
   * Build a cpp-throw side-effect expression for a named Python exception.
   *
   * @param exc     Exception class name, e.g. "TypeError".
   * @param message Human-readable message string.
   * @return        A side_effect_exprt of type cpp-throw.
   */
  exprt
  gen_exception_raise(const std::string &exc, const std::string &message) const;

  /// The one argument whose str() is the message of a builtin exception built
  /// from @p args: their text when all are constants, the lone argument
  /// itself, else `"(" + repr(a) + ", " + ... + ")"` (#12711).
  nlohmann::json message_argument(const nlohmann::json &args) const;

private:
  python_converter &converter_;
  type_handler &type_handler_;

  // ------------------------------------------------------------------
  // Internal helpers
  // ------------------------------------------------------------------

  /// Builds the instance thrown by `raise ValueError(...)` and the other
  /// builtin exceptions: a struct holding the message pointer.
  exprt
  build_builtin_exception(const nlohmann::json &exc, const typet &type) const;

  /// The class name in `module.Class` read at @p use, or empty unless the
  /// receiver is bound only by `import` of one module, imported at the top of
  /// the file before @p use, and that module's class is the program's only
  /// binding of the name.
  std::string module_class_name(
    const nlohmann::json &node,
    const nlohmann::json &use) const;

  /// True when `raise <exc>` names a variable holding an exception instance
  /// rather than an exception class.
  bool raises_instance_variable(
    const nlohmann::json &exc,
    const std::string &exc_name) const;

  /// Copies `finalbody` in front of every return/break/continue in `body` that
  /// leaves the enclosing try, so those exit edges run the finally as CPython
  /// does. A returned expression is spilled to a temporary first, because
  /// CPython evaluates it before the finally runs.
  nlohmann::json inject_finally_before_escapes(
    const nlohmann::json &body,
    const nlohmann::json &finalbody,
    bool in_loop);

  /// Appends `finalbody` followed by `stmt` to `out`, spilling a returned
  /// expression to a temporary first.
  void emit_finally_then_escape(
    const nlohmann::json &stmt,
    const nlohmann::json &finalbody,
    nlohmann::json &out);

  /// Names the spill temporaries inject_finally_before_escapes introduces.
  unsigned finally_spill_count_ = 0;

  // The exception an enclosing handler is handling, saved on entry to it. A
  // bare `raise` restores it: by then a nested handler may have overwritten
  // the in-flight state.
  struct handled_exceptiont
  {
    std::string function;
    std::string var; // the variable a `raise var` re-raises it from, or ""
    std::vector<exprt> saved; // copies of the exception-state globals
  };
  std::vector<handled_exceptiont> handled_;
  /// The handlers being converted belong to a try whose body rebinds a
  /// number to a list on the spine: each handler may see the number.
  bool refuse_handlers_ = false;

  // Pushes onto @p handled_stack the state that a handler re-raising with a
  // bare `raise` saves on entry, and returns the statements saving it.
  code_blockt save_handled_exception(
    const nlohmann::json &element,
    std::vector<handled_exceptiont> &handled_stack);

  // Copies the exception-state globals into fresh temporaries, recorded in
  // @p handled, and returns the statements doing so.
  code_blockt
  save_exception_state(const locationt &location, handled_exceptiont &handled);

  // The saved state a `raise` of @p exc restores: the innermost for a bare
  // `raise`, the handler binding the variable for `raise var`.
  const handled_exceptiont *handled_by(const nlohmann::json &exc) const;
  bool reraises_handled(const nlohmann::json &exc) const;

  // The variable of an enclosing handler whose body reads its class, and the
  // class of the exception it caught, saved on entry: the variable holds a
  // copy cast to the handler's class, which no longer tells a subclass apart.
  struct caught_exceptiont
  {
    std::string function;
    irep_idt var;
    std::string cls;                  // the handler's class
    std::vector<std::string> derived; // the classes derived from it
    exprt class_id; // the caught exception's runtime class value id
  };
  std::vector<caught_exceptiont> caught_;

  // Pushes onto @p caught_stack the variable @p var of handler @p element of
  // class @p cls when its body reads the variable's class, and returns the
  // statements saving the caught exception's class.
  code_blockt save_caught_exception(
    const nlohmann::json &element,
    const symbolt *var,
    const std::string &cls,
    std::vector<caught_exceptiont> &caught_stack);
  const caught_exceptiont *caught_by(const exprt &operand) const;
  // The classes derived from @p cls, each after every class it derives from.
  std::vector<std::string> derived_classes(const std::string &cls) const;
  void restore_handled_exception(
    const nlohmann::json &exc,
    const locationt &location,
    codet &block) const;

  exprt make_finally_rethrow_handler(const nlohmann::json &element);

  void emit_else_clause(
    const nlohmann::json &element,
    exprt else_block,
    const exprt &no_raise,
    codet &block);

  /** Create a temporary boolean symbol used by assertion helpers. */
  symbolt create_assert_temp_variable(const locationt &location) const;

  /**
   * Build a code_function_callt for a function-call expression, setting the
   * provided @p lhs_var as the return destination.
   */
  static code_function_callt create_function_call_statement(
    const exprt &func_call_expr,
    const exprt &lhs_var,
    const locationt &location);
};
