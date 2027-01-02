#pragma once

#include <python-frontend/numpy/numpy_dtype.h>
#include <array>
#include <deque>
#include <functional>
#include <nlohmann/json.hpp>
#include <python-frontend/math/complex_handler.h>
#include <python-frontend/function_call/cache.h>
#include <python-frontend/module/global_scope.h>
#include <python-frontend/python-dict/python_dict_handler.h>
#include <python-frontend/dynamic_type/dynamic_type_handler.h>
#include <python-frontend/dynamic_type/literal_divergence.h>
#include <python-frontend/math/python_math.h>
#include <python-frontend/numpy/numpy_nditer.h>
#include <python-frontend/string/string_handler.h>
#include <python-frontend/type/element_type_registry.h>
#include <python-frontend/type/type_handler.h>
#include <python-frontend/type/type_utils.h>
#include <python-frontend/set/python_set.h>
#include <util/symtab/context.h>
#include <util/symtab/namespace.h>
#include <util/irep/std_code.h>
#include <util/symtab/symbol_generator.h>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

class codet;
class struct_typet;
class function_id;
class symbol_id;
class function_call_expr;
class type_handler;
class string_builder;
class module_locator;
class tuple_handler;
class python_typechecking;
class python_class_builder;
class python_lambda;
class python_exception_handler;
class get_expr_depth_guard;

// Defined in converter_stmt.cpp; shared with numpy_call_expr.cpp so both can
// verify a Name/Attribute receiver actually resolves to the imported numpy
// module before treating a call as a numpy constructor/method.
/// Replaces stable names for slices and rows of literal numpy string arrays by
/// their source, whose storage they share.
void alias_numpy_string_views(nlohmann::json &ast);

/// Splits `r = np.f(x, out=o)` into the call and `r = o`, as the ufunc
/// returns its out= array, which r then aliases.
void alias_numpy_ufunc_outputs(nlohmann::json &ast);

bool is_imported_numpy_module_alias(
  const nlohmann::json &ast,
  const std::string &name);

struct node_slot;

// One `Call` node together with the name of the function whose body it
// textually appears in (empty for a module-level call). Declared here (Impl
// in converter_funcdef.cpp) so python_converter can cache the whole-AST scan
// that finds these instead of every caller re-walking the AST itself.
struct numpy_param_call_site
{
  const nlohmann::json *call;
  std::string enclosing_function;
};

// Sets @p var to @p value for the lifetime of this object.
template <typename T>
class restore_on_exit
{
public:
  restore_on_exit(T &var, T value)
    : var_(var), saved_(std::exchange(var, std::move(value)))
  {
  }
  ~restore_on_exit()
  {
    var_ = std::move(saved_);
  }

private:
  T &var_;
  T saved_;
};

/**
 * @class python_converter
 * @brief Main converter for transforming Python AST into ESBMC's intermediate
 * representation.
 *
 * This class is responsible for converting Python source code (represented as
 * JSON AST) into GOTO programs that can be processed by ESBMC's symbolic
 * execution engine.
 */
class python_converter
{
public:
  python_converter(
    contextt &_context,
    const nlohmann::json *ast,
    const global_scope &gs,
    const std::vector<nlohmann::json> *extra_asts = nullptr);

  ~python_converter();

  void convert();

  // Accessors for handlers
  void set_converting_rhs(bool value)
  {
    is_converting_rhs = value;
  }
  void set_current_lhs(exprt *value)
  {
    current_lhs = value;
  }
  void set_current_func_name(const std::string &name)
  {
    current_func_name_ = name;
  }
  void set_current_element_type(const typet &type)
  {
    current_element_type = type;
  }
  symbolt *add_symbol_and_get_ptr(symbolt &symbol)
  {
    return symbol_table_.move_symbol_to_context(symbol);
  }

  exprt create_lhs_expression(
    const nlohmann::json &target,
    symbolt *lhs_symbol,
    const locationt &location);

  const std::string &get_current_func_name() const
  {
    return current_func_name_;
  }
  const nlohmann::json &get_ast_json() const
  {
    return *ast_json;
  }
  /// The functions whose results temporaries hold, by temporary id: a call
  /// operand is bound to one with no declaration in the AST.
  std::unordered_map<std::string, std::string> &call_temp_callees()
  {
    return call_temp_callees_;
  }
  const std::unordered_map<std::string, std::string> &call_temp_callees() const
  {
    return call_temp_callees_;
  }
  /// \brief Symbol for __ESBMC_return_value in an ensures clause, null when
  ///   the name is something else or the function returns nothing.
  symbolt *contract_return_value_symbol(
    const std::string &var_name,
    const nlohmann::json &element);

  exprt get_expr(const nlohmann::json &element);

  /**
   * @brief Handles tuple `+`/`*` operators and lexicographic ordering.
   *
   * Concatenation builds a new tuple struct; repetition with a constant int
   * builds an n-fold repeat; `Lt`/`LtE`/`Gt`/`GtE` lower to element-wise
   * lexicographic comparisons. Returns nil_exprt for non-tuple operands or
   * unsupported variants. Public so the sorted()/reversed() lowering can reuse
   * the comparator for a convert-time sorting network over tuples.
   */
  exprt handle_tuple_operations(
    const std::string &op,
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &element);

  std::string get_op(const std::string &op, const typet &type) const;
  /// `Callable[[A, B], R]` as the function-pointer type `R (*)(A, B)`; the
  /// generic `Callable` pointer when the signature is not spelled.
  typet get_callable_type(
    const nlohmann::json &annotation,
    const nlohmann::json &stmt);
  /// A bare `Callable` return as the pointer type of the functions the body
  /// returns by name, when they agree on a signature (#7802).
  typet returned_function_type(const nlohmann::json &function_node);
  std::optional<code_typet>
  shared_signature(const std::vector<std::string> &names);
  typet unannotated_return_type(const nlohmann::json &function_node);
  bool imported_results_only_called(const std::string &name);
  typet named_return_type(
    const std::string &name,
    const nlohmann::json &return_node,
    const nlohmann::json &function_node);
  typet named_callee_type(const std::string &name);
  bool is_foldable_function(const std::string &name);
  std::optional<code_typet> returned_function(const nlohmann::json &callee);
  std::optional<code_typet> candidates_signature(const nlohmann::json &callee);
  /// `get()()`: a call through the function pointer that `get()` returns.
  /// `(lambda x: ...)(a)`: a call of the lambda, typed by its arguments.
  std::optional<exprt> call_returned_function(const nlohmann::json &element);
  exprt call_walrus_callee(const nlohmann::json &call);
  void convert_lambda_call(
    const nlohmann::json &element,
    side_effect_expr_function_callt &call);
  /// The copy of the once-bound lambda @p var points to, converted for a call
  /// passing an int where its one signature has a float (#8941), or null.
  const symbolt *
  lambda_copy_for_call(const nlohmann::json &call, const symbolt &var);
  /// Retarget @p call to that copy, if there is one.
  bool call_lambda_copy(
    const nlohmann::json &element,
    const symbolt &var,
    side_effect_expr_function_callt &call,
    const code_typet *&callee_type);
  std::optional<exprt> call_property_value(const nlohmann::json &element);
  std::optional<exprt> call_rebound_builtin(const nlohmann::json &element);
  std::optional<bool> import_binds_before(
    const std::string &name,
    const std::string &file,
    int line) const;
  /// Unknown, function or class-instance types: a call on such a value may
  /// succeed.
  bool may_be_callable(const typet &type);
  exprt not_callable_function(
    const typet &function,
    const typet &value,
    const locationt &location);
  bool slot_only_called(const node_slot &slot);
  bool imported_argument_only_called(
    const nlohmann::json &call,
    std::size_t index) const;
  bool ifexp_only_called(const nlohmann::json &ifexp);
  void decay_not_callable_arm(
    exprt &arm,
    code_blockt &side_effects,
    const exprt &function);
  void decay_function_choice(
    const nlohmann::json &ifexp,
    exprt &then,
    code_blockt &then_side_effects,
    exprt &else_expr,
    code_blockt &else_side_effects);
  void hoist_raising_arm(
    exprt &then,
    code_blockt &then_side_effects,
    exprt &else_expr,
    code_blockt &else_side_effects);
  void coerce_not_callable_return(
    exprt &value,
    const locationt &location,
    codet &target_block);

  typet get_type_from_annotation(
    const nlohmann::json &annotation_node,
    const nlohmann::json &element);
  /// The V of a `dict[K, V]` annotation, or an empty type.
  typet dict_annotation_value_type(const nlohmann::json &annotation);

  typet named_annotation_type(
    const nlohmann::json &annotation_node,
    const std::string &name,
    size_t type_size = 0);

  /// The type of `Optional[<slice>]`, or an empty typet when the slice is not
  /// handled.
  typet get_optional_type(const nlohmann::json &slice);
  typet optional_container_type(const nlohmann::json &slice);

  string_builder &get_string_builder();

  python_dict_handler *get_dict_handler()
  {
    return dict_handler_;
  }

  python_exception_handler &get_exception_handler()
  {
    return *exception_handler_;
  }

  const python_exception_handler &get_exception_handler() const
  {
    return *exception_handler_;
  }

  python_math &get_math_handler()
  {
    return math_handler_;
  }

  complex_handler &get_complex_handler()
  {
    return complex_handler_;
  }

  string_handler &get_string_handler()
  {
    return string_handler_;
  }

  tuple_handler &get_tuple_handler() const
  {
    return *tuple_handler_;
  }

  /// Whether a str literal in the user's files, other than a str expression
  /// statement, has a non-ASCII byte, or a chr() may make one. Without either,
  /// a str index counts bytes, which are its code points (#11690).
  bool has_non_ascii_str_literal() const;

  /// Whether some str of the program may hold a NUL, which a `char *` str is
  /// cut at (#12762).
  bool may_hold_nul_str() const;

  /// Whether \p holds of the AST of any module of the program, models aside.
  bool any_program_ast(bool (*holds)(const nlohmann::json &)) const;

  /// Whether the program calls id(), or compares with `is` other than to a
  /// constant.
  bool program_observes_identity() const;

  const nlohmann::json &ast() const
  {
    return *ast_json;
  }

  contextt &symbol_table() const
  {
    return symbol_table_;
  }

  type_handler &get_type_handler()
  {
    return type_handler_;
  }

  element_type_registry &get_element_type_registry()
  {
    return element_type_registry_;
  }

  const element_type_registry &get_element_type_registry() const
  {
    return element_type_registry_;
  }

  /// Record that a list symbol escaped into a function/method call and may have
  /// been mutated by the callee; see @ref call_escaped_lists_ (GitHub #5991).
  void mark_list_call_escaped(const std::string &id)
  {
    call_escaped_lists_.insert(id);
  }

  bool is_list_call_escaped(const std::string &id) const
  {
    return call_escaped_lists_.contains(id);
  }

  /// Makes @p id, a local of a nested body that has been closed, outlive that
  /// body, so that a later read does not follow its DEAD (#9185).
  void outlive_scope(const std::string &id);

  /// Runs @p check once every statement has been converted.
  void defer_check(std::function<void()> check)
  {
    deferred_checks_.push_back(std::move(check));
  }

  bool type_assertions_enabled() const;

  const std::string &python_file() const
  {
    return current_python_file;
  }

  bool imports_sklearn() const
  {
    const auto it = module_ast_pool_.lower_bound("sklearn.");
    return it != module_ast_pool_.end() && it->first.starts_with("sklearn.");
  }

  const std::string &main_python_filename() const
  {
    return main_python_file;
  }

  const std::string &current_function_name() const
  {
    return current_func_name_;
  }

  const std::string &current_classname() const
  {
    return current_class_name_;
  }

  /// The current function as the AST lookups in json_utils name it: a method
  /// is "Cls@C@m", so a same-named method of another class is not found.
  std::string current_ast_scope() const;

  const namespacet &name_space() const
  {
    return ns;
  }

  function_call_cache &get_function_call_cache()
  {
    return function_call_cache_;
  }

  const function_call_cache &get_function_call_cache() const
  {
    return function_call_cache_;
  }

  void add_symbol(const symbolt s)
  {
    symbol_table_.add(s);
  }

  void add_instruction(const exprt &expr)
  {
    if (current_block)
      current_block->copy_to_operands(expr);
  }

  void add_instructions(const code_blockt &block)
  {
    for (const exprt &instruction : block.operands())
      add_instruction(instruction);
  }

  // Converts `node` into `block` instead of the current block.
  exprt convert_into_block(const nlohmann::json &node, code_blockt &block);

  // Converts `ast_node` (an Assign statement) into GOTO and appends it to
  // current_block, the same way any real source-level assignment is
  // converted -- for a caller (numpy argument hoisting) that only has
  // add_instruction's implicit current_block, not a codet& of its own to
  // pass to get_var_assign directly. False when there is no current block to
  // emit into (e.g. converting outside statement context).
  bool emit_statement_into_current_block(const nlohmann::json &ast_node)
  {
    if (!current_block || !safe_to_emit_side_effecting_statement())
      return false;
    // get_var_assign always leaves current_lhs pointing at its own target
    // (or null) when it returns, clobbering whatever an enclosing
    // assignment's own RHS conversion had it pointing at -- e.g. a call
    // argument hoisted into a temp mid-conversion (hoist_call_argument_
    // into_temp) would otherwise silently erase the outer assignment's
    // ability to retype its own target from the freshly computed RHS
    // (retype_current_lhs_and_return and friends), leaving a stale
    // static-annotator guess in place. Save and restore around the nested
    // statement so it only ever affects its own target.
    exprt *outer_lhs = current_lhs;
    bool outer_is_converting_rhs = is_converting_rhs;
    bool outer_is_converting_lhs = is_converting_lhs;
    const nlohmann::json *outer_store_target = lhs_store_target_;
    typet outer_element_type = current_element_type;
    get_var_assign(ast_node, *current_block);
    current_lhs = outer_lhs;
    is_converting_rhs = outer_is_converting_rhs;
    is_converting_lhs = outer_is_converting_lhs;
    lhs_store_target_ = outer_store_target;
    current_element_type = std::move(outer_element_type);
    return true;
  }

  // True where a side-effecting statement (e.g. a hoisted temporary
  // assignment) is safe to plant into current_block without being evaluated
  // an extra time or leaking into a specification -- the same guard
  // needs_operand_guard applies before hoisting a side-effecting
  // divisor: not a lambda body at its definition (operands still unbound),
  // not the discarded type-probe pass of an assignment RHS (which runs the
  // real conversion again right after), and not inside a contract clause
  // (which must not plant a statement into the enclosing block at all).
  bool safe_to_emit_side_effecting_statement() const
  {
    return !converting_lambda_body_ && !in_rhs_type_probe_ &&
           !in_contract_clause_;
  }

  // A runtime guard emitted into current_block runs once, unconditionally,
  // ahead of the enclosing statement; that is wrong for an expression Python
  // evaluates conditionally or repeatedly (an and/or tail, a while test).
  bool unpack_record_in_force() const
  {
    return unpack_record_trusted_;
  }

  bool in_type_probe() const
  {
    return in_rhs_type_probe_;
  }

  bool can_emit_runtime_guard() const
  {
    return current_block && safe_to_emit_side_effecting_statement() &&
           !in_lazy_operand_;
  }

  // An and/or operand after the first plants its statements in a block of its
  // own, which runs only where the operand is evaluated.
  bool can_emit_operand_statement() const
  {
    return can_emit_runtime_guard() ||
           (in_operand_effects_block_ && current_block &&
            safe_to_emit_side_effecting_statement());
  }

  /// Convert a lambda's body with @p block current, so what it plants runs in
  /// the body, ahead of its return, each time the lambda is called.
  exprt get_lambda_body_expr(const nlohmann::json &body, code_blockt &block);

  /// The node a lambda returns, while its body is being converted.
  bool is_lambda_result(const nlohmann::json &node) const
  {
    return &node == lambda_result_;
  }
  /// A lambda has one return type, so an int it returns where it may also
  /// return a float would read back as a float (#10671). Plants into @p block
  /// an assertion, refusing the call, that @p returns_float holds.
  void refuse_int_lambda_result(
    const exprt &returns_float,
    code_blockt &block,
    const locationt &location) const;
  /// Arm @p arm of the conditional expression @p ifexp, with what it plants
  /// going to @p effects, which runs only where that arm is taken.
  exprt get_ifexp_arm(
    const nlohmann::json &ifexp,
    const char *arm,
    code_blockt &effects);
  /// Refuses @p value, an arm of @p ifexp joined into @p result_type, where
  /// it is an int a lambda returns as a float.
  void
  widen_char_ifexp_arm(exprt &arm, const exprt &other, code_blockt &effects);
  void refuse_int_ifexp_arm(
    const nlohmann::json &ifexp,
    const exprt &value,
    const typet &result_type,
    code_blockt &effects,
    const locationt &location) const;

  // A raise lowers to a jump to the function's end, which every later state
  // then merges with, so a guard that only replaces an operational-model
  // assert is planted only where an enclosing `try` can catch it.
  bool can_emit_catchable_guard() const
  {
    return try_body_depth_ > 0 && can_emit_runtime_guard();
  }

  /// Bind a static cell, named under @p lambda_id, for each scalar free
  /// variable of @p lambda_node that is a local of the enclosing function, as
  /// create_capture_cells does for a nested `def`.
  void capture_lambda_free_variables(
    const nlohmann::json &lambda_node,
    const std::string &lambda_id,
    const locationt &location);

  /// A raise of TypeError when the call @p call of a method of the type @p type
  /// passes more than @p most arguments, which are evaluated first; nullopt
  /// otherwise.
  std::optional<exprt> raise_extra_arguments(
    const nlohmann::json &call,
    const std::string &type,
    size_t most);

  /// The view that the call @p element of keys(), values() or items() gives of
  /// the dict @p dict.
  exprt build_dict_view(exprt dict, const nlohmann::json &element);

  exprt store_operand(
    const exprt &operand,
    const nlohmann::json &element,
    const std::string &prefix);

  // Hoists @p operand into a temporary when it carries a side effect, so a
  // guard and its use evaluate it once.
  exprt hoist_side_effecting_operand(
    const exprt &operand,
    const nlohmann::json &element,
    const std::string &prefix);

  /// @p list, or the variable that now holds it when it comes from a call: the
  /// list models take a value, and read it more than once.
  exprt hold_list_call(const exprt &list, const nlohmann::json &element);

  /// Before an access to `base.attr_name` through a class pointer or an
  /// Optional struct that may be None, raises AttributeError when it is, as
  /// CPython does. Planted only
  /// where the read runs exactly when the statement does, so never in an
  /// and/or tail or a while test, whose reads are left as before. `self` is
  /// never None, so `is_self` skips the guard.
  void guard_attribute_on_none(
    const exprt &base,
    const std::string &attr_name,
    const nlohmann::json &element,
    bool is_self = false);

  /// @p receiver of a call of @p method, raising AttributeError when it is
  /// None. The raise is part of the returned value, so it runs where the
  /// receiver is evaluated: after an earlier argument's calls, and only when an
  /// and/or operand or a comprehension's filter lets the call run.
  exprt guard_method_receiver(
    const exprt &receiver,
    const std::string &method,
    const nlohmann::json &element);

  bool is_attribute_base_expression(const nlohmann::json &node);

  codet get_compound_store(
    const exprt &lhs,
    const exprt &rhs,
    const locationt &location);
  void emit_guarded_raise(
    const exprt &cond,
    const std::string &exception,
    const std::string &message,
    const locationt &location);
  void emit_guarded_raise(
    const expr2tc &cond,
    const std::string &exception,
    const std::string &message,
    const locationt &location);

  exprt handle_tuple_add(
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &element);

  // `tuple + list` or `list + tuple`: raises TypeError unless the list was
  // built by tuple(x) (#8777), in which case the result is that tuple
  // concatenated with the other one.
  exprt concat_tuple_with_list(
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &element);
  exprt compare_tuple_with_list(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &element);
  bool lacks_list_operator(
    const std::string &op,
    const nlohmann::json &left,
    const nlohmann::json &right) const;
  exprt operator_type_error(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right);
  std::optional<exprt> cross_type_result(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right,
    const nlohmann::json &element);
  std::optional<exprt> cross_type_comparison(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &element);
  // Whether the members @p li and @p ri of two tuples are equal; nil when
  // their types never compare equal.
  expr2tc
  tuple_member_equality(exprt li, exprt ri, const nlohmann::json &element);

  expr2tc tuple_equality(
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &element);

  /// Notes that a list, set or dict of the program holds tuples of @p type.
  void note_stored_tuple(const typet &type);

  /// The result of the model's __ESBMC_tuple_equal for the tuples of types @p a
  /// and @p b at @p a_ptr and @p b_ptr; nil if it is that for other elements.
  exprt stored_tuple_equality(
    const typet &a,
    const typet &b,
    const exprt &a_ptr,
    const exprt &b_ptr);

  /// Writes the body of the model's __ESBMC_tuple_equal, for the tuples noted.
  void define_tuple_equality();

  /// The types of note_stored_tuple(), by the name their type_id is made from.
  std::map<std::string, typet> stored_tuples_;

  // Raises OverflowError (infinity) or ValueError (NaN) before a float
  // @p operand is converted to int, and with @p reject_none TypeError for a
  // pointer @p operand that is None; returns the operand to convert.
  exprt guard_nonfinite_float_to_int(
    exprt operand,
    const nlohmann::json &element,
    bool reject_none = false);

  /// Whether the int @p operand, divided by the int @p divisor, may be too
  /// large for a float, which only the unbounded ints of --ir can be.
  bool may_overflow_float(
    const exprt &operand,
    const exprt &divisor = nil_exprt()) const;
  void raise_if_overflows_float(
    const exprt &operand,
    const locationt &location,
    const exprt &divisor = nil_exprt());
  /// Raises OverflowError before float() converts an int @p operand that is
  /// too large; returns the operand to convert.
  exprt guard_int_to_float(exprt operand, const nlohmann::json &element);
  /// The same for each of @p args that a call has @p converted to a float,
  /// after all of them are evaluated.
  void guard_ints_to_float(
    exprt::operandst &args,
    const std::vector<bool> &converted,
    const nlohmann::json &element);

  /// Raises OverflowError when the int @p operand does not fit in @p length
  /// bytes, two's complement if @p is_signed; returns the operand to convert.
  exprt guard_int_fits_bytes(
    exprt operand,
    std::size_t length,
    bool is_signed,
    const nlohmann::json &element);

  // Raises TypeError with @p message before a None-typed @p operand of
  // float() is converted, when it holds None.
  exprt guard_none_conversion(
    exprt operand,
    const std::string &message,
    const nlohmann::json &element);

  exprt fit_numpy_integer_store(
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &value);

  void update_symbol(const exprt &expr) const;

  symbolt *find_symbol(const std::string &symbol_id) const;

  bool is_imported_module(const std::string &module_name) const;
  /// Whether @p name is bound, once in the whole program, by a top-level
  /// import of a module object that ends before @p line.
  bool names_module_object(const std::string &name, int line) const;
  /// FunctionDef stubs, each only a `name` and its `returns`, for the
  /// functions a call in the current module can name: its own and those an
  /// import binds, as `mk` after `from helper import mk` and `helper.mk`
  /// after `import helper`.
  nlohmann::json callable_function_stubs() const;
  /// Refuse passing @p argument, a local retyped across str and number, to a
  /// parameter of @p param_type, which is of the kind the local first held.
  void
  reject_retyped_argument(const exprt &argument, const typet &param_type) const;
  nlohmann::json callable_function_stubs(const nlohmann::json &module) const;
  /// The stubs followed by the current module's own statements, which a name
  /// read off the module is resolved against.
  nlohmann::json kind_module_body() const;
  /// kind_module_body for the module whose AST is \p module.
  nlohmann::json kind_module_body(const nlohmann::json &module) const;
  /// Whether a straight-line retype moved @p id's value to another symbol.
  bool is_retyped(const irep_idt &id) const
  {
    return retype_aliases_.contains(id.as_string());
  }
  /// How one scope binds a name: by an import, by anything else, or by a
  /// `global`/`nonlocal` declaration handing it to an outer scope.
  struct scope_bindings
  {
    bool by_import = false;
    bool by_other = false;
    bool declared_outer = false;
  };
  /// The bindings of @p name in @p module's own scope, with declared_outer
  /// meaning that a function rebinds it through `global`.
  static scope_bindings
  module_scope_bindings(const nlohmann::json &module, const std::string &name);
  /// The dunder method a binary operator such as "Add" calls, or "".
  static std::string op_to_dunder(const std::string &op);

  /// Whether @p name, read at @p use inside @p function (null at module or
  /// class level), reads a binding made by an import (true), another binding
  /// (false), or none in this module (empty). @p global is
  /// module_scope_bindings for @p name. With @p in_order, @p use runs in source
  /// order at module level, and an import must complete before it. Throws when
  /// the bindings leave that undecided.
  static std::optional<bool> binding_is_import(
    const nlohmann::json &module,
    const scope_bindings &global,
    const nlohmann::json *function,
    bool in_class,
    bool in_order,
    const std::string &name,
    const nlohmann::json &use);
  /// Whether @p receiver, a Name read by the call at @p use, is bound in its
  /// scope by something other than an import, so that it is not the module
  /// of the same name. Throws when the bindings leave that undecided.
  bool name_shadows_module(
    const nlohmann::json &receiver,
    const nlohmann::json &use) const;
  /// Whether @p receiver of the call at @p use is the imported module
  /// @p module_name rather than a binding that shadows it.
  bool is_module_receiver(
    const std::string &module_name,
    const nlohmann::json &receiver,
    const nlohmann::json &use) const;
  std::string current_module_name() const;

  /// The function that @p alias, a global of an imported module, is bound to
  /// when its module binds it once, by an assignment, and no attribute of
  /// that name is written anywhere; null otherwise.
  const symbolt *module_alias_target(const symbolt &alias) const;

  /// The file of the module named @p module_name, looked up by its own name:
  /// unlike get_imported_module_path, an alias bound in another module cannot
  /// stand in for it. Empty when the module was not collected.
  std::string module_file(const std::string &module_name) const
  {
    const auto pooled = module_ast_pool_.find(module_name);
    return pooled == module_ast_pool_.end()
             ? std::string()
             : pooled->second.value("filename", std::string());
  }

  const std::string
  get_imported_module_path(const std::string &module_name) const
  {
    if (imported_modules.contains(module_name))
      return imported_modules.at(module_name);

    return {};
  }

  // The symbol an annotated assignment to `name` creates.
  symbolt create_assigned_symbol(
    const std::string &module,
    const std::string &name,
    const symbol_id &sid,
    const locationt &location,
    const typet &type,
    bool is_global) const;

  symbolt create_symbol(
    const std::string &module,
    const std::string &name,
    const std::string &id,
    const locationt &location,
    const typet &type) const;

  // Register a ``void name(void)`` C intrinsic in the Python symbol
  // table if not already present. Used for ESBMC built-ins whose bodies
  // live in the C library (cprover_library) but whose call sites are
  // synthesised by the Python frontend (atomic_begin/end, yield, the
  // pthread main hooks, __pyt_*); the C-style ``c:@F@<name>`` id is
  // needed so c2goto's linker resolves the call to the library body.
  void ensure_void_void_intrinsic(
    const std::string &name,
    const locationt &location);

  exprt make_char_array_expr(
    const std::vector<unsigned char> &string_literal,
    const typet &t);

  /// A class used as a value (`x = int`, `type(v)`): its name as a char array,
  /// also held in `value` for the folds that read it back.
  exprt make_class_object(const std::string &name);

  /// The runtime class value (#8390) of the class `name`.
  exprt class_value(const std::string &name);
  /// `e` as a runtime class value when it is one, a class object, or a
  /// conditional between such; nil otherwise.
  exprt as_class_value(const exprt &e);
  /// `is`, `is not`, `==` or `!=` with a runtime class value on a side; nil
  /// when neither side is one.
  exprt compare_class_values(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs);
  /// `[A, B][i]` over classes only, as the runtime class value `i` selects;
  /// nil for any other expression.
  exprt listed_class_value(const nlohmann::json &node);
  /// Whether assigning `rhs` to the variable `ast_node` targets makes that
  /// variable a runtime class value: a class on one of several paths.
  bool binds_runtime_class(const nlohmann::json &ast_node, const exprt &rhs);
  /// Whether the assignment's target type is settled without the usual
  /// adjustments: a subscript keeps its own, and a variable that
  /// binds_runtime_class takes the class-value type, as does `rhs`.
  bool settle_target_type(
    symbolt *lhs_symbol,
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &ast_node);

  /// The category get_expr converts @p element as; CLASS_MRO for
  /// `Cls.__mro__` on a class whose MRO is known.
  ExpressionType expression_type(const nlohmann::json &element) const;

  /// `Cls.__mro__` as a tuple of class objects.
  exprt class_mro_tuple(const nlohmann::json &element);

  static bool is_class_object(const exprt &expr)
  {
    return expr.is_constant() && expr.type().is_array() &&
           !expr.get("value").empty();
  }

  exprt get_literal(const nlohmann::json &element);

  locationt get_location_from_decl(const nlohmann::json &element) const;

  void copy_location_fields_from_decl(
    const nlohmann::json &from,
    nlohmann::json &to) const;

  exprt handle_string_comparison(
    const std::string &op,
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &element);

  /// `lhs op rhs` by exact value when one operand is an int and the other a
  /// float; nil for any other pair or op.
  static expr2tc exact_int_float_relation(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    bool pure_reads = false);

  exprt int_float_comparison(
    const std::string &op,
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &element);

  expr2tc member_equal(const expr2tc &a, const expr2tc &b) const;

  bool scalar_order(
    exprt a,
    exprt b,
    const nlohmann::json &element,
    expr2tc &lt,
    expr2tc &eq);

  size_t unordered_tuple_component(
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &element);

  void raise_on_unordered_tie(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    size_t unordered,
    const expr2tc &prefix_eq,
    const nlohmann::json &element);

  python_typechecking &get_typechecker();
  const python_typechecking &get_typechecker() const;

  /// Enters a contract clause or loop invariant, staying entered when already
  /// inside one. Returns the previous state for @ref restore_contract_clause.
  bool enter_contract_clause(bool entering)
  {
    return std::exchange(in_contract_clause_, in_contract_clause_ || entering);
  }
  void restore_contract_clause(bool saved)
  {
    in_contract_clause_ = saved;
  }
  bool in_contract_clause() const
  {
    return in_contract_clause_;
  }
  size_t current_block_statement_count() const
  {
    return current_block ? current_block->operands().size() : 0;
  }

  /// The class a variable was last assigned as a value (`x = int`), or null.
  /// Kept here rather than read back from the symbol's value, which the IREP2
  /// seam cannot carry in this shape (docs/roadmap/scope-python-irep2.md §14).
  const std::string *class_object_name(const irep_idt &id) const
  {
    auto it = class_object_names_.find(id);
    return it == class_object_names_.end() ? nullptr : &it->second;
  }

  exprt once_bound_int(const nlohmann::json &node, const exprt &value) const;

  static std::string extract_class_name_from_tag(const std::string &tag_name);

  // The class name `t` names, or empty when it is neither a struct nor a
  // `tag-<Class>` symbol reference.
  static std::string class_name_of(const type2tc &t);
  static std::string class_name_of(const typet &t);

  /// The struct of the tuple every `return` of @p function gives, or
  /// empty_typet.
  typet returned_tuple_shape(const nlohmann::json &function);

private:
  // Hoists @p operand once and plants @p emit_guards over its value where the
  // operand is evaluated, also inside an and/or tail or a while test.
  exprt guard_operand(
    exprt operand,
    const nlohmann::json &element,
    const std::string &prefix,
    const std::function<void(const expr2tc &, const locationt &)> &emit_guards);

  // Functions whose return type is a guess from their return statements (an
  // expression counts as a double).
  std::set<std::string> guessed_return_functions_;
  void note_guessed_return(const nlohmann::json &function_node);
  typet any_return_type(const nlohmann::json &function_node);

  friend class bounded_math;
  friend class complex_handler;
  friend class function_call_expr;
  friend class numpy_call_expr;
  friend class numpy_random;
  friend class numpy_nditer;
  friend class function_call_builder;
  friend class type_handler;
  friend class python_list;
  friend class string_handler;
  friend class tuple_handler;
  friend class dynamic_type_handler;
  friend class python_typechecking;
  friend class python_class_builder;
  friend class python_dict_handler;
  friend class python_set;
  friend class python_exception_handler;
  friend class get_expr_depth_guard;
  friend class python_converter_test_access;

  template <typename Func>
  decltype(auto) with_ast(const nlohmann::json *new_ast, Func &&f)
  {
    const nlohmann::json *old_ast = ast_json;
    ast_json = new_ast;
    auto result = f();
    ast_json = old_ast;
    return result;
  }

  void load_c_intrisics(code_blockt &block);

  bool rhs_skips_type_probe(const nlohmann::json &value) const;
  void get_var_assign(const nlohmann::json &ast_node, codet &target_block);

  void preregister_global_variables(const nlohmann::json &ast_body);

  /// None/Optional redesign (step A/B): if `annotation` is a nullable reference
  /// to a user class — `Optional[Class]` or `Class | None` — return the user
  /// class name; else "". Callers form `Class*` and build the class on demand
  /// (so its struct symbol is complete, not a null/incomplete stub) per plan
  /// section 10.
  std::string annotated_optional_class(const nlohmann::json &annotation) const;

  typet
  resolve_variable_type(const std::string &var_name, const locationt &loc);

  void get_compound_assign(const nlohmann::json &ast_node, codet &target_block);
  void rebind_compound_target_to_float(
    const nlohmann::json &target,
    exprt &stored,
    exprt &rhs,
    const locationt &loc,
    codet &target_block);
  void store_compound_result(
    const nlohmann::json &target,
    const exprt &lhs,
    exprt rhs,
    const locationt &loc,
    codet &target_block);

  /// The symbol for @p name in an enclosing function's scope, or null. Python
  /// resolves a name a nested function only reads or mutates against the
  /// enclosing scope; only a bare-name assignment binds a new local.
  symbolt *find_symbol_in_enclosing_scopes(const std::string &name);

  symbolt *resolve_subscript_base_symbol(
    const nlohmann::json &target,
    const std::string &name,
    symbolt *found);

  /// Stand the static bounds check down for a list rebound by `xs += [...]`,
  /// whose declaring literal no longer describes it.
  void mark_augassign_list_escaped(const exprt &lhs, const exprt &rhs);

  void
  get_return_statements(const nlohmann::json &ast_node, codet &target_block);
  void get_return_with_conditional_spelling(
    const nlohmann::json &ast_node,
    codet &target_block);

  void get_function_definition(const nlohmann::json &function_node);

  bool unpack_unresolved(
    const nlohmann::json &ast_node,
    const nlohmann::json &target,
    const exprt &rhs,
    codet &target_block);

  /// Returns @p call_expr, a call through `callee` whose function type is
  /// unknown, made to pass the defaults of a top-level function `callee` may
  /// hold whose parameters @p call leaves out. Refuses the path where it
  /// holds one taking a different number of parameters that defaults cannot
  /// make up: such a call raises no TypeError.
  exprt dispatch_mismatched_callees(
    const exprt &callee,
    const nlohmann::json &call,
    const side_effect_expr_function_callt &call_expr);

  /// The type of a call through a function value whose target the converter
  /// cannot tell, @p untyped unless it may give a tagged value.
  typet
  untyped_call_type(const nlohmann::json &call, const typet &untyped) const;

  /// @p call with its keyword arguments passed by position, for a call
  /// through a function value, which passes only positional arguments.
  /// Throws unless every function the value may hold has the same
  /// positional parameters and the keywords name, in order, the ones after
  /// the positional arguments.
  nlohmann::json keywords_as_positional(const nlohmann::json &call);

  void add_marked_callees(
    exprt &holds,
    const exprt &callee,
    const nlohmann::json &module,
    const nlohmann::json &body,
    const std::string &clazz) const;
  /// Refuses the path where the call @p call of @p element, which the
  /// preprocessor found may reach functions returning different types, goes
  /// to anything but a def it marked to return a tagged value.
  void guard_tagged_callee(const exprt &call, const nlohmann::json &element);
  /// Writes the body of the check guard_tagged_callee calls, once every
  /// module is converted.
  void define_tagged_callee();

  exprt get_function_body_or_unsupported(const nlohmann::json &function_node);

  /// Moves the declaration of each local first assigned in a nested block of
  /// @p body to the top, as a Python local belongs to its whole function.
  exprt hoist_local_declarations(exprt body) const;

  bool function_may_be_called(const nlohmann::json &function_node) const;

  void
  get_class_definition(const nlohmann::json &class_node, codet &target_block);

  exprt get_unary_operator_expr(const nlohmann::json &element);

  /// Walrus operator `(target := value)` (PEP 572): bind value to target as a
  /// side effect (emitted into the current block) and evaluate to that value.
  exprt get_named_expr(const nlohmann::json &element);

  /// True if a walrus operator (NamedExpr) appears anywhere in `node`'s tree.
  /// Used to refuse a walrus in conditionally evaluated positions (ternary
  /// branch, short-circuit operand) where the unconditional binding emitted by
  /// get_named_expr would be unsound.
  static bool contains_named_expr(const nlohmann::json &node);

  /// True if a walrus sits inside a lambda or comprehension within `node`.
  static bool contains_nested_scope_named_expr(const nlohmann::json &node);

  exprt get_binary_operator_expr(const nlohmann::json &element);
  /// Replaces @p operand, a literal sequence of classes subscripted by a
  /// constant, `[A, B][1]`, with the class it reads when @p cmp is `Is` or
  /// `IsNot` (#9800).
  void fold_class_subscript(const std::string &cmp, nlohmann::json &operand);
  /// `a.m == b.m` for methods of instances, or nothing for any other shape.
  std::optional<exprt> try_bound_method_compare(const nlohmann::json &element);
  /// The receiver of `name.m` naming a method, and `C.m` for the class C
  /// that defines it, or nothing.
  std::optional<std::pair<exprt, std::string>>
  bound_method_operand(const nlohmann::json &operand);
  exprt get_binary_operator_expr(
    const nlohmann::json &element,
    const nlohmann::json &left,
    const nlohmann::json &right,
    const std::string &op,
    exprt &lhs,
    exprt &rhs);
  exprt
  keep_operand_calls(const exprt &result, const exprt &lhs, const exprt &rhs);

  /// An operand whose type was erased to `void *`, about to be read as an int
  /// in arithmetic. When @p node may produce values of two known kinds, adds a
  /// check that it holds an int, which fails as unsupported otherwise. Returns
  /// the operand, held in a temporary when reading it has a side effect.
  exprt checked_erased_int(
    exprt operand,
    const nlohmann::json &node,
    const nlohmann::json &element);
  /// An operand whose type was erased to `void *`, about to meet a float in
  /// arithmetic. Its bits cannot be read back as a float, so a check that
  /// fails as unsupported guards it. Returns it converted to @p float_type.
  void coerce_erased_arith_operands(
    const nlohmann::json &element,
    const nlohmann::json &left,
    const nlohmann::json &right,
    exprt &lhs,
    exprt &rhs);
  exprt refused_erased_float(
    const exprt &operand,
    const typet &float_type,
    const nlohmann::json &element);
  /// The right operand of @p element; a `str %` operand is only probed.
  exprt get_right_operand_expr(
    const nlohmann::json &element,
    const nlohmann::json &right,
    const exprt &lhs);
  exprt get_right_operand_after_left(
    const nlohmann::json &element,
    const nlohmann::json &left,
    const exprt &left_value,
    const nlohmann::json &right,
    exprt &lhs);
  exprt build_power(exprt base, exprt exponent, const nlohmann::json &element);
  exprt refuse_rounded_int_power(
    exprt power,
    const exprt &base,
    const exprt &exponent,
    const nlohmann::json &element);
  exprt guard_int_quotient(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    exprt result,
    const nlohmann::json &element);
  exprt build_guarded_binop(
    const std::string &op,
    exprt lhs,
    exprt rhs,
    const nlohmann::json &element);
  exprt build_arithmetic_binop(
    const std::string &op,
    exprt lhs,
    exprt rhs,
    const nlohmann::json &element);
  /// The static types of the arguments a `str %` right operand supplies.
  std::vector<typet>
  percent_arg_types(const nlohmann::json &right, const exprt &rhs) const;
  /// The f-string @p joined with each formatted operand stored as it is
  /// evaluated, so its operands run once and in order.
  exprt get_fstring_in_order(const nlohmann::json &joined);
  /// `str % args` with a literal format: an f-string when an argument is not
  /// constant, otherwise folded to a literal.
  exprt get_percent_format_expr(
    const nlohmann::json &left,
    const std::vector<nlohmann::json> &args,
    const std::map<std::string, nlohmann::json> &mapping,
    const std::vector<typet> &arg_types);
  /// The literal \p left formatted with \p args, or "" on a path that is
  /// ended as unsupported because the formatting cannot be modelled.
  std::string percent_format_or_refusal(
    const nlohmann::json &left,
    const std::vector<nlohmann::json> &args,
    const std::map<std::string, nlohmann::json> &mapping);

  /// Coarse Python-level type category used to decide whether two operands
  /// in an `Eq`/`NotEq` comparison are cross-type (Python's rule: different
  /// types compare unequal without coercion, except within the numeric
  /// tower of `bool`/`int`/`float`/`complex`).
  ///
  /// Returns one of `"numeric"`, `"string"`, `"bytes"`, `"list"`, `"dict"`,
  /// `"tuple"`, or `""` when the category cannot be determined (unannotated
  /// `any_type` void*, or a user-defined class instance whose `__eq__` must
  /// still be dispatched). The caller MUST fall through to the existing
  /// handling on the empty result.
  std::string get_python_type_category(const typet &t) const;
  bool may_be_union(const exprt &value, const nlohmann::json &node) const;
  exprt char_operand_type_error(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right);

  bool is_bytes_literal(const nlohmann::json &element);

  // V.3: build the `is` identity equality in IREP2 (shared by the `is` and
  // `is not` paths); the public wrappers back-migrate once at the legacy seam.
  expr2tc build_is_equality(
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right);

  void refuse_uncached_int_identity(
    const expr2tc &lhs,
    const expr2tc &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right);

  exprt get_binary_operator_expr_for_is(
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right);

  exprt get_negated_is_expr(
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right);

  exprt get_resolved_value(const exprt &expr);

  exprt get_function_constant_return(const exprt &func_value);

  exprt resolve_function_call(const exprt &func_expr, const exprt &args_expr);

  exprt get_lambda_expr(
    const nlohmann::json &element,
    const std::vector<std::optional<typet>> &argument_types = {});

  codet convert_expression_to_code(exprt &expr);

  bool function_has_missing_return_paths(const nlohmann::json &function_node);

  bool function_is_generator(const nlohmann::json &function_node);

  bool returns_implicit_none(
    const nlohmann::json &function_node,
    const code_typet &type);

  /// The registry id of the list symbol the function \p call names returns
  /// last, or empty when it returns no list symbol.
  std::string returned_list_id(const exprt &call);

  exprt materialize_list_function_call(
    const exprt &expr,
    const nlohmann::json &element,
    codet &target_block);

  std::optional<typet> call_dict_value_type(const nlohmann::json &call);
  nlohmann::json called_def(const nlohmann::json &call) const;
  typet list_dict_value_type(
    const nlohmann::json &dict,
    std::set<std::string> followed = {});
  typet param_list_dict_value_type(const std::string &list);

  bool is_boolop_bound(const nlohmann::json &name);
  bool is_call_bound_dict(const nlohmann::json &name);

  symbolt create_return_temp_variable(
    const typet &return_type,
    const locationt &location,
    const std::string &func_name);

  // Stage 1 object-model migration (#3067): copy a constructed class *value*
  // onto a fresh non-expiring `__ESBMC_new_object` heap object and return the
  // pointer to it, so a `-> Cls` function can hand back a `Cls*` reference that
  // survives its frame. `current_func_return_type_` must be the migrated
  // pointer type. Used by both return paths in get_return_statements.
  exprt box_value_on_heap(
    const exprt &value,
    const locationt &location,
    codet &target_block);

  // Same, but boxing behind an explicit pointer type instead of
  // `current_func_return_type_` (e.g. `char (*)[N]` for a local string
  // array whose bytes must survive the frame, #5571).
  exprt box_value_on_heap(
    const exprt &value,
    const locationt &location,
    codet &target_block,
    const typet &ptr_type);

  void register_instance_attribute(
    const std::string &symbol_id,
    const std::string &attr_name,
    const std::string &var_name,
    const std::string &class_tag);

  /// Refuses @p name, a private name the scikit-learn model in @p file
  /// defines, when the program reads it: the ndarray or estimator the model
  /// stands in for has no such attribute. Other models, such as Decimal's,
  /// mirror private fields the real class has.
  void reject_model_private_name(
    const std::string &name,
    const std::string &file) const;
  /// reject_model_private_name for attribute @p attr_name of @p object_type.
  void reject_model_private_attribute(
    const typet &object_type,
    const std::string &attr_name) const;
  /// Refuses a read of `obj.attr` through the instance field when the class
  /// also has a class attribute `attr` and the instance write is not certain
  /// to have run: on a path that skipped it, CPython reads the class's.
  void reject_maybe_unset_instance_attr(
    bool instance_written,
    const symbolt &symbol,
    const std::string &var_name,
    const std::string &attr_name,
    const std::string &obj_type_name);

  bool attr_never_set_on(
    const std::string &var_name,
    const std::string &class_name,
    const std::string &attr_name);

  /// Whether `var_name.attr_name` may read a field of the instance. A store on
  /// another instance also adds the field to the class type (#9836).
  bool instance_may_have_attr(
    const struct_typet &class_type,
    const symbolt &symbol,
    const std::string &var_name,
    const std::string &obj_type_name,
    const std::string &attr_name);

  bool is_instance_attribute(
    const std::string &symbol_id,
    const std::string &attr_name,
    const std::string &var_name,
    const std::string &class_tag);

  exprt create_member_expression(
    const symbolt &symbol,
    const std::string &attr_name,
    const typet &attr_type);

  typet clean_attribute_type(const typet &attr_type);

  /// The name under which the element types of the list in attribute @p attr of
  /// a @p class_name are recorded: the class in its MRO that declares the
  /// attribute, and the attribute.
  std::string attribute_list_id(
    const std::string &class_name,
    const std::string &attr) const;

  /// The attribute @p attr, of type @p type, of the instance @p object. A list
  /// gets the name its element types are recorded under: without one, the lists
  /// of all attributes would share one record.
  exprt attribute_member(
    const expr2tc &object,
    const typet &type,
    const std::string &attr) const;

  std::string create_normalized_self_key(const std::string &class_tag);

  /// The class-level symbol for `attr_name` on `class_name` or one of its
  /// direct bases, or null if none is declared.
  symbolt *find_class_attribute_symbol(
    const std::string &class_name,
    const std::string &attr_name);

  /// The body of the function being converted, or the module's.
  nlohmann::json current_scope_body() const;

  /// The number bindings of `name` in the scope being converted that are
  /// live at line `before`: the ones that reach it, or with `include_later`
  /// also the ones that share its storage further on.
  std::vector<dynamic_type_detail::numeric_bindingt> scope_numeric_bindings(
    const std::string &name,
    int before,
    bool include_later) const;
  std::string call_number_kind(const nlohmann::json &call) const;
  mutable std::unordered_map<std::string, std::string> call_number_kinds_;
  std::string source_position(const nlohmann::json &node) const;
  /// The kind of number, "int" or "float", that the augmented assignment at a
  /// source_position stores, for scope_numeric_bindings.
  std::unordered_map<std::string, std::string> augassign_kinds_;
  void
  record_augassign_kind(const nlohmann::json &statement, const exprt &stored);
  bool has_only_exact_int_bindings(const std::string &name) const;
  /// How many converted reads of a symbol keep it an int, so that promoting
  /// the symbol to a float afterwards would truncate them.
  std::unordered_map<std::string, unsigned> int_reads_;
  void record_int_read(const nlohmann::json &element, const exprt &read);
  void forgive_retypable_int_read(
    const nlohmann::json &element,
    const nlohmann::json &operand,
    const exprt &read,
    const exprt &other,
    const std::string &op);

  void reject_inexact_number_join(
    const nlohmann::json &element,
    const exprt &expr) const;

  // True iff `t` denotes a user-defined Python class struct — either the struct
  // itself or a `symbol_typet("tag-<Class>")` reference to it (robust to
  // whether the struct has been built yet). Excludes the list/dict/object model
  // structs.
  bool is_user_class_struct_type(const typet &t);

  // True iff `t` is a user class the object model migrates to the heap and
  // stores in a container as a `Class*`. A reserved `__ESBMC` name opts out:
  // the push and read paths must agree on which classes stay inline, so both
  // gate on this one predicate (#7685).
  bool is_heap_migrated_class_type(const typet &t);

  // True iff `t` is a pointer to a user-defined class struct (a migrated
  // `Class*` instance). Used to gate the object-model migration's
  // None-keeps-Class* and dunder-dispatch-through-pointer paths to real
  // classes.
  bool is_user_class_pointer(const typet &t);

  // After `x` is retyped from a class struct to the class reference by
  // `x = call(...)`, pass `x` itself where the call took `&x` (#9624).
  void pass_reference_receiver(
    exprt &rhs,
    const exprt &lhs,
    const typet &old_lhs_type);

  // The preprocessor lowers list() of an instance it can type to a
  // comprehension; the generic builder would reinterpret any other instance
  // as a list, so refuse it.
  void refuse_list_of_instance(const typet &t);

  /// Whether an object of type @p type is an instance of a class that has
  /// neither __lt__ nor __gt__, so that ordering two of them raises TypeError.
  bool is_unordered_instance(const typet &type);

  // @p operation calls one of @p dunders on the objects it handles, but its
  // model compares them without the call, so an exception or assert in a
  // user's method would be missed. Where @p t is an instance of a class that
  // may define one, report @p operation as unsupported and end the path.
  // Returns whether it did.
  bool refuse_skipped_dunder(
    const typet &t,
    const std::vector<std::string> &dunders,
    const std::string &operation,
    const locationt &loc);
  // The same for a value @p operation hashes with __hash__.
  bool refuse_skipped_hash(
    const typet &t,
    const std::string &operation,
    const locationt &loc);
  // Raise TypeError where @p key, which a set, a dict or hash() hashes, is sure
  // to be a list, a set or a dict, or a tuple that holds one.
  void raise_if_unhashable(const nlohmann::json &key);
  // The same for the element types recorded for the container @p id.
  bool refuse_skipped_element_dunder(
    const std::string &id,
    const std::vector<std::string> &dunders,
    const std::string &operation,
    const locationt &loc);

  // Widen a symbol rebound from a non-class placeholder (None, Any, a bare
  // scalar) to a class-pointer binding. Only those types are widened: a
  // struct-shaped one may already back an expression built elsewhere.
  void retype_placeholder_to_class(symbolt &sym, const typet &new_type);

  bool is_identity_function(
    const exprt &func_value,
    const std::string &func_identifier);

  exprt handle_none_comparison(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs);

  /// Binary operation with a None operand: raises for the operators CPython
  /// rejects, otherwise defers to handle_none_comparison (#6260).
  exprt handle_none_operand(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs);

  void raise_on_optional_none(
    const std::string &op,
    const exprt &lhs_none,
    const exprt &rhs_none,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &element);

  /// Rewrites `sl.start/stop/step is/is not None` to a check of the
  /// corresponding `has_start/has_stop/has_step` flag on __ESBMC_PySliceObj.
  /// Returns `nil_exprt()` when the operands are not a slice-member access
  /// paired with a None literal, so the caller continues with default
  /// None-comparison handling.
  exprt try_lower_slice_member_is_none(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs);

  symbolt &create_tmp_symbol(
    const nlohmann::json &element,
    std::string var_name,
    const typet &symbol_type,
    const exprt &symbol_value);

  /// Same as above, but for callers that already have a resolved
  /// `locationt` (e.g. string_handler's nondet-fallback materialisation)
  /// rather than an AST node to derive one from.
  symbolt &create_tmp_symbol(
    const locationt &location,
    std::string var_name,
    const typet &symbol_type,
    const exprt &symbol_value);

  exprt get_logical_operator_expr(const nlohmann::json &element);
  exprt bind_boolop_operand(
    const exprt &operand,
    const nlohmann::json &element,
    code_blockt &binding);
  bool reads_shared_storage(const exprt &e);
  static bool may_write(const exprt &code, const exprt &read, bool shared);
  static exprt with_binding(code_blockt binding, const exprt &value);
  exprt current_storage(const exprt &value, bool hoist);
  exprt read_stored_str(const exprt &value);
  void keep_argument(
    const nlohmann::json &call,
    exprt &arg,
    bool hoist,
    code_blockt &planted,
    code_blockt *before_next);
  bool is_literal_of(
    const nlohmann::json &value,
    const typet &type,
    const nlohmann::json *scope);
  /// The names is_literal_of() is looking at.
  std::set<std::string> literal_names_;
  bool binds_only_literals(
    const nlohmann::json &node,
    const std::string &name,
    const typet &type,
    const nlohmann::json *scope = nullptr);
  const nlohmann::json &scope_statements(const symbolt &symbol) const;
  bool rebound_across_scopes(const symbolt &symbol);
  bool may_be_rebound(const nlohmann::json &call, const exprt &arg);
  exprt detach_argument(const nlohmann::json &call, const exprt &arg);
  exprt convert_argument(
    const nlohmann::json &call,
    const nlohmann::json &node,
    exprt::operandst &args,
    size_t slot);
  void convert_held_call(
    const nlohmann::json &element,
    exprt callee,
    side_effect_expr_function_callt &call);

  exprt convert_boolop_operands(
    const nlohmann::json &element,
    exprt &logical_expr,
    std::vector<code_blockt> &effects,
    bool &contains_non_boolean);

  exprt get_value_expr(const nlohmann::json &node);
  exprt constructed_boolop_operand(const nlohmann::json &operand);
  exprt get_boolop_operand(
    const nlohmann::json &operand,
    std::vector<code_blockt> &effects);

  exprt lower_short_circuit_boolop(
    exprt &logical_expr,
    const std::vector<code_blockt> &effects,
    const std::function<exprt(const exprt &)> &truthy,
    const nlohmann::json &element);

  void emit_unguarded_boolop_effects(const std::vector<code_blockt> &effects);

  void guard_boolop_operands(
    exprt &logical_expr,
    const std::vector<code_blockt> &effects,
    const std::function<exprt(const exprt &)> &truthy,
    const nlohmann::json &element);

  exprt emit_guarded_boolop(
    const exprt &logical_expr,
    const std::vector<code_blockt> &effects,
    const std::function<exprt(const exprt &)> &truthy,
    const locationt &location);

  /// The and/or test of an if or while as one flat condition, which the
  /// coverage modes instrument operand by operand. A later operand whose
  /// conversion plants statements (a walrus binding, a bounds check) is
  /// guarded by the operands before it instead.
  exprt get_flat_boolop_test(
    const nlohmann::json &test_node,
    const std::function<exprt(const exprt &, const nlohmann::json &)> &to_bool);

  exprt get_conditional_stm(const nlohmann::json &ast_node);

  /**
   * @brief Converts `x = a if c else b`, whose two branches are literals of
   * incompatible kinds, as the `if`/`else` statement spelling of the same
   * code, so the dynamic-type tagging that spelling already gets applies
   * here too. Tagging the target around the ternary instead would store the
   * already-collapsed value under a single type id, which is what hid the
   * TypeError obligation (github #8263). A branch instantiating a class is
   * rewritten too: its constructor initialises the target in place and
   * yields no value for the ternary to select (github #8502). True if it
   * rewrote the assignment.
   */
  bool rewrite_divergent_conditional_assign(
    const nlohmann::json &ast_node,
    codet &target_block);

  /// `a and b` as `b if a else a`, and `a or b` as `a if a else b`, when the
  /// operands have incompatible literal kinds and `a`, read twice, has no
  /// side effect; null otherwise (#10143).
  nlohmann::json
  divergent_boolop_as_conditional(const nlohmann::json &boolop) const;

  std::string instantiated_class(const nlohmann::json &value) const;

  bool ternary_needs_if_spelling(const nlohmann::json &ifexp) const;
  void reject_divergent_attribute_classes(
    const nlohmann::json &target,
    const nlohmann::json &ifexp) const;

  bool is_coverage_mode() const;

  bool is_assert_fold_disabled() const;

  bool is_pytest_generation_mode() const;

  bool is_model_file(const nlohmann::json &node) const;

  /// True when @p file is one of the program's own first-class source files
  /// (the entry file or one of the extra positional command-line files,
  /// github #6211) rather than an operational model or an `import`ed
  /// module. Shared by every check that used to compare against
  /// `main_python_file` alone before extra command-line files existed.
  bool is_program_file(const std::string &file) const;

  /// Applies dict_argument to the arguments @p args of a call of a function of
  /// type @p type.
  void coerce_dict_arguments(
    const nlohmann::json &element,
    const code_typet &type,
    exprt::operandst &args);

  exprt get_function_call(const nlohmann::json &ast_block);
  exprt dict_argument(
    const nlohmann::json &element,
    const typet &dict_type,
    const exprt &arg);
  void coerce_struct_argument(
    const nlohmann::json &element,
    const typet &param_type,
    const typet &arg_actual_type,
    exprt &arg);
  /// A Call expression: folded into the caller when it passes a numpy view
  /// to a simple function, converted as a call otherwise.
  exprt get_call_expr(const nlohmann::json &element);

  /// Lowers len(obj) when obj is a class instance -- dispatching to its
  /// __len__, or raising TypeError as CPython does when it defines none.
  /// Returns nil when @p element is not such a call.
  exprt get_len_on_class_instance(const nlohmann::json &element);
  std::string lenless_type(const nlohmann::json &len_call);
  static bool is_pure_read(const nlohmann::json &node);
  exprt
  get_len_on_list_element(const nlohmann::json &arg, const locationt &location);
  exprt get_len_on_bound_instance(
    const nlohmann::json &arg,
    const nlohmann::json &element);
  exprt get_len_on_computed_instance(
    const nlohmann::json &arg,
    const locationt &location);
  static exprt list_element_type_id(const exprt &value);
  std::size_t count_user_classes();
  exprt checked_len_result(const exprt &len_call, const locationt &location);

  // len(v) where v is a pointer-backed numpy view (ADR-NP-003 etapa 2, 1-D
  // slice views). Split out of get_function_call() to keep that already
  // large function's own decision count from growing further; see
  // converter_funcall.cpp for the full rationale.
  std::optional<exprt>
  try_get_numpy_pointer_view_len(const nlohmann::json &element);
  std::optional<exprt>
  try_get_numpy_named_pointer_view_len(const nlohmann::json &arg) const;
  std::optional<exprt> try_get_numpy_subscript_pointer_view_len(
    const nlohmann::json &arg,
    const nlohmann::json &element);

  // v.shape / v.ndim where v is a pointer-backed numpy view (ADR-NP-003
  // etapa 2, 1-D slice views): unwrapping the pointer only reaches the
  // scalar element type, not a shape, so the view's own tracked logical
  // length is used instead. Split out of get_expr() to keep that already
  // large function's own decision count from growing further; see
  // converter_expr.cpp for the full rationale. Returns std::nullopt for
  // any other attribute or an untracked symbol, so the caller falls
  // through to the existing array/list handling.
  std::optional<exprt> try_get_numpy_pointer_view_shape_attr(
    const symbolt &symbol,
    const std::string &attr_name);

  // v.shape / v.ndim / v.size where v is a 2-D+ numpy array parameter: its
  // full logical shape is tracked in numpy_param_shapes_ (populated by
  // register_function_argument before the C-ABI row-pointer decay erases the
  // outer dimension). Mirrors try_get_numpy_pointer_view_shape_attr's split
  // reasoning. Returns std::nullopt for any other attribute or an untracked
  // symbol, so the caller falls through to the existing array/list handling.
  std::optional<exprt> try_get_numpy_param_shape_attr(
    const symbolt &symbol,
    const std::string &attr_name);

  // Tries try_get_numpy_pointer_view_shape_attr then
  // try_get_numpy_param_shape_attr, so get_expr's own Attribute dispatch
  // needs a single `if` for both tracked-shape sources instead of growing
  // its own decision count by one per source.
  std::optional<exprt>
  try_get_numpy_shape_attr(const symbolt &symbol, const std::string &attr_name);

  std::optional<std::vector<std::size_t>>
  tracked_numpy_shape_from_name(const std::string &name) const;

  std::optional<std::vector<std::size_t>>
  numpy_shape_from_indexed_decl(const std::string &name) const;

  exprt numpy_shape_attr_expr(
    const std::vector<std::size_t> &shape,
    const std::string &attr_name);

  std::optional<std::vector<std::size_t>>
  get_numpy_constructor_shape(const nlohmann::json &node) const;

  std::optional<exprt> try_get_numpy_value_shape_attr(
    const exprt &base_expr,
    const nlohmann::json &base_node,
    const std::string &attr_name);

  std::optional<exprt>
  try_get_numpy_shape_subscript(const nlohmann::json &element) const;

  std::optional<exprt> try_get_numpy_tracked_value_shape_attr(
    const exprt &base_expr,
    const nlohmann::json &base_node,
    const std::string &attr_name);

  void reject_numpy_shape_attr_on_nonobject_call_result(
    const exprt &base_expr,
    const nlohmann::json &base_node,
    const std::string &attr_name);

  bool should_reject_numpy_shape_attr_on_symbol(
    const symbolt &symbol,
    const std::string &attr_name);

  std::optional<exprt> try_get_numpy_bool_mask_rows_shape_attr(
    const exprt &base_expr,
    const typet &base_type,
    const std::string &attr_name);

  exprt get_block(
    const nlohmann::json &ast_block,
    bool is_function_body = false,
    bool is_loop_body = false);

  exprt get_static_array(const nlohmann::json &arr, const typet &shape);

  void adjust_statement_types(exprt &lhs, exprt &rhs) const;

  symbol_id create_symbol_id() const;

  /**
   * @brief Locate the function `--function` names, and the class owning it.
   *
   * Searches the module body and, for a method, the body of each class. A
   * method is named either `Class.method` or, when only one class defines it,
   * by its bare name. Only the module body used to be searched, so a method
   * could not be given an entry harness at all.
   *
   * @param owning_class Set to the class name for a method, cleared otherwise
   * @throws std::runtime_error if the name is missing, ambiguous, or names an
   *         instance method, whose `self` the harness cannot build
   */
  void find_entry_function(
    const std::string &target,
    nlohmann::json &node,
    std::string &owning_class) const;

  symbol_id create_symbol_id(const std::string &filename) const;

  void promote_int_to_float(exprt &op, const typet &target_type) const;

  void handle_float_division(exprt &lhs, exprt &rhs, exprt &bin_expr) const;

  exprt get_tuple_expr(const nlohmann::json &element);

  /**
   * @brief Build a Python slice object from a `Slice` AST node.
   *
   * Lowers `lower`, `upper` and `step` into integer fields of a
   * `PySliceObject` struct constant; absent components leave their integer
   * field zero and clear the corresponding `has_*` flag.
   */
  exprt build_slice_object(const nlohmann::json &slice_node);

  /**
   * @brief Build a Python slice object from a `slice()` builtin call.
   *
   * Supports the one-, two- and three-argument forms; missing trailing
   * arguments and explicit `None` arguments are recorded via the `has_*`
   * flags. Both lowering paths share the same `PySliceObject` shape.
   */
  exprt build_slice_from_args(
    const nlohmann::json &args,
    const nlohmann::json &source_node);

  std::pair<exprt, exprt>
  resolve_comparison_operands_internal(const exprt &lhs, const exprt &rhs);

  bool
  has_unsupported_side_effects_internal(const exprt &lhs, const exprt &rhs);

  TypeFlags infer_types_from_returns(const nlohmann::json &function_body);

  void process_function_arguments(
    const nlohmann::json &function_node,
    code_typet &type,
    const symbol_id &id,
    const locationt &location);

  // Records a numpy array parameter's pre-decay shape (when 2-D+) and its
  // tracked-array-symbol status once its arg_id is known. Split out of
  // register_function_argument to keep that function's own decision count
  // down -- both conditions live in here instead of as two more `if`s there.
  void track_numpy_param(
    const std::string &arg_id,
    const std::optional<std::vector<std::size_t>> &numpy_param_full_shape,
    bool numpy_array_param,
    const typet &array_type);

  // A numpy array parameter decays to a pointer; element-wise arithmetic
  // reads it back through its pre-decay array type.
  exprt numpy_param_as_array(const exprt &operand) const;
  exprt
  numpy_view_operand_as_array(const nlohmann::json &node, const exprt &operand);
  void numpy_view_operands_as_arrays(
    const nlohmann::json &element,
    const nlohmann::json &left,
    const nlohmann::json &right,
    exprt &lhs,
    exprt &rhs);
  std::optional<exprt> numpy_string_elementwise_compare(
    const nlohmann::json &element,
    const exprt &lhs,
    const exprt &rhs);
  std::optional<exprt> numpy_equality_result(
    const std::string &op,
    const nlohmann::json &element,
    const exprt &lhs,
    const exprt &rhs);
  void hoist_complex_view_reads(exprt &lhs, exprt &rhs);
  std::optional<exprt> try_numpy_attribute_expr(const nlohmann::json &element);
  bool store_through_numpy_view(
    const nlohmann::json &target,
    const exprt &lhs,
    const exprt &rhs,
    const locationt &location,
    codet &target_block);
  exprt snapshot_left_operand(
    const nlohmann::json &left,
    const exprt &lhs,
    const nlohmann::json &right,
    bool right_runs_user_code = false);
  bool may_rebind_left(
    const nlohmann::json &left,
    const exprt &lhs,
    const nlohmann::json &right,
    bool right_runs_user_code) const;
  bool calls_user_code(const nlohmann::json &node) const;
  exprt
  materialize_numpy_arithmetic(const nlohmann::json &node, const exprt &value);
  std::optional<std::vector<std::size_t>>
  numpy_param_shape(const std::string &symbol_id) const;

  size_t register_function_argument(
    const nlohmann::json &element,
    code_typet &type,
    const symbol_id &id,
    const locationt &location,
    bool is_keyword_only);

  /// Give the nested function @p id its own static cell for each free variable
  /// that resolves to a local of the enclosing function, and return the
  /// statements that bind those cells where the `def` executes.
  ///
  /// A nested `def` becomes a standalone GOTO function, so a free variable it
  /// reads resolves (converter_symbols.cpp's scope walk) to the enclosing
  /// function's own local. Once the closure outlives that frame the read is
  /// unconstrained, so `make_adder(5)(3) == 8` fails (#6256). The cell is
  /// static, so it survives the frame; the binding poisons it with a nondet
  /// value when a second instantiation disagrees, since a Python function
  /// value is one static symbol here (#6640) and cannot hold per-closure state.
  code_blockt create_capture_cells(
    const nlohmann::json &function_node,
    const symbol_id &id,
    const locationt &location);

  code_blockt bind_capture_cells(
    const std::set<std::string> &free_names,
    const std::string &enclosing_scope,
    const std::string &func_id,
    const locationt &location);

  /// Cell bindings produced by the last nested `get_function_definition`,
  /// drained by get_block where the `def` statement sits.
  code_blockt pending_captures_;

  /// The FunctionDef currently being converted, seen from a nested def as its
  /// enclosing scope. Null at module level.
  const nlohmann::json *enclosing_function_node_ = nullptr;

  /**
   * @brief Infer a numpy-array parameter's concrete array type by scanning
   * call sites of @c func_name across the module and returning the shape of
   * the first resolvable numpy-array argument fed to @c param_index (other
   * call sites are not cross-checked for consistency).
   *
   * Mirrors, at a smaller scope, the call-site-driven retyping already used
   * by `python_param_annotations::propagate_tuple_list_params`: a numpy
   * array assigned via `np.array([...])` and passed straight through, or
   * forwarded via another function's own array-typed parameter, resolves to
   * that array's shape/type. Parameters fed only non-array arguments, or
   * whose shape can't be determined this way, are left alone (defaulting to
   * `Any`/list as before) so the boundary check in
   * `function_call/expr.cpp` can reject the mismatch explicitly.
   *
   * @param visiting Tracks in-progress (function, index) pairs to guard
   * against infinite recursion on mutually forwarding functions.
   */
  bool try_infer_numpy_param_type(
    const std::string &func_name,
    size_t param_index,
    typet &out,
    std::set<std::string> &visiting) const;

  // A call-site argument that resolves to a numpy array's element type: a
  // literal `np.array([...])` call (is_numpy_array_literal_call), or a
  // `Call` to a user function whose body unconditionally returns one
  // (numpy_array_literal_return in converter_funcdef.cpp). nullopt for
  // anything else. Replaces try_infer_numpy_param_type's own former
  // is_numpy_array_literal_call() check one-for-one (same call count there)
  // instead of adding a second, separate dispatch branch for the `Call`
  // case, to keep that function's own decision count down.
  std::optional<typet>
  numpy_elementwise_return_type(const nlohmann::json &func_def) const;
  std::optional<typet> numpy_narrow_read_type(
    const nlohmann::json &arg,
    const std::string &enclosing) const;
  std::optional<typet> numpy_scalar_param_type(
    const std::string &func_name,
    std::size_t param_index) const;
  std::optional<typet> numpy_scalar_of_binop(
    const nlohmann::json &function_node,
    const nlohmann::json &value) const;
  std::optional<typet> numpy_scalar_of_element(
    const nlohmann::json &function_node,
    const nlohmann::json &value) const;
  void record_numpy_scalar_return(
    const nlohmann::json &function_node,
    code_typet &type,
    symbolt &function);
  void apply_numpy_scalar_param_type(
    const std::string &arg_name,
    bool numpy_array_param,
    const std::string &function,
    std::size_t index,
    typet &arg_type) const;
  std::optional<typet> numpy_scalar_of_returned(
    const nlohmann::json &function_node,
    const nlohmann::json &value) const;
  std::optional<typet>
  numpy_scalar_return_type(const nlohmann::json &function_node) const;
  // Functions whose every return is one narrow element.
  std::map<std::string, typet> numpy_scalar_returns_;
  std::optional<typet> try_infer_numpy_array_arg_type(
    const nlohmann::json &arg,
    const nlohmann::json &module_body) const;

  /**
   * @brief True if some call site of @c callee (a function, or `C.m` for a
   * method or `C.__init__`) passes at @c param_index a bare `Name`
   * that its enclosing scope assigns genuinely incompatible literal kinds
   * across an if/else
   */
  bool try_infer_dynamic_param_type(
    const std::string &callee,
    const std::string &param_name,
    size_t param_index) const;

  /// try_infer_dynamic_param_type, also true when a call site forwards a
  /// parameter of its own enclosing function that is itself tagged.
  /// @p visiting holds the `callee#index` pairs being decided.
  bool infer_dynamic_param_forwarded(
    const std::string &callee,
    const std::string &param_name,
    size_t param_index,
    std::set<std::string> &visiting) const;
  bool reads_mixed_param_element(
    const std::string &name,
    const nlohmann::json &function,
    const std::string &callee) const;
  bool infer_nested_dynamic_param(
    const std::string &callee,
    const std::string &param_name,
    size_t param_index) const;

  /// The entry module imports \p callee of the module being converted by
  /// name and passes it, at \p param_index, a name that holds an int or a
  /// str by path.
  bool entry_module_passes_tagged(const std::string &callee, size_t param_index)
    const;

  typet ctor_param_attr_type(
    const std::vector<const nlohmann::json *> &module_bodies,
    const std::string &class_name,
    const std::string &param_name,
    int param_idx) const;

  void reject_one_sided_tagged_store(const exprt &lhs, const exprt &rhs) const;

  /// A bare `bytes` annotation carries no length, so its parameter type
  /// defaults to a zero-size array (register_function_argument). Recovers a
  /// concrete length by following each call site's argument for `func_name`
  /// at `param_index` back to a `nondet_bytes(N)` literal, directly, through
  /// one local-variable assignment, or forwarded through an intermediate
  /// function's own bytes parameter; disagreeing call sites leave the
  /// parameter untyped (returns false), same policy as
  /// try_infer_numpy_param_type.
  bool infer_bytes_param_size_from_call_sites(
    const std::string &func_name,
    size_t param_index,
    long long &out_size) const;
  bool infer_bytes_param_size_from_call_sites(
    const std::string &func_name,
    size_t param_index,
    long long &out_size,
    std::set<std::string> &visiting) const;

  /// `arg` is a bare `Name` that did not resolve locally: if it names one
  /// of `enclosing_function`'s own parameters, resolves that parameter's
  /// bytes size recursively instead.
  std::optional<long long> resolve_forwarded_bytes_param_size(
    const nlohmann::json &arg,
    const nlohmann::json &module_body,
    const std::string &enclosing_function,
    std::set<std::string> &visiting) const;

  /// A single call site's argument (at `param_index`) resolved to a bytes
  /// length: locally within the call's enclosing scope, or forwarded
  /// through that scope's own bytes parameter
  /// (resolve_forwarded_bytes_param_size).
  std::optional<long long> resolve_bytes_call_site_arg_size(
    const std::string &enclosing_function,
    const nlohmann::json &call,
    size_t param_index,
    const nlohmann::json &module_body,
    std::set<std::string> &visiting) const;

  /// Wraps infer_bytes_param_size_from_call_sites for
  /// register_function_argument: nullopt for `self`/`cls`, a non-bytes or
  /// already-sized parameter, or one with no single inferable size; otherwise
  /// the resolved `bytes` type.
  std::optional<typet> try_infer_bytes_param_size(
    const std::string &arg_name,
    const typet &arg_type,
    const symbol_id &id,
    size_t param_index) const;

  void validate_return_paths(
    const nlohmann::json &function_node,
    const code_typet &type,
    exprt &function_body);

  exprt compare_constants_internal(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs);

  exprt handle_indexed_comparison_internal(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs);

  exprt handle_type_mismatches(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs);

  using param_annotationst = std::unordered_map<std::string, nlohmann::json>;

  typet any_attribute_type(
    const nlohmann::json &stmt,
    const std::string &attr_name,
    const nlohmann::json &method,
    const param_annotationst &param_annotations);
  typet dict_get_optional_type(
    const nlohmann::json &value,
    const std::unordered_map<std::string, nlohmann::json> &param_annotations,
    const typet &fallback) const;
  bool is_tagged_value_expr(
    const nlohmann::json &value,
    const nlohmann::json &func_node,
    const struct_typet &clazz) const;
  typet self_attribute_type(
    const nlohmann::json &node,
    const struct_typet &clazz) const;
  struct self_store_count
  {
    size_t stores = 0;
    size_t tagged = 0;
    bool untagged = false;
  };
  void count_self_stores(
    const nlohmann::json &method,
    const nlohmann::json &node,
    const std::string &attr,
    const struct_typet &clazz,
    self_store_count &count) const;
  void tag_none_flagged_attributes(
    const nlohmann::json &class_node,
    struct_typet &clazz) const;
  typet unannotated_attribute_type(
    const nlohmann::json &value,
    const nlohmann::json &func_node,
    const struct_typet &clazz,
    const typet &fallback) const;
  void get_attributes_from_self(
    const nlohmann::json &func_node,
    struct_typet &clazz);
  typet numpy_call_type(const nlohmann::json &value);
  typet numpy_self_store_type(const nlohmann::json &stmt, std::string &attr);

  // Infer the static type of `class_name.attr_name` by scanning non-None
  // assignments to that attribute — both `self.attr = <rhs>` within the
  // class's own methods and `<var>.attr = <rhs>` at module scope where
  // `<var>` was assigned `class_name(...)`. Returns nil if no useful
  // information is found (caller falls back to any_type()).
  typet infer_attr_type_from_usage(
    const std::string &class_name,
    const std::string &attr_name);

  // The entry module, every imported module and the current one, each once.
  std::vector<const nlohmann::json *> reachable_module_bodies() const;

  // None when every write to an attribute named `attr_name` stores None, and
  // Optional[T] when they store None and literals of one scalar type T.
  // any_type() for any other write or a setattr call.
  typet none_attribute_type(const std::string &attr_name) const;

  bool held_by_reference(
    bool rhs_is_aliased_name,
    const std::string &attr_name,
    const typet &type,
    const std::string &annotated_type) const;

  // Attributes stored None that none_attribute_type could not type: those
  // whose every write is a plain store carry a None flag per instance, the
  // others are refused in arithmetic.
  mutable std::set<std::string> untyped_none_attributes_;
  mutable std::set<std::string> none_flagged_attributes_;

  void add_none_flag_component(
    struct_typet &clazz,
    const std::string &attr_name) const;
  exprt none_flag_of_attribute(const exprt &operand) const;
  void guard_none_attribute_operands(
    const std::string &op,
    const nlohmann::json &left,
    const nlohmann::json &right,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &element);
  void set_none_flag(
    const exprt &lhs,
    const nlohmann::json &ast_node,
    codet &target_block) const;

  /**
   * @brief Build a tuple struct type from an AST value node when the annotation
   *        is bare `tuple`.
   *
   * Walks a `Tuple` literal's elements and synthesises a struct_typet whose
   * components mirror the element types. Constants are typed by their JSON
   * kind; `Name` elements are resolved through @p param_annotations (used to
   * recover types of parameters referenced inside `__init__`-style bodies);
   * everything else falls back to `any_type()`. Returns `empty_typet()` when
   * the node is not a Tuple literal.
   *
   * @param value_node       AST node holding the RHS of `attr: tuple = <rhs>`.
   * @param param_annotations Parameter-name → annotation AST map for the
   *                          enclosing function (may be empty).
   * @param method           AST node of that function, whose locals are looked
   *                          up, or null.
   * @return A struct_typet tagged as a tuple, or empty_typet on failure.
   */
  typet infer_tuple_struct_from_value(
    const nlohmann::json &value_node,
    const std::unordered_map<std::string, nlohmann::json> &param_annotations,
    const nlohmann::json &method = nlohmann::json());
  typet tuple_element_type(
    const nlohmann::json &elt,
    const std::unordered_map<std::string, nlohmann::json> &param_annotations,
    const nlohmann::json &method);
  typet tuple_binop_type(
    const nlohmann::json &binop,
    const std::unordered_map<std::string, nlohmann::json> &param_annotations,
    const nlohmann::json &method);
  /// The type of @p elt, a unary or boolean operation, a comparison, a
  /// conditional, a call, a nested tuple or an attribute of self; typet() when
  /// it is not known.
  typet computed_element_type(
    const nlohmann::json &elt,
    const param_annotationst &params,
    const nlohmann::json &method);
  typet unary_element_type(
    const nlohmann::json &elt,
    const param_annotationst &params,
    const nlohmann::json &method);
  /// What the built-in, or the function annotated with a number type, that
  /// @p call names returns.
  typet called_element_type(
    const nlohmann::json &call,
    const param_annotationst &params,
    const nlohmann::json &method);
  /// The number type that every one of @p elts has, or typet().
  typet common_element_type(
    const std::vector<const nlohmann::json *> &elts,
    const param_annotationst &params,
    const nlohmann::json &method);
  /// The number type of the local @p name that one plain assignment binds.
  typet local_element_type(
    const nlohmann::json &name,
    const param_annotationst &params,
    const nlohmann::json &method);
  /// The number type of `self.attr` when its one store is annotated with it.
  typet self_element_type(const nlohmann::json &attribute);

  /// The struct of the tuple @p value gives in @p method, as far as the syntax
  /// tree and the annotations @p params tell, or empty_typet.
  typet tuple_value_shape(
    const nlohmann::json &value,
    const nlohmann::json &method,
    const param_annotationst &params);
  /// The struct all of @p values have, or empty_typet.
  typet common_tuple_shape(
    const std::vector<const nlohmann::json *> &values,
    const nlohmann::json &method,
    const param_annotationst &params);
  /// The struct of `l + r` and `l * n`.
  typet computed_tuple_shape(
    const nlohmann::json &binop,
    const nlohmann::json &method,
    const param_annotationst &params);
  /// The struct of `t[lower:upper:step]` with literal bounds.
  typet sliced_tuple_shape(
    const nlohmann::json &subscript,
    const nlohmann::json &method,
    const param_annotationst &params);
  /// The struct of the local @p name that one plain assignment binds.
  typet local_tuple_shape(
    const nlohmann::json &name,
    const nlohmann::json &method,
    const param_annotationst &params);
  /// The struct a function of the module, a method of self, or the `get` of a
  /// parameter returns.
  typet called_tuple_shape(
    const nlohmann::json &call,
    const nlohmann::json &method,
    const param_annotationst &params);
  /// The struct `p.attr` holds, where the parameter `p` is annotated by a
  /// class.
  typet attribute_tuple_shape(
    const nlohmann::json &attribute,
    const param_annotationst &params);
  /// The struct a parameter annotated `dict[K, tuple[...]]` or
  /// `list[tuple[...]]` holds.
  typet held_tuple_shape(
    const nlohmann::json &container,
    const param_annotationst &params);
  typet annotated_tuple_shape(
    const nlohmann::json &annotation,
    const nlohmann::json &node);

  /// The type of an attribute that @p method stores @p value in, with no
  /// annotation: the struct of a tuple, or Any.
  typet stored_tuple_type(
    const nlohmann::json &value,
    const nlohmann::json &method,
    const param_annotationst &params);

  /// The struct of every value that can reach `value` in `method`, or
  /// empty_typet when it is unknown or not the same.
  typet shared_tuple_struct(
    const nlohmann::json &value,
    const nlohmann::json &method,
    const std::unordered_map<std::string, nlohmann::json> &param_annotations);

  exprt get_return_from_func(const char *func_symbol_id);

  void create_builtin_symbols();

  bool import_module_into_block(
    const nlohmann::json &import_node,
    module_locator &locator,
    code_blockt &code);

  bool import_one_module(
    const nlohmann::json &import_node,
    module_locator &locator,
    code_blockt &code);

  std::vector<const nlohmann::json *>
  import_nodes(std::deque<nlohmann::json> &submodules) const;

  std::string module_source_file(
    const std::string &module,
    const module_locator &locator) const;

  /// An `import <pkg>.<name> as <name>` node for each name that
  /// `from <pkg> import <name>` binds to a submodule rather than to a
  /// definition of <pkg> itself (#8375).
  std::vector<nlohmann::json> submodule_imports(
    const nlohmann::json &import_node,
    const module_locator &locator) const;

  /// Binds an `import <mod> as <alias>` alias to the module's file, so the
  /// alias resolves like the module name does (#6296).
  void register_import_alias(
    const nlohmann::json &import_node,
    const std::string &module_file);

  /// Converts every module-level and function-local Import/ImportFrom
  /// statement in the current AST, appending the resulting code to
  /// `all_imports_block`. Shared by both the whole-module conversion path
  /// and the --function entry path (github #5937): the latter used to
  /// build its own code block without ever calling this, so any call
  /// through an imported module fell through to the unsupported-function
  /// stub.
  void convert_module_imports(code_blockt &all_imports_block);

  /// Converts one additional positional Python file passed on the command
  /// line (github #6211) as an extra translation unit of the same program:
  /// its own imports/globals/statements are converted with
  /// `current_python_file` pointing at its own filename (so locations and
  /// `__name__`/`__file__` attribute correctly), and its top-level code is
  /// appended to `combined_user_code` so it actually executes, mirroring
  /// how the C frontend merges multiple .c files into one program.
  void convert_extra_translation_unit(
    const nlohmann::json &extra_ast,
    code_blockt &init_code,
    code_blockt &combined_user_code);

  nlohmann::json build_dunder_call(
    const nlohmann::json &object,
    const std::string &dunder_name,
    const nlohmann::json &args,
    const nlohmann::json &source_node) const;

  /// Stores the result of @p call_expr in a fresh temporary declared in
  /// @p block, current_block when null, and returns that temporary.
  exprt store_call_result(
    exprt call_expr,
    const locationt &location,
    const std::string &temp_prefix,
    codet *block = nullptr);

  void process_module_imports(
    const nlohmann::json &module_ast,
    module_locator &locator,
    code_blockt &accumulated_code);

  /// Walk the import graph rooted at @p module_ast (without annotating or
  /// generating code) and parse each reachable module's JSON AST into
  /// @ref module_ast_pool_. Mirrors @ref process_module_imports's reach:
  /// top-level imports plus imports directly inside top-level
  /// FunctionDef bodies. Idempotent on names already pooled. Used so that
  /// annotators for any one module can see subscript usages from any
  /// other module in the graph (GitHub #4554).
  void pre_collect_module_asts(
    const nlohmann::json &module_ast,
    module_locator &locator);
  void pre_collect_import(const nlohmann::json &node, module_locator &locator);

  symbolt *find_function_in_base_classes(
    const std::string &class_name,
    const std::string &symbol_id,
    std::string method_name,
    bool is_ctor) const;

  /// @p method_name reached by walking the bases of @p class_name inside the
  /// imported module that defines it. Ids are spelled against that module,
  /// which an id rewritten against this file cannot name (#7398).
  symbolt *find_function_in_imported_base_classes(
    const std::string &class_name,
    const std::string &method_name,
    bool is_ctor) const;

  /// AST and file path of the imported module that defines @p class_name, or
  /// a null AST when no single imported module does. Ambiguity across modules
  /// is declined rather than guessed.
  std::pair<const nlohmann::json *, std::string>
  find_imported_class_module(const std::string &class_name) const;

  /// True when @p class_name, defined in this file or an imported module,
  /// defines or inherits @p method_name.
  bool class_defines_method(
    const std::string &class_name,
    const std::string &method_name) const;

  /// @p method_name under @p base_class, as the module that defines the base
  /// spells it, or null when the base is not imported.
  symbolt *find_method_in_imported_base(
    const nlohmann::json &base_class_node,
    const std::string &base_class,
    const std::string &method_name,
    bool is_ctor) const;

  /// @p sym_id retried under the operational models' namespaces, for a base
  /// such as Exception that a model defines and this file does not.
  symbolt *find_method_in_model_base(
    const std::string &base_class,
    const std::string &sym_id) const;

  /// module_scope_bindings for @p name. Memoised: a module call reads them at
  /// every dispatch site, and each read walks the whole module.
  const scope_bindings &module_bindings(const std::string &name) const;
  mutable std::
    map<std::pair<const nlohmann::json *, std::string>, scope_bindings>
      module_bindings_memo_;
  using mro_memo =
    std::map<std::string, std::optional<std::vector<std::string>>>;

  /// The C3 method resolution order of class @p class_name in the file being
  /// converted. Only classes that file binds once, by their class statement,
  /// take part, each base named plainly; anything else (an import, a
  /// rebinding, a qualified base) yields nothing.
  std::optional<std::vector<std::string>>
  class_mro(const std::string &class_name) const;
  std::optional<std::vector<std::string>>
  class_mro(const std::string &class_name, mro_memo &memo) const;
  static std::optional<std::vector<std::string>>
  c3_merge(std::vector<std::vector<std::string>> seqs);
  /// The @p statement (a class or def) that alone binds @p name in the file
  /// being converted, or null.
  const nlohmann::json *sole_binding(
    const std::string &name,
    const std::string &statement = "ClassDef") const;
  /// The def that alone binds @p method in the body of class @p class_name,
  /// itself bound alone, or null.
  const nlohmann::json *sole_method_def(
    const std::string &class_name,
    const std::string &method) const;
  /// Whether a class other than @p class_name binds @p method and may derive
  /// from @p class_name, so that a receiver typed @p class_name may run that
  /// binding instead. A class whose bases cannot be resolved counts.
  bool overridden_below(
    const std::string &class_name,
    const std::string &method) const;

  /// The functions every store to an attribute assigns it (#8370): module
  /// functions by name, or methods of the receiver the store is made on
  /// (`self.a = self.m`), which a call through the attribute binds again.
  struct attribute_functions
  {
    bool bound;
    std::vector<std::string> ids;
    /// For each of `ids`, the class and method whose body stores it; empty
    /// outside a method.
    std::vector<std::pair<std::string, std::string>> stores;
  };
  /// The functions of @p held a receiver of class @p receiver, or of one of
  /// its subclasses, may hold: those its class's methods store, or all of
  /// them when that leaves none.
  std::vector<std::string>
  held_ids(const attribute_functions &held, const std::string &receiver) const;
  /// The class whose definition of @p name @p cls resolves, if any.
  std::optional<std::string>
  resolve_in_mro(const std::string &cls, const std::string &name) const;
  /// What attribute @p attr holds, or null when some store in the file may
  /// assign it anything else.
  const attribute_functions *function_attribute(const std::string &attr);
  static bool same_signature(const code_typet &a, const code_typet &b);
  void collect_attribute_stores(
    const nlohmann::json &node,
    const std::string &owner,
    const nlohmann::json *method);
  void record_function_store(
    const std::string &attr,
    const std::pair<bool, std::string> &stored,
    const std::string &owner,
    const nlohmann::json *method);
  /// @p class_name and every class in the file that derives from it.
  std::set<std::string> subclasses(const std::string &class_name) const;
  /// The class that @p class_name and all its subclasses resolve @p m to: ""
  /// when none resolves it, nullopt when they differ or an MRO is unknown.
  std::optional<std::string> family_method_owner(
    const std::string &class_name,
    const std::string &m) const;
  /// Whether @p class_name, a class this file imports, or a subclass this
  /// file defines may define @p m. True when the class or one of its bases
  /// cannot be found in the module it comes from.
  bool imported_family_may_define(
    const std::string &class_name,
    const std::string &m) const;
  std::optional<std::pair<bool, std::string>> stored_function(
    const nlohmann::json &target,
    const nlohmann::json &value,
    const std::string &owner,
    const nlohmann::json *method) const;
  /// The method `self.m` names in the method @p reader of @p owner, when no
  /// subclass that runs that @p reader resolves @p m elsewhere and it is a
  /// plain instance method.
  std::optional<std::string> bound_method_id(
    const std::string &owner,
    const std::string &m,
    const std::string &reader) const;
  bool try_bound_method_store(const nlohmann::json &ast_node, codet &block);
  bool try_walrus_item_store(const nlohmann::json &ast_node, codet &block);
  /// An assignment get_var_assign leaves to a dedicated lowering, which
  /// returns true once it has converted it.
  bool try_dedicated_assign(const nlohmann::json &ast_node, codet &block);
  bool try_numpy_nditer_assign(const nlohmann::json &ast_node);
  const nlohmann::json *
  numpy_slice_copy_source(const nlohmann::json &value) const;
  bool try_numpy_slice_copy_assign(const nlohmann::json &ast_node);
  std::optional<exprt> get_intercepted_expr(const nlohmann::json &element);
  void reject_bound_method_read(const nlohmann::json &element);
  exprt get_class_dunder_attribute(const nlohmann::json &element);
  exprt get_class_attribute(const nlohmann::json &element);
  exprt get_class_name(const nlohmann::json &value);
  bool is_hoisted_class(const std::string &name) const;
  exprt caught_class_name(const nlohmann::json &value);
  exprt get_function_name(const nlohmann::json &value);
  exprt
  get_module_member(const std::string &var_name, const nlohmann::json &element);
  void reject_method_value(const std::string &class_name, const std::string &m)
    const;
  /// "list.append" when @p element reads a method that the builtin type of a
  /// name has, such as append of a list, else empty.
  std::string builtin_method_read(const nlohmann::json &element) const;
  void reject_builtin_method_value(const nlohmann::json &element) const;
  bool has_no_effect(const nlohmann::json &value) const;
  nlohmann::json builtin_exception_args(const nlohmann::json &node) const;
  exprt read_undefined_attribute(
    const nlohmann::json &element,
    const std::string &class_name,
    const std::string &attr_name);
  /// Per module, what each attribute holds; nullopt when the module reaches
  /// attributes by a hook such as setattr.
  std::map<
    const nlohmann::json *,
    std::optional<std::map<std::string, std::optional<attribute_functions>>>>
    attribute_functions_;
  /// Whether the body of class @p class_name may bind @p name, hiding any
  /// base's @p name.
  bool class_binds_name(const std::string &class_name, const std::string &name)
    const;
  /// Whether the program and every module it imports bind @p name once only,
  /// at any depth, by a class statement.
  bool is_sole_class_binding(const std::string &name) const;

  symbolt *find_imported_symbol(const std::string &symbol_id) const;
  /// The symbol @p sym_id names in the module whose file it names, or through
  /// the current module's imports; null when neither binds it.
  symbolt *find_symbol_through_module(const std::string &sym_id) const;
  symbolt *find_nested_function_symbol(const std::string &name) const;
  symbolt *find_symbol_in_global_scope(const std::string &symbol_id) const;
  symbolt *find_model_symbol(const std::string &sym_id) const;
  void collect_model_namespaces();
  void build_models_block(code_blockt &models_block, bool models_precompiled);

  void copy_instance_attributes(
    const std::string &src_obj_id,
    const std::string &target_obj_id);

  void update_instance_from_self(
    const std::string &class_name,
    const std::string &func_name,
    const std::string &obj_symbol_id);

  void refuse_misaligned_self_calls() const;

  /// Whether `function_node`, a module-level function of an imported
  /// operational model, is one the program cannot reach
  /// (module/model_reach.h), in which case it is left unconverted and
  /// recorded; --python-all-model-functions converts every one.
  bool skips_unreachable_model_function(const nlohmann::json &function_node);
  bool may_skip_model_function() const;
  void compute_reachable_model_functions();
  void
  convert_function_statement(const nlohmann::json &element, code_blockt &block);
  /// Fails loudly if any converted code refers to a model function left
  /// unconverted: a wrong reachability guess must not become a call to a
  /// function without a body, which would return any value.
  void refuse_skipped_model_function_references() const;
  /// Fails loudly if a call targets `id`, a model function left
  /// unconverted: without its symbol the call would become an unsupported
  /// call, an AttributeError or a conversion error of its own.
  void refuse_unconverted_model_function(const std::string &id) const;
  void refuse_misaligned_self_call(
    const code_function_callt &call,
    const namespacet &ns) const;

  size_t get_type_size(const nlohmann::json &ast_node);

  void append_models_from_directory(
    std::list<std::string> &file_list,
    const std::string &dir_path);

  typet nullable_dict_pointee(const typet &t) const;
  bool is_dict(const typet &t) const;
  exprt stored_none_flag(const exprt &value) const;
  typet parameter_type(const nlohmann::json &element);
  bool holds_dict(const symbolt *symbol) const;
  bool is_optional_dict(const typet &t) const;
  bool keeps_pointer_type_on_none(const typet &t);
  void adopt_none_rhs(symbolt &lhs_symbol, exprt &lhs, exprt &rhs);
  void guard_none_container(
    exprt &rhs,
    typet &rhs_type,
    const nlohmann::json &element);
  void guard_none_typed_container(
    const std::string &op,
    exprt &rhs,
    const nlohmann::json &element);
  void guard_untyped_str_concat(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &element);
  exprt handle_membership_operator(
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &element,
    bool invert);
  exprt range_membership(const exprt &x, const nlohmann::json &element);
  exprt
  list_or_range_contains(exprt &lhs, exprt &rhs, const nlohmann::json &element);
  bool may_hold_none(const exprt &value) const;
  exprt nullable_item_in_list(
    const exprt &lhs,
    const exprt &list,
    const nlohmann::json &element);

  /// A PEP 604 union annotation, as the single type this
  /// monomorphic frontend has to represent it with.
  typet get_union_type_from_annotation(
    const nlohmann::json &annotation_node,
    const nlohmann::json &element);

  typet narrow_union_to_member(const std::string &member_name);

  std::string extract_non_none_type(const nlohmann::json &annotation_node);

  void
  get_delete_statement(const nlohmann::json &ast_node, codet &target_block);

  // =========================================================================
  // Helper methods for get_var_assign
  // =========================================================================

  std::pair<std::string, typet>
  extract_type_info(const nlohmann::json &ast_node);

  /// Types an unannotated (Any) parameter from its default value, when that
  /// default carries a usable concrete type.
  void upgrade_param_type_from_default(
    code_typet::argumentt &param_arg,
    const exprt &default_expr);

  /// Refines one unannotated parameter to the list model where warranted.
  void refine_any_param_to_list(
    code_typet::argumentt &param_arg,
    const nlohmann::json &body,
    const std::string &func_name,
    size_t param_index);

  /// Whether an unannotated parameter should be refined to the list model.
  bool param_is_list_like(
    const std::string &param_name,
    const nlohmann::json &body,
    const std::string &func_name,
    size_t param_index,
    typet &elem_type) const;

  bool called_only_with_flat_list_displays(
    const std::string &func_name,
    size_t param_index) const;

  /// Types an unannotated parameter filled with constant list elements.
  void refine_any_param_from_elements(
    code_typet::argumentt &param_arg,
    const std::string &func_name,
    size_t param_index);

  /// Records a list-annotated parameter's element type for subscript reads.
  void seed_list_param_element_type(
    const nlohmann::json &element,
    const symbol_id &id,
    const std::string &arg_id,
    size_t param_index);

  /// Recovers a bare `list` parameter's element type from its call sites.
  bool seed_mixed_call_site_elements(
    const std::string &param_id,
    const std::string &func_name,
    size_t param_index);
  void record_call_site_displays(
    const std::string &param_id,
    const std::string &func_name,
    size_t param_index);
  bool infer_list_elem_type_from_call_sites(
    const std::string &func_name,
    size_t param_index,
    typet &out) const;
  bool param_keeps_positions(
    const std::string &func_name,
    size_t param_index,
    bool any_index = false) const;
  bool param_elements(
    const nlohmann::json &arg,
    const std::string &enclosing_function,
    std::vector<nlohmann::json> &out,
    bool &direct,
    unsigned depth) const;
  bool call_site_list_literals(
    const std::string &func_name,
    size_t param_index,
    std::vector<nlohmann::json> &out,
    bool &direct,
    unsigned depth) const;
  bool literal_element_kinds(
    const std::vector<nlohmann::json> &literals,
    std::vector<std::vector<typet>> &kinds) const;
  bool record_literal_positions(
    const std::string &id,
    const std::vector<nlohmann::json> &literals,
    const std::vector<typet> &kinds);
  bool record_literal_elements(
    const std::string &id,
    const std::vector<nlohmann::json> &literals,
    bool positional);
  bool mixes_str_and_number(const std::vector<typet> &kinds) const;
  bool param_tuple_member_displays(
    const std::string &param_name,
    size_t member,
    std::vector<nlohmann::json> &out) const;

  void handle_array_unpacking(
    const nlohmann::json &ast_node,
    const nlohmann::json &target,
    exprt &rhs,
    codet &target_block);

  /// Handles an assignment whose target is a dynamically-typed (tagged)
  /// variable, returning false when the target is not tagged and the caller
  /// should fall through to the ordinary assignment path.
  bool
  try_tagged_var_assign(const nlohmann::json &ast_node, codet &target_block);
  void declare_tag_for_binop_result(
    const std::string &name,
    bool on_spine,
    const nlohmann::json &ast_node);

  /// Whether a module-scope assignment must probe its RHS type before fixing
  /// the target's type.
  bool module_scope_rhs_needs_type_probe(const nlohmann::json &ast_node);

  /// Mints a fresh symbol of `new_type` to hold `orig`'s value from here on,
  /// declares it in `target_block` when it is a local, and records the
  /// redirection in retype_aliases_ under `alias_key`.
  symbolt *mint_retyped_symbol(
    const symbolt &orig,
    const std::string &alias_key,
    const typet &new_type,
    const locationt &location,
    const symbol_id &sid,
    codet &target_block);

  void handle_list_literal_unpacking(
    const nlohmann::json &ast_node,
    const nlohmann::json &target,
    codet &target_block);

  void set_assigned_value(symbolt &symbol, const exprt &rhs);
  void retype_resized_str(symbolt &symbol, exprt &lhs, exprt &rhs);
  void read_str_variable(
    const nlohmann::json &ast_node,
    symbolt &symbol,
    exprt &lhs,
    exprt &rhs);
  bool store_optional_str(symbolt *lhs_symbol, const exprt &lhs, exprt &rhs);

  /// True when an assignment's annotation is only a guess that the rhs type
  /// should replace.
  bool annotation_yields_to_rhs(
    const nlohmann::json &ast_node,
    const exprt &rhs) const;

  /// A heap copy of a local bytes array that an attribute store keeps a
  /// pointer to; @p rhs itself otherwise.
  exprt outliving_bytes_store(
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &ast_node,
    codet &target_block);

  void handle_assignment_type_adjustments(
    symbolt *lhs_symbol,
    exprt &lhs,
    exprt &rhs,
    const std::string &lhs_type,
    const nlohmann::json &ast_node,
    bool is_ctor_call);

  std::string element_kind(const std::string &id) const;
  void take_element_types(const std::string &from, const std::string &to);
  bool element_kinds_differ(const std::string &a, const std::string &b) const;
  void
  record_boolop_list(const exprt &result, const exprt::operandst &operands);
  /// Carries the list element-type map from @p rhs to @p lhs on a
  /// container-level list assignment, resolving dict `.keys`/`.values`
  /// members to the dict's internal list symbol.
  void propagate_list_type_info(
    const exprt &lhs,
    const exprt &assigned,
    symbolt *lhs_symbol);

  /// Propagates the element-type map of the list backing a dict's `.keys` /
  /// `.values` member expression @p rhs onto @p lhs_identifier.
  void propagate_dict_member_list_type_info(
    const exprt &rhs,
    const std::string &lhs_identifier);

  // =========================================================================
  // Dictionary assignment helper methods
  // =========================================================================

  /**
   * @brief Gets RHS expression with dict subscript type resolution.
   *
   * When the RHS is a dict subscript and the target has a primitive type
   * (int, bool, etc.), fetches the dict value with the correct type instead
   * of the default char* pointer.
   *
   * @param ast_node The assignment AST node.
   * @param target_type The expected type from the LHS.
   * @return The RHS expression with proper type resolution.
   */
  exprt get_rhs_with_dict_resolution(
    const nlohmann::json &ast_node,
    const typet &target_type);

  // =========================================================================
  // Type inference helper methods
  // =========================================================================

  /**
   * @brief Infers type from function return when annotation is "Any".
   *
   * When a variable is annotated with "Any" but initialized from a function
   * call, attempts to infer the actual type from the function's return type.
   *
   * @param ast_node The assignment AST node.
   * @param lhs_type The current LHS type string ("Any" or other).
   * @return Updated type string (empty if type was inferred successfully).
   */
  std::string infer_type_from_any_annotation(
    const nlohmann::json &ast_node,
    const std::string &lhs_type);

  /**
   * @brief Preserves the array type of a subscript RHS instead of falling
   * back to the uninformative `Any` (void*) annotation.
   *
   * `row = a[i]` on a numpy array has no static annotation the Python-side
   * annotator can infer, so it defaults to `Any`; storing the symbol as
   * void* loses the array type and either reads back NONDET values or
   * crashes on a later chained subscript (`row[0]`). Scoped narrowly to a
   * `Subscript` RHS whose resolved type is a fixed-size array of at most
   * 2 dimensions, and to a source array of at most 2 dimensions, so
   * n-D indexing remains explicitly unsupported rather than silently
   * mis-modelled.
   *
   * @param ast_node The assignment AST node.
   * @param current_type The current LHS type (only consulted/adjusted when
   *   this is `any_type()`).
   * @return The array type to use, or the unmodified `current_type` when the
   *   RHS is not an eligible subscript.
   */
  typet resolve_any_subscript_array_type(
    const nlohmann::json &ast_node,
    const typet &current_type);

  typet resolve_call_argument_array_type(
    const nlohmann::json &ast_node,
    const typet &current_type);

  /**
   * @brief Preserves the concrete result type of a np.<reducer>(a, axis=...)
   * RHS instead of trusting the static annotator's guess.
   *
   * numpy.py necessarily declares sum/prod/mean/min/max/argmin/argmax's
   * return type as `Any`, since their real shape is data-dependent (a scalar
   * when flattened, an array along an axis); the static annotator resolves
   * that ambiguity either to `Any` (void*) or, for some of these, to a plain
   * scalar type guessed from the argument literal -- both wrong once axis=
   * makes the real result a concrete array, and both would box/truncate the
   * array numpy_call_expr's axis-aware fast paths actually produce, which
   * can't be indexed afterwards. Unlike resolve_any_subscript_array_type,
   * this does NOT gate on current_type being any_type() first: a wrong
   * scalar guess needs overriding too. It is instead scoped narrowly by
   * shape: a `Call` RHS whose callee is an attribute access on a name
   * resolving to the imported numpy module, naming one of the functions
   * above, and carrying a literal `axis=` keyword -- a shape that, on
   * success, only ever produces a 1-D array result, so trusting a probe of
   * the real call over the static guess is always correct here.
   *
   * @param ast_node The assignment AST node.
   * @param current_type The current LHS type.
   * @return The probed call result type, or the unmodified `current_type`
   *   when the RHS does not match that shape.
   */
  typet resolve_numpy_reducer_call_array_type(
    const nlohmann::json &ast_node,
    const typet &current_type);

  /**
   * @brief The return type of the lambda an inferred-annotation RHS calls.
   *
   * The annotator guesses a lambda call's result type from the shape of its
   * body (a BinOp is taken to be a float), while the converter declares the
   * type the body actually returns (#7745), so the guess loses an int result
   * (#8403).
   *
   * @return The lambda's integral or bool return type when the RHS is
   *   `name(...)` with `name` bound to a lambda, as the annotator sees it,
   *   and to a function pointer; otherwise `current_type`.
   */
  /// The callee type of `name(...)` with `name` bound to a lambda: the copy
  /// lambda_copy_for_call makes, else the lambda @p var points to, else null.
  const code_typet *
  lambda_call_callee(const nlohmann::json &call, const symbolt &var);
  typet resolve_lambda_call_result_type(
    const nlohmann::json &ast_node,
    const typet &current_type);
  // The array type of element-wise arithmetic the annotator typed as a list.
  typet resolve_numpy_arithmetic_type(
    const nlohmann::json &ast_node,
    const exprt &rhs,
    const typet &current_type) const;

  std::string resolve_name_symbol_id(const std::string &name) const;
  bool is_numpy_random_generator_call(const nlohmann::json &call) const;
  std::string numpy_random_state_id(const nlohmann::json &call) const;
  void reset_numpy_random_module_state();
  void update_numpy_random_generator_binding(
    const exprt &lhs,
    const nlohmann::json &rhs_node);
  exprt
  once_bound_exponent(const nlohmann::json &right, const exprt &rhs) const;
  symbolt *find_enclosing_scope_symbol(symbol_id sid) const;
  symbolt *find_global_symbol(const symbol_id &sid);
  symbolt *
  forward_guarded_local(const symbol_id &sid, const nlohmann::json &element);
  nlohmann::json binding_annotation(const nlohmann::json &binding);
  symbolt *find_callee_variable(const nlohmann::json &func);
  /// Pass the str literals in @p args, the last of @p arguments of a call
  /// through a function pointer to @p callee, as string constants.
  void pass_str_literals(
    const nlohmann::json &args,
    const code_typet *callee,
    exprt::operandst &arguments);
  symbolt *forward_function_global(
    const std::string &name,
    const nlohmann::json &binding);
  bool operand_has_type(const nlohmann::json &operand, const std::string &type)
    const;
  exprt
  module_function_expr(const std::string &name, const nlohmann::json &element);
  void track_unbound_global(
    const std::string &id,
    const nlohmann::json &binding,
    const typet &type,
    std::size_t bindings = 1);
  void guard_unbound_global(
    const std::string &id,
    const std::string &name,
    const nlohmann::json &element);
  void mark_global_bound(const nlohmann::json &stmt, code_blockt &block);
  typet forward_function_return_type(const std::string &name, const exprt &fn);
  /// A parameter default, evaluated where the def is, so a method's default
  /// still sees the class body's names (#8200).
  exprt get_default_expr(const nlohmann::json &node);

  std::string root_name_from_subscript(const nlohmann::json &node) const;

  bool is_basic_numpy_view_subscript(const nlohmann::json &node) const;

  // is_basic_numpy_view_subscript(), excluding `.shape[i]`: that indexes the
  // plain int tuple `.shape` returns, never the array's own data, so it must
  // never be tracked as a numpy view/alias (root_name_from_subscript drills
  // through any Attribute to its base Name, so without this exclusion
  // `shape_0 = a.shape[0]` would register shape_0 as a view copy of `a`
  // itself). A wrapper, not a change to is_basic_numpy_view_subscript
  // itself, to keep that already-large function's own decision count as-is.
  bool is_tracked_numpy_view_subscript(const nlohmann::json &node) const;

  // True for a transpose()/reshape()/ravel()/diagonal() Attribute-call node
  // (module or method form), independent of whether its root array name can
  // be resolved. Shared by is_numpy_view_copy_expr and
  // root_name_from_numpy_view_copy_expr so the view_functions set and the
  // Call/Attribute shape check live in one place.
  bool is_numpy_view_copy_call_node(const nlohmann::json &node) const;

  bool is_numpy_array_constructor_expr(const nlohmann::json &node) const;

  // The last direct assignment to `name` in `block[0..end)`, following into
  // both arms of a trailing if/else (nullptr unless both arms agree it's a
  // numpy array constructor call). Shared by block_assigns_numpy_array_to
  // and reject_incompatible_numpy_local_return_branches so both walk the
  // same "what did this name last bind to" search -- one only needs to know
  // whether it resolved, the other needs the value node itself to compare
  // shapes between branches.
  const nlohmann::json *find_numpy_ctor_value_assigned_to(
    const nlohmann::json &block,
    std::size_t end,
    const std::string &name) const;

  // True when `block[0..end)` ends (directly, or through both arms of a
  // trailing if/else) in an assignment binding `name` from a numpy array
  // constructor call. Shared by local_var_numpy_array_return's straight-line
  // and branching cases so both walk the same "what did this name last bind
  // to" search.
  bool block_assigns_numpy_array_to(
    const nlohmann::json &block,
    std::size_t end,
    const std::string &name) const;

  // True when `func_def`'s only top-level statement is `return <Name>`, and
  // that Name was last bound (directly, or identically on both arms of an
  // if/else) by a numpy array constructor call. get_function_definition
  // checks this before its own return-type dispatch: the static annotator's
  // pre-pass already resolved such a Name's own `np.zeros(...)`-shaped
  // assignment through the numpy operational model's declared signature
  // (`list[float]`) and wrote that bogus annotation into
  // `function_node["returns"]` ahead of real conversion -- locking the
  // function's return type to a generic PyListObject* before the body (which
  // actually returns a concrete array) is ever converted. A direct
  // `return np.zeros(...)` never hits this: static inference only chases a
  // Name-based callee, not np.zeros's Attribute-based one, so it leaves the
  // return type empty and the existing GOTO-scan fallback already types it
  // correctly. Treating the local-var case the same way here (by having the
  // caller skip the annotation-driven dispatch entirely) reaches that same
  // already-correct fallback instead of duplicating it.
  bool local_var_numpy_array_return(const nlohmann::json &func_def) const;
  // `return np.array(...) * 2`: the annotator types element-wise arithmetic
  // over a constructor as a list, so it takes the same fallback.
  bool numpy_arithmetic_return(const nlohmann::json &func_def) const;
  bool is_numpy_param_operand(
    const nlohmann::json &node,
    const nlohmann::json &func_def) const;
  bool is_numpy_arithmetic_node(
    const nlohmann::json &node,
    const nlohmann::json &func_def) const;
  bool is_numpy_arithmetic_value(
    const nlohmann::json &node,
    const nlohmann::json &func_def) const;
  bool is_numpy_arithmetic_binding(
    const nlohmann::json &node,
    const nlohmann::json &func_def) const;
  bool call_passes_numpy_array(const nlohmann::json &call_node) const;

  // The `returns` node get_function_definition's own dispatch should use:
  // null when local_var_numpy_array_return applies, function_node["returns"]
  // otherwise. Split out to keep the ternary this needs out of
  // get_function_definition's own decision count.
  const nlohmann::json &
  resolve_return_annotation_node(const nlohmann::json &function_node) const;

  // Throws an explicit TypeError when local_var_numpy_array_return's
  // trailing if/else binds the returned name from a numpy array constructor
  // call with a different literal shape argument on each arm -- e.g.
  // np.zeros(3) on one branch, np.zeros((2, 2)) on the other. Left
  // unchecked, converting the branch merge with two different concrete
  // array types crashes value_sett::assign's type-compatibility assertion
  // instead of rejecting cleanly (ADR-NP principle 3).
  void reject_incompatible_numpy_local_return_branches(
    const nlohmann::json &func_def) const;

  // True when `func_name`'s own body reads `param_name`'s `.shape`/`.ndim`/
  // `.size`/`.T`, or passes it to `numpy.transpose`/`numpy.sort`/
  // `numpy.argsort`, *and* some call site feeds the `param_index`-th
  // argument from a module-level numpy array constructor call whose shape
  // argument is not a literal (e.g. `np.ones(n)` for a variable `n`).
  // register_function_argument uses this to reject such a parameter with an
  // explicit diagnostic instead of leaving it untyped, which previously
  // surfaced as a generic runtime AttributeError the first time the callee
  // touched one of those. Deliberately excludes `len()`, which already
  // resolves soundly for a symbolic-shape parameter through a different
  // path.
  bool numpy_param_call_site_has_symbolic_shape(
    const std::string &func_name,
    size_t param_index,
    const std::string &param_name) const;

  // Every `Call` node in the AST, computed once and reused:
  // register_function_argument calls numpy_param_call_site_has_symbolic_shape
  // once per parameter, and each call previously re-walked the entire AST from
  // scratch.
  const std::vector<numpy_param_call_site> &numpy_call_sites() const;
  mutable std::vector<numpy_param_call_site> numpy_call_sites_cache_;
  mutable bool numpy_call_sites_cached_ = false;
  mutable std::optional<bool> non_ascii_str_literal_;
  mutable std::optional<bool> nul_str_;
  mutable std::optional<bool> observes_identity_;

  // True when some top-level statement in `module_body` binds `arg_name` to
  // a numpy array constructor call with a non-literal shape. Split out of
  // numpy_param_call_site_has_symbolic_shape to keep that function's own
  // decision count down.
  bool module_level_symbolic_ctor_binding(
    const nlohmann::json &module_body,
    const std::string &arg_name) const;

  // Throws when `numpy_array_param` is false and some call site feeds this
  // parameter from a numpy array constructor call with a non-literal shape.
  // Split out of register_function_argument to keep the `if` this check
  // needs out of that function's own decision count.
  void reject_if_symbolic_shape_param(
    bool numpy_array_param,
    const typet &arg_type,
    const std::string &func_name,
    size_t param_index,
    const std::string &arg_name) const;

  // `y = identity(x)`/`y = make()`: a call to a locally-defined function that
  // itself returns a numpy array is never an is_numpy_array_constructor_expr
  // (that only recognises a literal `np.<ctor>(...)` shape). lhs's own type
  // already reflects the array-return fix by the time update_numpy_array_
  // binding runs, so trust it instead of duplicating that resolution here.
  // Split out of update_numpy_array_binding to keep its own decision count
  // from growing further.
  bool is_numpy_arithmetic_result(
    const nlohmann::json &rhs_node,
    const exprt &lhs) const;
  bool is_array_returning_call_expr(
    const nlohmann::json &rhs_node,
    const exprt &lhs) const;

  bool is_numpy_view_copy_expr(const nlohmann::json &node) const;

  std::string
  root_name_from_numpy_view_copy_expr(const nlohmann::json &node) const;

  bool contains_tracked_numpy_view_name(const nlohmann::json &node);

  bool is_tracked_numpy_view_name_node(const nlohmann::json &node);

  bool is_basic_numpy_view_subscript_escape(const nlohmann::json &node);
  /// Runs @p convert, the conversion of the assigned @p value, for its type.
  /// The value is converted again for the store, so a walrus in it would bind
  /// its target twice if what this conversion plants were kept (#12909).
  exprt probe_rhs_type(
    const nlohmann::json &value,
    const std::function<exprt()> &convert);
  void save_walrus_targets(
    const nlohmann::json &node,
    std::vector<symbolt> &saved) const;
  /// Converts @p node into a discarded block, so only its value is kept and
  /// nothing it would emit reaches the program.
  exprt probe_expr(const nlohmann::json &node);
  std::optional<typet>
  literal_numpy_array_type(const nlohmann::json &call) const;
  nlohmann::json bind_numpy_constructor_argument(const nlohmann::json &arg);
  nlohmann::json
  bind_to_fresh_name(const nlohmann::json &value, const std::string &prefix);
  std::optional<exprt> try_lowered_compare(const nlohmann::json &element);
  std::optional<exprt> try_get_numpy_storage_attr(
    const nlohmann::json &base,
    const std::string &attr);
  std::optional<exprt> try_numpy_dtype_compare(const nlohmann::json &element);
  std::optional<exprt>
  try_chained_compare_with_call(const nlohmann::json &element);
  nlohmann::json chained_compare_as_pairs(const nlohmann::json &element);
  void reject_walrus_in_boolop(const nlohmann::json &element);

  bool contains_tracked_numpy_view_object(const nlohmann::json &node);

  void reject_numpy_view_mutating_method_call(const nlohmann::json &node);

  /// The storage a view ultimately reads: its source, through any chain of
  /// views, with storage aliases resolved.
  std::string numpy_view_storage_root(const std::string &id) const;
  bool is_numpy_storage_escaped(const nlohmann::json &name) const;
  bool is_closed_return_expression(
    const nlohmann::json &value,
    const nlohmann::json &params) const;
  std::optional<nlohmann::json>
  simple_call_return_value(const nlohmann::json &call) const;
  /// The return expression of a simple function that receives or returns a
  /// numpy view, with the call's arguments substituted; nullopt when it
  /// cannot be folded.
  std::optional<nlohmann::json>
  fold_numpy_view_call(const nlohmann::json &call);
  /// An assignment whose value is a foldable call is converted as the
  /// assignment of the folded expression.
  void
  get_folded_var_assign(const nlohmann::json &ast_node, codet &target_block);
  /// A `return` of a numpy view name: rejected, unless the function is simple
  /// enough for every supported call to be folded, in which case the body
  /// only fails if it is reached.
  void reject_or_defer_numpy_view_return(
    const nlohmann::json &ast_node,
    codet &target_block);
  bool bind_numpy_pointer_view_alias(
    const exprt &lhs,
    const std::string &lhs_id,
    const std::string &rhs_id);
  void reject_multi_path_numpy_view_return(const nlohmann::json &call);
  bool numpy_subscript_yields_view(const nlohmann::json &node) const;
  bool holds_numpy_view(const nlohmann::json &node) const;
  bool is_numpy_module_call(const nlohmann::json &node) const;
  bool is_numpy_view_value(const nlohmann::json &node) const;
  void reject_numpy_view_comprehension(const nlohmann::json &node) const;
  /// The per-statement numpy view checks: comprehensions over views and uses
  /// of storage that escaped.
  void check_numpy_view_statement(const nlohmann::json &statement) const;
  void reject_unfoldable_numpy_view_call(const nlohmann::json &call);
  bool reject_or_defer_numpy_view_name_return(
    const nlohmann::json &ast_node,
    codet &target_block);
  nlohmann::json current_user_function_node() const;
  bool is_numpy_module_param(const std::string &root_name) const;
  bool is_copied_numpy_view_local(const std::string &name) const;
  bool is_scalar_read_of_numpy_view_param(
    const exprt &lhs,
    const std::string &storage_id) const;
  code_blockt *while_condition_block(
    const nlohmann::json &ast_node,
    code_blockt &cond_prelude);
  void reject_live_numpy_view_copies_of(const nlohmann::json &args);
  bool passes_numpy_view(const nlohmann::json &arg);
  bool is_scalar_numpy_view_call(const nlohmann::json &call);
  bool passes_unnamed_numpy_view_argument(const nlohmann::json &call);
  bool contains_unnamed_numpy_view_argument(const nlohmann::json &node);
  const nlohmann::json &hoist_unnamed_numpy_view_arguments(
    const nlohmann::json &statement,
    nlohmann::json &rewritten,
    codet &target_block);
  nlohmann::json bind_numpy_view_temporary(
    const nlohmann::json &statement,
    const nlohmann::json &value,
    const std::string &prefix,
    codet &target_block);
  bool hoist_numpy_view_arguments(
    const std::string &key,
    nlohmann::json &rewritten,
    codet &target_block);
  bool needs_numpy_view_call_binding(const nlohmann::json &node);
  std::string numpy_view_callee_name(const symbol_id &function) const;
  std::optional<std::pair<std::string, std::size_t>>
  numpy_view_method_callee(const nlohmann::json &call) const;
  bool binds_every_numpy_view_argument(const nlohmann::json &call);
  bool names_python_builtin(const std::string &name) const;
  bool consumes_numpy_view_as_list(const nlohmann::json &node) const;
  bool is_builtin_over_numpy_view(const nlohmann::json &node) const;
  symbolt *find_symbol_in_import(
    const nlohmann::json &obj,
    const std::string &symbol_id,
    const std::string &lookup_name) const;
  symbolt *find_symbol_in_module(
    const std::string &symbol_id,
    const std::string &module_file,
    const std::string &lookup_name,
    const std::string &name) const;
  /// The symbol @p symbol_id names when the module in @p module_file binds
  /// its last component, @p name, only by a top-level `from` import; null
  /// otherwise.
  symbolt *find_reexported_symbol(
    const std::string &symbol_id,
    const std::string &module_file,
    const std::string &name) const;
  bool import_hides_builtin(
    const nlohmann::json &import,
    const std::string &symbol_id,
    const std::string &name) const;
  bool needs_fresh_retype_slot(
    const exprt &lhs,
    const exprt &rhs,
    const std::string &lhs_id,
    const symbol_id &sid,
    const nlohmann::json &stmt) const;
  bool is_local_number_to_list_rebind(
    const exprt &lhs,
    const exprt &rhs,
    const symbol_id &sid,
    const nlohmann::json &stmt) const;
  /// Whether the body of \p if_node, whose test is \p test, always runs on
  /// the spine of a function; it is then recorded in spine_arms_.
  bool always_runs_on_spine(const nlohmann::json &if_node, const exprt &test);
  /// Whether \p try_node, on the spine of a function and with no else or
  /// finally, binds a list to a number parameter in its body; the body is
  /// then recorded in spine_arms_.
  bool try_body_on_spine(const nlohmann::json &try_node);
  bool is_numpy_array_to_view_rebind(
    const exprt &lhs,
    const exprt &rhs,
    const std::string &lhs_id) const;
  std::string pointee_class(const typet &type) const;
  void retype_for_class_rebind(
    const nlohmann::json &target,
    const nlohmann::json &ast_node,
    bool is_ctor_call,
    const symbol_id &sid,
    const locationt &location,
    symbolt *&lhs_symbol,
    exprt &lhs,
    codet &target_block);
  void
  reject_numpy_array_retype(const symbolt &symbol, const typet &type) const;
  void reject_bytes_resize(const symbolt &symbol, const typet &type) const;
  void reject_bytes_retype(const symbolt &symbol, const typet &type) const;
  void
  reject_number_to_list_retype(const symbolt &symbol, const typet &type) const;
  void
  reject_list_to_str_retype(const symbolt &symbol, const typet &type) const;
  void
  reject_tuple_retype_off_spine(const symbolt &symbol, const typet &type) const;
  void reject_bool_to_int_retype(
    const symbolt *symbol,
    const typet &type,
    const nlohmann::json &assignment) const;
  void reject_number_to_str_retype_in_loop(
    const symbolt *symbol,
    const exprt &lhs,
    const typet &type) const;
  bool needs_fresh_numpy_array_slot(
    const exprt &lhs,
    const exprt &rhs,
    const std::string &lhs_id) const;
  bool is_numpy_array_reshape_rebind(
    const exprt &lhs,
    const exprt &rhs,
    const std::string &lhs_id) const;
  bool may_have_retype_slot(const exprt &lhs) const;
  bool is_bytes_retype_rebind(
    const exprt &lhs,
    const exprt &rhs,
    const std::string &lhs_id,
    const symbol_id &sid) const;
  bool passes_numpy_view_anywhere(const nlohmann::json &call);
  bool is_handled_numpy_view_call(const nlohmann::json &call);
  bool is_attribute_store_of_numpy_view(
    const nlohmann::json &target,
    const nlohmann::json &value);
  bool call_needs_view_argument_hoist(const nlohmann::json &call);
  bool takes_numpy_view_argument(const nlohmann::json &call, std::size_t index);
  bool is_rank1_numpy_view(const nlohmann::json &node) const;
  bool is_rank1_numpy_array_name(const nlohmann::json &node) const;
  void reject_builtin_over_opaque_array(const nlohmann::json &node);
  bool is_foldable_constant_index(const exprt &expr) const;
  bool adapt_numpy_view_builtin_arguments(nlohmann::json &node);
  std::optional<nlohmann::json>
  inline_numpy_view_lambda_call(const nlohmann::json &call);
  bool is_inlined_numpy_view_lambda(const nlohmann::json &statement);
  std::optional<bool> bind_lambda_arguments(
    const nlohmann::json &signature,
    const nlohmann::json &args,
    std::map<std::string, nlohmann::json> &values) const;
  std::set<std::string> numpy_inlined_lambdas_;
  const nlohmann::json &adapt_numpy_view_builtin_calls(
    const nlohmann::json &statement,
    nlohmann::json &rewritten);
  bool split_conditional_numpy_view_assignment(
    const nlohmann::json &statement,
    nlohmann::json &rewritten);
  bool needs_numpy_view_hoist(const nlohmann::json &node);
  bool freeze_numpy_view_operand(
    const nlohmann::json::json_pointer &path,
    nlohmann::json &rewritten,
    codet &target_block);
  bool hoist_first_evaluated_numpy_view_call(
    const nlohmann::json::json_pointer &path,
    bool skip,
    nlohmann::json &rewritten,
    codet &target_block);
  std::size_t numpy_view_arg_count_ = 0;
  /// Whether every `return` of @p func_node yields one of its bound view
  /// parameters.
  bool returns_bound_numpy_view_param(const nlohmann::json &func_node);
  /// The view argument such a function hands back for @p call, or nullptr.
  const nlohmann::json *
  returned_numpy_view_argument(const nlohmann::json &call);
  bool try_bind_returned_numpy_view_param(
    const nlohmann::json &ast_node,
    codet &target_block);
  /// The call whose result is not used as a value.
  const nlohmann::json *numpy_discarded_call_ = nullptr;
  /// The call that is the whole value of the assignment being converted.
  const nlohmann::json *assigned_call_ = nullptr;
  void reject_numpy_view_argument_use(const nlohmann::json &call);
  void reject_numpy_view_method_call(const nlohmann::json &func) const;
  void reject_numpy_view_callee(const nlohmann::json &call);
  void reject_inline_runtime_numpy_slice(const nlohmann::json &call) const;
  void reject_unmodelled_class_call(const nlohmann::json &call) const;
  void reject_numpy_view_container_store(const nlohmann::json &ast_node);
  bool is_numpy_view_syntax(
    const nlohmann::json &value,
    const std::string &scope,
    std::size_t depth) const;
  bool is_numpy_storage_syntax(
    const nlohmann::json &value,
    const std::string &scope,
    std::size_t depth) const;
  bool is_fold_only_numpy_function(const nlohmann::json &function_node);
  /// Converts a function definition unless every call to it is folded.
  void get_unfolded_function_definition(const nlohmann::json &function_node);
  /// Records the storage of every view passed to a call that is not folded.
  void track_numpy_view_call_escape(const nlohmann::json &call);
  /// Refuses a call of a def that passes a dict holding instances of more
  /// than one class.
  void refuse_mixed_instance_dict_argument(const nlohmann::json &call);
  void reject_escaped_numpy_view_read(const nlohmann::json &node) const;
  void reject_escaped_numpy_view_write(const nlohmann::json &target) const;
  /// Rejects value reads and writes of storage that escaped to an unknown
  /// call; shape queries stay allowed.
  void reject_escaped_numpy_view_use(const nlohmann::json &statement) const;

  void reject_numpy_view_identity_query(const nlohmann::json &node);

  void reject_copied_numpy_view_in_container(
    const nlohmann::json &ast_node,
    const std::set<std::string> &container_types);

  nlohmann::json
  get_ravel_receiver_node(const nlohmann::json &ravel_call) const;
  bool is_numpy_ravel_receiver(const nlohmann::json &ravel_call) const;
  nlohmann::json
  flat_subscript_receiver_node(const nlohmann::json &subscript_node) const;
  bool try_handle_flat_index_assignment(
    const nlohmann::json &ast_node,
    const nlohmann::json &target,
    codet &target_block);
  std::optional<exprt> try_build_flat_index_read(const nlohmann::json &element);

  // ExpressionType::SUBSCRIPT's handler, split out of get_expr into its own
  // function plus these sub-dispatch helpers -- each phase of a[...]'s
  // handling (base resolution, dict/tuple pointer unwrap, and one dispatch
  // per index shape: tuple, dict, bool-mask-rows, multi-axis tuple, fancy
  // list, bool-mask variable, __getitem__) is independently a return early
  // or fall-through step, so extracting them keeps every one individually
  // simple instead of one function accumulating get_expr's own decision
  // count as ADR-NP-003 etapa 2 adds more index shapes.
  exprt handle_subscript_expr(const nlohmann::json &element);
  std::optional<exprt>
  resolve_subscript_base(const nlohmann::json &element, exprt &array);
  std::optional<exprt> try_fold_constant_string_slice(
    const nlohmann::json &element,
    const exprt &array);
  void unwrap_subscript_base_types(
    exprt &array,
    typet &array_type,
    typet &array_type_for_dict,
    bool &array_is_dict_pointer,
    const nlohmann::json &element);
  std::optional<exprt> try_dispatch_tuple_subscript(
    const exprt &array,
    const typet &array_type,
    const nlohmann::json &slice,
    const nlohmann::json &element);
  std::optional<exprt> try_dispatch_dict_subscript(
    exprt &array,
    const typet &array_type_for_dict,
    bool array_is_dict_pointer,
    const nlohmann::json &element);
  bool subscript_targets_list_model(const typet &array_type) const;
  std::optional<exprt> try_dispatch_multidim_tuple_index(
    const exprt &array,
    const typet &array_type,
    const nlohmann::json &slice,
    const nlohmann::json &element,
    bool tuple_index_targets_list_model);
  std::optional<exprt> try_dispatch_multidim_tuple_axes(
    const exprt &array,
    const nlohmann::json &element,
    const std::vector<nlohmann::json> &idx_nodes);
  std::optional<exprt> try_dispatch_chained_axis_index(
    const exprt &array,
    const nlohmann::json &element,
    const std::vector<nlohmann::json> &idx_nodes);
  std::optional<exprt> try_dispatch_fancy_list_index(
    const exprt &array,
    const nlohmann::json &slice,
    const nlohmann::json &element,
    bool tuple_index_targets_list_model);
  std::optional<exprt> try_dispatch_bool_mask_variable_index(
    const exprt &array,
    const typet &array_type,
    const nlohmann::json &slice,
    const nlohmann::json &element,
    bool tuple_index_targets_list_model);
  std::optional<exprt> try_dispatch_fancy_index_via_list_variable(
    const exprt &array,
    const nlohmann::json &slice,
    const nlohmann::json &element);
  std::optional<exprt> try_dispatch_dunder_getitem(
    const nlohmann::json &element,
    const nlohmann::json &slice,
    const exprt &receiver);
  void reject_scalar_subscript(
    const typet &array_type,
    const nlohmann::json &element) const;

  std::optional<nlohmann::json>
  select_return_value_for_call(const nlohmann::json &call_node) const;

  nlohmann::json substitute_call_arguments(
    const nlohmann::json &node,
    const nlohmann::json &call_node) const;

  bool return_value_uses_call_argument(
    const nlohmann::json &return_value,
    const nlohmann::json &call_node) const;

  // return <call>(<param>, ...), e.g. `def transposed(a): return
  // np.transpose(a)`: true when every Name the call expression references is
  // either one of `params` or an imported module alias. Split out of
  // return_value_uses_call_argument to keep that function's own decision
  // count down.
  bool return_call_only_references_params_or_modules(
    const nlohmann::json &return_value,
    const nlohmann::json &params) const;

  void reject_unsafe_numpy_view_target(const nlohmann::json &target);
  void reject_unsafe_numpy_view_write_to(const std::string &root_id);

  void reject_numpy_view_slice_assignment(const nlohmann::json &target);

  /// Raise Python's TypeError for item assignment on an immutable container,
  /// reporting whether `container_type` is one.
  bool
  reject_immutable_item_assignment(const exprt &container, codet &target_block);

  void record_numpy_view_copy(const exprt &lhs, const nlohmann::json &rhs_node);
  std::string numpy_view_source_of(const std::string &storage_id) const;

  bool is_tracked_numpy_view_id(const std::string &symbol_id) const;

  void reject_nonconstant_numpy_view_write(const nlohmann::json &target) const;

  std::optional<std::vector<nlohmann::json>>
  build_numpy_nditer_logical_elements(const nlohmann::json &arg) const;

  std::optional<std::pair<std::vector<std::size_t>, std::vector<exprt>>>
  build_numpy_descriptor_materialized_elements(
    const nlohmann::json &arg,
    const std::string &unsupported_rank_error);

  std::optional<std::vector<std::size_t>>
  get_empty_numpy_literal_slice_shape(const nlohmann::json &arg) const;

  std::optional<exprt> build_numpy_descriptor_materialized_list(
    const nlohmann::json &arg,
    bool nested);

  /// Set when a view-shaped call (transpose, ravel, ...) was lowered to an
  /// independent copy rather than a view; consumed by the assignment binding.
  bool numpy_result_is_fresh_copy_ = false;
  /// Set when a numpy call registered the assignment target as a view.
  bool numpy_result_is_view_ = false;

  /// `a[...]` with a slice axis over a numpy parameter.
  bool is_numpy_param_slice(const nlohmann::json &subscript) const;

  /// `element` copied into a named temporary (or itself without a block).
  exprt hoist_numpy_element(const exprt &element);

  /// Named temporary holding `elems` (row-major) as an array of `shape`.
  exprt materialize_numpy_elements(
    const nlohmann::json &location_node,
    const std::vector<std::size_t> &shape,
    const std::vector<exprt> &elems,
    const typet &elem_type);

  /// `reshape_to`, when given, lays the same elements out in that shape.
  std::optional<exprt> build_numpy_descriptor_materialized_array(
    const nlohmann::json &arg,
    const std::vector<std::size_t> *reshape_to = nullptr);

  std::optional<std::vector<std::size_t>>
  get_numpy_nditer_logical_shape(const std::string &root_id) const;

  std::optional<typet>
  get_numpy_descriptor_element_type(const std::string &root_id) const;

  bool is_numpy_readonly_view_arg(const nlohmann::json &arg) const;

  void clear_numpy_view_copy(const exprt &lhs);

  void
  update_numpy_array_binding(const exprt &lhs, const nlohmann::json &rhs_node);
  void keep_numpy_shape_across_paths(
    const std::string &lhs_id,
    const nlohmann::json &rhs_node,
    bool unconditional_assignment,
    const std::optional<std::vector<std::size_t>> &shape_before);

  bool update_numpy_array_binding_from_name(
    const exprt &lhs,
    const std::string &lhs_id,
    const nlohmann::json &rhs_node,
    bool unconditional_assignment);

  bool preserve_conditional_numpy_alias_shape(
    const std::string &lhs_id,
    const std::string &rhs_id,
    bool unconditional_assignment);

  void copy_numpy_alias_shape_state(
    const std::string &lhs_id,
    const std::string &rhs_id);

  void reject_conditional_numpy_alias_rebind(
    const exprt &lhs,
    const nlohmann::json &rhs_node) const;

  bool record_numpy_view_copy_from_returned_argument(
    const exprt &lhs,
    const std::string &lhs_id,
    const nlohmann::json &rhs_node);

  void clear_numpy_array_storage_aliases_for(const std::string &symbol_id);

  void bind_numpy_array_storage_alias(
    const std::string &lhs_id,
    const std::string &rhs_id);

  symbolt *resolve_numpy_array_storage_alias(symbolt *symbol) const;

  std::string
  resolve_numpy_array_storage_alias_id(const std::string &symbol_id) const;

  /// Detach every live pointer-backed view (ADR-NP-003 etapa 2) of
  /// @p rebound_id from its storage, right before a plain `Name = ...`
  /// assignment rebinds that symbol to a new value. Real NumPy rebind
  /// semantics leave the old array object -- and anything still viewing it
  /// -- untouched; without this, a view's raw pointer would keep aliasing
  /// the same storage and silently start observing the new value instead.
  std::vector<std::string> numpy_views_of(const std::string &rebound_id) const;

  bool keep_numpy_result_view(const std::string &lhs_id);
  bool is_readonly_numpy_view_expr(const nlohmann::json &node) const;

  void record_numpy_constructor_binding(
    const exprt &lhs,
    const std::string &lhs_id,
    const nlohmann::json &rhs_node,
    bool unconditional_assignment);

  void detach_numpy_pointer_views_of(
    const std::string &rebound_id,
    const locationt &location,
    codet &target_block);

  /// Detach one view into a snapshot of just what it sees.
  void detach_numpy_pointer_view(
    const std::string &view_id,
    const locationt &location,
    codet &target_block);

  /// Detach several views of one storage into a single snapshot of that
  /// storage, so they keep aliasing each other.
  void share_numpy_storage_snapshot(
    const std::string &storage_id,
    const std::vector<std::string> &view_ids,
    const locationt &location,
    codet &target_block,
    const std::string &heir_id = "");
  std::vector<std::string>
  numpy_storage_aliases_of(const std::string &rebound_id) const;
  std::string hand_numpy_storage_to_alias(
    const std::string &rebound_id,
    const locationt &location,
    codet &target_block);

  bool should_rebuild_cached_numpy_row_subscript_rhs(
    const nlohmann::json &rhs_node) const;

  bool is_tracked_2d_numpy_array_symbol(const std::string &source_id) const;

  std::optional<nlohmann::json>
  rewrite_numpy_method_call_node(const nlohmann::json &call_node) const;
  bool is_numpy_subscript_reducer_receiver(
    const nlohmann::json &method_base,
    const std::string &method_name) const;

  // get_var_assign's RHS preprocessing step: rewrites `a.T` into
  // `np.transpose(a)` (numpy's own Attribute-shaped transpose sugar, with
  // no method-call node to reach rewrite_numpy_method_call_node through),
  // or else defers to rewrite_numpy_method_call_node for any other numpy
  // method-call RHS. Split out to keep get_var_assign's own decision count
  // from growing as more special-cased RHS rewrites land there.
  nlohmann::json rewrite_assign_rhs_node(const nlohmann::json &ast_node) const;
  nlohmann::json numpy_transpose_base(const nlohmann::json &node) const;

  // Classifies a Call node as a numpy method call: (is_a_method_call,
  // method_name, method_base, is_a_supported_copy_method,
  // is_a_supported_dispatch_rewrite_method). Split out of
  // rewrite_numpy_method_call_node() to keep that function's own decision
  // count low.
  std::tuple<bool, std::string, nlohmann::json, bool, bool>
  classify_numpy_method_call(const nlohmann::json &call_node) const;

  bool
  method_base_is_imported_module(const std::string &method_base_name) const;

  bool
  method_base_is_tracked_numpy_array(const std::string &method_base_name) const;

  // Builds the np.<method_name>(method_base, ...original args...) rewrite of
  // a recognized numpy method call.
  nlohmann::json build_numpy_method_rewrite_node(
    const nlohmann::json &call_node,
    const std::string &method_name,
    const nlohmann::json &method_base) const;

  // =========================================================================
  // Unpacking helper methods
  // =========================================================================

  /**
   * @brief Handles tuple/list unpacking assignment.
   *
   * Detects and processes assignments where the target is a Tuple or List,
   * performing unpacking of the RHS into multiple variables.
   *
   * @param ast_node The assignment AST node.
   * @param target The assignment target (Tuple or List node).
   * @param target_block The code block to add generated code to.
   * @return true if this was an unpacking assignment and was handled.
   */
  void register_unpacked_linalg_results(
    const nlohmann::json &value,
    const nlohmann::json &target);
  bool handle_unpacking_assignment(
    const nlohmann::json &ast_node,
    const nlohmann::json &target,
    codet &target_block);

  bool unpack_record_is_trusted(const nlohmann::json &value) const;

  /// Unpacks @p value, an element of an enclosing unpacking, into the nested
  /// Tuple or List @p target. A list must be a symbol, or a member of a tuple
  /// variable or parameter, with element types recorded exactly; any other
  /// value or target is refused.
  void unpack_nested_target(
    const nlohmann::json &ast_node,
    const nlohmann::json &target,
    const exprt &value,
    codet &target_block);

  exprt tuple_member_list_source(const exprt &value) const;

  void bind_tuple_member_list_types(
    const nlohmann::json &ast_node,
    const exprt &lhs,
    const exprt &rhs);

  exprt hold_tuple_member_list(
    const nlohmann::json &ast_node,
    const exprt &value,
    codet &target_block);

  exprt hold_param_tuple_member_list(
    const nlohmann::json &ast_node,
    const exprt &value,
    codet &target_block);
  typet annotated_tuple_member_elem_type(const exprt &value);
  bool record_annotated_tuple_member(const exprt &value, const exprt &target);
  exprt hold_annotated_tuple_member_list(
    const nlohmann::json &ast_node,
    const exprt &value,
    codet &target_block);
  void note_tuple_member_list(
    const struct_typet &tuple_type,
    std::size_t i,
    const exprt &list);
  typet tuple_member_list_elem_type(const exprt &list) const;
  exprt hold_noted_tuple_member_list(
    const nlohmann::json &ast_node,
    const nlohmann::json &target,
    const exprt &value,
    typet &elem_type,
    codet &target_block);
  exprt hold_unpack_elem(
    const nlohmann::json &ast_node,
    const exprt &value,
    codet &target_block);
  bool stores_through_nested_subscript();

  bool record_param_tuple_member(
    const exprt &tuple,
    std::size_t i,
    const exprt &list);

  /**
   * Desugar a tuple/list unpacking whose targets include lvalues (a[i],
   * obj.attr) into temp-mediated single assignments routed through the normal
   * single-assignment path. Evaluates every RHS element into a temporary
   * first (Python evaluates the whole RHS before assigning), then stores each
   * target, so the swap a[i], a[j] = a[j], a[i] is handled soundly (#4792).
   * Requires the RHS to be a Tuple/List literal of matching arity.
   */
  void desugar_unpacking_with_lvalue_targets(
    const nlohmann::json &ast_node,
    const nlohmann::json &target,
    codet &target_block);

  // =========================================================================
  // Symbol creation helper methods
  // =========================================================================

  /**
   * @brief Creates symbol for unannotated assignment with inferrable types.
   *
   * For assignments without type annotations where the RHS type can be
   * inferred (Lambda, Call, BoolOp), creates the appropriate symbol.
   *
   * @param ast_node The assignment AST node.
   * @param target The assignment target node.
   * @param sid The symbol ID for the variable.
   * @param is_global Whether this is a global variable.
   * @return Pointer to created symbol, or nullptr if not applicable.
   */
  symbolt *create_symbol_for_unannotated_assign(
    const nlohmann::json &ast_node,
    const nlohmann::json &target,
    const symbol_id &sid,
    bool is_global);

  /**
   * @brief Checks if variable is in global declarations.
   *
   * @param sid The symbol ID to check.
   * @return true if the variable is declared as global.
   */
  bool is_global_variable(const symbol_id &sid) const;

  /// Binds each name of a `nonlocal` statement to the enclosing function's
  /// local, refusing the forms whose writes would not reach it.
  void declare_nonlocal(const nlohmann::json &element);

  /// Points @p sid at the enclosing function's local when the current
  /// function declared its name `nonlocal`.
  void redirect_nonlocal(symbol_id &sid) const;

  /**
   * @brief Extracts variable name from assignment target.
   *
   * Handles Name, Attribute, and Subscript target types.
   *
   * @param target The assignment target node.
   * @return The extracted variable name.
   * @throws std::runtime_error if target type is unsupported.
   */
  std::string extract_target_name(const nlohmann::json &target) const;

  // =========================================================================
  // RHS processing helper methods
  // =========================================================================

  /// The first argument of \p call when it is a call to a reordering builtin
  /// (sorted/reversed/list), else nullptr.
  static const nlohmann::json *
  reordering_builtin_arg(const nlohmann::json &call);

  void record_annotated_list_elem_type(
    const nlohmann::json &ast_node,
    const std::string &lhs_id);
  void copy_elem_types_from_reordering_builtin(
    const nlohmann::json &call_node,
    const exprt &call,
    const std::string &lhs_id);

  /**
   * @brief Handles function call RHS assignment.
   *
   * Processes assignments where the RHS is a function call, handling
   * constructor calls, instance attribute copying, and list return types.
   *
   * @param ast_node The assignment AST node.
   * @param lhs_symbol The LHS symbol.
   * @param lhs The LHS expression.
   * @param rhs The RHS expression (function call).
   * @param location The source location.
   * @param is_ctor_call Whether this is a constructor call.
   * @param target_block The code block to add generated code to.
   */
  std::string user_class_of(const typet &type);
  void
  add_presence_flags(const nlohmann::json &class_node, struct_typet &clazz);
  void flag_class_attrs_read_in_init(
    const nlohmann::json &class_node,
    struct_typet &clazz);
  std::vector<std::string>
  outside_stored_class_attrs(const nlohmann::json &class_node) const;
  exprt presence_flag_of(const exprt &member) const;
  void clear_presence_flags(const code_typet &type, exprt &body) const;
  static exprt::operandst
  presence_flag_clears(const struct_typet &clazz, const exprt &self);
  exprt
  guard_presence_flagged_read(const nlohmann::json &element, const exprt &expr);
  void set_presence_flag(
    const exprt &lhs,
    const nlohmann::json &ast_node,
    codet &target_block);
  exprt read_unless_shadowed(const exprt &member, const exprt &flag);
  void reject_attribute_added_on_some_paths(
    const std::string &receiver,
    const std::string &class_name,
    const std::string &attr) const;
  void reject_attribute_scalar_change(const exprt &lhs, const exprt &rhs);
  void reject_list_slot_class_change(
    const exprt &lhs,
    const nlohmann::json &ast_node,
    bool is_ctor_call);
  void reject_attribute_class_change(
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &ast_node,
    bool is_ctor_call);
  void widen_int_target_for_float_call(
    exprt &lhs,
    const exprt &rhs,
    bool is_ctor_call);
  // Retype a plain symbol target typed as a class struct to the `Cls*`
  // reference it is assigned, so the reference is bound, not copied.
  void bind_class_reference(symbolt *lhs_symbol, exprt &lhs, const exprt &rhs);
  void handle_function_call_rhs(
    const nlohmann::json &ast_node,
    symbolt *lhs_symbol,
    exprt &lhs,
    exprt &rhs,
    const locationt &location,
    bool is_ctor_call,
    codet &target_block);

  void wrap_call_result_in_optional(
    const nlohmann::json &ast_node,
    const exprt &lhs,
    exprt &rhs,
    const locationt &location,
    codet &target_block);

  /**
   * @brief Handles string literal assignment to str-typed variable.
   *
   * When assigning a string literal to a variable with str type annotation,
   * converts the literal to a character array expression.
   *
   * @param ast_node The assignment AST node.
   * @param lhs_type The LHS type string.
   * @param rhs The current RHS expression.
   * @return Updated RHS expression (character array if applicable).
   */
  exprt handle_string_literal_rhs(
    const nlohmann::json &ast_node,
    const std::string &lhs_type,
    const exprt &rhs);

  // =========================================================================
  // Helper methods for binary operator expression handling
  // =========================================================================

  /**
   * @brief Handles type identity checks (value is type_identifier).
   *
   * Handles identity checks involving Python type objects.
   * Type objects are singletons, so identity comparisons between
   * type objects can be resolved by comparing their identifiers.
   *
   * @param op The operator string ("Is" or "IsNot").
   * @param lhs The left operand expression.
   * @param rhs The right operand expression.
   * @param left The left operand JSON AST node.
   * @param right The right operand JSON AST node.
   * @return Boolean result expression, or nil_exprt if not a type identity
   * check.
   */
  exprt handle_type_identity_check(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right);

  /// handle_erased_type_comparison, else handle_type_identity_check.
  exprt handle_type_comparison(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right);

  exprt erased_type_argument(const nlohmann::json &node);

  /// The class object type(x) yields for a pointer whose runtime class is not
  /// known statically; not an identifier, so it never names a real class.
  static constexpr const char *unknown_class_name = "<unknown class>";

  /// `type(x) is T`, `is not`, `==` or `!=` for a builtin scalar T when x's
  /// static type was erased to `void *`; nil otherwise.
  exprt handle_erased_type_comparison(
    const std::string &op,
    const nlohmann::json &left,
    const nlohmann::json &right);

  /// The class an `is` operand certainly denotes, or nullopt for one that is
  /// not a class. Throws for a variable holding a class when its name is bound
  /// more than once, since which class it holds then depends on the path.
  std::optional<std::string>
  class_identity_operand(const nlohmann::json &node, const exprt &expr) const;

  /// Runtime dispatch for a tagged-scalar (PyObject-shaped) operand, which none
  /// of the static-type-driven paths can handle. Throws for an operator this
  /// mode does not model.
  void box_into_tagged_slot(
    const exprt &rhs,
    const locationt &location,
    const exprt &lhs,
    codet &target_block);
  exprt compare_none_flagged(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right);
  exprt tagged_equality(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right);
  exprt tagged_identity(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right,
    const nlohmann::json &element);
  exprt tag_runtime_str(
    const std::string &op,
    const exprt &operand,
    const exprt &tagged,
    const nlohmann::json &element);
  exprt handle_tagged_scalar_binop(
    const std::string &op,
    const exprt &untagged_lhs,
    const exprt &untagged_rhs,
    const nlohmann::json &left,
    const nlohmann::json &right,
    const nlohmann::json &element);
  exprt tagged_membership(
    const std::string &op,
    exprt lhs,
    exprt rhs,
    const nlohmann::json &right,
    const nlohmann::json &element);
  std::optional<exprt>
  tagged_equals_any(const exprt &tagged, const nlohmann::json &right);
  exprt tagged_key_membership(
    const exprt &tagged,
    exprt rhs,
    const exprt &is_str,
    const nlohmann::json &element,
    bool invert);

  /// `d1 | d2` (PEP 584) on two dicts; nil if either operand is not a dict.
  /// Throws for the other bitwise operators on dicts.
  exprt handle_dict_bitwise(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &element);

  exprt
  build_emptiness_check(const exprt &value, const nlohmann::json &element);

  /// A call statement nested in an expression is invisible to goto-convert's
  /// side-effect removal, so it would reach the solver unevaluated.
  static void convert_function_call_to_side_effect(exprt &expr);

  /**
   * @brief Converts function calls in binary operands to side effects.
   * @param lhs Left operand expression (may be modified).
   * @param rhs Right operand expression (may be modified).
   */
  void convert_function_calls_to_side_effects(exprt &lhs, exprt &rhs);

  /**
   * @brief Handles chained comparison expressions (e.g., 0 <= x <= 10).
   * @param element The JSON AST node containing the chained comparison.
   * @param bin_expr The base binary expression.
   * @param reuse The temporary bin_expr binds comparators[0] to, or nil.
   * @return The combined expression for the chained comparison.
   */
  exprt handle_chained_comparisons_logic(
    const nlohmann::json &element,
    exprt &bin_expr,
    exprt reuse = nil_exprt());

  /// Converts the operands of the chained comparison's pair \p i, binding
  /// those an adjacent pair also reads; \p first_pair is pair 0.
  std::pair<exprt, exprt> chained_pair_operands(
    const nlohmann::json &element,
    size_t i,
    exprt &first_pair,
    exprt &reuse);

  /// exact_int_float_relation where an operand has a side effect: evaluates it
  /// once, in place, into a temporary, which \p rhs_reuse is set to for the
  /// right one. Nil where no operand can be bound or promoting is exact.
  exprt bound_int_float_relation(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &element,
    exprt &rhs_reuse);

  /// Binds a side-effecting comparator that two adjacent pairs of a chained
  /// comparison read to a temporary, so Python's single evaluation is kept.
  /// Returns the expression that assigns and yields it, setting \p reuse to
  /// the temporary, or nil when the operand needs no binding.
  exprt bind_chained_comparator(
    const exprt &operand,
    const nlohmann::json &element,
    exprt &reuse);

  /// Prepares \p operand for two reads: returns the first read and sets
  /// \p reread to the second, binding a side-effecting operand to a
  /// temporary. Nil when such an operand cannot be bound.
  exprt bind_operand_read_twice(
    const exprt &operand,
    const nlohmann::json &element,
    exprt &reread);

  /**
   * @brief Determines if None comparison setup is needed.
   *
   * Checks whether the operation involves None comparisons that shouldn't
   * unwrap optional types.
   *
   * @param op The operator string (e.g., "Eq", "Is").
   * @param lhs The left operand expression.
   * @param rhs The right operand expression.
   * @return true if this is a None comparison, false otherwise.
   */
  bool handle_none_check_setup(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs);

  /**
   * @brief Handles array-related binary operations.
   *
   * Processes zero-length array comparisons and string concatenation.
   *
   * @param op The operator string.
   * @param lhs The left operand expression (may be modified for concatenation).
   * @param rhs The right operand expression (may be modified for
   * concatenation).
   * @param left The left operand JSON AST node.
   * @param right The right operand JSON AST node.
   * @param element The full binary operation JSON AST node.
   * @return The result expression, or nil_exprt if not an array operation.
   */
  exprt numpy_array_arithmetic(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right,
    const locationt &location);
  bool is_numpy_valued_node(const nlohmann::json &node) const;
  void reject_rebound_numpy_scalar_name(const nlohmann::json &node) const;
  bool
  is_weak_numpy_operand(const nlohmann::json &node, const typet &type) const;
  exprt raise_if_outside_numpy_integer(
    const exprt &value,
    const typet &element,
    const typet &result_type,
    const locationt &location);
  exprt numpy_complex_element_op(
    const std::string &op,
    const exprt &x,
    const exprt &y,
    const typet &type);
  exprt numpy_complex_quotient(const exprt &x, const exprt &y, const typet &dt);
  exprt numpy_or_array_operation(
    const std::string &op,
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right,
    const nlohmann::json &element);
  void cast_weak_float_compare(
    const std::string &op,
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right) const;
  void
  guard_negative_exponents(const exprt &exponents, const locationt &location);
  exprt numpy_elementwise(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const typet &type);
  exprt raise_in_expression(
    const std::string &exception,
    const std::string &message,
    const typet &type);
  exprt str_arithmetic_type_error(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs);
  void reject_unmodelled_array_arithmetic(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &element);
  exprt
  numpy_float_remainder(const exprt &x, const exprt &y, const typet &type);
  exprt
  numpy_float_floor_divide(const exprt &x, const exprt &y, const typet &type);
  exprt numpy_element_op(
    const std::string &op,
    const exprt &x,
    const exprt &y,
    const typet &type);
  exprt handle_array_operations(
    const std::string &op,
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right,
    const nlohmann::json &element);

  /// Builds a `bytes` concatenation (`lhs + rhs`) as a fresh array literal of
  /// size `len(lhs) + len(rhs)`, indexing each source in turn. Returns
  /// nil_exprt if either side's length is not a compile-time constant.
  exprt build_bytes_concat(const exprt &lhs, const exprt &rhs);
  /// `bytes * n` for a literal int n, as a fresh array literal of the bytes
  /// n times over (#13385); nil_exprt otherwise.
  exprt build_bytes_repeat(const exprt &bytes, const exprt &count);
  /// `bytes + bytes` or a bytes repetition; nil_exprt for any other operands.
  exprt bytes_operation(
    const std::string &op,
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &element);

  // A right operand of list + that is never a list: a scalar, a str, or a
  // tuple outside `+=` (which extends the list).
  bool is_definite_non_list_addend(
    const typet &type,
    const nlohmann::json &element) const;

  /**
   * @brief Handles list-related binary operations.
   *
   * Processes list comparison, concatenation, and repetition.
   *
   * @param op The operator string.
   * @param lhs The left operand expression (may be modified for repetition).
   * @param rhs The right operand expression (may be modified for repetition).
   * @param left The left operand JSON AST node.
   * @param right The right operand JSON AST node.
   * @param element The full binary operation JSON AST node.
   * @return The result expression, or nil_exprt if not a list operation.
   */
  exprt handle_list_operations(
    const std::string &op,
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right,
    const nlohmann::json &element);

  /**
   * @brief Handles type mismatches in relational operations.
   *
   * Processes single-character comparisons and float-vs-string comparisons.
   *
   * @param op The operator string.
   * @param lhs The left operand expression (may be modified).
   * @param rhs The right operand expression (may be modified).
   * @param element The full binary operation JSON AST node.
   * @return The result expression, or nil_exprt if no special handling needed.
   */
  exprt handle_relational_type_mismatches(
    const std::string &op,
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &element);

  /**
   * @brief Handles string-related binary operations.
   *
   * Processes string type inference and delegates to string handler.
   *
   * @param op The operator string.
   * @param lhs The left operand expression (may be modified).
   * @param rhs The right operand expression (may be modified).
   * @param left The left operand JSON AST node.
   * @param right The right operand JSON AST node.
   * @param element The full binary operation JSON AST node.
   * @return The result expression, or nil_exprt if not a string operation.
   */
  exprt handle_string_binary_operations(
    const std::string &op,
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right,
    const nlohmann::json &element);

  /**
   * @brief Builds a binary expression with proper type and location.
   *
   * Determines result type, sets location, handles type promotions,
   * and adds operands to the expression.
   *
   * @param op The operator string.
   * @param lhs The left operand expression (may be modified for type casting).
   * @param rhs The right operand expression (may be modified for type casting).
   * @return The constructed binary expression.
   */
  exprt build_binary_expression(const std::string &op, exprt &lhs, exprt &rhs);

  /**
   * @brief Infers function return type from return statements in the body.
   *
   * @param body The JSON AST node representing the function body statements.
   * @return The inferred return type (struct_typet for tuples), or empty_typet
   *         if no inferrable return type is found.
   */
  typet infer_return_type_from_body(const nlohmann::json &body);

  // =========================================================================
  // String method helpers
  // =========================================================================

  exprt handle_string_type_mismatch(
    const exprt &lhs,
    const exprt &rhs,
    const std::string &op);

  void process_forward_reference(
    const nlohmann::json &annotation,
    codet &target_block);

  // Build the class a `tag-<Name>` symbol type refers to when it is defined
  // later in the module, so the type can be followed.
  void build_forward_class(const typet &type);

  // =========================================================================
  // Optional type helpers
  // =========================================================================

  /// Wrap values in Optional
  typet optional_return_type(
    const nlohmann::json &function_node,
    const typet &declared);
  typet union_return_type(
    const nlohmann::json &return_node,
    const nlohmann::json &function_node,
    bool &is_optional);
  exprt wrap_in_optional(const exprt &value, const typet &optional_type);
  /// \p value wrapped when \p type is an Optional<T> struct, else unchanged.
  exprt wrap_if_optional(const exprt &value, const typet &type)
  {
    return type_utils::is_optional_struct(type) ? wrap_in_optional(value, type)
                                                : value;
  }
  /// None, a literal or a scalar stored into an Optional<T> variable, wrapped
  /// (#8016, #8248).
  exprt wrap_stored_if_optional(const exprt &value, const typet &type);
  typet optional_ternary_type(exprt &then, exprt &else_expr, bool then_is_none);
  exprt get_return_value(const nlohmann::json &value);
  typet subscript_annotation_type(
    const std::string &base,
    const nlohmann::json &var_node);

  // =========================================================================
  // Enum support helpers
  // =========================================================================

  /// Build a struct expression for an enum member (e.g. TrafficLight.GREEN)
  /// so that it carries the enum class type rather than a raw int.
  exprt make_enum_member_struct_expr(
    const symbolt &int_sym,
    const std::string &class_name,
    const std::string &member_name);

  void adopt_tagged_element(symbolt *lhs_symbol, exprt &lhs, const exprt &rhs);

  void adopt_array_type(
    symbolt &lhs_symbol,
    exprt &lhs,
    exprt &rhs,
    bool rebound = false);
  bool takes_other_strs(const symbolt &symbol, const typet &type);

  /// Handle Optional value access
  exprt materialize_optional(const exprt &expr, const nlohmann::json &element);
  exprt check_float_fits_int_return(
    const nlohmann::json &ast_node,
    const exprt &value,
    codet &target_block);
  /// The address of \p array, a constant char array holding a string literal.
  static exprt string_literal_address(const exprt &array);
  void
  decay_string_literal_returns(exprt &node, const typet &return_type) const;
  exprt coerce_optional_return(
    const exprt &value,
    const locationt &location,
    codet &target_block);
  exprt narrow_optional_return(
    const exprt &value,
    const locationt &location,
    codet &target_block);
  exprt resolve_optional_operands(
    const std::string &op,
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &element,
    bool is_none_check);
  exprt unwrap_optional_if_needed(
    const exprt &expr,
    const nlohmann::json &element = nlohmann::json());
  /// The tuple an Optional[tuple] \p value holds, raising TypeError with
  /// \p message where it holds None; any other value is returned as is.
  exprt optional_tuple_payload(
    const exprt &value,
    const nlohmann::json &element,
    const std::string &message);

  // =========================================================================
  // Dunder method dispatch for user-defined struct types
  // =========================================================================

  static std::string op_to_rdunder(const std::string &op);
  exprt optional_truthiness(const exprt &optional);
  /// Rewrite @p cond into its class's __bool__, or else __len__() != 0, when
  /// it has one.
  exprt apply_bool_dunder(exprt cond, const locationt &location);
  symbolt *truth_dunder(const std::string &class_name);
  exprt dunder_result_truth(const exprt &result, const locationt &location);
  /// An instance held by value whose class defines neither __bool__ nor
  /// __len__, so it is always true.
  bool is_always_true_instance(const exprt &value);
  /// The truth of an Optional, or of an instance that is always true or whose
  /// class defines __bool__ or __len__; any other value comes back unchanged.
  exprt
  optional_or_instance_truth(const exprt &value, const locationt &location);
  /// The truth of an instance whose class defines __bool__ or __len__, as a
  /// call that runs where @p value is tested; a reference holding None is
  /// false. Nil for any other value, or one with a side effect.
  exprt instance_bool_call(const exprt &value, const locationt &location);
  /// Whether @p e is an instance whose class may make it false: it defines
  /// __bool__ or __len__.
  bool instance_may_be_false(const exprt &e);

  /// `is` on a tagged value that folds to a constant; nil when it does not.
  exprt fold_tagged_identity(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right,
    const nlohmann::json &element);

  /// `is` between two tagged values: True when the payload is one object,
  /// otherwise an unsupported property. Nil where no guard can be emitted.
  exprt tagged_identity_by_payload(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &element);

  /// Python truthiness of a tagged value, a call on its address.
  exprt tagged_truthiness(exprt value, const nlohmann::json &node);

  /// A subscript whose base is a tagged value, read as the str it holds;
  /// nullopt for any other base.
  std::optional<exprt>
  try_index_tagged_str(exprt array, const nlohmann::json &element);

  /// A unary operator on a tagged operand: `-` and `not` are modelled.
  exprt handle_tagged_unary_operator(
    const std::string &op,
    const exprt &operand,
    const nlohmann::json &element);

  /// Throws on a tagged operand of an `and`/`or` whose value is used.
  void refuse_tagged_boolop_operand(const exprt &operand) const;
  void refuse_bool_with_list_operand(const exprt &logical_expr) const;
  void refuse_lossy_any_boolop_operand(
    const exprt &logical_expr,
    const typet &result_type,
    const nlohmann::json &element) const;
  bool boolop_takes_tagged_value(
    const exprt &logical_expr,
    const typet &result_type,
    const nlohmann::json &element) const;
  exprt build_tagged_boolop(
    const exprt &logical_expr,
    const std::function<exprt(const exprt &)> &truthy,
    const locationt &location);
  void refuse_lossy_instance_boolop_operand(
    const exprt &logical_expr,
    const typet &result_type,
    const nlohmann::json &element);

  /// The truthiness of a str and/or operand: false for None or "", else true;
  /// an instance's is its __bool__. Any other value comes back unchanged.
  exprt boolop_string_truthiness(const exprt &value, const locationt &location);

  /// Rewrite a string @p str into `strlen(str) != 0`, its truthiness; any
  /// other value comes back unchanged.
  exprt apply_string_truthiness(const exprt &str, const locationt &location);
  exprt chosen_branch_truthiness(const exprt &value, const locationt &location);
  exprt bound_value_truthiness(const exprt &bound, const locationt &location);
  void take_str_branch_truth(
    const typet &result_type,
    exprt &then,
    exprt &else_expr,
    const locationt &location);

  /// apply_bool_dunder for the `not` operator; a no-op for any other @p op.
  exprt apply_bool_dunder_for_not(
    const std::string &op,
    exprt operand,
    const locationt &location);

  symbolt *find_dunder_method(
    const std::string &class_name,
    const std::string &dunder_name);
  /// The operational model's per-key-type copy of @p dunder that a subscript
  /// of a @p class_name instance with key @p key_node reaches, such as
  /// Counter's `__getitem_str__`; @p dunder itself when there is none.
  std::string keyed_dunder_name(
    const std::string &class_name,
    const std::string &dunder,
    const nlohmann::json &key_node);
  /// Whether the operational model of @p class_name defines method @p name.
  bool is_model_dunder(const std::string &class_name, const std::string &name);
  /// The bounds of a step-less slice @p key_node, 0 and the largest int when
  /// omitted, as the leading arguments of @p variant (such as array's
  /// `__getitem_slice__`) when the operational model of @p class_name
  /// defines it.
  std::optional<nlohmann::json> model_slice_bounds(
    const std::string &class_name,
    const std::string &variant,
    const nlohmann::json &key_node);

  /// Class @p value_node is an instance of, or "" when it is not an instance.
  /// Resolves both a bound name and a constructor temporary.
  std::string instance_class_name(const nlohmann::json &value_node);
  nlohmann::json fixed_attribute_value(const nlohmann::json &attribute);
  nlohmann::json fixed_attribute_value(
    const nlohmann::json &attribute,
    const std::string &owner);
  std::string attribute_class_name(const nlohmann::json &attribute);
  std::string
  attribute_owner_class(const nlohmann::json &attribute, const exprt &member);
  bool holds_fixed_value(const nlohmann::json &attribute, const exprt &member);

  /// True when @p value_node denotes a user-defined class instance, as opposed
  /// to a model container that merely resolves to a class name.
  bool is_class_instance(const nlohmann::json &value_node);
  /// The user class a Name's symbol is bound to, or "" when it is none.
  std::string bound_class_name(const nlohmann::json &value_node);
  bool has_dunder_method(
    const nlohmann::json &value_node,
    const std::string &dunder_name);
  std::string new_instance_class(const exprt &operand) const;
  /// `C() == C()` for classes that define no equality: each call makes an
  /// object of its own, so equal fields do not make them equal (#13737). Nil
  /// for any other operator or operands.
  exprt compare_new_instances(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs);
  exprt dispatch_dunder_operator(
    const std::string &op,
    exprt &lhs,
    exprt &rhs,
    const locationt &loc);
  exprt dispatch_unary_dunder_operator(
    const std::string &op,
    exprt &operand,
    const locationt &loc);
  symbolt *own_text_method(
    const std::string &cls,
    std::initializer_list<const char *> names);
  exprt str_dunder_call(const exprt &value, const locationt &loc);
  exprt read_property(
    const exprt &object,
    const std::string &name,
    const nlohmann::json &node);
  const symbolt *exact_repr_method(const nlohmann::json &node);
  void run_element_reprs(const exprt &list, const nlohmann::json &node);
  bool try_dispatch_dunder_setitem(
    const nlohmann::json &target,
    const nlohmann::json &ast_node,
    const exprt &container,
    codet &target_block);
  std::optional<exprt> dispatch_item_dunder_by_type(
    const exprt &receiver,
    const nlohmann::json &receiver_node,
    const std::string &dunder,
    const nlohmann::json &args);
  bool is_plain_user_class(const std::string &class_name);
  bool is_plain_instance(const typet &type);
  bool may_bind_method(std::vector<std::string> methods) const;
  bool lacks_binary_dunder(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs);
  exprt
  operand_type_error(const std::string &op, const exprt &lhs, const exprt &rhs);
  bool holds_mixed_constructor_arg(const exprt &operand);
  exprt refuse_mixed_constructor_arg(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const locationt &loc);
  /// Reports \p message as an unsupported construct where the path reaches
  /// \p loc, and ends the path there.
  void
  end_path_as_unsupported(const std::string &message, const locationt &loc);
  void guard_str_number_return(
    const nlohmann::json &value_node,
    exprt &value,
    const locationt &location);

  // =========================================================================
  // Member variables
  // =========================================================================

  contextt &symbol_table_;
  const nlohmann::json *ast_json;
  /// The entry-point module AST, captured at construction. `ast_json` is
  /// temporarily swapped to imported modules during conversion (see with_ast),
  /// so this retains a stable handle to the top-level module whose body holds
  /// the constructor call sites used by cross-module attribute-type inference.
  const nlohmann::json *entry_ast_;
  /// Additional positional Python files passed on the command line
  /// (github #6211), each a fully parsed and annotated module AST. May be
  /// null (single-file invocations) or empty.
  const std::vector<nlohmann::json> *extra_asts_;
  const global_scope &global_scope_;
  type_handler type_handler_;
  element_type_registry element_type_registry_;
  /// The scalar element type of the lists tuples of one shape were built
  /// holding at a member, nil once two of them disagree (#10234).
  std::map<std::pair<std::string, std::size_t>, typet> tuple_member_list_elems_;
  /// Lists whose recorded element type is such a guess, so a read checks it.
  std::unordered_set<std::string> checked_lists_;
  std::optional<bool> nested_subscript_store_;
  std::vector<std::function<void()>> deferred_checks_;
  string_builder *string_builder_;
  symbol_generator sym_generator_;

  namespacet ns;
  typet current_element_type;
  typet current_func_return_type_;
  /// The V of the current function's `-> dict[K, V]` annotation (#9306).
  typet current_func_dict_value_type_;
  /// Whether the program annotates the current function `-> int`.
  bool current_func_annotated_int_ = false;
  /// Whether the current function has one `return` statement (#9074).
  bool current_func_single_return_ = false;
  /// The target of a ternary that is itself a return value; see
  /// optional_ternary_type.
  typet ternary_return_target_;
  std::string main_python_file;
  std::string current_python_file;
  size_t not_callable_count_ = 0;
  nlohmann::json imported_module_json;
  std::string current_func_name_;
  std::string current_class_name_;
  std::size_t get_expr_depth_ = 0;
  code_blockt *current_block;
  exprt *current_lhs;
  /// The operands of the `is`, `is not`, `==` or `!=` being converted: a
  /// type() call that is one of them may yield unknown_class_name.
  std::array<const nlohmann::json *, 2> type_compared_operands_{};
  /// The operands of the operator being converted, which read a tagged
  /// attribute's None flag themselves (#10350).
  std::array<const nlohmann::json *, 2> none_aware_operands_{};
  exprt
  guard_none_flagged_read(const nlohmann::json &element, const exprt &expr);
  string_handler string_handler_;
  python_math math_handler_;
  complex_handler complex_handler_;
  dynamic_type_handler dynamic_type_handler_;
  tuple_handler *tuple_handler_;
  python_dict_handler *dict_handler_;
  python_typechecking *typechecker_ = nullptr;
  python_lambda *lambda_handler_;
  python_exception_handler *exception_handler_;

  bool is_converting_lhs = false;
  bool is_converting_rhs = false;

  // The assignment target node currently being converted, or null. Reads
  // nested inside a target -- the index in `xs[idx[0]] = v`, the base in
  // `xs[0][1] = v` -- are converted with is_converting_lhs set too, so only
  // node identity picks out the slot actually being stored to.
  const nlohmann::json *lhs_store_target_ = nullptr;

  /// Is @p node the slot this assignment stores into? A store target must
  /// stay an lvalue; a read may be bound to a temporary.
  bool is_store_target(const nlohmann::json &node) const
  {
    return is_converting_lhs && lhs_store_target_ == &node;
  }

  /// The operand of an isinstance() that asks only for int, float, bool or str.
  const nlohmann::json *scalar_isinstance_operand_ = nullptr;

  // The ZeroDivisionError guard (and its divisor hoist) must be emitted only
  // where the division is really code-generated in its execution context.
  // Keep it inside a lambda body converted at its definition (the enclosing
  // block is still current) and suppress it during the discarded type-probe
  // pass of an assignment RHS (which would otherwise emit the guard twice as
  // dead code and evaluate a side-effecting divisor an extra time).
  bool converting_defaults_ = false;
  bool converting_lambda_body_ = false;
  const nlohmann::json *lambda_result_ = nullptr;
  std::map<std::string, irep_idt> lambda_copies_;
  bool in_rhs_type_probe_ = false;
  // Set while probe_expr() evaluates a node only to inspect its result.
  bool in_scratch_probe_ = false;
  // A clause is a specification, not code: converting one must not plant a
  // statement into the enclosing block. The guard did, so annotating a file
  // changed its verification result with contracts switched off, and a `//` in
  // a loop invariant raised inside the loop body. C emits nothing from a
  // clause either.
  bool in_contract_clause_ = false;
  bool lowering_chained_compare_ = false;
  bool in_lazy_operand_ = false;
  // Number of try bodies enclosing the statement being converted.
  unsigned try_body_depth_ = 0;
  // The test of the assert statement being converted; see
  // lower_short_circuit_boolop.
  const nlohmann::json *asserted_test_ = nullptr;
  // The and/or nodes whose value is only tested; see take_dict_operand_truth.
  std::set<const nlohmann::json *> tested_boolops_;
  static std::set<const nlohmann::json *>
  boolops_tested_by(const nlohmann::json &test);
  /// tested_boolops_ for the operand of the UnaryOp @p unary: `not` only needs
  /// its truth.
  std::set<const nlohmann::json *>
  boolops_tested_under(const nlohmann::json &unary);
  // The value of the assignment being converted; see
  // refuse_lossy_any_boolop_operand.
  const nlohmann::json *assigned_value_ = nullptr;
  const nlohmann::json *returned_value_ = nullptr;

  bool needs_operand_guard(const std::string &op, const exprt &rhs) const;
  // Set by resolve_any_subscript_array_type when it adopts an array type for
  // an Any-annotated `row = a[i]`-style assignment. The RHS in that case is a
  // raw index/slice expression rather than an already-materialized array
  // symbol, and the backend rejects a single whole-array-to-whole-array
  // code_assignt between those (Z3 sort mismatch) -- get_var_assign's final
  // store must copy it element by element instead.
  bool any_subscript_array_needs_copy_ = false;
  // An array-type probe may already have built this exprt while resolving the
  // RHS's real type. get_var_assign's RHS fetch reuses it instead of converting
  // the same RHS AST node a second time (which would duplicate any temporaries/
  // instructions the probe emitted, e.g. for fancy/mask/column selection).
  exprt cached_any_subscript_rhs_;
  bool has_cached_any_subscript_rhs_ = false;
  std::set<std::string> numpy_array_symbols_;
  std::unordered_map<std::string, std::string> numpy_random_generator_states_;
  std::size_t numpy_random_module_state_version_ = 0;
  std::unordered_map<irep_idt, std::string, irep_id_hash> class_object_names_;
  /// Ids of the classes used as runtime class values.
  std::map<std::string, int> class_ids_;

  /// Whether the element types recorded for the lists the current unpacking
  /// reaches are exact; see unpack_record_is_trusted.
  bool unpack_record_trusted_ = false;
  std::unordered_map<std::string, std::string> numpy_view_copy_sources_;
  std::unordered_map<std::string, std::string> numpy_array_storage_aliases_;
  // A pointer-backed numpy view's logical shape (ADR-NP-003 etapa 2 scalar
  // strided views: 1-D unit-stride slices, 2-D row views, column views,
  // stepped/reversed 1-D slices, diagonal views, ravel/.flat). `length` is
  // the number of logical elements: __ESBMC_get_object_size on the pointer
  // reports the base object's remaining size from that offset, not this
  // (which may be shorter -- e.g. an empty view still points at a valid
  // position), so len() looks the value up here instead for a tracked view
  // symbol. `stride` is the step, in elements, between consecutive logical
  // indices (1 for unit-stride slices and row views, num_cols for column
  // views, num_cols+1 for the main diagonal, an explicit step for a
  // stepped slice). `readonly` rejects writing through the view (the
  // diagonal view NumPy itself treats as read-only); false for every other
  // kind. See list_access.cpp's handle_range_slice/handle_index_access and
  // converter_funcall.cpp's len() dispatch.
  struct numpy_scalar_pointer_view_infot
  {
    std::size_t length;
    long long stride;
    bool readonly;
    std::vector<std::size_t> shape;
    std::string source_id;
    // The other storages a view bound to different arrays on different
    // paths may point at.
    std::set<std::string> other_sources;
    // Per-axis element strides of an N-D view over a scalar pointer; empty
    // for a contiguous view (typed pointer to rows) or a legacy 1-D view.
    std::vector<long long> strides;
    // Runtime extents and strides, as the ids of the signed 64-bit temporaries
    // holding them ("" for an axis whose value is a constant). Parallel to
    // shape/strides, whose entries are placeholders for a runtime axis.
    std::vector<std::string> shape_symbols;
    std::vector<std::string> stride_symbols;
    bool is_symbolic() const
    {
      for (const std::string &id : shape_symbols)
        if (!id.empty())
          return true;
      for (const std::string &id : stride_symbols)
        if (!id.empty())
          return true;
      return false;
    }
  };
  std::unordered_map<std::string, numpy_scalar_pointer_view_infot>
    numpy_pointer_view_info_;
  /// `np.nditer` objects and the names bound to what they yield, keyed by
  /// numpy_nditer::key.
  std::map<std::string, numpy_nditer_state> numpy_nditers_;
  std::map<std::string, numpy_nditer_item> numpy_nditer_items_;
  nlohmann::json current_nditer_call_;
  std::string current_nditer_state_;
  unsigned nditer_counter_ = 0;
  std::vector<exprt> prebuilt_exprs_;
  const numpy_scalar_pointer_view_infot *
  find_numpy_pointer_view_info(const std::string &name) const;
  // Scans call sites of `func_name` for subscript view arguments at
  // `param_index`; returns the common elem type and view info when all sites
  // agree; returns false on conflict or when no analyzable view site exists.
  bool try_infer_numpy_view_param(
    const std::string &func_name,
    std::size_t param_index,
    typet &out_elem_type,
    numpy_scalar_pointer_view_infot &out_info) const;
  bool try_infer_numpy_view_param(
    const std::string &func_name,
    std::size_t param_index,
    typet &out_elem_type,
    numpy_scalar_pointer_view_infot &out_info,
    std::set<std::string> &visiting) const;
  std::optional<typet> numpy_literal_array_type(
    const std::string &arr_name,
    const std::string &function,
    int line,
    unsigned depth = 0) const;
  std::optional<typet> numpy_filled_array_type(
    const nlohmann::json &value,
    const std::string &function) const;
  std::optional<typet> numpy_arange_array_type(
    const nlohmann::json &value,
    const std::string &function) const;
  exprt list_argument_expr(const nlohmann::json &arg);
  /// The return type of a function stored as a dict value: a lambda's
  /// inferred type, or a named function's declared one. Empty otherwise.
  typet returned_function_return_type(const nlohmann::json &call);
  typet stored_function_return_type(const nlohmann::json &value);
  /// The return type every function stored into the dict `container` (a
  /// literal or a name) shares; nothing when a stored value is not a function.
  std::optional<typet>
  dict_function_return_type(const nlohmann::json &container);
  bool dict_values(
    const nlohmann::json &container,
    std::vector<nlohmann::json> &out);
  typet stored_function_code_type(const nlohmann::json &value);
  /// The type of a value read `d[k]` of a dict that holds functions: a
  /// pointer to their one signature. A read has one static type, so a dict
  /// that also holds other values, or functions whose signatures differ or
  /// are not known, is refused (#10341). Nothing when it holds no function.
  std::optional<typet> dict_read_function_type(const nlohmann::json &element);
  /// The return type of @p call, a call through a subscript, with
  /// @p func_ptr the value called.
  typet
  subscript_call_return_type(const exprt &func_ptr, const nlohmann::json &call);
  std::optional<std::vector<std::size_t>>
  numpy_filled_array_shape(const nlohmann::json &value) const;
  const std::optional<std::pair<typet, numpy_scalar_pointer_view_infot>> &
  inferred_numpy_view_param(
    const std::string &func_name,
    std::size_t param_index);
  bool is_bound_numpy_view_param(
    const std::string &func_name,
    std::size_t param_index);
  void reject_numpy_view_argument_type_mismatch(const nlohmann::json &call);
  std::map<
    std::string,
    std::optional<std::pair<typet, numpy_scalar_pointer_view_infot>>>
    numpy_view_param_layouts_;
  // Parameters whose conversion has decided whether they bind a view, and
  // what callers converted before that were told.
  std::set<std::string> numpy_view_params_decided_;
  std::map<std::string, bool> numpy_view_params_assumed_;
  static std::optional<numpy_scalar_pointer_view_infot>
  slice_view_info(std::size_t length, const nlohmann::json &slice_node);
  static std::optional<numpy_scalar_pointer_view_infot> row_slice_view_info(
    std::size_t rows,
    std::size_t cols,
    const nlohmann::json &slice_node);
  static std::optional<numpy_scalar_pointer_view_infot> column_view_info(
    std::size_t rows,
    std::size_t cols,
    const nlohmann::json &slice_node);
  static std::optional<numpy_scalar_pointer_view_infot>
  view_info_from_subscript(
    const std::vector<std::size_t> &src_shape,
    const nlohmann::json &slice_node);
  static numpy_scalar_pointer_view_infot
  runtime_view_info(std::size_t rank = 1);
  static std::optional<numpy_scalar_pointer_view_infot>
  slice_or_runtime_view_info(
    std::size_t length,
    const nlohmann::json &slice_node);
  static std::optional<std::pair<typet, numpy_scalar_pointer_view_infot>>
  merge_view_layouts(
    const std::pair<typet, numpy_scalar_pointer_view_infot> &a,
    const std::pair<typet, numpy_scalar_pointer_view_infot> &b);
  // Symbol ids holding the extent and stride of each axis of a view whose
  // layout is read at run time.
  struct numpy_runtime_view_layoutt
  {
    std::vector<std::string> extents;
    std::vector<std::string> strides;
  };
  // Keyed like numpy_view_params_: the statics every caller writes, and the
  // parameter symbol with the callee's own copies.
  std::map<std::string, numpy_runtime_view_layoutt> numpy_runtime_view_statics_;
  std::map<std::string, std::pair<std::string, numpy_runtime_view_layoutt>>
    numpy_runtime_view_locals_;
  const nlohmann::json *numpy_runtime_bound_call_ = nullptr;
  const numpy_runtime_view_layoutt &
  runtime_numpy_view_statics(const std::string &key, std::size_t rank);
  void declare_runtime_numpy_view_param(
    numpy_scalar_pointer_view_infot &info,
    const std::string &arg_id,
    const std::string &key);
  void prepend_runtime_numpy_view_prologue(
    const std::string &function_id,
    exprt &function_body);
  void
  declare_walrus_locals(const std::string &function_id, exprt &function_body);
  void bind_runtime_numpy_view_arguments(
    const nlohmann::json &statement,
    codet &target_block);
  void store_runtime_numpy_view_layout(
    const nlohmann::json &call,
    const std::string &func_name,
    std::size_t param_index,
    codet &target_block);
  std::string numpy_view_callee_of(const nlohmann::json &call);
  std::vector<std::size_t>
  runtime_numpy_view_params(const std::string &func_name);
  void reject_unbound_runtime_numpy_view_call(const nlohmann::json &call);
  static bool same_view_layout(
    const std::pair<typet, numpy_scalar_pointer_view_infot> &a,
    const std::pair<typet, numpy_scalar_pointer_view_infot> &b);
  static std::optional<numpy_scalar_pointer_view_infot> subview_info(
    const numpy_scalar_pointer_view_infot &parent,
    const nlohmann::json &slice_node);
  std::optional<std::pair<typet, numpy_scalar_pointer_view_infot>>
  infer_diagonal_view_layout(
    const nlohmann::json &call,
    const std::string &function) const;
  std::optional<std::pair<typet, numpy_scalar_pointer_view_infot>>
  infer_branch_bound_view_layout(
    const nlohmann::json &node,
    const std::string &function,
    std::set<std::string> &visiting,
    unsigned depth) const;
  std::optional<std::pair<typet, numpy_scalar_pointer_view_infot>>
  infer_numpy_view_layout(
    const nlohmann::json &node,
    const std::string &function,
    std::set<std::string> &visiting,
    unsigned depth = 0) const;
  std::optional<numpy_scalar_pointer_view_infot> infer_numpy_view_param_type(
    const std::string &func_name,
    std::size_t param_index,
    const std::string &arg_name,
    bool numpy_array_param,
    typet &arg_type) const;
  void register_numpy_view_param(
    const std::optional<numpy_scalar_pointer_view_infot> &view_param,
    const std::string &arg_id,
    const std::string &func_name,
    std::size_t param_index);
  // Runtime length of the named view when its extent is not a constant.
  std::optional<exprt>
  symbolic_numpy_view_length(const std::string &name) const;
  // Axis `axis` extent / stride of a view as signed 64-bit expressions.
  exprt numpy_view_extent(
    const numpy_scalar_pointer_view_infot &info,
    std::size_t axis) const;
  exprt numpy_view_stride(
    const numpy_scalar_pointer_view_infot &info,
    std::size_t axis) const;
  // Consumers that need a constant length/stride reject a symbolic view.
  static void
  reject_symbolic_numpy_view(const numpy_scalar_pointer_view_infot &info);

  /// One axis of an N-D copy loop: signed 64-bit extent and stride.
  struct strided_copy_axis
  {
    exprt extent;
    exprt stride;
  };

  /// Appends `dst[i0]..[ik] = src[offset + sum(ik * stride_k)]` over every
  /// index, as nested loops, to `block`. `dst` has one array level per axis,
  /// `src` is a scalar pointer, `offset` a size_type element count.
  void emit_strided_copy(
    codet &block,
    const exprt &dst,
    const exprt &src,
    const exprt &offset,
    const std::vector<strided_copy_axis> &axes,
    const locationt &location);

  /// Detach for a view with a runtime extent or stride: copies what the view
  /// sees into a fresh dense snapshot with loops and repoints the view at
  /// it. Returns the snapshot's id.
  std::string snapshot_symbolic_numpy_view(
    const exprt &old_ptr,
    numpy_scalar_pointer_view_infot &info,
    const locationt &location,
    codet &target_block);
  void reject_numpy_view_rebind() const;
  /// Whether the assignment target may be registered as a view described by
  /// `candidate`: it is not a view yet, or it already is one with the same
  /// layout over the same storage. A different view on a conditional path
  /// is rejected.
  bool accepts_numpy_view_binding(
    const std::string &lhs_id,
    const numpy_scalar_pointer_view_infot &candidate,
    const typet &view_ptr_type,
    const exprt &source);
  bool can_merge_numpy_view_layouts(const std::string &view_id) const;
  const numpy_runtime_view_layoutt &
  numpy_view_layout_vars(const std::string &view_id, std::size_t rank);
  void record_numpy_view_layout(
    const std::string &view_id,
    const std::string &storage_id);
  void merge_numpy_view_binding(const std::string &view_id, bool same_kind);
  static bool same_numpy_view_kind(
    const numpy_scalar_pointer_view_infot &a,
    const numpy_scalar_pointer_view_infot &b);
  // Layout variables of each view name, the function-local ones among them,
  // and the names whose metadata reads them.
  std::map<std::string, numpy_runtime_view_layoutt> numpy_view_layout_vars_;
  std::vector<std::string> numpy_view_layout_locals_;
  // The names a walrus binds, declared at the top of their function.
  std::set<std::string> walrus_locals_;
  std::set<std::string> numpy_merged_views_;
  std::map<std::string, std::set<std::string>> numpy_view_other_sources_;
  std::set<std::string> numpy_view_storage_roots(const std::string &id) const;
  unsigned numpy_loop_depth_ = 0;
  // Conditional expressions being converted; their arms run on one path only.
  unsigned conditional_expr_depth_ = 0;
  // Converting an and/or operand into the block of effects it owns.
  bool in_operand_effects_block_ = false;
  // The block an and/or is converted in, outside every operand's block.
  code_blockt *boolop_statement_block_ = nullptr;
  /// Detach for a constant-shape view: copies what it sees into a dense
  /// snapshot and repoints it there. Returns the snapshot's id.
  std::vector<exprt> read_strided_view_elements(
    const exprt &base,
    const std::vector<long long> &strides,
    const std::vector<std::size_t> &shape);
  std::vector<exprt> read_contiguous_view_elements(
    exprt base,
    std::size_t count,
    long long stride,
    const std::vector<std::size_t> &shape);
  std::string snapshot_constant_numpy_view(
    const symbolt &view_symbol,
    numpy_scalar_pointer_view_infot &info,
    const locationt &location,
    codet &target_block);
  /// A local list/tuple/dict literal holding numpy views: each element is
  /// bound to its own hidden view variable, so the view metadata follows the
  /// element. Keyed by scope and name.
  struct numpy_view_containert
  {
    std::vector<std::string> elements;
    std::map<std::string, std::size_t> keys;
    bool is_dict = false;
  };
  std::unordered_map<std::string, numpy_view_containert> numpy_view_containers_;
  std::size_t numpy_view_container_count_ = 0;
  const numpy_view_containert *
  find_numpy_view_container(const nlohmann::json &node) const;
  std::string numpy_view_container_element(
    const numpy_view_containert &container,
    const nlohmann::json &slice) const;
  std::optional<nlohmann::json>
  resolve_numpy_view_container_use(const nlohmann::json &node) const;
  /// Replaces each literal-index read of a view container by the element's
  /// own variable; rejects any other use of the container.
  nlohmann::json
  rewrite_numpy_view_container_reads(const nlohmann::json &node) const;
  const nlohmann::json &resolve_numpy_view_containers(
    const nlohmann::json &statement,
    nlohmann::json &rewritten) const;
  bool try_bind_numpy_view_container(
    const nlohmann::json &ast_node,
    codet &target_block);
  /// Simple functions whose body returns a numpy view name: sound only
  /// through a folded call.
  std::unordered_set<std::string> numpy_view_return_functions_;
  /// Simple functions whose body was not converted because every call
  /// passes a numpy view and is folded.
  std::unordered_set<std::string> numpy_fold_only_functions_;
  /// Storage roots passed to a call the frontend could not fold.
  std::unordered_set<std::string> numpy_escaped_storage_;
  /// Names bound to a read-only numpy view that is not a pointer view.
  std::unordered_set<std::string> numpy_readonly_arrays_;
  /// Namespace of each operational model loaded this run, in load order.
  std::vector<std::string> model_namespaces_;
  // A 2-D+ numpy array parameter's full logical shape, keyed by the
  // parameter's own symbol id. register_function_argument decays such a
  // parameter to a pointer to its row type for the C ABI (gen_pointer_type
  // over arg_type.subtype()), which is what the backend needs but erases the
  // outer dimension from the parameter's own type -- unwrapping the pointer
  // recovers only the row shape, not the row count. `.shape`/`.ndim`/`.size`
  // and the array-consuming numpy calls (transpose, sort/argsort/
  // searchsorted, reducers) read the pre-decay shape from here instead.
  std::unordered_map<std::string, std::vector<std::size_t>> numpy_param_shapes_;
  std::unordered_map<std::string, typet> numpy_param_array_types_;
  std::unordered_set<std::string> numpy_ambiguous_shape_symbols_;
  // List parameters mixing strings and numbers whose call sites agree on
  // each position's type, so a constant index reads that type (#8670).
  std::unordered_set<std::string> positional_list_params_;
  // Keys are "func_name#param_index" for parameters that receive numpy views
  // and have registered view metadata in numpy_pointer_view_info_.
  std::set<std::string> numpy_view_params_;
  /// Symbol ids of the parameters bound as views.
  std::unordered_set<std::string> numpy_view_param_symbols_;
  bool is_loading_models = false;
  bool is_importing_module = false;
  /// The classes whose constructor was found in a base class by the call
  /// being converted, until its assignment reads them. A constructor call in
  /// an argument adds its class too.
  std::set<std::string> base_ctor_called;
  bool build_static_lists = false;
  exprt get_expr_without_lhs(const nlohmann::json &node);
  std::optional<numpy_dtypet> numpy_array_dtype(const nlohmann::json &base);
  void reject_unmodelled_array_method(const nlohmann::json &call);
  void reject_numpy_scalar_crossing(
    const typet &type,
    const std::string &action) const;
  void reject_unsafe_numpy_string_slice(const nlohmann::json &array) const;
  void reject_unsafe_numpy_string_binding(
    const nlohmann::json &value,
    const exprt &lhs);
  void reject_numpy_scalars_in_container(const nlohmann::json &assign);
  void reject_numpy_scalar_return(const nlohmann::json &value);
  void reject_numpy_scalar_read(
    const nlohmann::json &value,
    const std::string &action);
  void
  reject_numpy_scalar_in_attribute(const exprt &lhs, const exprt &rhs) const;
  void reject_subscript_of_unmodelled_method(const nlohmann::json &element);
  void reject_narrow_method_result_operands(
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &left,
    const nlohmann::json &right);
  exprt raise_if_weak_store_outside(
    const exprt &rhs,
    const typet &element,
    const nlohmann::json &value);
  std::optional<numpy_dtypet>
  constructor_keyword_dtype(const nlohmann::json &call) const;
  typet literal_call_array_type(
    const nlohmann::json &call,
    const std::optional<numpy_dtypet> &dtype) const;
  bool is_narrow_builtin_sum(const nlohmann::json &node);
  const nlohmann::json *
  numpy_element_annotation(const nlohmann::json &function_node) const;
  std::optional<exprt>
  try_numpy_string_membership(const nlohmann::json &element);
  /// `b = a[0]` keeps the scalar's dtype; rebinding such a name rejects.
  void bind_numpy_scalar_name(
    const nlohmann::json &target,
    symbolt *symbol,
    exprt &lhs,
    const exprt &rhs);
  exprt numpy_narrow_unary(const std::string &op, const exprt &operand);
  /// The element type a numpy constructor's dtype= gives the static array
  /// get_static_array builds; empty when the literal's own type is used.
  typet numpy_element_type;

  /// List symbols passed as an argument to a function/method call, keyed by
  /// symbol id. Such a list may have been mutated (e.g. appended to) by the
  /// callee, which the caller's static length tracking (the registry / the AST
  /// literal) does not observe. The convert-time constant-index bounds check in
  /// python-list/list_access.cpp is therefore suppressed for these lists, so
  /// the access falls back to the sound runtime __ESBMC_list_at path (GitHub
  /// #5991).
  std::set<std::string> call_escaped_lists_;

  /// Map object to list of instance attributes
  std::map<std::string, std::set<std::string>> instance_attr_map;
  /// The subset of instance_attr_map written on the unconditional spine, so
  /// set on every path that reaches a later read.
  std::map<std::string, std::set<std::string>> certain_instance_attrs_;
  /// Map imported modules to their corresponding paths
  std::unordered_map<std::string, std::string> imported_modules;

  /// Pool of every reachable imported module's parsed JSON AST, keyed by
  /// module name. Populated by @ref pre_collect_module_asts before any
  /// annotation runs so that @ref import_module_into_block can expose the
  /// full pool to each module's annotator as extra subscript inference
  /// sources (GitHub #4554). Owns the JSONs to keep their addresses stable
  /// across annotator calls.
  std::map<std::string, nlohmann::json> module_ast_pool_;
  /// The model functions the program may reach, computed when the first is
  /// converted, the symbol ids of those left unconverted, and the names of
  /// the functions directly in a model's body.
  std::optional<std::unordered_set<std::string>> reachable_model_functions_;
  std::unordered_set<std::string> skipped_model_functions_;
  std::unordered_set<std::string> model_function_names_;
  /// Maps any symbol currently known to refer to an input() string
  /// (e.g. $input_str$N or a variable aliasing it) to its $input_len$N symbol
  /// ID
  std::unordered_map<std::string, std::string> input_str_to_len_sym_;

  /// Straight-line dynamic-retyping support (#4770, #4774). Maps the original
  /// (first-typed) symbol ID of a variable to the symbol that currently holds
  /// its value after an incompatible numeric<->string reassignment. Loads of
  /// the variable (and the LHS of a later reassignment) are redirected through
  /// this map so they observe the new type. Only populated for retypes at
  /// block_nesting_ == 1 (an unconditional top-level statement), where there is
  /// no control-flow join that could make the runtime type ambiguous.
  std::unordered_map<std::string, std::string> retype_aliases_;

  /// The bodies of the `if` statements whose test is always true: each runs
  /// on the spine of its function.
  std::unordered_set<const nlohmann::json *> spine_arms_;
  /// How many of spine_arms_ are being converted, and the retype slots made
  /// in them: such a slot outlives its arm, so its declaration is hoisted.
  unsigned spine_arm_depth_ = 0;
  std::unordered_set<std::string> spine_slots_;
  /// The symbol holding @p symbol's current value after a retype, else
  /// @p symbol itself, which may be null.
  symbolt *follow_retype_alias(symbolt *symbol) const;
  /// The symbol a retyping store to @p target writes, given its @p lhs.
  symbolt *retype_store_symbol(
    const nlohmann::json &target,
    const exprt &lhs,
    symbolt *lhs_symbol);

  /// A module global or function read by code converted before its binding,
  /// mapped to the flag its bindings set, the type the reads took (#8369) and
  /// the bindings not yet converted.
  struct unbound_globalt
  {
    std::string flag;
    typet type;
    std::size_t bindings;
  };
  std::unordered_map<std::string, unbound_globalt> unbound_global_flags_;
  /// Classes deriving, directly or through another class, from a base in a
  /// module that has no model, mapped to that base as spelled. Such a class
  /// is converted without the base's members, so creating one is refused.
  std::unordered_map<std::string, std::string> unmodelled_base_classes_;
  std::unordered_map<std::string, std::string> call_temp_callees_;
  /// Symbols whose stored value is a str literal; see str_value_scope_guard.
  std::unordered_set<std::string> str_valued_symbols_;
  /// The answers of rebound_across_scopes, by symbol.
  std::unordered_map<std::string, bool> rebound_across_scopes_;
  /// Symbols ever assigned a str literal; see retype_resized_str.
  std::unordered_set<std::string> str_assigned_symbols_;
  /// Locals declared directly in a nested body that has been closed.
  std::unordered_set<std::string> out_of_scope_locals_;
  /// Records the locals @p block declares, which goto_convert marks DEAD where
  /// the block ends.
  void end_block_scope(const code_blockt &block);

  /// Flow-sensitive class tracking (#4771/#4772). Maps a straight-line lvalue
  /// access path -- "v" for a Name `v`, "v.attr" for an `obj.attr` lvalue -- to
  /// the class (struct tag, without the "tag-" prefix) most recently assigned
  /// to it at the current program point, last-write-wins. Only written for
  /// unconditional top-level (block_nesting_ == 1) assignments and cleared on
  /// entry to any nested/conditional body, so a class is never carried across a
  /// control-flow join. Read in converter_expr to resolve nested attribute
  /// access on a field the usage-site scanner left as any_type().
  std::unordered_map<std::string, std::string> flow_class_map_;

  /// Canonicalise a Name / `Name.attr` AST node into a flow_class_map_ key.
  /// Returns "" for any other shape (e.g. subscript, nested attribute base).
  std::string flow_lvalue_path(const nlohmann::json &node) const;

  /// Class name of an assignment RHS for flow_class_map_: a `Cls(...)` call to
  /// a known class, or a Name already tracked in flow_class_map_. Else "".
  std::string flow_rhs_class(const nlohmann::json &rhs) const;

  /// Class name of the instance an assignment RHS refers to: flow_rhs_class,
  /// else that of a Name whose symbol holds an instance reference, which the
  /// flow map forgets on converting a nested body, an `if` or a `def` (#8468).
  /// Else "".
  std::string alias_rhs_class(const nlohmann::json &rhs);

  /// Class name of the instance the attribute read @p rhs gives, when only
  /// the `__init__` that builds an object binds that attribute: the attribute
  /// then keeps holding one instance, which a name bound to the read aliases
  /// (#13416). Else "".
  std::string held_instance_class(const nlohmann::json &rhs);

  /// The address of the instance @p rhs reads, when the assignment @p ast_node
  /// binds the name @p target to an attribute held_instance_class accepts, so
  /// the name aliases that instance (#13416). Else @p rhs.
  exprt held_instance_reference(
    const nlohmann::json &ast_node,
    const nlohmann::json &target,
    const exprt &rhs);

  /// User-class name returned by a non-constructor call RHS (`y = f(...)` where
  /// `f` is annotated `-> Cls`), so the LHS can be typed as a `Cls*` reference.
  /// Returns "" for constructor calls, unannotated returns, or non-class types.
  /// Scope: only a direct `Name` call to a module-level function with a `Name`
  /// or forward-reference-string return annotation. Method calls
  /// (`obj.method()`), `Attribute` annotations (`-> mod.Cls`), and nested or
  /// imported callees are not resolved here — those reach `Cls*` typing via the
  /// explicit-annotation fallback in get_var_assign instead.
  std::string call_return_class(const nlohmann::json &rhs) const;

  /// Nesting depth of get_block() invocations. The module/imported-module body
  /// is depth 1; every nested body (function, if/while/for, try/except) is
  /// deeper because those bodies are converted through get_block() too.
  unsigned block_nesting_ = 0;

  /// How many of the enclosing get_block() frames are genuine function/method
  /// bodies (bumped only when get_block is called for a function body). The
  /// "unconditional spine" — the module body plus the chain of function bodies
  /// containing the current statement — is exactly the frames where straight-
  /// line retyping (#4770/#4774) is sound: there is no control-flow join that
  /// could leave the runtime type ambiguous. That spine is precisely
  /// block_nesting_ == function_body_depth_ + 1 (the +1 is the module body);
  /// any if/while/for/try body adds a block_nesting_ frame WITHOUT a
  /// function_body_depth_ frame, so the equality fails and retyping is refused.
  /// Fail-safe: an unrecognised block kind is treated as conditional.
  unsigned function_body_depth_ = 0;

  /// How many enclosing get_block() frames are while/for loop bodies. A loop
  /// target variable (and any rebinding inside the body) leaks past the loop in
  /// Python, so reverting its retype at the body's join would be wrong (it
  /// would hide the leaked value). Dynamic retyping (#4770/#4774) is therefore
  /// refused while loop_body_depth_ > 0 and left to the existing fallback — the
  /// pre-#5716 behaviour — whereas if/else/try bodies do retype-with-revert.
  unsigned loop_body_depth_ = 0;

  function_call_cache function_call_cache_;

  std::vector<std::string> global_declarations;
  /// A nested function's local id -> the enclosing function it is `nonlocal`
  /// to.
  std::map<std::string, std::string> nonlocal_scopes_;
  /// The ids of the enclosing functions' locals those names write.
  std::unordered_set<std::string> nonlocal_targets_;
  std::vector<std::string> local_loads;
  bool is_right = false;
  std::vector<std::string> scope_stack_;

  exprt extract_type_from_boolean_op(const exprt &bool_op);
  void type_none_operands_as_list(exprt &logical_expr) const;
  bool is_list_value(const typet &type) const;
  exprt list_truthiness(const exprt &value, const locationt &location);
  exprt dict_truthiness(const exprt &value, const locationt &location);
  void take_dict_operand_truth(
    exprt &logical_expr,
    bool &contains_non_boolean,
    const std::function<exprt(const exprt &)> &truthy,
    const nlohmann::json &element);
  exprt or_yielded_types(const exprt &logical_expr) const;
  exprt value_held(const exprt &value, const nlohmann::json &element);
};
