#pragma once

#include <nlohmann/json.hpp>
#include <util/irep/expr.h>

class python_converter;
class symbol_id;
class symbolt;

class function_call_builder
{
public:
  /*
   * The class of a method call's receiver that is not a plain name. For an
   * item of a list of class instances (`xs[i].m()`) it is their class, so
   * the call dispatches as `x = xs[i]; x.m()` does; otherwise "str". Throws
   * when the list's items are not known to share one class, since no single
   * method can then be chosen statically.
   */
  std::string subscript_receiver_class(const nlohmann::json &receiver) const;

  function_call_builder(
    python_converter &converter,
    const nlohmann::json &call);

  exprt build() const;

  /*
   * Extracts information from the call to populate the function_id attribute.
   */
  symbol_id build_function_id() const;

  /*
   * Checks if assume (__ESBMC_assume or __VERIFIER_assume) function is being
   * invoked.
   */
  bool is_assume_call(const symbol_id &function_id) const;

  /*
   * Checks if __ESBMC_assert function is being invoked.
   */
  bool is_assert_call(const symbol_id &function_id) const;

  /*
   * Checks if __ESBMC_cover function is being invoked.
   */
  bool is_cover_call(const symbol_id &function_id) const;

  /*
   * Checks if __ESBMC_unreachable function is being invoked.
   */
  bool is_unreachable_call(const symbol_id &function_id) const;

  /*
   * Checks if the Python len() function is being invoked.
   */
  bool is_len_call(const symbol_id &function_id) const;

  /*
   * len() of an operand that lowered to a bitvector: length 1 for a single
   * character, TypeError for a number, which defines no __len__ (#6261).
   */
  exprt len_of_bitvector_operand(
    const nlohmann::json &arg,
    const typet &lowered_type) const;

  /// A bitvector or a tagged value, whose len() has no container to measure.
  bool is_scalar_len_operand(const typet &type) const;

  /// len() of an is_scalar_len_operand: a tagged value's str length or
  /// TypeError, else as len_of_bitvector_operand.
  exprt
  len_of_scalar_operand(const nlohmann::json &arg, const exprt &operand) const;

  /*
   * Checks if a NumPy function is being invoked.
   */
  bool is_numpy_call(const symbol_id &function_id) const;

private:
  /*
   * Validates a call to __ESBMC_requires / __ESBMC_ensures / __ESBMC_assigns;
   * a no-op for any other callee.
   */
  void check_contract_call(const symbol_id &function_id) const;

  /// Whether the receiver of `name.method(...)` is a name bound only once, to
  /// None.
  bool receiver_is_bound_to_none() const;
  bool nested_function_exists(const symbol_id &sid) const;
  void use_imported_class_file(
    symbol_id &function_id,
    const symbolt &receiver,
    const std::string &class_name) const;

  /// Raises AttributeError ahead of `name.method(...)` when `name` is a str or
  /// class-instance reference holding None (a null pointer).
  void raise_if_none_receiver() const;

  /// The class an instance expression holds, read from the symbol table so
  /// that no instruction is emitted; empty when it is not statically known.
  std::string instance_class_name(const nlohmann::json &node) const;

  /// Whether the receiver of `recv.method(...)` is an instance of a class that
  /// defines `method`, which then wins over a str method of the same name.
  bool receiver_class_defines_method() const;

  /// For `recv.method(...)`: the AttributeError of a None receiver or the
  /// str-method lowering, or nil when neither applies.
  bool receiver_is_untyped_name() const;
  exprt build_method_call_on_receiver() const;
  exprt build_attribute_call() const;

  /// The call to the C intrinsic for __ESBMC_unreachable() or
  /// __ESBMC_unroll(n), or nil for any other callee.
  exprt build_c_intrinsic_call(const symbol_id &function_id) const;

  /// AttributeError for a str-only method called on an int, float or bool,
  /// which would otherwise lower as a 1-char str (#8379); nil otherwise.
  exprt str_method_on_number_error() const;

  /*
   * Rejects a contract clause that does not lower to a pure expression.
   * Throws with a diagnostic naming the offending construct.
   */
  /*
   * Rejects a name a clause may not mention: the return value in a
   * precondition or in a None-returning function, or a value whose type
   * could not be determined.
   */
  void check_clause_name(const nlohmann::json &node, const std::string &clause)
    const;

  const symbolt *clause_name_symbol(const std::string &name) const;

  bool is_pure_list_query(const nlohmann::json &node) const;

  void
  check_clause_planted_nothing(const std::string &clause, size_t planted) const;
  void drop_len_argument_statements(size_t planted) const;

  void check_contract_clause(
    const nlohmann::json &node,
    const std::string &clause) const;

  /*
   * Validates a contract-intrinsic call and, for the ones that denote a value,
   * builds it. Registers the bodiless symbol the clause intrinsics need.
   * Returns nullopt for any callee that is not one, or that denotes no value.
   */
  std::optional<exprt>
  build_contract_intrinsic(const symbol_id &function_id) const;

  /*
   * __ESBMC_old(x) as the C macro spells it: the value x held before the body
   * ran. Throws when x is not a scalar the frontend can snapshot.
   */
  exprt build_old_snapshot() const;

  /// Rejects an __ESBMC_assigns target the caller cannot observe.
  void check_assigns_targets() const;

  /// __ESBMC_assigns(t, ...) as the call goto_convert reads a frame from.
  exprt build_assigns_call() const;

  /*
   * Whether the name is a parameter of the function being converted, or a
   * module-level global. Only those have a value from before the body ran.
   */
  bool names_enclosing_parameter(const std::string &name) const;
  bool names_module_global(const std::string &name) const;

  /*
   * Return type of the function currently being converted; nil when there is
   * no enclosing function.
   */
  typet enclosing_return_type() const;


  /**
   * The type of a method call's receiver that is the call @p inner_call. For
   * `d.pop(k)` on a dict name whose values are class instances it is their
   * class: pop without a default returns a stored value or raises KeyError,
   * while a default or get() may yield None or another type. Otherwise it is
   * the type get_operand_type infers.
   */
  std::string call_receiver_class(const nlohmann::json &inner_call) const;
  /// Whether a class of some module of the program defines @p method.
  bool program_defines_method(const std::string &method) const;
  std::string self_method_result_class(const nlohmann::json &inner_call) const;
  std::string called_name_receiver(const std::string &name) const;
  bool overridden_below(
    const std::string &current,
    const std::string &definer,
    const std::string &method) const;
  std::string sole_constructed_class(const nlohmann::json &def) const;
  std::string
  method_result_class(const std::string &cls, const std::string &method) const;
  bool list_holds_only(const std::string &name, const std::string &cls) const;
  std::string dict_sole_class(const symbolt &dict) const;
  std::string dict_value_class(const symbolt &dict) const;
  std::string stored_item_class(
    const nlohmann::json &value,
    const std::string &name,
    const std::string &cls) const;

  python_converter &converter_;
  const nlohmann::json &call_;
};
