/**
 * @file python_dict_handler.h
 * @brief Handler for Python dictionary operations in ESBMC's Python frontend.
 *
 * This module provides support for converting Python dictionary constructs
 * into ESBMC's intermediate representation (GOTO programs). It handles
 * dictionary literals, subscript access, assignment, membership testing,
 * and deletion operations.
 *
 * @section dict_representation Dictionary Representation
 *
 * Python dictionaries are represented as a struct containing two parallel
 * lists: one for keys and one for values. The struct type is defined as:
 *
 * @code
 * struct __python_dict__ {
 *   PyListObject* keys;    // List of dictionary keys
 *   PyListObject* values;  // List of dictionary values (parallel to keys)
 * };
 * @endcode
 *
 * Dictionary values are stored as PyObject instances with type information
 * (type_id) that allows runtime type identification for proper value
 * extraction.
 *
 * @section nested_dict_support Nested Dictionary Support
 *
 * Nested dictionaries (e.g., `dict[int, dict[int, int]]`) require special
 * handling because dict structs contain pointer fields. Instead of copying
 * the entire nested dict struct, we store a **pointer** to the dict.
 *
 * **Memory Model:**
 * @code
 * Parent Dict:
 *   values_list -> [ptr1, ptr2, ...]
 *                   ↓
 *               [Points to nested dict struct]
 * @endcode
 *
 * **Type Safety:**
 * Each nested dict type gets a unique hash based on its full type structure,
 * ensuring `dict[int, dict[int, int]]` has a different hash than
 * `dict[str, dict[str, str]]`. This prevents type confusion during retrieval.
 *
 * @section supported_types Supported Value Types
 *
 * The handler supports dictionaries with values of the following types:
 * - Strings (char*)
 * - Integers (signed/unsigned bitvectors)
 * - Booleans
 * - Floating-point numbers
 * - Lists
 * - Nested dictionaries (with pointer-based storage)
 *
 * @section usage Usage Example
 *
 * @code
 * // Python code:
 * config: dict = {'port': 8080, 'debug': True}
 * x = config['port']
 * assert config['debug'] == True
 *
 * // Nested dict example:
 * nested: dict[int, dict[int, int]] = {1: {3: 4}}
 * value = nested[1][3]
 * assert value == 4
 * @endcode
 *
 * @see python_converter
 * @see python_list
 * @see type_handler
 */

#ifndef PYTHON_DICT_HANDLER_H
#define PYTHON_DICT_HANDLER_H

#include <irep2/irep2_type.h>
#include <python-frontend/symbol_id.h>
#include <python-frontend/type/element_type_registry.h>

#include <util/irep/std_types.h>
#include <util/irep/std_code.h>
#include <util/irep/expr.h>
#include <nlohmann/json.hpp>

#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>

class python_converter;
class type_handler;
class contextt;
class symbolt;

/**
 * @class python_dict_handler
 * @brief Handles Python dictionary operations for ESBMC verification.
 *
 * This class is responsible for converting Python dictionary operations
 * into equivalent C/GOTO constructs that can be processed by ESBMC's
 * symbolic execution engine.
 *
 * The handler works in conjunction with python_converter to process
 * dictionary-related AST nodes from the Python frontend.
 *
 * **Key Features:**
 * - Dictionary literal creation
 * - Subscript access with type-safe value retrieval
 * - Dictionary mutation (assignment, deletion)
 * - Membership testing (`in` / `not in`)
 * - Nested dictionary support with proper reference semantics
 * - Type resolution for dictionary subscripts
 */
class python_dict_handler
{
public:
  /**
   * @brief Constructs a new dictionary handler.
   *
   * @param converter Reference to the main Python converter for expression
   * handling.
   * @param symbol_table Reference to the symbol table (context) for symbol
   * management.
   * @param type_handler Reference to the type handler for type operations.
   */
  python_dict_handler(
    python_converter &converter,
    contextt &symbol_table,
    type_handler &type_handler);

  /**
   * @brief Checks if a JSON AST node represents a dictionary literal.
   *
   * Determines whether the given AST element is a Python dictionary
   * literal (e.g., `{'key': 'value'}`).
   *
   * @param element The JSON AST node to check.
   * @return true if the element is a dictionary literal, false otherwise.
   */
  bool is_dict_literal(const nlohmann::json &element) const;

  /**
   * @brief Creates a dictionary literal expression.
   *
   * Returns a symbol expression for a dictionary literal. For nested
   * dictionaries, this creates a temporary variable to ensure the dict
   * exists as a concrete symbol that can be referenced via pointer.
   *
   * The actual initialization is performed by create_dict_from_literal().
   *
   * @param element The JSON AST node containing the dictionary literal.
   * @return A symbol expression representing the initialized dictionary.
   * @throws std::runtime_error if the element is not a dictionary literal.
   */
  exprt get_dict_literal(const nlohmann::json &element);

  exprt get_dict_comprehension(const nlohmann::json &element);

  // Build a dict comprehension whose iterable is range(...) with a
  // non-constant bound by iterating a counter (the range element value)
  // instead of materialising range into a backing list. See #5222.
  exprt build_range_dict_comprehension(
    const nlohmann::json &element,
    const nlohmann::json &generator,
    symbolt &dict_sym);

  /**
   * @brief Creates and initializes a dictionary from a literal expression.
   *
   * Generates the GOTO instructions to:
   * 1. Create empty keys and values lists
   * 2. Push all key-value pairs from the literal
   *    - For nested dicts: stores pointer to dict (reference semantics)
   *    - For regular values: stores value directly (value semantics)
   * 3. Assign the lists to the target dictionary struct
   *
   * **Nested Dictionary Handling:**
   * When a value is a nested dict, the implementation:
   * - Creates a pointer to the dict struct
   * - Generates a unique type hash for the specific dict type
   * - Stores the pointer (8 bytes) instead of copying the struct
   *
   * @param element The JSON AST node containing the dictionary literal.
   * @param target_symbol The LHS expression (dictionary variable) to assign to.
   * @return The target symbol expression after initialization.
   */
  exprt create_dict_from_literal(
    const nlohmann::json &element,
    const exprt &target_symbol);

  /// Initialises \p target_symbol as an empty dict located at \p element.
  void
  create_empty_dict(const nlohmann::json &element, const exprt &target_symbol);

  /// Builds a dict display holding a `**` unpack ({**a, "k": v, **b}) by
  /// applying its entries in order to an empty dict.
  exprt create_dict_with_unpacking(
    const nlohmann::json &element,
    const exprt &target_symbol);

  /**
   * @brief Handles dictionary subscript access (e.g., `dict['key']`).
   *
   * Generates GOTO instructions to:
   * 1. Find the index of the key in the keys list
   * 2. Retrieve the value at that index from the values list
   * 3. Extract and cast the value based on the expected type
   *
   * **Type-Safe Retrieval:**
   * - For nested dicts: reconstructs dict reference from stored pointer
   * - For primitive types: casts void* to appropriate type
   * - Uses expected_type to ensure correct casting
   *
   * @param dict_expr The expression representing the dictionary.
   * @param slice_node The JSON AST node for the subscript key.
   * @param expected_type The expected type of the value (used for proper
   *        type casting). If not specified, defaults to string (char*).
   *        Supported types: signedbv, unsignedbv, bool, floatbv, string,
   *        list, and nested dict types.
   * @return An expression representing the accessed value, properly typed.
   *
   * @note When comparing dictionary values with primitive types (int, bool,
   *       float), the caller should pass the comparison operand's type as
   *       expected_type to ensure proper value extraction.
   *
   * @note For nested dicts, the expected_type must be the complete dict type.
   *       This enables type-safe retrieval with proper hash validation.
   *
   * @param check_type Assert that the stored value has expected_type, for an
   *        expected_type inferred from records a later store may not update.
   */
  exprt handle_dict_subscript(
    const exprt &dict_expr,
    const nlohmann::json &slice_node,
    const typet &expected_type = typet(),
    bool check_type = false);

  /// When @p enabled, assert that the PyObject @p obj holds a value of @p type.
  void check_value_type(
    bool enabled,
    const exprt &obj,
    const typet &type,
    const locationt &location);

  /// Stop a lookup with a key of unknown type, which would never match.
  void refuse_untyped_key(const typet &key_type, const locationt &location);

  /// Whether the dict whose keys member is @p keys may hold @p key's number
  /// under another type: 1, 1.0 and True are one key. With no key type
  /// recorded, as for a returned or nondet dict, only a float or bool key may.
  bool may_hold_other_number_key(const exprt &key, const exprt &keys) const;

  /// @p find_call, or a search of the same keys for @p key by value.
  codet key_lookup(
    const code_function_callt &find_call,
    const exprt &key,
    const nlohmann::json &node);

  /// Whether @p key is one of @p keys.
  exprt contains_key(const exprt &key, const exprt &keys);

  /// Stop a read of unknown type that can see a value other than a scalar.
  void refuse_untyped_aggregate_read(
    const exprt &dict_expr,
    const nlohmann::json &slice_node,
    const typet &read_type,
    const locationt &location);

  /// Report @p message as unsupported where the read runs and end the path.
  void refuse(const std::string &message, const locationt &location);

  /// The classes, by name, of the instances stored in the dict @p dict_id
  /// under @p key, or under any key when @p key is empty.
  std::map<std::string, typet>
  stored_instance_classes(const std::string &dict_id, const std::string &key);

  /// The class of the instances a read of @p dict_expr at @p slice_node can
  /// see, or @p read_type when it sees none. Refuses a read that can see two
  /// classes.
  typet stored_instance_type(
    const exprt &dict_expr,
    const nlohmann::json &slice_node,
    const typet &read_type,
    const locationt &location);

  /**
   * @brief Handles dictionary subscript assignment (e.g., `dict['key'] =
   * value`).
   *
   * Generates GOTO instructions to update or insert a key-value pair:
   * - If key exists: updates the existing value at that index
   * - If key doesn't exist: appends new key-value pair
   *
   * This provides proper Python dictionary semantics where assignment
   * either updates or creates entries.
   *
   * @param dict_expr The expression representing the dictionary.
   * @param slice_node The JSON AST node for the subscript key.
   * @param value The expression representing the value to assign.
   * @param target_block The code block to append generated instructions to.
   */
  void handle_dict_subscript_assign(
    const exprt &dict_expr,
    const exprt &key_expr,
    const exprt &value,
    const locationt &location,
    const nlohmann::json &node,
    codet &target_block);

  void store_comprehension_pair(
    const exprt &dict,
    const exprt &key,
    const exprt &value,
    const locationt &location,
    const nlohmann::json &element,
    code_blockt &pair_block);

  /**
   * @brief Handles dictionary membership testing (`in` / `not in` operators).
   *
   * Checks whether a key exists in the dictionary's keys list.
   *
   * @param key_expr The expression representing the key to search for.
   * @param dict_expr The expression representing the dictionary.
   * @param negated If true, implements `not in`; if false, implements `in`.
   * @return A boolean expression representing the membership test result.
   *
   * @code
   * // Python: 'key' in my_dict
   * // Python: 'key' not in my_dict
   * @endcode
   */
  exprt handle_dict_membership(
    const exprt &key_expr,
    const exprt &dict_expr,
    bool negated);

  /**
   * @brief Handles dictionary key deletion (e.g., `del dict['key']`).
   *
   * Generates GOTO instructions to:
   * - Check if key exists (membership test)
   * - If exists: find index and remove from both keys and values lists
   * - If not exists: raise KeyError exception
   *
   * This provides proper Python semantics where deleting a non-existent
   * key raises an error.
   *
   * @param dict_expr The expression representing the dictionary.
   * @param slice_node The JSON AST node for the key to delete.
   * @param target_block The code block to append generated instructions to.
   */
  void handle_dict_delete(
    const exprt &dict_expr,
    const nlohmann::json &slice_node,
    codet &target_block);

  /**
   * @brief Checks if a type represents a Python dictionary.
   *
   * @param type The type to check.
   * @return true if the type is the dictionary struct type, false otherwise.
   */
  static bool is_dict_type(const type2tc &type);
  static bool is_dict_type(const typet &type);

  /// True when a dict value of \p type holds a dict's list pointers, which a
  /// byte copy into the values list does not preserve: a dict or an
  /// Optional<dict> (#9081).
  bool holds_dict_lists(const typet &type) const;

  /**
   * @brief Gets or creates the dictionary struct type.
   *
   * Returns the struct type used to represent Python dictionaries.
   * If the type doesn't exist in the symbol table, it is created and added.
   *
   * The dict struct contains:
   * - `keys`: PyListObject* - list of dictionary keys
   * - `values`: PyListObject* - list of dictionary values
   *
   * @return The struct_typet representing Python dictionaries.
   */
  struct_typet get_dict_struct_type();

  /**
   * @brief Resolve dictionary subscript types for comparisons
   *
   * When comparing dict[key] with primitives, this method ensures both
   * operands have compatible types by dereferencing dict subscripts.
   *
   * Handles three cases:
   * 1. LHS is dict subscript, RHS is primitive
   * 2. RHS is dict subscript, LHS is primitive
   * 3. Both are dict subscripts
   *
   * @param left Left JSON AST node
   * @param right Right JSON AST node
   * @param lhs Left operand expression (modified in place)
   * @param rhs Right operand expression (modified in place)
   * @param membership Whether RHS is the container of an `in` or `not in`,
   *   which keeps its own type
   */
  void resolve_dict_subscript_types(
    const nlohmann::json &left,
    const nlohmann::json &right,
    exprt &lhs,
    exprt &rhs,
    bool membership);

  bool is_retypable_subscript(const nlohmann::json &node);

  /**
   * @brief Extract value type from dict type annotation
   *
   * For annotations like `dict[K, V]`, extracts the value type V.
   *
   * @param annotation_node The annotation AST node (Subscript with slice)
   * @return The value type, or empty_typet if cannot be determined
   */
  typet get_dict_value_type_from_annotation(const nlohmann::json &annotation);

  /**
   * @brief Returns the tuple type (key_type, value_type) for dict.popitem().
   * @param dict_expr The dictionary expression (must be a symbol)
   * @return struct_typet with element_0=key_type, element_1=value_type
   */
  typet get_popitem_tuple_type(const exprt &dict_expr);

  /// @p key_type if known, else the type shared by the literal keys stored
  /// into the empty dict, else str.
  typet key_type_or_default(const typet &key_type, const exprt &dict_expr);
  typet resolve_stored_key_type(const exprt &dict_expr);
  typet recorded_number_key_type(const exprt &dict_expr) const;

  /**
   * @brief Handles dict.popitem() method calls.
   * Implements Python's dict.popitem() semantics:
   * - Raises KeyError if the dictionary is empty.
   * - Otherwise removes and returns the last (key, value) pair as a tuple.
   * @param dict_expr The dictionary expression
   * @param call_node The function call AST node
   * @return Expression representing the (key, value) tuple
   */
  exprt
  handle_dict_popitem(const exprt &dict_expr, const nlohmann::json &call_node);

  /**
   * @brief Resolve expected type for dict subscript using variable annotation
   *
   * Looks up the dict variable's annotation to determine what type
   * the subscript operation should return.
   *
   * @param dict_expr The dictionary expression (must be a symbol)
   * @return The expected value type from annotation, or empty_typet
   */
  typet resolve_expected_type_for_dict_subscript(const exprt &dict_expr);

  typet nested_literal_value_type(const nlohmann::json &subscript);

  typet operand_value_type(const nlohmann::json &operand);
  typet boolop_value_type(const nlohmann::json &value);
  /// The dicts operand_value_type() is looking at.
  std::set<std::string> operand_names_;

  /// Set @p type to what @p subscript reads from @p dict_expr,
  /// if that is a dict no name holds, as in `{1: x}[1]` or `(d | e)[k]`: the
  /// one type of the values built at its key, or else the tagged object, which
  /// carries its own type. Return whether it was set.
  bool type_unnamed_dict_read(
    const exprt &dict_expr,
    const nlohmann::json &subscript,
    typet &type);

  /**
   * @brief Read a struct value of type @p type from a dict item's value
   * pointer @p obj_value. A class instance is stored by reference, as a list
   * stores it (#7685); any other struct is stored by value. With
   * @p as_reference, an instance is read as that reference, as a list read
   * gives it, so a name bound to it shares the instance.
   * @return The value, or nil when @p type is not a struct
   */
  exprt read_struct_value(
    const exprt &obj_value,
    const typet &type,
    bool as_reference = false);

  /// The number the PyObject @p obj holds, as a float. A `dict[K, float]` may
  /// hold an int or a bool, which keeps its own type_id and bytes.
  exprt read_as_float(const exprt &obj) const;

  /// The value type a dict literal not bound to an annotated name takes, such
  /// as one passed straight to an annotated parameter (#8016).
  typet literal_value_type_hint;
  typet literal_value_type(const exprt &target);

  /**
   * @brief Stored tuple struct type of a literal dict's values, recorded at
   * construction; empty unless every value has the same tuple type.
   * @param dict_expr The dictionary expression (must be a symbol)
   */
  typet recorded_tuple_value_type(const exprt &dict_expr) const;
  typet recorded_value_type(const exprt &dict_expr) const;

  /// Whether a read of @p dict_expr yields the stored item as a tagged scalar.
  bool reads_value_as_tagged(
    const exprt &dict_expr,
    const nlohmann::json &slice_node,
    const element_type_registry::entries &entries,
    const typet &read_type);

  char annotated_value_kind(const exprt &dict_expr);

  /// The scalar or str value type shared by every dict literal recorded as an
  /// element of list @p list_id; empty when an element is not one, the types
  /// differ, or the type is an aggregate.
  typet uniform_list_dict_value_type(const std::string &list_id) const;

  /**
   * @brief Check and handle dictionary subscript assignment
   *
   * Checks if the target is a dictionary subscript and handles the assignment
   * @param converter Reference to python_converter
   * @param ast_node Assignment AST node
   * @param target Target subscript node
   * @param target_block Code block to append instructions
   * @return true if handled, false otherwise
   */
  bool handle_subscript_assignment_check(
    python_converter &converter,
    const nlohmann::json &ast_node,
    const nlohmann::json &target,
    codet &target_block);

  /**
   * @brief Check and handle dictionary literal assignment
   *
   * @param converter Reference to python_converter
   * @param ast_node Assignment AST node
   * @param lhs Left-hand side expression
   * @return true if handled, false otherwise
   */
  bool handle_literal_assignment_check(
    python_converter &converter,
    const nlohmann::json &ast_node,
    const exprt &lhs);

  /**
   * @brief Check and handle unannotated dictionary literal
   *
   * @param converter Reference to python_converter
   * @param ast_node Assignment AST node
   * @param target Target node
   * @param sid Symbol identifier
   * @return true if handled, false otherwise
   */
  bool handle_unannotated_literal_check(
    python_converter &converter,
    const nlohmann::json &ast_node,
    const nlohmann::json &target,
    const symbol_id &sid);

  /// An argument of a dict method, evaluated here and once: the default may
  /// go unused, and Python still evaluates it (#13732).
  exprt get_method_argument(const nlohmann::json &node);

  /**
   * @brief Handles dict.get() method calls
   *
   * Implements Python's dict.get(key, default=None) semantics:
   * - Returns value if key exists
   * - Returns default (or None) if key doesn't exist
   *
   * @param dict_expr The dictionary expression
   * @param call_node The function call AST node containing arguments
   * @return Expression representing the result (value or default)
   */
  exprt
  handle_dict_get(const exprt &dict_expr, const nlohmann::json &call_node);

  /**
   * @brief Handles dict.setdefault() method calls
   *
   * Implements Python's dict.setdefault(key, default=None) semantics:
   * - If key exists in the dictionary: returns its current value (no mutation)
   * - If key does not exist: inserts (key, default) into the dictionary
   *   and returns default
   *
   * @param dict_expr The dictionary expression
   * @param call_node The function call AST node containing arguments
   * @return Expression representing the result (existing value or default)
   */
  exprt handle_dict_setdefault(
    const exprt &dict_expr,
    const nlohmann::json &call_node);

  /**
   * @brief Handles dict.pop() method calls.
   *
   * Implements Python's dict.pop(key[, default]) semantics:
   * - If key exists: removes it and returns its value.
   * - If key doesn't exist and default is given: returns default.
   * - If key doesn't exist and no default: raises KeyError.
   *
   * @param dict_expr The dictionary expression
   * @param call_node The function call AST node containing arguments
   * @return Expression representing the removed value (or default)
   */
  exprt
  handle_dict_pop(const exprt &dict_expr, const nlohmann::json &call_node);

  /**
   * @brief Returns true for dict methods that return a value and emit IR.
   *
   * Used to avoid double-evaluation during type inference: these methods
   * must not be called via get_expr() in
   * create_symbol_for_unannotated_assign(), because they already emit GOTO
   * instructions as a side-effect.
   *
   * Keep in sync with handle_dict_method() when adding new value-returning
   * dict methods.
   *
   * @param method_name The method name to check.
   * @return true if the method is a value-returning, IR-emitting dict method.
   */
  static bool is_value_returning_method(const std::string &method_name);

  /// Gives a tuple key an identity so value-reading folds can resolve it.
  std::string
  materialize_tuple_key(exprt &key_expr, const nlohmann::json &element);

  /// Return the keys-list or values-list symbol id for dict_sym_id.
  /// Returns an empty string when the dict was not created via a literal
  /// (e.g. it is a function parameter).
  static const std::string &
  get_internal_list_id(const std::string &dict_sym_id, bool keys)
  {
    static const std::string empty;
    auto &m = keys ? dict_keys_list_id_ : dict_vals_list_id_;
    auto it = m.find(dict_sym_id);
    return it != m.end() ? it->second : empty;
  }

  /// Records the key type that the annotation `dict[K, V]` of a parameter
  /// states. The dict itself is built by the caller, so nothing else tells how
  /// to read a key taken from `list(d)` or `sorted(d)`.
  void seed_param_key_type(
    const std::string &param_id,
    const nlohmann::json &annotation);

  /**
   * @brief Handles dict.update() method calls.
   * Implements Python's dict.update(other) semantics:
   * - For each key-value pair in other: if key exists, update value;
   *   otherwise insert the new key-value pair.
   * - Returns nil_exprt (update() is a void operation).
   * @param dict_expr The dictionary expression to update
   * @param call_node The function call AST node containing the argument dict
   * @return nil_exprt (void operation)
   */
  exprt
  handle_dict_update(const exprt &dict_expr, const nlohmann::json &call_node);

  exprt bind_dict_source(const exprt &source, const nlohmann::json &node);

  /// Copies every entry of \p source into \p dict_expr, overwriting keys
  /// already present (dict.update(other) semantics).
  void copy_dict_entries(
    const exprt &dict_expr,
    const exprt &source,
    const nlohmann::json &call_node);

  /// Builds `lhs | rhs` (PEP 584) as a new dict holding lhs's entries updated
  /// with rhs's.
  exprt handle_dict_union(
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &element);

  /**
   * @brief Handles dict.copy() method calls.
   * Returns a shallow copy of the dictionary: a new dict whose keys and
   * values lists are independent copies of the source's, so mutating the
   * copy does not affect the original.
   * @param dict_expr The source dictionary expression
   * @param call_node The function call AST node
   * @return Expression representing the copied dict.
   */
  exprt
  handle_dict_copy(const exprt &dict_expr, const nlohmann::json &call_node);

  /**
   * @brief Handles dict.clear() method calls.
   *
   * Empties the dictionary in place by clearing both backing lists (keys and
   * values). Returns nil; dict.clear() has no return value in Python.
   * @param dict_expr The dictionary expression to clear
   * @param call_node The function call AST node
   * @return nil_exprt (the method returns None).
   */
  exprt
  handle_dict_clear(const exprt &dict_expr, const nlohmann::json &call_node);

  /**
   * @brief Handles dict.fromkeys() class method calls.
   *
   * Implements dict.fromkeys(iterable, value=None):
   * - Creates a new dict whose keys come from iterable and whose values
   *   all share the same given value (None by default).
   * - Only supports iterable passed as a list literal (e.g. dict.fromkeys([1,
   * 2, 3])).
   *
   * @param call_node The function call AST node.
   * @return Expression for the resulting dict symbol.
   */
  exprt handle_dict_fromkeys(const nlohmann::json &call_node);

  /**
   * @brief Handles dict(iterable) constructor calls.
   *
   * Synthesises a Dict literal from the iterable and routes through
   * get_dict_literal. Supported iterable forms:
   * - list/tuple/set of 2-tuples: dict([(k1,v1), (k2,v2), ...])
   * - list of 2-char strings: dict(["ab", "cd"])
   * - set wrapping any of the above: dict(set([(k,v),...]))
   *
   * Returns nil_exprt for unsupported forms. The caller falls back to
   * generic call dispatch, which may produce broken GOTO for iterables
   * this handler does not recognise — extend the matcher in the .cpp
   * implementation rather than relying on the fallback for new forms.
   *
   * @param call_node The function call AST node (Call(Name("dict"), [arg])).
   * @return Expression for the resulting dict symbol, or nil_exprt.
   */
  exprt handle_dict_constructor(const nlohmann::json &call_node);
  exprt build_dict_from_keywords(const nlohmann::json &call_node);
  exprt build_dict_with_keywords(const nlohmann::json &call_node);
  void apply_keyword_arguments(
    const exprt &dict_expr,
    const nlohmann::json &call_node);

  /**
   * @brief Compares two dictionaries for equality or inequality
   *
   * Implements Python's dictionary comparison semantics by performing
   * order-independent content comparison:
   * - Calls __ESBMC_dict_eq which checks if all key-value pairs in lhs
   *   exist in rhs with matching values (regardless of insertion order)
   * - Returns true only if both dictionaries have the same keys and
   *   corresponding values are equal
   *
   * This correctly handles cases such as {"a": 1, "b": 2} == {"b": 2, "a": 1}
   *
   * Supports both == (Eq) and != (NotEq) operators.
   *
   * @param lhs Left-hand side dictionary expression
   * @param rhs Right-hand side dictionary expression
   * @param op Comparison operator ("Eq" or "NotEq")
   * @return Boolean expression representing the comparison result
   */
  exprt compare(const exprt &lhs, const exprt &rhs, const std::string &op);

  /**
   * @brief Constant-fold a dict-vs-dict equality when both AST operands are
   * literal int-keyed, int-valued dicts (or their ``dict.fromkeys([...], v)``
   * equivalent).
   *
   * Replaces the otherwise-quadratic ``__ESBMC_dict_eq`` runtime model call
   * for the common literal-vs-literal pattern, which is the dominant cost
   * under ``--incremental-bmc`` when each k iteration re-symbolises the
   * comparison from scratch.
   *
   * Returns ``nullopt`` when either operand falls outside the recognised
   * literal shape; callers must then fall back to the runtime model.
   * Only int keys and int values are recognised today: string / nested /
   * mixed-type dict literals fall through unchanged.
   *
   * @param lhs Left-hand AST node (Compare.left or BinOp.left).
   * @param rhs Right-hand AST node (Compare.comparators[0] or BinOp.right).
   * @return ``true`` / ``false`` if both sides fold; ``nullopt`` otherwise.
   */
  std::optional<bool> try_constant_fold_eq(
    const nlohmann::json &lhs,
    const nlohmann::json &rhs) const;

private:
  /// Reference to the main Python converter
  python_converter &converter_;

  /// Reference to the symbol table for symbol management
  contextt &symbol_table_;

  /// Reference to the type handler for type operations
  type_handler &type_handler_;

  /// Maps dict struct symbol id to its internal keys-list symbol id.
  /// Populated in create_dict_from_literal; queried when lowering
  /// ESBMC_keys_N = d.keys() to propagate recorded element types.
  static std::unordered_map<std::string, std::string> dict_keys_list_id_;

  /// Maps dict struct symbol id to its internal values-list symbol id.
  static std::unordered_map<std::string, std::string> dict_vals_list_id_;

  /**
   * @brief Extract key type from dict type annotation.
   * For annotations like `dict[K, V]`, extracts the key type K.
   * @param annotation_node The annotation AST node (Subscript with slice)
   * @return The key type, or empty_typet if cannot be determined
   */
  typet
  get_dict_key_type_from_annotation(const nlohmann::json &annotation_node);

  /**
   * @brief Extracts the key expression from a subscript slice node.
   *
   * @param slice_node The JSON AST node representing the subscript slice.
   * @return The expression representing the key.
   */
  exprt get_key_expr(const nlohmann::json &slice_node);
  exprt intern_tuple_key(const exprt &key, const locationt &location);

  /**
   * @brief Generate a unique type hash for nested dictionary types
   * Creates a stable hash based on the full type structure including key/value
   * types. This ensures type safety when retrieving nested dicts from the
   * generic list.
   * @param dict_type The dictionary type to hash
   * @return A unique hash value for this specific dict type
   */
  static size_t generate_nested_dict_type_hash(const typet &dict_type);

  /// Emit the pushes of one dict literal pair onto its keys and values lists
  /// and record their types.
  void push_literal_pair(
    const nlohmann::json &element,
    const symbolt &keys_list,
    const symbolt &values_list,
    exprt key_expr,
    const exprt &value_expr,
    const std::string &key_id,
    bool all_values_float,
    const locationt &location);

  /**
   * @brief Store a nested dictionary value in the values list
   * @param element AST node for the dict element
   * @param values_list Symbol for the values list
   * @param value_expr Expression for the nested dict
   * @param location Source location
   */
  void store_nested_dict_value(
    const nlohmann::json &element,
    const symbolt &values_list,
    const exprt &value_expr,
    const locationt &location);

  /// Append to \p target_block a heap copy of the dict \p value; returns the
  /// pointer to it.
  const symbolt &heap_copy_dict(
    const nlohmann::json &node,
    const exprt &value,
    const locationt &location,
    codet &target_block);

  constant_exprt nested_dict_type_hash(const typet &dict_type);

  /**
   * @brief Store the dict v of `d[k] = v` by pointer to a heap copy, as
   * store_nested_dict_value stores a nested dict literal by pointer
   * @param node AST node of the assignment
   * @param value The dict being stored
   * @param values_member The dict's values list
   * @param index Index of the existing key, used by set_call
   * @param location Source location
   * @param target_block Block receiving the copy, ahead of both calls
   * @param set_call Replaced by the store at an existing key
   * @param push_call Replaced by the store at a new key
   */
  void store_dict_value_by_pointer(
    const nlohmann::json &node,
    const exprt &value,
    const exprt &values_member,
    const exprt &index,
    const locationt &location,
    codet &target_block,
    code_function_callt &set_call,
    code_function_callt &push_call);

  /**
   * @brief Retrieve a nested dictionary from the values list
   * @param slice_node AST node for the slice operation
   * @param obj_value The stored pointer value
   * @param expected_type The expected dict type
   * @param location Source location
   * @return Expression referencing the dict struct
   */
  exprt retrieve_nested_dict_value(
    const nlohmann::json &slice_node,
    const exprt &obj_value,
    const typet &expected_type,
    const locationt &location);

  /**
   * @brief Generate a unique dictionary name based on source location
   *
   * Creates deterministic names using file, line, and column information.
   * Falls back to JSON node hash if location is unavailable.
   *
   * @param element The JSON AST node for the dictionary
   * @param location The source location
   * @return A unique dictionary identifier
   */
  std::string generate_unique_dict_name(
    const nlohmann::json &element,
    const locationt &location) const;
};

#endif // PYTHON_DICT_HANDLER_H
