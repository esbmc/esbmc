#ifndef ESBMC_PYTHON_TUPLE_HANDLER_H
#define ESBMC_PYTHON_TUPLE_HANDLER_H

#include <python-frontend/python_converter.h>
#include <util/irep/type.h>
#include <util/irep/expr.h>
#include <nlohmann/json.hpp>
#include <string>

class python_converter;
class type_handler;

/**
 * @brief Handler for Python tuple operations
 *
 * This class manages tuple creation, subscripting, unpacking, and type handling
 * for Python tuples in the ESBMC converter.
 */
class tuple_handler
{
public:
  /**
   * @brief Fixed byte width of string tuple members (content + NUL padding)
   *
   * Tuple types built from annotations (tuple[str, ...]) cannot know each
   * string's length, so construction and annotation agree on one static
   * char-array width; strings needing more bytes are a conversion error.
   */
  static constexpr size_t tuple_str_member_size = 16;

  /**
   * @brief Construct a new tuple handler
   * @param converter Reference to the parent python_converter
   * @param type_handler Reference to the type_handler for type operations
   */
  tuple_handler(python_converter &converter, type_handler &type_handler);

  /**
   * @brief Create a tuple expression from AST elements
   * @param element JSON AST node representing a Tuple
   * @return exprt The tuple represented as a struct expression
   */
  exprt get_tuple_expr(const nlohmann::json &element);

  /**
   * @brief Handle tuple subscripting (e.g., t[0])
   * @param array The tuple expression to subscript
   * @param slice The index expression
   * @param element The original AST element for location info
   * @return exprt Member access expression for the tuple element
   */
  exprt handle_tuple_subscript(
    const exprt &array,
    const nlohmann::json &slice,
    const nlohmann::json &element);

  /**
   * @brief Check if a type represents a tuple
   * @param type The type to check
   * @return bool True if the type is a tuple struct type
   */
  static bool is_tuple_type(const type2tc &type);
  static bool is_tuple_type(const typet &type);

  /// What tells whether two tuples are equal.
  enum class equality
  {
    never,   ///< their types: a different arity, or a str beside a number
    bytes,   ///< their bytes, as for ints and strs held by value
    members, ///< each member: 0.0 equals -0.0, 1 equals 1.0, a bool is followed
             ///< by padding, and a str may be held by value or by pointer
  };

  /// What tells whether tuples of types @p a and @p b are equal. The bytes, if
  /// a member is a list, an object or of unknown type.
  static equality equality_of(const typet &a, const typet &b);

  /**
   * @brief Handle tuple unpacking assignments
   * @param ast_node The assignment AST node
   * @param target The target tuple pattern (e.g., (x, y, z))
   * @param rhs The right-hand side expression
   * @param target_block The code block to append assignments to
   */
  void handle_tuple_unpacking(
    const nlohmann::json &ast_node,
    const nlohmann::json &target,
    exprt &rhs,
    codet &target_block);

  /**
   * @brief Get tuple type from annotation (e.g., tuple[int, str])
   * @param annotation_node The annotation AST node
   * @return typet The tuple struct type
   */
  typet get_tuple_type_from_annotation(const nlohmann::json &annotation_node);

  /**
   * @brief Prepare RHS for unpacking (handle function calls)
   * @param ast_node The assignment AST node
   * @param rhs The right-hand side expression
   * @param target_block The code block to append temporary declarations to
   * @return exprt The prepared expression (original or temporary variable)
   */
  exprt prepare_rhs_for_unpacking(
    const nlohmann::json &ast_node,
    exprt &rhs,
    codet &target_block);

  /**
   * @brief Handle tuple membership test (e.g., x in tuple)
   * @param lhs The element to search for
   * @param rhs The tuple to search in
   * @param invert Whether this is "not in" operation
   * @param element The original AST node (for location and string comparison)
   * @return exprt Boolean expression representing membership test
   */
  exprt handle_tuple_membership(
    const exprt &lhs,
    const exprt &rhs,
    bool invert,
    const nlohmann::json &element);

  /**
   * @brief Create a tuple struct type from element types
   * @param element_types Vector of types for tuple elements
   * @return struct_typet The tuple struct type with components
   */
  struct_typet
  create_tuple_struct_type(const std::vector<typet> &element_types) const;

  /**
   * @brief Obtain an addressable expression for tuple element @p idx
   *
   * For an inline tuple literal (a struct_exprt whose operands are
   * already-materialised temp symbols) a member access into the constant
   * struct rvalue is not addressable, so any downstream address_of (e.g. a
   * strcmp on a string element) aborts SMT encoding (#5185). In that case the
   * operand symbol is returned directly; for a named tuple variable a member
   * access is a proper lvalue.
   * @param array The tuple expression (literal or named variable)
   * @param tuple_type The tuple struct type
   * @param idx The element index
   * @return exprt An addressable expression denoting element @p idx
   */
  exprt get_tuple_element(
    const exprt &array,
    const struct_typet &tuple_type,
    size_t idx) const;

  /// get_tuple_element in IREP2.
  expr2tc get_tuple_element2(
    const exprt &array,
    const struct_typet &tuple_type,
    size_t idx) const;

  /// @p value with any alignment padding members dropped, typed as the
  /// unpadded tuple a literal of the same element types has.
  exprt strip_padding(const exprt &value) const;

  /**
   * @brief Convert tuple @p value to the annotation-built tuple type @p target
   *
   * A str element held as a char* (e.g. from nondet_str() or a str parameter)
   * is copied into the fixed-width char array member a tuple[str, ...]
   * annotation declares, and an integer member is cast to the declared width.
   * Any other member mismatch leaves @p value unchanged.
   */
  exprt coerce_to_tuple_type(
    const exprt &value,
    const typet &target,
    const locationt &loc,
    codet &target_block);

  /// What an element of a tuple or list display, or the right operand of a
  /// binary operation, finds before it is converted: the size of the current
  /// block, and the element types if a walrus in it may change them.
  struct before_element
  {
    size_t planted_from = 0;
    std::optional<element_type_registry> types;
  };
  before_element before_converting(const nlohmann::json &element) const;

  /// @p value of the tuple element @p node, as an int when it is a len() call:
  /// that is computed as a size_t, which would give (0, len(x)) another type
  /// than (0, 0).
  exprt length_as_int(const nlohmann::json &node, const exprt &value) const;

  /// Python reads an element before a later one runs. When the statements the
  /// later one planted may change an element of @p elems, binds those a call or
  /// they may change to temporaries, in order, ahead of them (#12771, #12911).
  void keep_overwritten_elements(
    const nlohmann::json &element,
    std::vector<exprt> &elems,
    const before_element &before);

private:
  /// `lhs == member` for one element of a tuple membership test.
  expr2tc member_equality(
    const exprt &lhs,
    const exprt &member,
    const nlohmann::json &element);

  /**
   * @brief Build a unique tag name for a tuple based on element types
   * @param element_types Vector of types for tuple elements
   * @return std::string The tag name (e.g., "tag-tuple_int_str")
   */
  std::string build_tuple_tag(const std::vector<typet> &element_types) const;

  /**
   * @brief Widen a string element to char[tuple_str_member_size], NUL-padded
   *
   * Annotation-built tuple types cannot know each string's length, so
   * construction and annotation agree on one static member width (#5571).
   * Longer strings are rejected with a conversion error.
   * @param elem The string element (char array or bare char)
   * @return exprt The element as a char[tuple_str_member_size] value
   */
  exprt pad_string_element(const exprt &elem) const;

  /// A temporary holding @p value, declared and assigned in @p block.
  exprt hold_value(
    const nlohmann::json &element,
    const exprt &value,
    code_blockt &block);

  /// Index of the Starred node in @p targets, or targets.size() if none.
  exprt unpacked_list_source(const exprt &rhs, size_t i) const;

  void raise_index_error(const nlohmann::json &element, const exprt &cond);

  exprt tuple_index(const nlohmann::json &node);

  exprt slice_through_list(
    const nlohmann::json &element,
    const struct_typet::componentst &members,
    const std::string &symbolic_key);

  size_t starred_target_index(const nlohmann::json &targets) const;

  /// The symbol a Name unpacking target denotes, created with @p type if new
  /// and then declared in @p target_block when it is a function local.
  symbolt &unpack_target_symbol(
    const nlohmann::json &name_node,
    const typet &type,
    codet &target_block);

  typet unpack_target_type(const exprt &rhs, const typet &member_type) const;

  /// Store the tuple element @p member_access in the unpacking @p target.
  void assign_unpacked_element(
    const exprt &target,
    const exprt &member_access,
    const locationt &loc,
    codet &target_block);

  /// Bind a starred target to a list of elements [first, first + count) of
  /// the tuple @p rhs, as CPython always makes a list.
  void assign_starred_elements(
    const nlohmann::json &ast_node,
    const nlohmann::json &star_value,
    const exprt &rhs,
    size_t first,
    size_t count,
    codet &target_block);

  /// Copy the str that @p str points to into a fresh char array of type
  /// @p member_type, asserting that it fits.
  exprt copy_str_to_member(
    const exprt &str,
    const array_typet &member_type,
    const locationt &loc,
    codet &target_block);

  /// The member type a tuple[...] annotation element @p node denotes.
  typet tuple_member_type_from_annotation(const nlohmann::json &node);

  python_converter &converter_;
  type_handler &type_handler_;
};

#endif // ESBMC_PYTHON_TUPLE_HANDLER_H