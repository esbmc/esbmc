#pragma once

#include <nlohmann/json.hpp>
#include <util/irep/type.h>
#include <util/irep/expr.h>
#include <util/symtab/symbol.h>

class python_converter;

/**
 * @class python_set
 * @brief Handles Python set operations and set-specific functionality
 *
 * This class is responsible for converting Python set operations into
 * ESBMC's intermediate representation. Sets are internally represented
 * as lists with unique elements.
 */
class python_set
{
public:
  python_set(python_converter &converter, const nlohmann::json &set_node)
    : converter_(converter), set_value_(set_node)
  {
  }

  /**
   * @brief Create a set from a set literal
   * @return Expression representing the set
   */
  exprt get();

  /**
   * @brief Create an empty set
   * @return Expression representing the empty set
   */
  exprt get_empty_set();

  /**
   * @brief Create a set from an iterable (e.g., set(list) or set(str))
   * @param iterable Expression for the iterable
   * @param element AST node for location info
   * @return Expression representing the set
   */
  exprt get_from_iterable(const exprt &iterable, const nlohmann::json &element);

  /**
   * @brief Build set difference operation (set1 - set2)
   * @param lhs Left operand (set expression)
   * @param rhs Right operand (set expression)
   * @param element AST node for location information
   * @return Expression representing the result set
   */
  exprt build_set_difference_call(
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &element);

  /**
   * @brief Build set intersection operation (set1 & set2)
   * @param lhs Left operand (set expression)
   * @param rhs Right operand (set expression)
   * @param element AST node for location information
   * @return Expression representing the result set
   */
  exprt build_set_intersection_call(
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &element);

  /**
   * @brief Build set union operation (set1 | set2)
   * @param lhs Left operand (set expression)
   * @param rhs Right operand (set expression)
   * @param element AST node for location information
   * @return Expression representing the result set
   */
  exprt build_set_union_call(
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &element);

  /**
   * @brief Build a fresh shallow copy of @p self as a new set. Used for the
   * zero-argument variadic forms s.union()/intersection()/difference(), which
   * return a copy of the set in CPython.
   */
  exprt build_set_copy(const symbolt &self, const nlohmann::json &element);

  /**
   * @brief Build set symmetric difference (set1 ^ set2):
   *        (lhs - rhs) ∪ (rhs - lhs), collected into a fresh set.
   * @param lhs Left operand (set expression)
   * @param rhs Right operand (set expression)
   * @param element AST node for location information
   * @return Expression representing the result set
   */
  exprt build_set_symmetric_difference_call(
    const exprt &lhs,
    const exprt &rhs,
    const nlohmann::json &element);

  /**
   * @brief Emit the IR for a binary set method (issubset / issuperset /
   *        isdisjoint / update / symmetric_difference / union / intersection /
   *        difference) called on @p self with @p other.
   *
   * - issubset / issuperset / isdisjoint return a bool expression.
   * - update mutates @p self in place and returns nil.
   * - symmetric_difference / union / intersection / difference return a fresh
   *   set expression and leave @p self unchanged.
   *
   * Reuses the same loop / contains / push primitives as
   * build_set_union_call to keep encoding consistent.
   */
  exprt build_set_method_call(
    const symbolt &self,
    const exprt &other,
    const nlohmann::json &element,
    const std::string &method_name);

  /**
   * @brief Emit the IR for issubset / issuperset / isdisjoint over two
   *        list-typed expressions and return the bool result expression.
   *
   * Set materialization is unnecessary for these relations (deduplication
   * cannot change a subset/superset/disjoint verdict), so callers may pass any
   * list expression as @p self — e.g. the iterable argument of a
   * `set(<iterable>).issuperset(...)` receiver — without building the set.
   */
  exprt build_set_relation_call(
    const exprt &self,
    const exprt &other,
    const nlohmann::json &element,
    const std::string &method_name);

  /**
   * @brief Handle set operations (difference, intersection, union)
   * Entry point for all set binary operations
   * @param converter Reference to python_converter
   * @param op Operation type ("Sub", "BitAnd", "BitOr")
   * @param lhs Left operand
   * @param rhs Right operand
   * @param element JSON element with location info
   * @return Expression representing the result set, or nil_exprt if not a set
   * operation
   */
  static exprt handle_operations(
    python_converter &converter,
    const std::string &op,
    exprt &lhs,
    exprt &rhs,
    const nlohmann::json &element);

  /// Whether the declaration of the name @p node makes it a frozenset, which
  /// has no method or operator that changes it.
  bool is_declared_frozenset(const nlohmann::json &node) const;

  /// The argument @p node of a set method, as the list that the methods read:
  /// the items of a tuple, the characters of a str or the keys of a dict.
  exprt iterable_argument(const nlohmann::json &node);

private:
  /// The set of @p items. An iterable that is not a set can repeat an item.
  exprt build_unique_items(const exprt &items, const nlohmann::json &element);

  /**
   * @brief Create an internal list representation for the set
   * @return Symbol representing the underlying list structure
   */
  symbolt &create_set_list();

  /// The set the augmented set operator @p op updates in place, @p lhs being
  /// its target; null for any other statement or operator, or when the target
  /// may be a frozenset, which `|=` and the others rebind.
  const symbolt *in_place_target(const std::string &op, const exprt &lhs);

  /// `s op= t` for the set operator @p op: updates @p target, which @p lhs
  /// names, in place so an alias of it sees the change, and returns @p lhs.
  exprt update_in_place(
    const symbolt &target,
    const std::string &op,
    const exprt &lhs,
    const exprt &rhs);

  /// Whether python_list::contains tells elements of @p type apart by value.
  /// It cannot for a function, a value of erased or tagged type, a str
  /// holding a NUL (#12762), or a tuple holding a str.
  bool compares_by_value(const typet &type) const;

  /**
   * @brief Walk @p source list, push every element into @p sink whose
   *        membership in @p ref matches @p want_in_ref. Used by
   *        update / symmetric_difference to express "elements not in X"
   *        and "elements in X" filters with a single helper.
   */
  static void emit_filtered_extend(
    python_converter &converter,
    const exprt &source_expr,
    const exprt &ref_expr,
    const symbolt &sink,
    bool want_in_ref,
    const nlohmann::json &element);

  python_converter &converter_;
  const nlohmann::json &set_value_;
};
