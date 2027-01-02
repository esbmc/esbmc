#pragma once

#include <util/lang/c_types.h>
#include <util/arith/arith_tools.h>
#include <util/irep/std_expr.h>
#include <util/irep/std_types.h>
#include <util/irep/migrate.h>
#include <irep2/irep2_utils.h>
#include <nlohmann/json.hpp>
#include <optional>

class python_converter;

// P26: Cached double type — avoids constructing a new floatbv_typet on every
// call. Initialized once on first use; thread-safe (C++11 static local
// semantics).
inline const typet &cached_double_type()
{
  static const typet instance = double_type();
  return instance;
}

/// The type of a C model function: unnamed arguments, no ellipsis.
inline type2tc
function_type2(const type2tc &ret, const std::vector<type2tc> &args = {})
{
  const std::vector<irep_idt> names(args.size());
  return code_type2tc(args, ret, names, /*ellipsis=*/false, names);
}

/// The type of a str of unknown length, an array of no characters, as
/// get_typet("str", 0) gives it.
inline type2tc untyped_str_type2()
{
  return array_type2tc(char_type2(), gen_zero(size_type2()), false);
}

/// The struct of a Python complex: two doubles.
inline const type2tc &get_complex_struct_type2()
{
  static const type2tc instance = [] {
    const std::vector<irep_idt> names{"real", "imag"};
    return struct_type2tc(
      std::vector<type2tc>(2, double_type2()), names, names, "complex");
  }();
  return instance;
}

/// The complex number of two doubles.
inline expr2tc complex_value(const expr2tc &real, const expr2tc &imag)
{
  return constant_struct2tc(
    get_complex_struct_type2(), std::vector<expr2tc>{real, imag});
}

// P4: Static-local struct type — eliminates repeated heap allocations.
// Returns a const reference to the single global instance.
inline const struct_typet &get_complex_struct_type()
{
  static const struct_typet instance =
    to_struct_type(migrate_type_back(get_complex_struct_type2()));
  return instance;
}

// complex64: two float32 components. Its readers go through complex_part, which
// widens them, so the handlers over complex stay in double.
inline const struct_typet &get_complex64_struct_type()
{
  static const struct_typet instance = [] {
    struct_typet t;
    t.tag("complex64");
    t.components().emplace_back("real", "real", float_type());
    t.components().emplace_back("imag", "imag", float_type());
    return t;
  }();
  return instance;
}

inline bool is_complex64_struct(const type2tc &type)
{
  return is_struct_type(type) && to_struct_type(type).name == "complex64";
}

/// Whether @p type is a Python complex, which is a struct. IREP2's own
/// is_complex_type asks for the C `_Complex` kind and never holds here.
inline bool is_complex_struct(const type2tc &type)
{
  if (is_symbol_type(type))
    return to_symbol_type(type).symbol_name == "tag-complex";
  if (!is_struct_type(type))
    return false;
  const irep_idt &name = to_struct_type(type).name;
  return name == "complex" || name == "tag-complex" || name == "complex64";
}

/// The IREP2 struct with the name of @p type and no members, for a test of the
/// name: migrate_type crashes on a member that is an array without a size.
inline type2tc migrate_struct_name(const struct_typet &type)
{
  struct_typet named;
  named.tag(type.tag());
  return migrate_type(named);
}

/// The IREP2 name of the struct @p type, empty for any other type.
inline irep_idt struct_name_of(const typet &type)
{
  return type.is_struct()
           ? to_struct_type(migrate_struct_name(to_struct_type(type))).name
           : irep_idt();
}

inline bool is_complex_type(const typet &type)
{
  if (type.id() == typet::t_symbol)
    return is_complex_struct(migrate_type(type));
  return type.is_struct() &&
         is_complex_struct(migrate_struct_name(to_struct_type(type)));
}

inline bool is_complex64_type(const typet &type)
{
  return type.is_struct() &&
         is_complex64_struct(migrate_struct_name(to_struct_type(type)));
}

/// A component of the complex value @p value, as a double.
inline expr2tc complex_part(const expr2tc &value, const irep_idt &component)
{
  const type2tc wide = double_type2();
  if (is_complex64_struct(value->type))
    return typecast2tc(wide, member2tc(float_type2(), value, component));
  return member2tc(wide, value, component);
}

inline exprt complex_part(const exprt &value, const irep_idt &component)
{
  if (is_complex64_type(value.type()))
    return typecast_exprt(
      member_exprt(value, component, build_float_type(32)),
      cached_double_type());
  return member_exprt(value, component, cached_double_type());
}

/// Member @p name of the complex-typed value @p base (a member2t source); a
/// complex64 component is widened to double, as complex_part does.
inline exprt
complex_member(const exprt &base, const irep_idt &name, const typet &t)
{
  expr2tc base2;
  migrate_expr(base, base2);
  if (is_complex64_struct(base2->type))
    return migrate_expr_back(complex_part(base2, name));
  return migrate_expr_back(member2tc(migrate_type(t), base2, name));
}

inline exprt make_complex(const exprt &real, const exprt &imag)
{
  // V.3: build the complex struct literal in IREP2, back-migrating once. Each
  // non-double operand's int/bool/float -> double conversion is exactly the
  // typecast2t migrate_expr builds for the legacy typecast_exprt (ieee cast,
  // rounding mode implicit), so the back-migrated struct is byte-identical to
  // the old struct_exprt. Mirrors build_plain_typecast / complex_to_bool_expr.
  const typet &dt = cached_double_type();
  const type2tc dt2 = double_type2();

  auto to_double2 = [&](const exprt &v) -> expr2tc {
    expr2tc v2;
    migrate_expr(v, v2);
    return v.type() == dt ? v2 : typecast2tc(dt2, v2);
  };

  const expr2tc real2 = to_double2(real);
  const expr2tc imag2 = to_double2(imag);
  return migrate_expr_back(complex_value(real2, imag2));
}

/// @p value, real or complex, stored as an element of the complex type @p type.
inline exprt
complex_as_element(const exprt &real, const exprt &imag, const typet &type)
{
  const type2tc dt = double_type2();
  const type2tc element = migrate_type(type);
  const auto component = [&](const exprt &part) -> expr2tc {
    expr2tc value;
    migrate_expr(part, value);
    if (!is_complex64_struct(element))
      return part.type() == cached_double_type() ? value
                                                 : typecast2tc(dt, value);
    return typecast2tc(float_type2(), value);
  };
  std::vector<expr2tc> members{component(real), component(imag)};
  return migrate_expr_back(constant_struct2tc(element, members));
}

inline exprt promote_to_complex(const exprt &value)
{
  if (value.statement() == "cpp-throw")
    return value;

  if (is_complex_type(value.type()))
    return value;

  // Bool cannot be directly typecast to float64 in the SMT encoder.
  // Convert bool → int first; make_complex will then typecast int → double.
  exprt real = value;
  if (is_bool_type(migrate_type(real.type())))
    real = typecast_exprt(real, long_long_int_type());

  return make_complex(real, from_double(0.0, cached_double_type()));
}

inline exprt complex_to_bool_expr(const exprt &complex_expr)
{
  // V.3: build `z.real != 0.0 || z.imag != 0.0` in IREP2, back-migrating once.
  // member2t over a complex source is exactly the node migrate_expr builds for
  // the legacy member access at goto-convert (util/migrate.cpp:1580), and the
  // not(equal) shape mirrors the legacy
  // or_exprt(not_exprt(equality_exprt(...))) verbatim, so the back-migrated
  // tree is byte-identical to the old one.
  const expr2tc zero2 = from_double(0.0, double_type2());
  expr2tc complex2;
  migrate_expr(complex_expr, complex2);

  expr2tc real_nz = not2tc(equality2tc(complex_part(complex2, "real"), zero2));
  expr2tc imag_nz = not2tc(equality2tc(complex_part(complex2, "imag"), zero2));
  return migrate_expr_back(or2tc(real_nz, imag_nz));
}

class type_handler
{
public:
  type_handler(const python_converter &converter);

  /*
   * Checks if the AST node represents a constructor call.
   * @param json AST node in JSON format corresponding to a function call.
   * @return true if the node is a constructor call, false otherwise.
   */
  bool is_constructor_call(const nlohmann::json &json) const;

  /*
   * True iff `t`'s storage has no pointer fields (primitives, char arrays,
   * or structs whose components are recursively pointer-free). Used to gate
   * uint64 fast paths in the list operational model — a struct payload with
   * a pointer field cannot be reinterpreted as a uint64 array under
   * ESBMC's byte-encoding.
   */
  bool is_pointer_free(const typet &t) const;

  /*
   * True iff `t` is a struct whose every component is a pointer.
   */
  bool is_pointer_record(const typet &t) const;

  /*
   * For a struct of two 8-byte fields, each a pointer or pointer-free,
   * bit i is set when field i is a pointer; 0 for any other struct.
   */
  unsigned pointer_word_mask(const typet &t) const;

  /*
   * The `ptr_free` argument of a list-model store whose payload argument is
   * `payload` and whose element has type `elem_type`. 2 when the payload is
   * the address of a pointer -- a nested list or an object reference -- so
   * the model copies it as a pointer and the stored element still names its
   * object; 1 when is_pointer_free(elem_type); 3 when
   * is_pointer_record(elem_type); 3 + pointer_word_mask(elem_type) for a
   * pair mixing a pointer and a pointer-free word; otherwise 0.
   */
  exprt ptr_free_arg(const exprt &payload, const typet &elem_type) const;

  /*
   * Converts a typet to its string representation.
   * @param t The typet to convert.
   * @return A string containing the type name.
   */
  std::string type_to_string(const typet &t) const;

  /// The name whose hash is the type_id of a list, set or dict element of type
  /// @p t. That of a tuple tells the types of its members.
  std::string element_type_name(const typet &t) const;

  /**
   * Returns the Python type name for an ESBMC type, as produced by type().
   * Maps: bool→"bool", floatbv→"float", signedbv/unsignedbv→"int",
   * char array/pointer→"str", complex→"complex", struct→class name.
   */
  std::string get_python_type_name(const typet &t) const;

  /*
   * Returns the detected type for a variable.
   * @param var_name The name of the variable.
   * @return A string representing the variable's type.
   */
  std::string get_var_type(const std::string &var_name) const;
  /// get_var_type(@p var_name) when every binding of the name in its scope
  /// gives that type, else empty. The type of a variable is not tracked per
  /// path, so one rebound to another type has none here.
  std::string get_stable_var_type(const std::string &var_name) const;
  std::string get_var_classname(const nlohmann::json &value_node) const;

  /*
   * Creates an array_typet.
   * @param sub_type The type of elements in the array.
   * @param size The number of elements in the array.
   * @return The constructed array typet.
   */
  typet build_array(const typet &sub_type, size_t size) const;

  std::vector<int> get_array_type_shape(const typet &array_type) const;

  /*
   * Creates a typet based on a Python type.
   * @param ast_type The name of the Python type (e.g., "int", "str").
   * @param type_size The size used for container types like arrays and lists
   * (default is 0).
   * @return The corresponding typet.
   */
  typet get_typet(const std::string &ast_type, size_t type_size = 0) const;

  /// A class used as a value that is not known statically, as a variable
  /// bound to one of several classes is: a struct holding the class's id, so
  /// two such values compare by id (#8390).
  static typet class_value_type();
  static bool is_class_value_type(const type2tc &type);
  static bool is_class_value_type(const typet &type);

  /**
   * Lowering for Python `int` — arbitrarily large in the language spec.
   * Default (bitvector backends): int64 approximation via long_long_int_type().
   * Under --ir (int-encoding=true): a wide signed bitvector. SMT layer strips
   * the width at conversion time, giving true unbounded semantics; the width
   * exists only to keep the IR self-consistent and to size constant-fold
   * intermediate values. See issue #4642.
   */
  static typet python_int_typet();
  static type2tc python_int_type2();

  /// The type a container cell of type @p t has. The list model compares sizes
  /// before values, so python_int_typet() is stored at the size of other ints;
  /// under --ir the cast keeps the value.
  static typet int_storage_type(const typet &t);

  /// Bit width of python_int_typet() — exposed for callsites that need to
  /// compute representable ranges (e.g. constant-fold exponent caps).
  static unsigned python_int_width();

  /*
   * Creates a typet directly from a JSON value.
   * @param elem A JSON node representing a value.
   * @return The corresponding typet.
   */
  typet get_typet(const nlohmann::json &elem) const;

  // The element type of `a[i]` when `a` names an array of non-char scalars or
  // a pointer to one (a NumPy view).
  std::optional<typet>
  scalar_array_element_type(const nlohmann::json &elem) const;

  /*
   * Checks if a container contains elements of different types.
   * @param container The JSON node representing the container.
   * @return true if the container contains multiple types, false otherwise.
   */
  bool has_multiple_types(const nlohmann::json &container) const;

  /*
   * Builds an array_typet from a list of JSON elements by detecting the
   * elements' subtypes and size.
   * @param list_value The list of elements of an array.
   * @return The array_typet capable of holding the list's values.
   */
  typet get_list_type(const nlohmann::json &list_value) const;

  const typet get_list_type() const;
  type2tc get_list_type2() const;

  /// Whether @p t is get_list_type(), the pointer to the list model.
  static bool is_list_type(const typet &t);

  /// Whether @p t names the list model, or is a pointer to it.
  static bool is_list_model(const typet &t);

  typet get_list_element_type() const;

  typet get_tagged_object_type() const;

  /// Whether @p t is get_tagged_object_type(), the symbol of the list item
  /// model, which holds a value and its run-time type.
  static bool is_tagged_scalar_type(const typet &t);

  /// The type_id of a list, set or dict element of type @p type.
  exprt tagged_scalar_type_id(const typet &type) const;

  /// Whether @p tagged_type_id is the type_id of @p type.
  expr2tc tagged_scalar_has_type(
    const expr2tc &tagged_type_id,
    const typet &type) const;

  /// As tagged_scalar_has_type, but an int and a bool match each other.
  expr2tc tagged_scalar_type_matches(
    const expr2tc &tagged_type_id,
    const typet &literal_type) const;

  // Whether a tag holds an int, a bool or a float.
  expr2tc tagged_scalar_is_number(const expr2tc &tagged_type_id) const;

  exprt tagged_scalar_byte_size(const exprt &value) const;

  // A Python str is a char array or char*.
  bool is_string_type(const typet &t) const;
  bool is_string_type(const type2tc &t) const;

  // A Python numeric scalar is an int (>=16-bit bitvector, excluding the
  // 8-bit char that backs a 1-character string), float, or bool.
  bool is_numeric_scalar_type(const typet &t) const;
  bool is_numeric_scalar_type(const type2tc &t) const;

  /*
   * Gets the generic dictionary type from the symbol table.
   * @return A pointer to the generic __python_dict__ struct type.
   */
  const typet get_dict_type() const;

  /*
   * Infers the specific dictionary type from a JSON value.
   * @param dict_value The JSON node representing the dict value.
   * @return The inferred dictionary type based on the value's structure.
   */
  typet get_dict_type(const nlohmann::json &dict_value) const;

  /**
   * @brief Returns the registered struct type used for Python slice objects.
   *
   * The struct is defined in `c2goto/library/python/python_types.h` as
   * `__ESBMC_PySliceObj`. The frontend constructs values of this type when
   * lowering `Slice` AST nodes and the `slice()` builtin.
   */
  typet get_slice_type() const;

  /*
   * Determines the type of an operand in binary operations.
   * @param operand The JSON node representing the operand.
   * @return A string representing the operand's type.
   */
  std::string get_operand_type(const nlohmann::json &operand) const;

  /*
   * Checks whether the given JSON object represents a 2D array (list of lists).
   * @param arr The JSON object to check.
   * @return true if it's a 2D array, false otherwise.
   */
  bool is_2d_array(const nlohmann::json &arr) const;

  int get_array_dimensions(const nlohmann::json &arr) const;

  /*
   * Determines the numeric width (in bits) of a given type.
   * @param type The type object to analyze for width determination.
   * @return The width of the type in bits as a size_t value.
   */
  size_t get_type_width(const typet &type) const;

  typet get_generic_typet(
    const std::string &ast_type,
    size_t bracket_pos,
    size_t type_size) const;
  typet build_optional_type(const typet &base_type) const;

  /*
   * Returns true if `class_name` is the same as, or derives (directly or
   * indirectly) from, `expected_base` in the current AST.
   */
  bool class_derives_from(
    const std::string &class_name,
    const std::string &expected_base) const;

  /// Resolves `Alias = builtin` (e.g. `Bytes32 = bytes`) to the builtin's
  /// name, or "" if `name` is not such an alias.
  std::string resolve_builtin_alias(const std::string &name) const;

private:
  std::string
  assigned_type(const nlohmann::json &stmt, const nlohmann::json &value) const;
  bool binds_only_type(
    const nlohmann::json &node,
    const std::string &name,
    const std::string &type,
    bool scope) const;

  /// Encapsulate the const_cast in one place with clear documentation
  exprt get_expr_helper(const nlohmann::json &json) const;

  /// Check if two types are compatible for list homogeneity checking
  bool are_types_compatible(const typet &t1, const typet &t2) const;

  /// Get a normalized/canonical type for list element type inference
  typet get_canonical_string_type(const typet &t) const;

  /// Resolves a Call's func node (id or Attribute) to a typet
  typet get_typet_from_call_func(const nlohmann::json &func) const;

  const python_converter &converter_;
};
