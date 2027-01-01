#pragma once

#include <util/lang/c_types.h>
#include <util/irep/expr.h>
#include <util/irep/std_types.h>
#include <util/expr/expr_util.h>
#include <util/irep/type.h>
#include <util/lang/python_types.h>
#include <python-frontend/json_utils.h>
#include <python-frontend/python_expr_builder.h>
#include <python-frontend/type/type_handler.h>

#include <nlohmann/json.hpp>

#include <cctype>
#include <cstdlib>
#include <map>
#include <set>
#include <string>

enum class StatementType
{
  VARIABLE_ASSIGN,
  COMPOUND_ASSIGN,
  FUNC_DEFINITION,
  IF_STATEMENT,
  WHILE_STATEMENT,
  FOR_STATEMENT,
  EXPR,
  RETURN,
  ASSERT,
  CLASS_DEFINITION,
  PASS,
  IMPORT,
  BREAK,
  CONTINUE,
  RAISE,
  UNKNOWN,
  GLOBAL,
  NONLOCAL,
  TRY,
  EXCEPTHANDLER,
  DELETE_STATEMENT
};

enum class ExpressionType
{
  BINARY_OPERATION,
  UNARY_OPERATION,
  FUNC_CALL,
  IF_EXPR,
  LOGICAL_OPERATION,
  LITERAL,
  SUBSCRIPT,
  VARIABLE_REF,
  LIST,
  UNKNOWN,
  FSTRING,
  TUPLE,
  SLICE,
  CLASS_MRO
};

struct TypeFlags
{
  bool has_float = false;
  bool has_int = false;
  bool has_bool = false;
  bool has_none = false;
  /// A union member this tracker cannot represent -- a list, dict, class or any
  /// other non-scalar. Set by update_type_flags_from_node for anything it does
  /// not recognise, so select_widest_type can decline to narrow
  /// (esbmc/esbmc#7872).
  bool has_other = false;
};

class type_utils
{
public:
  /// A parameter's id, preferring `#identifier`: frontends disagree on which
  /// key holds it and only `#identifier` crosses the IREP2 seam
  /// (clang_cpp_convert.cpp:2880 sets the plain key alone).
  static const irep_idt &
  argument_identifier(const code_typet::argumentt &argument)
  {
    return argument.get_identifier().empty() ? argument.identifier()
                                             : argument.get_identifier();
  }

  static bool is_builtin_type(const std::string &name)
  {
    return (
      name == "int" || name == "float" || name == "bool" || name == "str" ||
      name == "chr" || name == "hex" || name == "oct" || name == "bin" ||
      name == "ord" || name == "tuple" || name == "list" || name == "dict" ||
      name == "set" || name == "frozenset" || name == "bytes" ||
      name == "bytearray" || name == "range" || name == "complex" ||
      name == "type" || name == "object" || name == "abs" || name == "None" ||
      name == "divmod" || name == "slice");
  }

  /// The type that a call of a nondet_<type> function gives, or "" for any
  /// other function, such as a parameter called nondet_value.
  static std::string nondet_call_type(const std::string &func_name)
  {
    if (!func_name.starts_with("nondet_"))
      return "";
    const std::string name = func_name.substr(func_name.rfind('_') + 1);
    return is_builtin_type(name) || name == "uint" || name == "string" ? name
                                                                       : "";
  }

  /// A method of str that int and float lack: set(dir(str)) - set(dir(int))
  /// - set(dir(float)), public names only.
  static bool is_str_only_method(const std::string &name)
  {
    static const std::set<std::string> str_only_methods = {
      "capitalize",   "casefold",     "center",    "count",     "encode",
      "endswith",     "expandtabs",   "find",      "format",    "format_map",
      "index",        "isalnum",      "isalpha",   "isascii",   "isdecimal",
      "isdigit",      "isidentifier", "islower",   "isnumeric", "isprintable",
      "isspace",      "istitle",      "isupper",   "join",      "ljust",
      "lower",        "lstrip",       "maketrans", "partition", "removeprefix",
      "removesuffix", "replace",      "rfind",     "rindex",    "rjust",
      "rpartition",   "rsplit",       "rstrip",    "split",     "splitlines",
      "startswith",   "strip",        "swapcase",  "title",     "translate",
      "upper",        "zfill"};
    return str_only_methods.contains(name);
  }

  /// Whether a list has a method (or dunder) named @p name.
  static bool is_list_method(const std::string &name)
  {
    static const std::set<std::string> names = {
      "append",
      "extend",
      "insert",
      "remove",
      "pop",
      "clear",
      "index",
      "count",
      "sort",
      "reverse",
      "copy"};
    return names.contains(name) || name.starts_with("__");
  }

  /// The methods of a tuple, dict or set, as CPython 3.12 defines them, or
  /// null for any other type.
  static const std::set<std::string> *container_methods(const std::string &type)
  {
    static const std::map<std::string, std::set<std::string>> methods = {
      {"tuple", {"count", "index"}},
      {"dict",
       {"clear",
        "copy",
        "fromkeys",
        "get",
        "items",
        "keys",
        "pop",
        "popitem",
        "setdefault",
        "update",
        "values"}},
      {"set",
       {"add",
        "clear",
        "copy",
        "difference",
        "difference_update",
        "discard",
        "intersection",
        "intersection_update",
        "isdisjoint",
        "issubset",
        "issuperset",
        "pop",
        "remove",
        "symmetric_difference",
        "symmetric_difference_update",
        "union",
        "update"}}};
    const auto found = methods.find(type);
    return found == methods.end() ? nullptr : &found->second;
  }

  /// Whether a value of the builtin @p type (list, str, tuple, dict or set)
  /// has the public method @p name.
  static bool
  has_public_method(const std::string &type, const std::string &name)
  {
    if (name.starts_with('_'))
      return false;
    if (type == "list")
      return is_list_method(name);
    if (type == "str")
      return is_str_only_method(name);
    const std::set<std::string> *methods = container_methods(type);
    return methods != nullptr && methods->contains(name);
  }

  static bool is_consensus_type(const std::string &name)
  {
    return (
      name == "uint64" || name == "uint256" || name == "Epoch" ||
      name == "Gwei" || name == "BLSFieldElement" || name == "Slot" ||
      name == "GeneralizedIndex");
  }

  /**
   * @brief Check if a name is TypedDict from typing module
   *
   * TypedDict is a special construct that should not be treated as a
   * user-defined base class. Classes inheriting from TypedDict are
   * converted to dict type (matching Python's runtime behavior).
   *
   * @param name The base class name to check
   * @return true if it's TypedDict
   */
  static bool is_typeddict(const std::string &name)
  {
    return name == "TypedDict";
  }

  static bool is_consensus_func(const std::string &name)
  {
    return consensus_func_to_type().contains(name);
  }

  static std::string get_type_from_consensus_func(const std::string &name)
  {
    if (!is_consensus_func(name))
      return std::string();
    return consensus_func_to_type().at(name);
  }

  /// True for the monomorphic collection builders in models/nondet.py
  /// (`_nondet_list_int`, `_nondet_dict_str_float`, ...), which the
  /// preprocessor substitutes for `nondet_list`/`nondet_dict`.
  static bool is_nondet_collection_builder(const std::string &name)
  {
    return name.starts_with("_nondet_list_") ||
           (name.starts_with("_nondet_dict_") && name != "_nondet_dict_size");
  }

  static bool is_python_model_func(const std::string &name)
  {
    return (
      name == "ESBMC_range_next_" || name == "ESBMC_range_has_next_" ||
      name == "bit_length" || name == "conjugate" || name == "from_bytes" ||
      name == "to_bytes" || name == "randint" || name == "random" ||
      name == "all" || is_nondet_collection_builder(name));
  }

  static bool is_python_exceptions(const std::string &name)
  {
    static const std::unordered_set<std::string> exceptions = {
      "BaseException",     "Exception",
      "ValueError",        "TypeError",
      "AttributeError",    "IndexError",
      "KeyError",          "ZeroDivisionError",
      "OverflowError",     "AssertionError",
      "NameError",         "OSError",
      "FileNotFoundError", "FileExistsError",
      "PermissionError",   "NotImplementedError",
      "ImportError",       "ModuleNotFoundError",
      "RuntimeError",      "StopIteration",
      "EOFError",          "UnboundLocalError",
      "ArithmeticError",   "FloatingPointError",
      "LookupError",       "LinAlgError"};
    return exceptions.contains(name);
  }

  static bool is_c_model_func(const std::string &func_name)
  {
    return func_name == "ceil" || func_name == "floor" || func_name == "fabs" ||
           func_name == "sin" || func_name == "cos" || func_name == "exp" ||
           func_name == "fmod" || func_name == "sqrt" || func_name == "fmin" ||
           func_name == "fmax" || func_name == "trunc" ||
           func_name == "round" || func_name == "copysign" ||
           func_name == "arctan" || func_name == "arccos" ||
           func_name == "dot" || func_name == "add" ||
           func_name == "subtract" || func_name == "multiply" ||
           func_name == "divide" || func_name == "transpose" ||
           func_name == "det" || func_name == "matmul" || func_name == "pow" ||
           func_name == "log" || func_name == "pow_by_squaring" ||
           func_name == "log2" || func_name == "log1p_taylor" ||
           func_name == "ldexp" || func_name == "__ESBMC_sin" ||
           func_name == "__ESBMC_cos" || func_name == "__ESBMC_sqrt" ||
           func_name == "__ESBMC_exp" || func_name == "__ESBMC_log";
  }

  static bool is_ordered_comparison(const std::string &op)
  {
    return op == "Lt" || op == "Gt" || op == "LtE" || op == "GtE";
  }

  static bool is_relational_op(const std::string &op)
  {
    return (
      op == "Eq" || op == "Lt" || op == "LtE" || op == "NotEq" || op == "Gt" ||
      op == "GtE" || op == "And" || op == "Or");
  }

  // Encapsulated accessors for the irep string attributes the Python
  // frontend attaches to legacy typet nodes. These attributes are read by
  // shared/downstream passes — "#cpp_type" by clang_cpp_adjust, the C/C++
  // pretty-printers and goto2c; "#member_name" by the shared clang-cpp pass
  // — so they must stay on the legacy node at the migrate seam. Funnelling
  // every raw .set/.get("#…") through one seam each is the Phase 4.1
  // hardening step of the IREP2 migration (docs/roadmap/irep2-migration.md Part
  // IV, F-P5 / §15). Keep the keys and values byte-identical: this is a
  // behaviour-preserving relocation, not a semantic change.
  static void set_cpp_type(typet &t, const irep_idt &value)
  {
    t.cpp_type(value);
  }

  static irep_idt get_cpp_type(const typet &t)
  {
    return t.cpp_type();
  }

  static void set_member_name(typet &t, const irep_idt &value)
  {
    t.member_name(value);
  }

  static void remove_member_name(typet &t)
  {
    t.remove_member_name();
  }

  // A scalar T whose `Optional[T]` is the Optional<T> struct, not a T*.
  static bool is_optional_scalar(const typet &t)
  {
    const type2tc kind = scalar_kind(t);
    return kind == long_long_int_type2() || kind == long_long_uint_type2() ||
           kind == double_type2() || is_bool_type(kind) || is_complex_type(t);
  }

  // The Optional<T> struct type_handler::build_optional_type makes.
  static bool is_optional_struct(const type2tc &t)
  {
    return ::is_optional_struct(t);
  }

  static bool is_optional_struct(const typet &t)
  {
    return t.is_struct() &&
           is_optional_struct(migrate_struct_name(to_struct_type(t)));
  }

  // As should_skip_type_assertion of the IREP2 type, but without migrating the
  // members of a struct or the target of a pointer.
  static bool should_skip_type_assertion(const typet &t)
  {
    return t.is_nil() || t.id().empty() || t.is_empty() ||
           python_expr::is_void_pointer(t) || is_optional_struct(t);
  }

  // Optional[str]: a pointer to an unsized char array, NULL for None.
  static bool is_optional_str_pointer(const typet &t)
  {
    return t.is_pointer() && t.subtype().is_array() &&
           is_char_storage(t.subtype().subtype()) &&
           to_array_type(t.subtype()).size().is_zero();
  }

  /// scalar_probe_type for a type that may be no scalar. An aggregate, pointer
  /// or function reads as the empty type, as migrate_type crashes on one that
  /// holds an array without a size.
  static type2tc scalar_kind(const typet &t)
  {
    return t.is_array() || t.is_pointer() || t.is_struct() || t.is_union() ||
               t.is_code()
             ? get_empty_type()
             : python_expr::scalar_probe_type(t);
  }

  /// Whether @p t is `none_type()`, the `bool *` that stands for None.
  static bool is_none_type(const typet &t)
  {
    return t.is_pointer() && is_bool_type(scalar_kind(t.subtype()));
  }

  /// Whether a function returning @p t yields nothing a postcondition could
  /// name: `-> None` or no annotation.
  static bool returns_no_value(const typet &t)
  {
    return t.is_nil() || is_none_type(t) || t.is_empty();
  }

  /// The `#cpp_type` of an integer type; empty for any other type.
  static irep_idt integer_spelling(const type2tc &t)
  {
    if (is_signedbv_type(t))
      return to_signedbv_type(t).cpp_type;
    return is_unsignedbv_type(t) ? to_unsignedbv_type(t).cpp_type : irep_idt();
  }

  static bool is_char_type(const type2tc &t)
  {
    return integer_spelling(t) == "char";
  }

  static bool is_char_type(const typet &t)
  {
    return is_char_type(scalar_kind(t));
  }

  // Distinguishes a `bytes` value from a numpy-style numeric array, so `+`
  // routes to concatenation only for the former. Both share the same legacy
  // `array of long_long_int_type` representation here
  // (type_handler::get_typet's "bytes" branch).
  static bool is_bytes_array(const typet &t)
  {
    return t.is_array() && get_cpp_type(t) == "bytes";
  }

  // A `bytes` value, or a `bytes` parameter of unknown length, which decays to
  // a pointer to its elements.
  static bool is_bytes_value(const typet &t)
  {
    if (t.is_pointer())
      return scalar_kind(t.subtype()) == long_long_int_type2();
    return is_bytes_array(t);
  }

  static bool is_float_vs_char(const exprt &a, const exprt &b)
  {
    const type2tc type_a = scalar_kind(a.type());
    const type2tc type_b = scalar_kind(b.type());
    return (is_floatbv_type(type_a) && is_char_type(type_b)) ||
           (is_floatbv_type(type_b) && is_char_type(type_a));
  }

  static std::string remove_quotes(const std::string &str)
  {
    if (str.length() < 2)
      return str;

    // Check for single quotes
    if (str.front() == '\'' && str.back() == '\'')
      return str.substr(1, str.length() - 2);

    // Check for double quotes
    if (str.front() == '"' && str.back() == '"')
      return str.substr(1, str.length() - 2);

    // No quotes found, return original string
    return str;
  }

  // Select widest type from flags based on hierarchy: float > int > bool
  static typet
  select_widest_type(const TypeFlags &flags, const typet &default_type)
  {
    // A member outside the float/int/bool hierarchy has no place in it, so
    // widening would pick a scalar for a union that is not one (#7872).
    if (flags.has_other)
      return default_type;

    if (flags.has_float)
      return double_type();
    if (flags.has_int)
      return long_long_int_type();
    if (flags.has_bool)
      return bool_type();

    return default_type;
  }

  // Extract type flags from Union annotation slice
  static TypeFlags extract_union_types(const nlohmann::json &slice)
  {
    TypeFlags flags;

    if (slice["_type"] == "Tuple" && slice.contains("elts"))
    {
      for (const auto &elem : slice["elts"])
        update_type_flags_from_node(elem, flags);
    }

    return flags;
  }

  // Extract type flags from PEP 604 union syntax: int | bool
  static TypeFlags extract_binop_union_types(const nlohmann::json &binop_node)
  {
    TypeFlags flags;

    // Extract from left operand. `|` is left-associative, so a chained union
    // nests on the left: `int | bool | float` is
    // BinOp(BinOp(int, bool), float).
    if (binop_node.contains("left"))
    {
      const auto &left = binop_node["left"];
      if (left["_type"] == "BinOp")
        merge_type_flags(flags, extract_binop_union_types(left));
      else
        update_type_flags_from_node(left, flags);
    }

    // Extract from right operand (may be nested BinOp for chained unions)
    if (binop_node.contains("right"))
    {
      const auto &right = binop_node["right"];
      if (right["_type"] == "BinOp")
      {
        // Recursively handle chained unions: int | bool | float
        TypeFlags right_flags = extract_binop_union_types(right);
        merge_type_flags(flags, right_flags);
      }
      else
        update_type_flags_from_node(right, flags);
    }

    return flags;
  }

  /// Whether @p annotation names a set type: `set`, `Set`, `frozenset`, or one
  /// of them subscripted.
  static bool is_set_annotation(const nlohmann::json &annotation)
  {
    if (!annotation.is_object())
      return false;
    const nlohmann::json &base = annotation.value("_type", "") == "Subscript"
                                   ? annotation["value"]
                                   : annotation;
    const std::string name = base.value("id", "");
    return name == "set" || name == "Set" || name == "frozenset";
  }

  // Whether an annotation spells a union with None (`T | None`,
  // `Union[T, None]`).
  static bool annotation_admits_none(const nlohmann::json &ann)
  {
    if (!ann.is_object())
      return false;
    if (ann.value("_type", "") == "BinOp")
      return type_utils::extract_binop_union_types(ann).has_none;
    if (
      ann.value("_type", "") != "Subscript" ||
      ann["value"].value("id", "") != "Union")
      return false;
    const nlohmann::json &slice = ann["slice"];
    for (const auto &elt : slice.value("elts", nlohmann::json::array()))
      if (elt.value("_type", "") == "Constant" && elt["value"].is_null())
        return true;
    return false;
  }

  /// The `T` of an annotation `Optional[T]`, `T | None` or `None | T`, and any
  /// other annotation itself.
  static const nlohmann::json &optional_inner(const nlohmann::json &ann)
  {
    if (!ann.is_object())
      return ann;
    if (
      ann.value("_type", "") == "Subscript" && ann.contains("value") &&
      ann["value"].value("id", "") == "Optional" && ann.contains("slice"))
      return ann["slice"];
    if (
      ann.value("_type", "") != "BinOp" || !ann.contains("op") ||
      ann["op"].value("_type", "") != "BitOr" || !ann.contains("left") ||
      !ann.contains("right"))
      return ann;
    if (json_utils::is_none_literal(ann["right"]))
      return ann["left"];
    return json_utils::is_none_literal(ann["left"]) ? ann["right"] : ann;
  }

  /// The name `T` of such an annotation; "" for any other.
  static std::string optional_inner_name(const nlohmann::json &ann)
  {
    const nlohmann::json &inner = optional_inner(ann);
    return &inner == &ann ? "" : inner.value("id", "");
  }

  /// A bool, an int or a float.
  static bool is_number_type(const type2tc &t)
  {
    return is_floatbv_type(t) || is_bv_type(t) || is_bool_type(t);
  }

  static bool is_number_type(const typet &t)
  {
    return is_number_type(scalar_kind(t));
  }

  /// A numpy array of fixed-width strings: arrays of char arrays.
  static bool is_numpy_string_array(const typet &type)
  {
    if (!type.is_array() || !type.subtype().is_array())
      return false;
    return is_char_storage(type.subtype().subtype()) ||
           is_numpy_string_array(type.subtype());
  }

  /// @p integer as a numeric NumPy element. An 8-bit one would otherwise equal
  /// char_type(), and the array would read as a string.
  static typet numpy_integer_type(typet integer)
  {
    integer.cpp_type("numpy_numeric");
    return integer;
  }

  /// An element tagged by numpy_integer_type.
  static bool is_numpy_numeric_element(const type2tc &type)
  {
    return integer_spelling(type) == "numpy_numeric";
  }

  static bool is_numpy_numeric_element(const typet &type)
  {
    return is_numpy_numeric_element(scalar_kind(type));
  }

  /// A declared fixed-width unsigned type (uint64, Gwei, ...), which wraps
  /// rather than reading as a Python int.
  static bool is_fixed_width_unsigned(const typet &type)
  {
    return integer_spelling(scalar_kind(type)) == "fixed_width_unsigned";
  }

  /// A Python int in the type of the C helper that computed it: `size_t` from
  /// len(), `int` from str.find().
  static bool is_c_helper_int(const typet &type)
  {
    const type2tc kind = scalar_kind(type);
    return (kind == size_type2() || kind == int_type2()) &&
           !is_numpy_numeric_element(kind) && !is_fixed_width_unsigned(type);
  }

  /// A scalar a NumPy operation reads at its dtype: a tagged integer, or a
  /// float narrower than a Python float.
  static bool is_numpy_scalar_type(const typet &type)
  {
    const type2tc probe = scalar_kind(type);
    if (is_floatbv_type(probe))
      return probe->get_width() < 64;
    return is_numpy_numeric_element(probe) || is_complex64_type(type);
  }

  /// An integer of char's width and sign, whatever its tag: a string's
  /// character, or a numeric 8-bit element.
  static bool is_char_integer(const type2tc &type)
  {
    return type == char_type2();
  }

  static bool is_char_integer(const typet &type)
  {
    return is_char_integer(scalar_kind(type));
  }

  /// A character of a string's storage, which a numeric 8-bit element is not.
  static bool is_char_storage(const type2tc &type)
  {
    return is_char_integer(type) && !is_numpy_numeric_element(type);
  }

  static bool is_char_storage(const typet &type)
  {
    return is_char_storage(scalar_kind(type));
  }

  /// The scalar type at the leaves of the (possibly nested) array @p type.
  static typet array_scalar_type(const typet &type)
  {
    typet scalar = type;
    while (scalar.is_array())
      scalar = scalar.subtype();
    return scalar;
  }

  /// A numpy array of complex numbers.
  static bool is_numpy_complex_array(const typet &type)
  {
    return type.is_array() && is_complex_type(array_scalar_type(type));
  }

  static bool is_string_type(const typet &type)
  {
    // String types are represented as arrays or pointers to char
    if (type.is_array() && is_char_storage(type.subtype()))
      return true;

    if (type.is_pointer())
    {
      const typet &subtype = type.subtype();
      // Direct pointer to char: char*
      if (is_char_storage(subtype))
        return true;
      // Pointer to char array: char(*)[N] (string literals)
      if (subtype.is_array() && is_char_storage(subtype.subtype()))
        return true;
    }

    return false;
  }

  static bool is_string_type(const type2tc &type)
  {
    if (is_array_type(type))
      return is_char_storage(to_array_type(type).subtype);

    if (!is_pointer_type(type))
      return false;

    const type2tc &subtype = to_pointer_type(type).subtype;
    if (is_char_storage(subtype))
      return true;
    return is_array_type(subtype) &&
           is_char_storage(to_array_type(subtype).subtype);
  }

  static bool has_string_elements(const type2tc &type)
  {
    if (is_array_type(type))
      return is_string_type(to_array_type(type).subtype);
    return is_pointer_type(type) &&
           is_string_type(to_pointer_type(type).subtype);
  }

  static bool is_dict_subscript(const nlohmann::json &element)
  {
    return element.contains("_type") && element["_type"] == "Subscript" &&
           element.contains("value");
  }

  static bool is_type_identifier(const std::string &name)
  {
    static const std::unordered_set<std::string> type_identifiers = {
      "int",
      "float",
      "str",
      "bool",
      "bytes",
      "list",
      "set",
      "tuple",
      "type",
      "object",
      "complex",
      "frozenset",
      "NoneType"};
    return type_identifiers.contains(name);
  }

  /// Copies @p s to @p out with PEP 515 underscore separators removed.
  /// Returns false when one is misplaced: a numeric string may carry a single
  /// underscore between two digits, never leading, trailing or doubled.
  static bool strip_pep515_underscores(const std::string &s, std::string &out)
  {
    out.clear();
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size(); i++)
    {
      if (s[i] != '_')
      {
        out.push_back(s[i]);
        continue;
      }
      const bool between_digits =
        i > 0 && i + 1 < s.size() &&
        isdigit(static_cast<unsigned char>(s[i - 1])) &&
        isdigit(static_cast<unsigned char>(s[i + 1]));
      if (!between_digits)
        return false;
    }
    return true;
  }

  /// Parses @p s, already trimmed, as float() does. strtod also takes a hex
  /// form and a nan payload, which Python rejects (#12714).
  static bool parse_py_float(const std::string &s, double &out)
  {
    std::string digits;
    if (
      s.empty() || s.find_first_of("xX(") != std::string::npos ||
      !strip_pep515_underscores(s, digits))
      return false;
    char *end = nullptr;
    out = std::strtod(digits.c_str(), &end);
    return end == digits.c_str() + digits.size();
  }

private:
  static void
  update_type_flags_from_node(const nlohmann::json &node, TypeFlags &flags)
  {
    if (node["_type"] == "Name" && node.contains("id"))
    {
      const std::string type_str = node["id"].get<std::string>();
      if (type_str == "float")
        flags.has_float = true;
      else if (type_str == "int")
        flags.has_int = true;
      else if (type_str == "bool")
        flags.has_bool = true;
      else if (type_str == "None" || type_str == "NoneType")
        flags.has_none = true;
      else
        flags.has_other = true;
    }
    else if (
      node["_type"] == "Constant" && node.contains("value") &&
      node["value"].is_null())
    {
      flags.has_none = true;
    }
    else
      flags.has_other = true;
  }

  static void merge_type_flags(TypeFlags &dest, const TypeFlags &src)
  {
    dest.has_float = dest.has_float || src.has_float;
    dest.has_int = dest.has_int || src.has_int;
    dest.has_bool = dest.has_bool || src.has_bool;
    dest.has_none = dest.has_none || src.has_none;
    dest.has_other = dest.has_other || src.has_other;
  }

  static const std::map<std::string, std::string> &consensus_func_to_type()
  {
    // hash() -> bytes (Bytes32), matching models/consensus.py's real
    // signature -- not the real Python builtin's int.
    static const std::map<std::string, std::string> func_to_type = {
      {"hash", "bytes"}};
    return func_to_type;
  }
};
