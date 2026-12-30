#include <python-frontend/string/char_utils.h>
#include <python-frontend/exception/exception_utils.h>
#include <python-frontend/json_utils.h>
#include <python-frontend/math/python_int_overflow.h>
#include <python-frontend/python-list/python_list.h>
#include <util/arith/mp_arith.h>
#include <util/base/host_rounding_mode.h>
#include <python-frontend/string/string_method_dispatch.h>
#include <python-frontend/string/string_handler.h>
#include <algorithm>
#include <charconv>
#include <optional>
#include <python-frontend/string/string_handler_utils.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/exception/python_exception_handler.h>
#include <python-frontend/function_call/expr.h>
#include <python-frontend/python_expr_builder.h>
#include <python-frontend/string/string_builder.h>
#include <python-frontend/tuple/tuple_handler.h>
#include <python-frontend/type/type_utils.h>
#include <python-frontend/symbol_id.h>
#include <irep2/irep2_utils.h>
#include <util/arith/arith_tools.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <util/arith/ieee_float.h>
#include <util/irep/migrate.h>
#include <util/lang/python_types.h>
#include <util/irep/std_expr.h>
#include <util/irep/std_code.h>
#include <util/expr/string_constant.h>
#include <util/symtab/symbol.h>
#include <util/irep/type.h>

#include <boost/algorithm/string/predicate.hpp>
#include <array>
#include <cmath>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string_view>
#include <set>
#include <functional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace python_expr;

string_handler::string_handler(
  python_converter &converter,
  contextt &symbol_table,
  type_handler &type_handler,
  string_builder *str_builder)
  : converter_(converter),
    symbol_table_(symbol_table),
    type_handler_(type_handler),
    string_builder_(str_builder)
{
}

namespace
{
static size_t utf8_codepoint_count(const std::string &text)
{
  size_t count = 0;
  for (unsigned char c : text)
  {
    if ((c & 0xC0) != 0x80)
      ++count;
  }
  return count;
}

static std::optional<std::vector<BigInt>>
extract_constant_char_values(const exprt *array_expr)
{
  if (array_expr == nullptr || !array_expr->type().is_array())
    return std::nullopt;

  const exprt::operandst &ops = array_expr->operands();
  if (ops.empty())
    return std::vector<BigInt>{};

  std::vector<BigInt> values;
  values.reserve(ops.size() - 1);
  for (size_t i = 0; i + 1 < ops.size(); ++i)
  {
    if (!ops[i].is_constant())
      return std::nullopt;

    values.push_back(constant_int_value(ops[i]));
  }

  return values;
}

/// len() of a constant UTF-8 char array: its code points, not its bytes.
static std::optional<size_t> constant_codepoint_len(const exprt &array_expr)
{
  auto chars = extract_constant_char_values(&array_expr);
  if (!chars)
    return std::nullopt;
  std::string bytes;
  for (const BigInt &c : *chars)
    bytes.push_back(static_cast<char>(c.to_int64()));
  return utf8_codepoint_count(bytes);
}

static constexpr long long kMembershipMaxHaystackContentLen = 256;
static constexpr long long kMembershipMaxNeedleLen = 64;

static bool contains_subsequence(
  const std::vector<BigInt> &haystack,
  const std::vector<BigInt> &needle)
{
  if (needle.empty())
    return true;
  if (needle.size() > haystack.size())
    return false;

  for (size_t start = 0; start + needle.size() <= haystack.size(); ++start)
  {
    bool match = true;
    for (size_t i = 0; i < needle.size(); ++i)
    {
      if (haystack[start + i] != needle[i])
      {
        match = false;
        break;
      }
    }

    if (match)
      return true;
  }

  return false;
}

static std::optional<BigInt> get_constant_array_extent(const exprt &array_expr)
{
  if (!array_expr.type().is_array())
    return std::nullopt;

  const auto &array_type = to_array_type(array_expr.type());
  if (!array_type.size().is_constant())
    return std::nullopt;

  BigInt sz;
  if (to_integer(array_type.size(), sz))
    return std::nullopt;
  return sz;
}

static exprt
make_binary_bool_expr(const irep_idt &id, const exprt &lhs, const exprt &rhs)
{
  // V.3: build the boolean binop in IREP2 (the only ids used are =/and/or),
  // back-migrated for the legacy callers.
  expr2tc l2, r2;
  migrate_expr(lhs, l2);
  migrate_expr(rhs, r2);
  if (id == "=")
    return migrate_expr_back(equality2tc(l2, r2));
  if (id == "and")
    return migrate_expr_back(and2tc(l2, r2));
  if (id == "or")
    return migrate_expr_back(or2tc(l2, r2));
  exprt out(id, bool_type()); // fallback for any other id
  out.copy_to_operands(lhs, rhs);
  return out;
}

static std::optional<exprt> build_symbolic_membership_from_array(
  const exprt &haystack_array_expr,
  const std::vector<BigInt> &needle_values)
{
  if (!haystack_array_expr.type().is_array())
    return std::nullopt;

  const std::optional<BigInt> extent_opt =
    get_constant_array_extent(haystack_array_expr);
  if (!extent_opt.has_value())
    return std::nullopt;

  const BigInt extent = *extent_opt;
  // V.3: membership constant results built in IREP2.
  if (extent <= 0)
    return migrate_expr_back(
      needle_values.empty() ? gen_true_expr() : gen_false_expr());

  const BigInt haystack_content_len = extent - 1;
  const BigInt needle_len = static_cast<unsigned long>(needle_values.size());
  if (needle_len == 0)
    return migrate_expr_back(gen_true_expr());
  if (needle_len > haystack_content_len)
    return migrate_expr_back(gen_false_expr());

  // Keep this bounded to avoid path explosion in symbolic membership.
  if (
    haystack_content_len > kMembershipMaxHaystackContentLen ||
    needle_len > kMembershipMaxNeedleLen)
    return std::nullopt;

  const long long max_start = (haystack_content_len - needle_len).to_int64();
  exprt disjunction = migrate_expr_back(gen_false_expr()); // V.3

  for (long long start = 0; start <= max_start; ++start)
  {
    // Prefix guard first; only build the full window match if prefix matches.
    exprt prefix_index("index", char_type());
    prefix_index.copy_to_operands(haystack_array_expr);
    prefix_index.copy_to_operands(from_integer(start, int_type()));
    exprt prefix_expected = from_integer(needle_values.front(), char_type());
    exprt conjunction =
      make_binary_bool_expr("=", prefix_index, prefix_expected);

    for (std::size_t i = 1; i < needle_values.size(); ++i)
    {
      exprt index_expr("index", char_type());
      index_expr.copy_to_operands(haystack_array_expr);
      index_expr.copy_to_operands(
        from_integer(static_cast<long long>(start + i), int_type()));

      exprt expected = from_integer(needle_values[i], char_type());
      exprt equal_expr = make_binary_bool_expr("=", index_expr, expected);
      conjunction = make_binary_bool_expr("and", conjunction, equal_expr);
    }
    disjunction = make_binary_bool_expr("or", disjunction, conjunction);
  }

  return disjunction;
}

static int count_name_assignments_in_node(
  const nlohmann::json &node,
  const std::string &var_name,
  bool &has_augassign)
{
  int count = 0;
  if (!node.is_object() && !node.is_array())
    return 0;

  if (node.is_object() && node.contains("_type"))
  {
    const std::string type = node["_type"].get<std::string>();
    if (type == "Assign" && node.contains("targets"))
    {
      for (const auto &tgt : node["targets"])
      {
        if (
          tgt.contains("_type") && tgt["_type"] == "Name" &&
          tgt.contains("id") && tgt["id"] == var_name)
          ++count;
      }
    }
    else if (type == "AnnAssign" && node.contains("target"))
    {
      const auto &tgt = node["target"];
      if (
        tgt.contains("_type") && tgt["_type"] == "Name" && tgt.contains("id") &&
        tgt["id"] == var_name)
      {
        ++count;
      }
    }
    else if (type == "AugAssign" && node.contains("target"))
    {
      const auto &tgt = node["target"];
      if (
        tgt.contains("_type") && tgt["_type"] == "Name" && tgt.contains("id") &&
        tgt["id"] == var_name)
      {
        has_augassign = true;
        ++count;
      }
    }

    // Keep counting scoped to the current body: nested function/class/lambda
    // assignments must not affect fast-path eligibility of outer variables.
    if (
      type == "FunctionDef" || type == "AsyncFunctionDef" ||
      type == "ClassDef" || type == "Lambda")
    {
      return count;
    }
  }

  if (node.is_array())
  {
    for (const auto &elem : node)
      count += count_name_assignments_in_node(elem, var_name, has_augassign);
  }
  else if (node.is_object())
  {
    for (const auto &item : node.items())
      count +=
        count_name_assignments_in_node(item.value(), var_name, has_augassign);
  }

  return count;
}

using json_utils::is_name;
using json_utils::is_none_literal;

struct list_use_scan
{
  const std::string &var_name;
  unsigned stores = 0;
  // Reads of var_name that can neither change the list nor hand it to other
  // code, keyed by address in the AST being scanned.
  std::unordered_set<const nlohmann::json *> safe_reads;
};

static void mark_if_list_name(const nlohmann::json &node, list_use_scan &scan)
{
  if (is_name(node, scan.var_name))
    scan.safe_reads.insert(&node);
}

static void
mark_safe_call_reads(const nlohmann::json &call, list_use_scan &scan)
{
  static const std::set<std::string> pure_methods = {"count", "index", "copy"};
  static const std::set<std::string> pure_builtins = {
    "len",
    "list",
    "tuple",
    "set",
    "sorted",
    "str",
    "min",
    "max",
    "sum",
    "any",
    "all",
    "enumerate",
    "reversed",
    "print"};

  const auto &func = call["func"];
  bool args_safe = false;
  if (func["_type"] == "Attribute")
  {
    const std::string attr = func["attr"].get<std::string>();
    if (pure_methods.count(attr))
      mark_if_list_name(func["value"], scan);
    args_safe = attr == "join";
  }
  else if (func["_type"] == "Name")
    args_safe = pure_builtins.count(func["id"].get<std::string>()) > 0;

  if (args_safe)
    for (const auto &arg : call["args"])
      mark_if_list_name(arg, scan);
}

static void
mark_safe_list_reads(const nlohmann::json &node, list_use_scan &scan)
{
  const std::string type = node["_type"].get<std::string>();
  if (type == "Call" && node.contains("func") && node.contains("args"))
    mark_safe_call_reads(node, scan);
  else if (
    type == "Subscript" && node.contains("ctx") &&
    node["ctx"]["_type"] == "Load")
    mark_if_list_name(node["value"], scan);
  else if (type == "For" || type == "AsyncFor" || type == "comprehension")
    mark_if_list_name(node["iter"], scan);
  else if (type == "Compare")
  {
    mark_if_list_name(node["left"], scan);
    for (const auto &cmp : node["comparators"])
      mark_if_list_name(cmp, scan);
  }
}

static bool declares_list_name_outer(
  const nlohmann::json &node,
  const std::string &var_name)
{
  return (node["_type"] == "Global" || node["_type"] == "Nonlocal") &&
         std::find(node["names"].begin(), node["names"].end(), var_name) !=
           node["names"].end();
}

// Returns true if the list bound to `scan.var_name` may hold something other
// than its initialiser when it is read: the name is bound more than once, or
// some read of it can mutate the list or let another name or a callee reach
// it (`ys = xs; ys.append(..)`, #8422). str.join folds a list variable from
// its initialiser only when this is false. Conservative by design: a false
// "may change" only costs the (correct) runtime dispatch.
static bool list_var_may_change(const nlohmann::json &node, list_use_scan &scan)
{
  if (node.is_array())
  {
    for (const auto &elem : node)
      if (list_var_may_change(elem, scan))
        return true;
    return false;
  }
  if (!node.is_object() || !node.contains("_type"))
    return false;

  if (is_name(node, scan.var_name))
  {
    if (node.contains("ctx") && node["ctx"]["_type"] == "Store")
      return ++scan.stores > 1;
    return scan.safe_reads.count(&node) == 0;
  }
  if (declares_list_name_outer(node, scan.var_name))
    return true;

  mark_safe_list_reads(node, scan);
  for (const auto &item : node.items())
    if (list_var_may_change(item.value(), scan))
      return true;
  return false;
}

static bool
list_var_may_change(const std::string &var_name, python_converter &converter)
{
  list_use_scan scan{var_name, 0, {}};
  return list_var_may_change(converter.get_ast_json()["body"], scan);
}

bool is_list_or_tuple_literal(const nlohmann::json &node)
{
  return node.contains("_type") &&
         (node["_type"] == "List" || node["_type"] == "Tuple");
}

// A char-typed value is a 1-char str, and a value of unknown type may still
// hold a str at run time, so only these are known to make join() raise.
bool is_non_str_join_item(const nlohmann::json &elem, const typet &type)
{
  const type2tc probe = python_expr::scalar_probe_type(type);
  return is_none_literal(elem) || is_bool_type(probe) ||
         is_floatbv_type(probe) ||
         (is_bv_type(probe) && !type_utils::is_char_type(type));
}

bool is_nonempty_constants(const nlohmann::json &elements)
{
  return !elements.empty() &&
         std::all_of(elements.begin(), elements.end(), [](const auto &elem) {
           return elem.value("_type", "") == "Constant";
         });
}

} // namespace

// Narrow AST-level constant propagation for a Name receiver:
// when `var_name` has exactly one Assign / AnnAssign to it inside `func_scope`
// AND that assignment's value is a string Constant, return the literal.
//
// Deliberately narrow: we only look at the function's own body, not enclosing
// scopes; we don't trace through aliases; we don't handle augmented
// assignments. The point is to unlock the common pattern
//
//     def f():
//         msg = "hello"
//         ...                       # no reassignment of msg
//         return msg.swapcase()     # receiver looks constant in source
//                                   # but the local symbol's value is nil
//                                   # at conversion time
//
// without taking on the soundness obligations of a real const-prop pass.
// If we find more than one assignment we bail (no flow-sensitive reasoning).
static bool try_const_string_from_single_assignment(
  const std::string &var_name,
  const nlohmann::json &func_scope,
  std::string &out)
{
  if (!func_scope.contains("body") || !func_scope["body"].is_array())
    return false;

  const nlohmann::json *first_const = nullptr;
  int assignment_count = 0;

  std::function<void(const nlohmann::json &)> walk =
    [&](const nlohmann::json &body) {
      for (const auto &stmt : body)
      {
        if (!stmt.contains("_type"))
          continue;

        const std::string &t = stmt["_type"].get<std::string>();

        // Don't descend into nested function/class scopes -- those are
        // separate symbol tables.
        if (t == "FunctionDef" || t == "ClassDef" || t == "Lambda")
          continue;

        // Match `var_name = <expr>` and `var_name: T = <expr>`.
        const nlohmann::json *assigned_value = nullptr;
        if (
          t == "Assign" && stmt.contains("targets") &&
          stmt["targets"].is_array() && !stmt["targets"].empty())
        {
          const auto &tgt = stmt["targets"][0];
          if (
            tgt.contains("_type") && tgt["_type"] == "Name" &&
            tgt.contains("id") && tgt["id"] == var_name &&
            stmt.contains("value"))
            assigned_value = &stmt["value"];
        }
        else if (
          t == "AnnAssign" && stmt.contains("target") &&
          stmt["target"].contains("_type") &&
          stmt["target"]["_type"] == "Name" && stmt["target"].contains("id") &&
          stmt["target"]["id"] == var_name && stmt.contains("value") &&
          !stmt["value"].is_null())
        {
          assigned_value = &stmt["value"];
        }
        // AugAssign (`var_name += ...`) is also a write -- count it so we
        // bail if it appears, but don't capture its value as the constant.
        else if (
          t == "AugAssign" && stmt.contains("target") &&
          stmt["target"].contains("_type") &&
          stmt["target"]["_type"] == "Name" && stmt["target"].contains("id") &&
          stmt["target"]["id"] == var_name)
        {
          ++assignment_count;
          continue;
        }

        if (assigned_value != nullptr)
        {
          ++assignment_count;
          if (first_const == nullptr)
            first_const = assigned_value;
          continue;
        }

        for (const char *key : {"body", "orelse", "finalbody"})
          if (stmt.contains(key) && stmt[key].is_array())
            walk(stmt[key]);

        if (stmt.contains("handlers") && stmt["handlers"].is_array())
          for (const auto &h : stmt["handlers"])
            if (h.contains("body") && h["body"].is_array())
              walk(h["body"]);
      }
    };

  walk(func_scope["body"]);

  if (assignment_count != 1 || first_const == nullptr)
    return false;
  if (!first_const->contains("_type") || (*first_const)["_type"] != "Constant")
    return false;
  if (!first_const->contains("value") || !(*first_const)["value"].is_string())
    return false;

  out = (*first_const)["value"].get<std::string>();
  return true;
}

bool string_handler::try_extract_const_string_expr(
  const exprt &expr,
  std::string &out)
{
  exprt tmp = expr;
  exprt str_expr = ensure_null_terminated_string(tmp);

  if (str_expr.is_symbol())
  {
    const auto &sym_expr = to_symbol_expr(str_expr);
    const symbolt *symbol =
      find_cached_symbol(sym_expr.get_identifier().as_string());
    if (
      symbol && !symbol->get_value().is_nil() &&
      symbol->get_value().type().is_array())
    {
      out = extract_string_from_array_operands(symbol->get_value());
      return true;
    }

    // AST-level fallback: narrow single-assignment constant lookup. Useful
    // for `s = "abc"; ... s.method()` patterns where the local symbol's
    // value isn't yet materialised at conversion time but the assignment
    // is statically determinable from the function's AST. See the helper
    // comment above for the soundness scope.
    const std::string &full_id = sym_expr.get_identifier().as_string();
    auto last_at = full_id.rfind('@');
    if (last_at != std::string::npos && last_at + 1 < full_id.size())
    {
      std::string bare_name = full_id.substr(last_at + 1);
      const std::string &current_scope = converter_.get_current_func_name();
      if (!current_scope.empty())
      {
        const nlohmann::json &ast = converter_.get_ast_json();
        if (ast.contains("body") && ast["body"].is_array())
        {
          auto path = json_utils::split_function_path(current_scope);
          if (!path.empty())
          {
            nlohmann::json func_scope =
              json_utils::try_find_function(ast["body"], path.back());
            if (
              !func_scope.empty() && try_const_string_from_single_assignment(
                                       bare_name, func_scope, out))
              return true;
          }
        }
      }
    }
    return false;
  }

  if (str_expr.type().is_array())
  {
    out = extract_string_from_array_operands(str_expr);
    return true;
  }

  return false;
}

std::string
string_handler::fstring_repr_of_constant(const nlohmann::json &operand)
{
  if (operand["_type"] != "Constant")
    return {};

  const nlohmann::json &literal = operand["value"];
  if (literal.is_boolean())
    return literal.get<bool>() ? "True" : "False";
  if (literal.is_number_integer())
    return std::to_string(literal.get<long long>());

  // A tagged bignum (#4642) or non-finite float is not None.
  if (
    literal.is_null() && !operand.contains("_bigint") &&
    !operand.contains("value_nonfinite"))
    return "None";

  if (!literal.is_string())
    return {};

  const std::string text = literal.get<std::string>();
  const bool needs_escape =
    std::any_of(text.begin(), text.end(), [](unsigned char c) {
      return c < 0x20 || c > 0x7e || c == '\'' || c == '"' || c == '\\';
    });
  return needs_escape ? std::string() : "'" + text + "'";
}

exprt string_handler::build_repr(const exprt &value, const locationt &location)
{
  // A char is an integer type but not a number. A float's repr is its str(),
  // which __python_float_to_str renders only where it is exact.
  const typet &type = value.type();
  if (type_utils::is_char_type(type))
    return nil_exprt();
  if (type_utils::is_none_type(type))
    return converter_.get_string_builder().build_string_literal("None");
  if (value.is_symbol() && python_expr::is_void_pointer(type))
    return untyped_to_string(value, location, true);
  const type2tc probe = python_expr::scalar_probe_type(type);
  if (
    is_bool_type(probe) || is_bv_type(probe) || is_floatbv_type(probe) ||
    type_handler::is_list_type(type))
    return convert_to_string(value);
  if (!type_utils::is_string_type(type))
    return nil_exprt();

  symbolt *repr_symbol =
    find_cached_c_function_symbol("c:@F@__python_str_repr");
  if (!repr_symbol)
    throw std::runtime_error(
      "__python_str_repr function not found in symbol table");

  exprt string_copy = value;
  exprt str = ensure_null_terminated_string(string_copy);
  if (str.type().is_array() && !str.is_symbol())
    str = bind_string_to_tmp(str, "$repr_arg$", location);
  exprt str_addr = get_array_base_address(str);
  exprt repr_call =
    build_call_expr(*repr_symbol, pointer_typet(char_type()), {str_addr});
  repr_call.location() = location;
  return repr_call;
}

exprt string_handler::bind_string_to_tmp(
  const exprt &str,
  const std::string &name,
  const locationt &location)
{
  symbolt &tmp =
    converter_.create_tmp_symbol(location, name, str.type(), exprt());
  code_declt decl(symbol_expr(tmp));
  decl.location() = location;
  converter_.add_instruction(decl);
  code_assignt assign(symbol_expr(tmp), str);
  assign.location() = location;
  converter_.add_instruction(assign);
  return symbol_expr(tmp);
}

exprt string_handler::build_fstring_conversion(
  const nlohmann::json &value,
  int conversion,
  const exprt &operand,
  const locationt &location)
{
  // !r and !a render repr(); fold the spellings whose repr is exactly the
  // digits or the quoted text (#7559).
  const bool reprs = conversion == 'r' || conversion == 'a';
  const std::string repr =
    reprs ? fstring_repr_of_constant(value["value"]) : std::string();

  if (repr.empty())
  {
    if (reprs)
    {
      exprt runtime_repr = build_repr(operand, location);
      if (runtime_repr.is_not_nil())
        return runtime_repr;
    }
    log_warning(
      "f-string conversion '!{}' is not modelled: using a nondet string",
      static_cast<char>(conversion));
    return build_nondet_string_fallback(location);
  }

  typet string_type = type_handler_.build_array(char_type(), repr.size() + 1);
  std::vector<unsigned char> chars(repr.begin(), repr.end());
  chars.push_back('\0');
  return make_char_array_expr(chars, string_type);
}

namespace
{
// Default length used for nondeterministic strings when the user has
// not provided an explicit value via --nondet-str-length.
constexpr int DEFAULT_NONDET_STR_LENGTH = 16;

int get_nondet_str_length()
{
  std::string opt_value = config.options.get_option("nondet-str-length");
  if (!opt_value.empty())
  {
    try
    {
      int length = std::stoi(opt_value);
      if (length > 0)
        return length;
    }
    catch (...)
    {
    }
  }
  return DEFAULT_NONDET_STR_LENGTH;
}
} // namespace

// +1 for the NUL: --nondet-str-length N promises len() can reach N (#7377).
int string_handler::nondet_str_buffer_size()
{
  const int length = get_nondet_str_length();
  return length < std::numeric_limits<int>::max() ? length + 1 : length;
}

/// Assume 0 <= @p length < @p buffer_size. The lower bound is not implied
/// under --ir, where an unsigned value is an unbounded integer.
void string_handler::assume_length_in_buffer(
  const exprt &length,
  int buffer_size,
  const locationt &location)
{
  exprt below("<", bool_type());
  below.copy_to_operands(length, from_integer(buffer_size, size_type()));
  exprt not_negative(">=", bool_type());
  not_negative.copy_to_operands(length, from_integer(0, size_type()));
  for (const exprt &bound : {below, not_negative})
  {
    code_assumet assume(bound);
    assume.location() = location;
    converter_.add_instruction(assume);
  }
}

/// Assume @p array holds a NUL at @p length, and store one in its last byte.
/// Assumed at each constant index rather than stored at the symbolic one: such
/// a store leaves no constant terminator, so a scan without --unwind never
/// stops, and its bounds checks become unreachable coverage goals (#10455).
void string_handler::assume_nul_at(
  const exprt &array,
  const exprt &length,
  int buffer_size,
  const locationt &location)
{
  code_assignt last_nul(
    build_index(array, from_integer(buffer_size - 1, size_type())),
    from_integer(0, char_type()));
  last_nul.location() = location;
  converter_.add_instruction(last_nul);
  for (int i = 0; i + 1 < buffer_size; ++i)
  {
    const exprt index = from_integer(i, size_type());
    exprt elsewhere("notequal", bool_type());
    elsewhere.copy_to_operands(length, index);
    code_assumet term_assume(or_exprt(
      elsewhere,
      equality_exprt(build_index(array, index), from_integer(0, char_type()))));
    term_assume.location() = location;
    converter_.add_instruction(term_assume);
  }
}

/// Assume the bytes of @p array before @p length are not NUL, so strlen of
/// the string agrees with @p length (#9955).
void string_handler::assume_no_nul_before(
  const exprt &array,
  const exprt &length,
  int buffer_size,
  const locationt &location)
{
  for (int i = 0; i + 1 < buffer_size; ++i)
  {
    const exprt index = from_integer(i, size_type());
    exprt past_end("<=", bool_type());
    past_end.copy_to_operands(length, index);
    exprt not_nul("notequal", bool_type());
    not_nul.copy_to_operands(
      build_index(array, index), from_integer(0, char_type()));
    exprt holds("or", bool_type());
    holds.copy_to_operands(past_end, not_nul);
    code_assumet assume(holds);
    assume.location() = location;
    converter_.add_instruction(assume);
  }
}

/// Assume the bytes of @p array before @p length are printable ASCII
/// (0x09-0x0D, 0x20-0x7E), the characters _sv_verifier.nondet_str() draws
/// from string.printable. Byte and code-point lengths then agree (#12321).
void string_handler::assume_printable_before(
  const exprt &array,
  const exprt &length,
  int buffer_size,
  const locationt &location)
{
  auto in_range = [](const exprt &c, int lo, int hi) {
    exprt above(">=", bool_type());
    above.copy_to_operands(c, from_integer(lo, char_type()));
    exprt below("<=", bool_type());
    below.copy_to_operands(c, from_integer(hi, char_type()));
    return and_exprt(above, below);
  };
  for (int i = 0; i + 1 < buffer_size; ++i)
  {
    const exprt index = from_integer(i, size_type());
    const exprt c = build_index(array, index);
    exprt past_end("<=", bool_type());
    past_end.copy_to_operands(length, index);
    code_assumet assume(or_exprt(
      past_end, or_exprt(in_range(c, 0x09, 0x0D), in_range(c, 0x20, 0x7E))));
    assume.location() = location;
    converter_.add_instruction(assume);
  }
}

exprt string_handler::build_nondet_string(const locationt &location)
{
  const int max_str_length = nondet_str_buffer_size();

  typet char_array_type =
    array_typet(char_type(), from_integer(max_str_length, size_type()));

  symbolt &nondet_str_symbol = converter_.create_tmp_symbol(
    location, "$nondet_str$", char_array_type, exprt());

  code_declt decl(symbol_expr(nondet_str_symbol));
  decl.location() = location;
  converter_.add_instruction(decl);

  exprt nondet_value("sideeffect", char_array_type);
  nondet_value.statement("nondet");

  code_assignt nondet_assign(symbol_expr(nondet_str_symbol), nondet_value);
  nondet_assign.location() = location;
  converter_.add_instruction(nondet_assign);

  // A length symbol, as input() has, lets len() answer without scanning the
  // buffer, so a guard such as len(s) <= 4 bounds every later scan.
  symbolt &len_sym = converter_.create_tmp_symbol(
    location, "$nondet_str_len$", size_type(), exprt());
  code_declt len_decl(symbol_expr(len_sym));
  len_decl.location() = location;
  converter_.add_instruction(len_decl);
  code_assignt len_assign(
    symbol_expr(len_sym), side_effect_expr_nondett(size_type()));
  len_assign.location() = location;
  // The buffer already holds the input, so a generated test must not take
  // the length as an argument of its own.
  len_assign.location().set("#decl_nondet", true);
  converter_.add_instruction(len_assign);
  assume_length_in_buffer(symbol_expr(len_sym), max_str_length, location);
  assume_nul_at(
    symbol_expr(nondet_str_symbol),
    symbol_expr(len_sym),
    max_str_length,
    location);
  assume_printable_before(
    symbol_expr(nondet_str_symbol),
    symbol_expr(len_sym),
    max_str_length,
    location);
  converter_.input_str_to_len_sym_[nondet_str_symbol.id.as_string()] =
    len_sym.id.as_string();

  // Return address of first element: &arr[0] which is char*
  exprt first_elem =
    build_index(symbol_expr(nondet_str_symbol), from_integer(0, size_type()));
  return build_address_of(first_elem);
}

/// str() of a value whose type was lost, or repr() when @p repr is set: the
/// value itself where it is a str (quoted for repr), "None" where it is None,
/// and any string otherwise.
exprt string_handler::untyped_to_string(
  const exprt &value,
  const locationt &location,
  bool repr)
{
  expr2tc value2;
  migrate_expr(value, value2);
  const expr2tc str2 = gen_zero(untyped_str_type2());
  const exprt is_str = migrate_expr_back(isinstance2tc(value2, str2));
  const exprt none_str = bind_string_to_tmp(
    converter_.get_string_builder().build_string_literal("None"),
    "$none_str$",
    location);
  const exprt other = build_nondet_string_fallback(location);
  const exprt str = build_typecast(value, gen_pointer_type(char_type()));
  return if_exprt(
    is_str,
    repr ? build_repr(str, location) : str,
    if_exprt(
      equality_exprt(value, gen_zero(value.type())),
      get_array_base_address(none_str),
      other));
}

exprt string_handler::build_nondet_string_fallback(const locationt &location)
{
  // Sound over-approximation when a str.*() handler cannot extract a
  // compile-time constant receiver. Subsequent string ops over this value
  // see arbitrary content, which preserves soundness for safety properties
  // (we cannot conclude a specific functional result, but we cannot
  // wrongly conclude SAFE).
  //
  // Materialised into a declared temporary (decl + assign) rather than
  // returned as a raw `side_effect_expr_nondett`: callers may embed the
  // result directly in a comparison (e.g. `f"{w:e}" == "x"`), and
  // handle_string_comparison's has_unsupported_side_effects_internal()
  // rejects any bare `sideeffect` operand whose statement isn't
  // "function_call" (#5767 — this used to abort GOTO conversion with
  // "Cannot compare non-function side effects" instead of yielding a
  // sound verdict). Routing the nondet value through a temp symbol first
  // matches the materialisation pattern used elsewhere in the frontend
  // (e.g. the dict-truthiness $dict_size$ temp in
  // get_unary_operator_expr), and keeps the fallback usable in any
  // expression position.
  //
  // Known under-approximation: in a `while <fallback-compare>:` TEST the
  // decl+assign land in the enclosing block (the per-iteration
  // materialisation path only fires for Call tests), so the nondet is
  // fixed across iterations where Python re-evaluates the f-string each
  // time. Still strictly better than the pre-#5767 conversion abort for
  // comparisons; route while-tests through the loop-body materialisation
  // machinery if per-iteration freshness is ever needed there.
  typet ptr_type = gen_pointer_type(char_type());

  if (!converter_.current_block)
  {
    // No statement context to hang a decl+assign on. Not expected on the
    // module/function statement spine (get_block always installs a
    // current_block there); kept as a defensive fallback to the previous
    // raw-sideeffect behaviour rather than dereferencing a null block.
    side_effect_expr_nondett nondet(ptr_type);
    nondet.location() = location;
    return nondet;
  }

  return build_nondet_string(location);
}

exprt string_handler::build_default_object_repr(
  const std::string &prefix,
  const locationt &location)
{
  constexpr int max_digits = 16;
  const int start = prefix.size();
  const typet array_type =
    array_typet(char_type(), from_integer(start + max_digits + 2, size_type()));
  symbolt &repr = converter_.create_tmp_symbol(
    location, "$object_repr$", array_type, exprt());
  const exprt text = symbol_expr(repr);

  auto add = [&](codet code) {
    code.location() = location;
    converter_.add_instruction(code);
  };
  auto at = [&](const exprt &index) { return build_index(text, index); };
  auto chr = [](char c) { return from_integer(c, char_type()); };

  add(code_declt(text));
  add(code_assignt(text, side_effect_expr_nondett(array_type)));
  for (int i = 0; i < start; ++i)
    add(code_assignt(at(from_integer(i, size_type())), chr(prefix[i])));

  symbolt &count = converter_.create_tmp_symbol(
    location, "$repr_digits$", size_type(), exprt());
  const exprt digits = symbol_expr(count);
  add(code_declt(digits));
  add(code_assignt(digits, side_effect_expr_nondett(size_type())));
  add(code_assumet(and_exprt(
    binary_relation_exprt(digits, ">=", from_integer(1, size_type())),
    binary_relation_exprt(
      digits, "<=", from_integer(max_digits, size_type())))));

  // Concrete indices only, so a terminator stays at a known position and a
  // later strlen() stops unwinding.
  for (int i = 0; i <= max_digits; ++i)
  {
    const exprt pos = from_integer(i, size_type());
    const exprt c = at(from_integer(start + i, size_type()));
    auto in = [&](char lo, char hi) {
      return and_exprt(
        binary_relation_exprt(c, ">=", chr(lo)),
        binary_relation_exprt(c, "<=", chr(hi)));
    };
    const exprt is_digit = binary_relation_exprt(pos, "<", digits);
    if (i < max_digits)
      add(code_assumet(
        or_exprt(not_exprt(is_digit), or_exprt(in('0', '9'), in('a', 'f')))));
    add(code_assignt(
      c,
      if_exprt(
        is_digit,
        c,
        if_exprt(equality_exprt(pos, digits), chr('>'), chr('\0')))));
  }
  add(code_assignt(
    at(from_integer(start + max_digits + 1, size_type())), chr('\0')));
  return build_address_of(at(from_integer(0, size_type())));
}

BigInt string_handler::get_string_size(const exprt &expr)
{
  if (!expr.type().is_array())
  {
    // For non-array types in f-strings, convert them first to get actual size
    if (
      expr.is_constant() &&
      is_bv_type(python_expr::scalar_probe_type(expr.type())))
    {
      // Convert the actual integer to string to get real size
      BigInt value = constant_int_value(expr);
      std::string str_repr = integer2string(value);
      return BigInt(str_repr.size() + 1); // +1 for null terminator
    }

    if (expr.is_symbol())
    {
      const symbolt *symbol = find_cached_symbol(expr.identifier().as_string());
      if (symbol && is_array_type(migrate_symbol_type(*symbol)))
      {
        const auto &arr_type = to_array_type(symbol->get_type());
        return binary2integer(arr_type.size().value().as_string(), false);
      }
      // For non-array symbols, we need a reasonable default since we can't
      // compute actual size
      return BigInt(20); // Conservative default
    }

    // For other types, use conservative defaults
    if (is_bool_type(python_expr::scalar_probe_type(expr.type())))
      return BigInt(6); // "False" + null terminator

    // Default fallback
    return BigInt(20);
  }

  const auto &arr_type = to_array_type(expr.type());
  return binary2integer(arr_type.size().value().as_string(), false);
}

std::string
string_handler::process_format_spec(const nlohmann::json &format_spec)
{
  if (format_spec.is_null() || !format_spec.contains("_type"))
    return "";

  // Handle direct Constant format spec
  if (format_spec["_type"] == "Constant" && format_spec.contains("value"))
    return format_spec["value"].get<std::string>();

  // Handle JoinedStr format spec (which contains Constant values)
  if (format_spec["_type"] == "JoinedStr" && format_spec.contains("values"))
  {
    std::string result;
    for (const auto &value : format_spec["values"])
      if (value["_type"] == "Constant" && value.contains("value"))
        result += value["value"].get<std::string>();
    return result;
  }

  // Log warning for unsupported format specifications
  std::string spec_type = format_spec.contains("_type")
                            ? format_spec["_type"].get<std::string>()
                            : "unknown";
  log_warning("Unsupported f-string format specification type: {}", spec_type);

  return "";
}

std::string string_handler::float_to_string(
  const std::string &float_bits,
  std::size_t width,
  int precision)
{
  // snprintf honours the host FP rounding mode, which the pipeline can leave
  // non-default; pin FE_TONEAREST so the decimal fold matches CPython
  // regardless of the host's mode.
  const host_rounding_mode rounding_guard(FE_TONEAREST);
  double val = 0.0;

  if (width == 32 && float_bits.length() == 32)
  {
    // IEEE 754 single precision
    uint32_t bits = 0;
    for (std::size_t i = 0; i < width; ++i)
      if (float_bits[i] == '1')
        bits |= (1U << (width - 1 - i));

    float float_val;
    std::memcpy(&float_val, &bits, sizeof(float));
    val = static_cast<double>(float_val);
  }
  else if (width == 64 && float_bits.length() == 64)
  {
    // IEEE 754 double precision
    uint64_t bits = 0;
    for (std::size_t i = 0; i < width; ++i)
      if (float_bits[i] == '1')
        bits |= (1ULL << (width - 1 - i));

    std::memcpy(&val, &bits, sizeof(double));
  }
  else
  {
    throw std::runtime_error("Invalid float bit width");
  }

  // CPython rounds the exact binary value half-to-even, as printf does:
  // f"{0.125:.2f}" is "0.12" and f"{2.675:.2f}" is "2.67".
  if (std::isnan(val))
    return "nan";
  const int n = std::snprintf(nullptr, 0, "%.*f", precision, val);
  if (n < 0)
    throw std::runtime_error("float formatting failed");
  std::string out(static_cast<std::size_t>(n), '\0');
  std::snprintf(&out[0], out.size() + 1, "%.*f", precision, val);
  return out;
}

std::string string_handler::cpython_float_str(double d)
{
  if (std::isnan(d))
    return "nan";
  if (std::isinf(d))
    return d < 0 ? "-inf" : "inf";

  // to_chars emits the shortest digits that read back as d, the digits
  // CPython's repr chooses, as d.ddde<exp>. Lay them out as CPython does:
  // scientific iff the exponent is < -4 or >= 16, with a sign and at least
  // two exponent digits; fixed notation otherwise, keeping a ".0".
  char buf[64];
  const std::to_chars_result r = std::to_chars(
    buf, buf + sizeof(buf), std::fabs(d), std::chars_format::scientific);
  const std::string sci(buf, r.ptr);
  const std::size_t e_pos = sci.find('e');
  std::string digits = sci.substr(0, e_pos);
  digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
  const int exp = std::stoi(sci.substr(e_pos + 1));

  std::string out = std::signbit(d) ? "-" : "";
  if (exp < -4 || exp >= 16)
  {
    out += digits.substr(0, 1);
    if (digits.size() > 1)
      out += "." + digits.substr(1);
    const int mag = std::abs(exp);
    out += std::string("e") + (exp < 0 ? "-" : "+") + (mag < 10 ? "0" : "") +
           std::to_string(mag);
  }
  else if (exp < 0)
    out += "0." + std::string(-exp - 1, '0') + digits;
  else if (digits.size() <= static_cast<std::size_t>(exp) + 1)
    out += digits + std::string(exp + 1 - digits.size(), '0') + ".0";
  else
    out += digits.substr(0, exp + 1) + "." + digits.substr(exp + 1);
  return out;
}

// Parse the leading [[fill]align][0][width] portion of a Python format
// spec. Returns true if any padding parameters were extracted; on success,
// *rest is set to the remainder of the spec (precision/type) for further
// handling. The '0'-before-width shorthand sets fill='0' and zero_pad; the
// implied alignment depends on the value's type ('=' for numbers, '<' for
// strings), which the caller resolves.
static bool parse_format_padding(
  const std::string &format,
  char &fill,
  char &align,
  int &width,
  bool &zero_pad,
  std::string &rest)
{
  fill = ' ';
  align = '\0';
  width = 0;
  zero_pad = false;
  rest = format;

  if (
    format.size() >= 2 && (format[1] == '<' || format[1] == '>' ||
                           format[1] == '^' || format[1] == '='))
  {
    fill = format[0];
    align = format[1];
    rest = format.substr(2);
  }
  else if (
    !format.empty() && (format[0] == '<' || format[0] == '>' ||
                        format[0] == '^' || format[0] == '='))
  {
    align = format[0];
    rest = format.substr(1);
  }

  // Zero-padding shorthand: a '0' before the width sets fill='0'
  // ("{:03d}" -> "007"); the implied alignment is type-dependent and is
  // resolved by the caller ('=' sign-aware for numbers, '<' for strings).
  if (
    align == '\0' && rest.size() >= 2 && rest[0] == '0' &&
    std::isdigit(static_cast<unsigned char>(rest[1])))
  {
    fill = '0';
    zero_pad = true;
    rest = rest.substr(1);
  }

  size_t i = 0;
  while (i < rest.size() && std::isdigit(static_cast<unsigned char>(rest[i])))
    ++i;
  if (i > 0)
  {
    try
    {
      width = std::stoi(rest.substr(0, i));
    }
    catch (...)
    {
      width = 0;
    }
    rest = rest.substr(i);
  }

  return align != '\0' || width > 0;
}

// Apply fill/align/width padding to a literal string per Python's
// format-spec mini-language. Returns the padded string.
static std::string
apply_padding(const std::string &input, char fill, char align, int width)
{
  if (width <= 0 || static_cast<int>(input.size()) >= width)
    return input;

  size_t pad = static_cast<size_t>(width) - input.size();
  switch (align)
  {
  case '<':
    return input + std::string(pad, fill);
  case '^':
  {
    size_t left = pad / 2;
    size_t right = pad - left;
    return std::string(left, fill) + input + std::string(right, fill);
  }
  case '=':
  {
    // Padding goes between the sign and the digits ("-0042", not "00-42").
    std::string sign;
    std::string digits = input;
    if (!digits.empty() && (digits[0] == '-' || digits[0] == '+'))
    {
      sign = digits.substr(0, 1);
      digits = digits.substr(1);
    }
    return sign + std::string(pad, fill) + digits;
  }
  case '>':
  default:
    return std::string(pad, fill) + input;
  }
}

exprt string_handler::apply_format_specification(
  const exprt &expr,
  const std::string &format)
{
  // Basic format specification handling
  if (format.empty())
    return convert_to_string(expr);

  const type2tc probe = python_expr::scalar_probe_type(expr.type());

  // Thousands grouping for an integer: "{:,}" / "{:,d}". Computed exactly for
  // a constant integer value here; grouping combined with a width, sign
  // option, or float presentation falls through to the existing handling
  // (which uses a sound nondet fallback), so this never introduces a wrong
  // value. Without this the ',' is not consumed and the whole format is a
  // nondet string.
  if ((format == "," || format == ",d") && is_bv_type(probe))
  {
    exprt v = expr;
    if (v.is_symbol())
    {
      const symbolt *sym =
        find_foldable_symbol(to_symbol_expr(v).get_identifier().as_string());
      if (sym && !sym->get_value().is_nil())
        v = sym->get_value();
    }
    // A negative literal is stored as unary- over a constant; fold it so
    // grouping sees the concrete value.
    if (v.id() == "unary-" && v.operands().size() == 1 && v.op0().is_constant())
    {
      BigInt neg_v;
      if (!to_integer(v.op0(), neg_v))
        v = from_integer(-neg_v, v.op0().type());
    }
    BigInt n;
    if (v.is_constant() && !to_integer(v, n))
    {
      const bool neg = n < 0;
      std::string digits = integer2string(neg ? -n : n);
      std::string grouped;
      int cnt = 0;
      for (auto it = digits.rbegin(); it != digits.rend(); ++it)
      {
        if (cnt != 0 && cnt % 3 == 0)
          grouped.push_back(',');
        grouped.push_back(*it);
        ++cnt;
      }
      std::reverse(grouped.begin(), grouped.end());
      if (neg)
        grouped = "-" + grouped;
      std::vector<unsigned char> chars(grouped.begin(), grouped.end());
      chars.push_back('\0');
      return make_char_array_expr(
        chars, type_handler_.build_array(char_type(), grouped.size() + 1));
    }
  }

  // Pad/align prefix ([[fill]align][width]). Default-align right for
  // numerics and left for strings, matching CPython.
  char fill, align;
  int width;
  bool zero_pad;
  std::string rest;
  const bool numeric_expr =
    is_bv_type(probe) || is_floatbv_type(probe) || is_bool_type(probe);
  // A trailing 'd'/'i' presentation type on an integer value renders the
  // same text as str(), so padding composes with it directly.
  auto int_presentation = [&](const std::string &type_char) {
    return (type_char == "d" || type_char == "i") && is_bv_type(probe);
  };
  // The '0'-shorthand's implied alignment is type-dependent (CPython:
  // sign-aware '=' for numbers, '<' for strings — format('ab', '05') is
  // 'ab000').
  auto resolve_zero_pad_align = [&]() {
    if (zero_pad && align == '\0')
      align = numeric_expr ? '=' : '<';
  };
  if (
    parse_format_padding(format, fill, align, width, zero_pad, rest) &&
    (rest.empty() || int_presentation(rest)))
  {
    resolve_zero_pad_align();
    // Resolve a variable to its compile-time constant value where possible
    // so padding can fold: a negative int literal is stored as unary- over
    // a constant, and convert_to_string returns string symbols unread.
    exprt fmt_expr = expr;
    if (fmt_expr.is_symbol())
    {
      const symbolt *sym = find_foldable_symbol(
        to_symbol_expr(fmt_expr).get_identifier().as_string());
      if (sym && !sym->get_value().is_nil())
      {
        const exprt &val = sym->get_value();
        if (
          val.id() == "unary-" && val.operands().size() == 1 &&
          val.op0().is_constant())
        {
          BigInt v;
          if (!to_integer(val.op0(), v))
            fmt_expr = from_integer(-v, val.op0().type());
        }
      }
    }
    exprt body = convert_to_string(fmt_expr);
    if (body.is_symbol())
    {
      const symbolt *sym =
        find_cached_symbol(to_symbol_expr(body).get_identifier().as_string());
      if (
        sym && sym->get_value().is_constant() &&
        sym->get_value().type().is_array())
        body = sym->get_value();
    }
    // When the rendered text cannot be read at conversion time, returning
    // the unpadded body would be a wrong value whenever the width exceeds
    // the runtime length. Model decimal padding and use a nondet string for
    // other specifications.
    auto unfoldable_padding = [&]() {
      return format_runtime_padding(expr, format, rest, width, align, fill);
    };
    if (
      !body.type().is_array() ||
      !type_utils::is_char_integer(body.type().subtype()))
      return width > 0 ? unfoldable_padding() : body;
    // Extract the literal characters; bail out if the body isn't a
    // string-constant or constant char array we can read.
    std::string content = extract_string_from_array_operands(body);
    if (
      content.empty() && !body.is_constant() && body.id() != "string-constant")
      return width > 0 ? unfoldable_padding() : body;
    if (align == '\0')
      align = numeric_expr ? '>' : '<';
    std::string padded = apply_padding(content, fill, align, width);
    typet string_type =
      type_handler_.build_array(char_type(), padded.size() + 1);
    std::vector<unsigned char> chars(padded.begin(), padded.end());
    chars.push_back('\0');
    return make_char_array_expr(chars, string_type);
  }

  // Presentation types that render the same text as str(): integer 'd'/'i'
  // and string 's'.
  if (format == "d" || format == "i" || format == "s")
    return convert_to_string(expr);

  // The 'c' type renders an integer as the character with that code point.
  // Fold only 0-127 (ASCII) for a constant integer: > 127 is multi-byte UTF-8,
  // so it falls through to the nondet handling. Code point 0 is the array
  // {NUL, NUL} of length 1, as chr(0) builds it (#12784).
  if (format == "c" && is_bv_type(probe))
  {
    exprt v = expr;
    if (v.is_symbol())
    {
      const symbolt *sym =
        find_foldable_symbol(to_symbol_expr(v).get_identifier().as_string());
      if (sym && !sym->get_value().is_nil())
        v = sym->get_value();
    }
    BigInt n;
    if (v.is_constant() && !to_integer(v, n) && n >= 0 && n <= 127)
    {
      std::vector<unsigned char> chars{
        static_cast<unsigned char>(n.to_uint64()), '\0'};
      return make_char_array_expr(
        chars, type_handler_.build_array(char_type(), 2));
    }
  }

  // Integer base presentations: 'x'/'X' (hex), 'o' (octal), 'b' (binary), for a
  // constant integer value (resolving a symbol's constant value and a negative
  // unary- literal). A non-constant value falls through to the handling below.
  if (
    (format == "x" || format == "X" || format == "o" || format == "b") &&
    is_bv_type(probe))
  {
    exprt v = expr;
    if (v.is_symbol())
    {
      const symbolt *sym =
        find_foldable_symbol(to_symbol_expr(v).get_identifier().as_string());
      if (sym && !sym->get_value().is_nil())
        v = sym->get_value();
    }
    if (v.id() == "unary-" && v.operands().size() == 1 && v.op0().is_constant())
    {
      BigInt neg_v;
      if (!to_integer(v.op0(), neg_v))
        v = from_integer(-neg_v, v.op0().type());
    }
    BigInt n;
    if (v.is_constant() && !to_integer(v, n))
    {
      const bool neg = n < 0;
      BigInt mag = neg ? -n : n;
      const unsigned base = (format == "o") ? 8 : (format == "b") ? 2 : 16;
      const char *alpha =
        (format == "X") ? "0123456789ABCDEF" : "0123456789abcdef";
      std::string digits;
      if (mag == 0)
        digits = "0";
      while (mag != 0)
      {
        digits.insert(digits.begin(), alpha[(mag % base).to_uint64()]);
        mag /= base;
      }
      const std::string out = (neg ? "-" : "") + digits;
      std::vector<unsigned char> chars(out.begin(), out.end());
      chars.push_back('\0');
      return make_char_array_expr(
        chars, type_handler_.build_array(char_type(), out.size() + 1));
    }
    // Any other integer falls through: `format` is a base type, never a float
    // spec, so the `else if` float branch below is skipped and the tail nondet
    // fallback handles it.
  }

  // Handle float formatting with precision
  else if (format.find(".") != std::string::npos && format.back() == 'f')
  {
    // Extract precision from format string (e.g., ".2f" -> 2)
    size_t dot_pos = format.find(".");
    size_t f_pos = format.find("f");
    if (
      dot_pos != std::string::npos && f_pos != std::string::npos &&
      f_pos > dot_pos)
    {
      std::string precision_str =
        format.substr(dot_pos + 1, f_pos - dot_pos - 1);
      int precision = 6; // default
      try
      {
        precision = std::stoi(precision_str);
      }
      catch (...)
      {
        precision = 6;
      }

      // Handle floatbv expressions (both constant and symbols)
      if (is_floatbv_type(probe))
      {
        const std::size_t float_width = bv_width(expr.type());

        // Support common floating point widths
        if (float_width == 32 || float_width == 64)
        {
          const std::string *float_bits = nullptr;
          std::string negated_bits;

          // Handle constant expressions
          if (expr.is_constant())
            float_bits = &expr.value().as_string();
          // Handle symbol expressions
          else if (expr.is_symbol())
          {
            const symbol_exprt &sym_expr = to_symbol_expr(expr);
            const symbolt *symbol =
              find_foldable_symbol(sym_expr.get_identifier().as_string());

            if (symbol && symbol->get_value().is_constant())
              float_bits = &symbol->get_value().value().as_string();
            else if (symbol)
            {
              // A negative float literal is stored as unary- over a
              // constant; IEEE negation is a sign-bit flip (MSB first).
              const exprt &val = symbol->get_value();
              if (
                val.id() == "unary-" && val.operands().size() == 1 &&
                val.op0().is_constant() &&
                is_floatbv_type(
                  python_expr::scalar_probe_type(val.op0().type())))
              {
                negated_bits = val.op0().value().as_string();
                if (negated_bits.length() == float_width)
                {
                  negated_bits[0] = negated_bits[0] == '0' ? '1' : '0';
                  float_bits = &negated_bits;
                }
              }
            }
          }

          if (float_bits && float_bits->length() == float_width)
          {
            std::string formatted_str =
              float_to_string(*float_bits, float_width, precision);

            // Compose any fill/align/width prefix parsed above with the
            // precision-formatted text ("{:07.2f}" of 1.5 -> "0001.50"),
            // instead of silently dropping the width.
            if (width > 0)
            {
              resolve_zero_pad_align();
              if (align == '\0')
                align = '>';
              formatted_str = apply_padding(formatted_str, fill, align, width);
            }

            typet string_type =
              type_handler_.build_array(char_type(), formatted_str.size() + 1);
            std::vector<unsigned char> chars(
              formatted_str.begin(), formatted_str.end());
            chars.push_back('\0');

            return make_char_array_expr(chars, string_type);
          }
        }
      }
    }
  }

  return format_runtime_value(expr, format);
}

exprt string_handler::wide_int_to_text(
  const exprt &expr,
  int shift,
  char prefix,
  bool upper,
  int width,
  char fill)
{
  const type2tc probe = python_expr::scalar_probe_type(expr.type());
  if (
    !is_signedbv_type(probe) ||
    probe->get_width() <= config.ansi_c.long_long_int_width)
    return nil_exprt();
  symbolt *model =
    find_cached_c_function_symbol("c:@F@__python_wide_int_to_base");
  if (!model)
    return nil_exprt();
  return build_call_expr(
    *model,
    gen_pointer_type(char_type()),
    {build_typecast(expr, type_handler::python_int_typet()),
     from_integer(shift, int_type()),
     from_integer(prefix, char_type()),
     from_integer(upper, bool_type()),
     from_integer(width, size_type()),
     from_integer(fill, char_type())});
}

exprt string_handler::format_runtime_padding(
  const exprt &expr,
  const std::string &format,
  const std::string &presentation,
  int width,
  char align,
  char fill)
{
  // A number is aligned right, or after the sign for a '0' fill, unless the
  // spec says otherwise.
  if (align == '\0')
    align = fill == '0' ? '=' : '>';
  if (
    (presentation == "d" || presentation.empty()) && width < 1000000 &&
    is_signedbv_type(python_expr::scalar_probe_type(expr.type())) &&
    !type_utils::is_char_type(expr.type()))
  {
    // __python_wide_int_to_base pads on the left, after the sign only for a
    // '0' fill.
    if (align == (fill == '0' ? '=' : '>'))
    {
      const exprt wide = wide_int_to_text(expr, 0, 0, false, width, fill);
      if (wide.is_not_nil())
        return wide;
    }
    if (
      symbolt *decimal =
        find_cached_c_function_symbol("c:@F@__python_decimal_aligned"))
      return build_call_expr(
        *decimal,
        gen_pointer_type(char_type()),
        {build_typecast(expr, long_long_int_type()),
         from_integer(width, size_type()),
         from_integer(fill, char_type()),
         from_integer(align, char_type())});
  }
  log_warning(
    "f-string format spec '{}' on a value not foldable at conversion "
    "time: using a nondet string",
    format);
  return build_nondet_string_fallback(expr.location());
}

// The precision of a bare "f" or ".<digits>f" spec of at most 15 digits.
static std::optional<long long> fixed_point_precision(const std::string &format)
{
  if (format == "f")
    return 6;
  if (
    format.size() < 3 || format.size() > 4 || format.front() != '.' ||
    format.back() != 'f')
    return std::nullopt;
  const std::string digits = format.substr(1, format.size() - 2);
  if (!std::all_of(digits.begin(), digits.end(), [](unsigned char c) {
        return std::isdigit(c);
      }))
    return std::nullopt;
  const long long precision = std::stoll(digits);
  return precision <= 15 ? std::optional<long long>(precision) : std::nullopt;
}

exprt string_handler::format_runtime_value(
  const exprt &expr,
  const std::string &format)
{
  const std::optional<long long> precision = fixed_point_precision(format);
  symbolt *fixed_symbol =
    find_cached_c_function_symbol("c:@F@__python_float_to_fixed_str");
  const type2tc probe = python_expr::scalar_probe_type(expr.type());
  if (is_floatbv_type(probe) && precision && fixed_symbol)
    return build_call_expr(
      *fixed_symbol,
      gen_pointer_type(char_type()),
      {build_typecast(expr, double_type()),
       from_integer(*precision, long_long_int_type())});

  char fill, align;
  int width;
  bool zero_pad;
  std::string presentation;
  parse_format_padding(format, fill, align, width, zero_pad, presentation);
  symbolt *to_base = find_cached_c_function_symbol("c:@F@__python_int_to_base");
  if (
    to_base && presentation.size() == 1 && align == '\0' && width < 1000000 &&
    std::string_view("xXob").find(presentation[0]) != std::string_view::npos &&
    is_signedbv_type(probe) && !type_utils::is_char_type(expr.type()))
  {
    const int shift = presentation[0] == 'o'   ? 3
                      : presentation[0] == 'b' ? 1
                                               : 4;
    const bool upper = presentation[0] == 'X';
    const char pad = zero_pad ? '0' : ' ';
    const exprt wide = wide_int_to_text(expr, shift, 0, upper, width, pad);
    if (wide.is_not_nil())
      return wide;
    return build_call_expr(
      *to_base,
      gen_pointer_type(char_type()),
      {build_typecast(expr, long_long_int_type()),
       from_integer(shift, int_type()),
       from_integer(0, char_type()),
       from_integer(upper, bool_type()),
       from_integer(width, size_type()),
       from_integer(pad, char_type())});
  }

  // Any other spec (e.g. ",", combined width+precision) changes the
  // rendered text; folding to the unformatted value would be a wrong value
  // that can satisfy a false assertion. Fall back to a sound nondet string.
  log_warning(
    "f-string format spec '{}' is not modelled: using a nondet string", format);
  return build_nondet_string_fallback(expr.location());
}

exprt string_handler::make_char_array_expr(
  const std::vector<unsigned char> &chars,
  const typet &type)
{
  exprt arr = gen_zero(type);
  for (size_t i = 0; i < chars.size() && i < arr.operands().size(); ++i)
  {
    arr.operands()[i] = from_integer(chars[i], char_type());
  }
  return arr;
}

exprt string_handler::char_to_string(const exprt &expr)
{
  const typet str_type = type_handler_.build_array(char_type(), 2);
  if (expr.is_constant())
    return make_char_array_expr(
      {static_cast<unsigned char>(
         binary2integer(expr.value().as_string(), true).to_int64()),
       '\0'},
      str_type);
  symbolt &tmp = converter_.create_tmp_symbol(
    expr.location(), "$char_to_str$", str_type, exprt());
  const exprt str = build_symbol(tmp);
  converter_.add_instruction(code_declt(str));
  converter_.add_instruction(
    code_assignt(build_index(str, from_integer(0, size_type())), expr));
  converter_.add_instruction(code_assignt(
    build_index(str, from_integer(1, size_type())), gen_zero(char_type())));
  return str;
}

/// The str of a constant None, int, float or bool, or nil for any other
/// constant.
exprt string_handler::constant_to_string(const exprt &expr)
{
  const typet &t = expr.type();
  // str(None) is repr(None): NoneType inherits object.__str__.
  if (type_utils::is_none_type(t))
    return converter_.get_string_builder().build_string_literal("None");

  const type2tc probe = python_expr::scalar_probe_type(t);
  if (is_signedbv_type(probe) || is_unsignedbv_type(probe))
  {
    BigInt value = constant_int_value(expr);
    std::string str_value = integer2string(value);

    typet string_type =
      type_handler_.build_array(char_type(), str_value.size() + 1);
    std::vector<unsigned char> chars(str_value.begin(), str_value.end());
    chars.push_back('\0'); // null terminator

    return make_char_array_expr(chars, string_type);
  }
  else if (is_floatbv_type(probe))
  {
    // Fold to CPython's shortest round-trip repr. Only a 64-bit double with a
    // concrete value is rendered; a 32-bit float or an empty (nondet) value
    // stays a sound nondet string.
    std::optional<std::string> folded;
    if (!expr.value().empty() && bv_width(t) == 64)
    {
      ieee_floatt f;
      f.from_expr(to_constant_expr(expr));
      folded = cpython_float_str(f.to_double());
    }
    if (!folded)
      return build_nondet_string_fallback(expr.location());

    typet string_type =
      type_handler_.build_array(char_type(), folded->size() + 1);
    std::vector<unsigned char> chars(folded->begin(), folded->end());
    chars.push_back('\0');

    return make_char_array_expr(chars, string_type);
  }
  else if (is_bool_type(probe))
  {
    // Convert boolean to string
    bool value = expr.is_true();
    std::string str_value = value ? "True" : "False";

    typet string_type =
      type_handler_.build_array(char_type(), str_value.size() + 1);
    std::vector<unsigned char> chars(str_value.begin(), str_value.end());
    chars.push_back('\0');

    return make_char_array_expr(chars, string_type);
  }
  return nil_exprt();
}

/// A str symbol itself, the str of a foldable constant value, or nil.
exprt string_handler::symbol_to_string(const exprt &expr)
{
  const symbolt *symbol = find_cached_symbol(expr.identifier().as_string());
  if (symbol == nullptr)
    return nil_exprt();
  const type2tc symbol_type = migrate_symbol_type(*symbol);
  if (
    is_array_type(symbol_type) &&
    to_array_type(symbol_type).subtype == char_type2())
    return expr;
  const symbolt *foldable = find_foldable_symbol(expr.identifier().as_string());
  if (foldable != nullptr && foldable->get_value().is_constant())
    return convert_to_string(foldable->get_value());
  return nil_exprt();
}

static bool names_frozenset(const nlohmann::json &node)
{
  if (node.is_string())
    return node == "frozenset" || node == "FrozenSet";
  return node.is_structured() &&
         std::any_of(node.begin(), node.end(), names_frozenset);
}

/// The text of a list or a set, which are both held as a list (#13737). A set
/// that may be a frozenset, whose text differs, gives any string.
exprt string_handler::list_to_string(const exprt &expr)
{
  string_builder &builder = converter_.get_string_builder();
  const symbolt *symbol = expr.is_symbol()
                            ? find_cached_symbol(expr.identifier().as_string())
                            : nullptr;
  if (!symbol || !symbol->is_set)
    return builder.build_runtime_list_repr_call(expr);
  if (converter_.any_program_ast(names_frozenset))
    return build_nondet_string_fallback(expr.location());
  return builder.build_runtime_list_repr_call(expr, "__python_set_repr");
}

/// A str held as a pointer, or any string for a pointer to a list or a class
/// instance, whose bytes are not a str.
exprt string_handler::pointer_to_string(const exprt &expr)
{
  if (type_handler::is_list_type(expr.type()))
    return list_to_string(expr);
  if (expr.is_symbol() && python_expr::is_void_pointer(expr.type()))
    return untyped_to_string(expr, expr.location());
  if (expr.type().subtype().id() == typet::t_symbol)
    return build_nondet_string_fallback(expr.location());

  const typet char_ptr = gen_pointer_type(char_type());
  if (expr.type() != char_ptr)
    return build_typecast(expr, char_ptr);
  return expr;
}

exprt string_handler::convert_to_string(const exprt &expr)
{
  const typet &t = expr.type();

  // Already a string/char array - return as is
  if (t.is_array() && type_utils::is_char_integer(t.subtype()))
    return expr;

  // A char is a one-character str (an element of a str), not an int.
  if (type_utils::is_char_integer(t))
    return char_to_string(expr);

  if (expr.is_symbol())
  {
    const exprt from_symbol = symbol_to_string(expr);
    if (from_symbol.is_not_nil())
      return from_symbol;
  }

  if (expr.is_constant())
  {
    exprt folded = constant_to_string(expr);
    if (folded.is_not_nil())
      return folded;
  }

  // Handle pointer types from struct member access (e.g. self.name).
  // Skip code/side-effect expressions (function calls) — their declared
  // return type may be a zero-length array that migrates to empty_type2t,
  // causing a type mismatch when nested inside __python_str_concat.
  if (t.is_pointer() && !expr.is_code())
    return pointer_to_string(expr);

  // Non-constant scalars: dispatch to the matching __python_*_to_str
  // operational model in src/c2goto/library/python/string.c. The model
  // returns a char* whose contents depend on the runtime value of `expr`,
  // so symex builds an accurate string for every reachable case.
  const type2tc probe = python_expr::scalar_probe_type(t);
  if (is_bool_type(probe))
    return converter_.get_string_builder().build_runtime_str_conversion_call(
      "__python_bool_to_str", bool_type(), expr);

  if (const exprt wide = wide_int_to_text(expr, 0); wide.is_not_nil())
    return wide;

  if (is_bv_type(probe))
    return converter_.get_string_builder().build_runtime_str_conversion_call(
      "__python_int_to_str", long_long_int_type(), expr);

  if (is_floatbv_type(probe))
    return converter_.get_string_builder().build_runtime_str_conversion_call(
      "__python_float_to_str", double_type(), expr);

  // A tagged scalar's own type_id, not `t`, decides which OM conversion
  // applies. Only int vs str is modelled here (bool/float tagged values
  // fall through to the nondet fallback below) since the test suite
  // exercises isinstance()-guarded int/str joins.
  if (type_handler_.is_tagged_scalar_type(t))
  {
    const locationt &location = expr.location();
    const typet char_ptr_type = gen_pointer_type(char_type());
    symbolt &result_sym = converter_.create_tmp_symbol(
      location, "$tagged_to_str$", char_ptr_type, exprt());
    code_declt result_decl(build_symbol(result_sym));
    result_decl.location() = location;
    converter_.add_instruction(result_decl);

    exprt value_ptr = build_member(expr, "value", pointer_typet(empty_typet()));
    exprt tagged_type_id = build_member(expr, "type_id", size_type());
    exprt str_id =
      type_handler_.tagged_scalar_type_id(type_handler_.get_typet("str", 0));
    exprt int_id = type_handler_.tagged_scalar_type_id(long_long_int_type());

    code_assignt str_assign(
      build_symbol(result_sym), build_typecast(value_ptr, char_ptr_type));
    str_assign.location() = location;

    exprt as_int = build_dereference(
      build_typecast(value_ptr, pointer_typet(long_long_int_type())),
      long_long_int_type());
    code_assignt int_assign(
      build_symbol(result_sym),
      converter_.get_string_builder().build_runtime_str_conversion_call(
        "__python_int_to_str", long_long_int_type(), as_int));
    int_assign.location() = location;

    code_assignt fallback_assign(
      build_symbol(result_sym), build_nondet_string_fallback(location));
    fallback_assign.location() = location;

    code_ifthenelset inner;
    inner.cond() = build_equal(tagged_type_id, int_id);
    inner.location() = location;
    inner.then_case() = int_assign;
    inner.else_case() = fallback_assign;

    code_ifthenelset outer;
    outer.cond() = build_equal(tagged_type_id, str_id);
    outer.location() = location;
    outer.then_case() = str_assign;
    outer.else_case() = inner;

    converter_.add_instruction(outer);
    return build_symbol(result_sym);
  }

  // The str of anything else (a list, tuple, dict, instance...) is not
  // modelled, so it is any string.
  return build_nondet_string_fallback(expr.location());
}

exprt string_handler::format_fstring_part(const nlohmann::json &value)
{
  exprt expr = converter_.get_expr(value["value"]);
  const bool has_spec =
    value.contains("format_spec") && !value["format_spec"].is_null();

  // A !r/!a conversion changes the rendered text ("{s!r}" quotes). A format
  // spec then pads the converted text, which is not modelled: a sound nondet
  // string. !s renders the same text as the default.
  const int conversion =
    (value.contains("conversion") && value["conversion"].is_number())
      ? value["conversion"].get<int>()
      : -1;

  // A format spec or conversion may render a nondet string that drops the
  // operand, so a call there runs as its own statement first. Elsewhere it
  // becomes a side effect, hoisted when the enclosing statement is emitted
  // rather than during the RHS type probe.
  if ((has_spec || conversion != -1) && converter_.can_emit_runtime_guard())
    expr = converter_.store_call_result(expr, expr.location(), "fstring_arg");
  converter_.convert_function_call_to_side_effect(expr);
  converter_.run_element_reprs(expr, value["value"]);

  if (conversion != -1 && conversion != 's')
    return has_spec ? build_nondet_string_fallback(expr.location())
                    : build_fstring_conversion(
                        value, conversion, expr, expr.location());

  if (has_spec)
    return apply_format_specification(
      expr, process_format_spec(value["format_spec"]));
  // An instance renders as str() does, running its class's __str__ (#13733).
  const exprt str_call = converter_.str_dunder_call(expr, expr.location());
  return convert_to_string(str_call.is_nil() ? expr : str_call);
}

exprt string_handler::get_fstring_expr(const nlohmann::json &element)
{
  if (!element.contains("values") || element["values"].empty())
  {
    // Empty f-string
    typet empty_string_type = type_handler_.build_array(char_type(), 1);
    exprt empty_str = gen_zero(empty_string_type);
    empty_str.operands().at(0) = from_integer(0, char_type());
    return empty_str;
  }

  const auto &values = element["values"];
  std::vector<exprt> parts;
  BigInt total_estimated_size = BigInt(1); // Start with 1 for null terminator

  for (const auto &value : values)
  {
    exprt part_expr;

    try
    {
      if (value["_type"] == "Constant")
      {
        // String literal part - delegate to converter
        part_expr = converter_.get_literal(value);
      }
      else if (value["_type"] == "FormattedValue")
        part_expr = format_fstring_part(value);
      else
      {
        // Other expression types
        exprt expr = converter_.get_expr(value);
        part_expr = convert_to_string(expr);
      }

      parts.push_back(part_expr);
      total_estimated_size += get_string_size(part_expr) -
                              1; // -1 to avoid double counting terminators
    }
    catch (const python_int_overflow_excp &)
    {
      // Bignum overflow is a soundness diagnostic, not a recoverable
      // parse hiccup — re-throw so the top-level error path surfaces it
      // instead of letting the f-string silently render as "<e>" and
      // the surrounding assertion succeed for the wrong reason. Issue
      // #4642.
      throw;
    }
    catch (const std::exception &e)
    {
      log_warning("Error processing f-string part: {}", e.what());
      // Create error placeholder
      std::string error_str = "<e>";
      typet error_type =
        type_handler_.build_array(char_type(), error_str.size() + 1);
      std::vector<unsigned char> chars(error_str.begin(), error_str.end());
      chars.push_back('\0');
      parts.push_back(make_char_array_expr(chars, error_type));
      total_estimated_size += BigInt(error_str.size());
    }
  }

  // If only one part, return it directly
  if (parts.size() == 1)
    return parts[0];

  // Concatenate all parts
  exprt result = parts[0];
  for (size_t i = 1; i < parts.size(); ++i)
  {
    nlohmann::json empty_left, empty_right;
    result =
      handle_string_concatenation(result, parts[i], empty_left, empty_right);
  }

  return result;
}

exprt string_handler::handle_string_concatenation(
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &left,
  const nlohmann::json &right)
{
  return string_builder_->concatenate_strings(lhs, rhs, left, right);
}

exprt string_handler::handle_string_repetition(exprt &lhs, exprt &rhs)
{
  return string_builder_->handle_string_repetition(lhs, rhs);
}

bool string_handler::is_zero_length_array(const exprt &expr)
{
  if (expr.id() == "sideeffect")
    return false;

  if (!expr.type().is_array())
    return false;

  const auto &arr_type = to_array_type(expr.type());
  if (!arr_type.size().is_constant())
    return false;

  BigInt size = binary2integer(arr_type.size().value().as_string(), false);
  return size == 0;
}

std::string string_handler::extract_string_from_array_operands(
  const exprt &array_expr) const
{
  // constant_exprt char arrays with no operands store their string content
  // in the value attribute (e.g. type identifiers like `int`, `str`).
  // String literals built with build_string_literal() are also constant_exprt
  // but store chars as individual operands with an empty value attribute.
  if (
    array_expr.is_constant() && array_expr.operands().empty() &&
    array_expr.type().is_array() &&
    type_utils::is_char_integer(array_expr.type().subtype()))
    return to_constant_expr(array_expr).get_value().as_string();

  std::string result;
  for (const auto &op : array_expr.operands())
  {
    if (op.is_constant())
    {
      BigInt val = constant_int_value(op);
      if (val == 0)
        break;
      result += static_cast<char>(val.to_int64());
    }
  }
  return result;
}

void string_handler::ensure_string_array(exprt &expr)
{
  if (expr.type().is_pointer())
    return;

  if (!expr.type().is_array())
  {
    // Explicitly build the array and
    // ensure null-termination (size 2: char + \0)
    typet t = type_handler_.build_array(expr.type(), 2);
    exprt arr = gen_zero(t);
    arr.operands().at(0) = expr;
    expr = arr;
  }
}

exprt string_handler::handle_string_operations(
  const std::string &op,
  exprt &lhs,
  exprt &rhs,
  const nlohmann::json &left,
  const nlohmann::json &right,
  const nlohmann::json &element)
{
  if (op == "Mult")
    return handle_string_repetition(lhs, rhs);

  ensure_string_array(lhs);
  ensure_string_array(rhs);

  assert(lhs.type().is_array() || lhs.type().is_pointer());
  assert(rhs.type().is_array() || rhs.type().is_pointer());

  if (op == "Eq" || op == "NotEq" || type_utils::is_ordered_comparison(op))
    return compare_str_or_none(op, lhs, rhs, element);
  else if (op == "Add")
    return handle_string_concatenation(lhs, rhs, left, right);

  return nil_exprt();
}

/// `p == NULL` for a str operand held by a pointer that is NULL for None, as a
/// name assigned both None and a str is (#12780); nil for any other operand.
static expr2tc none_pointer_test(const exprt &operand)
{
  const typet &t = operand.type();
  if (
    !python_expr::is_void_pointer(t) &&
    !(t.is_pointer() && t.subtype().is_array()))
    return expr2tc();
  expr2tc p;
  migrate_expr(operand, p);
  return equality2tc(p, gen_zero(p->type));
}

/// `==` or `!=` where an operand may be None: None equals None only, and the
/// strings are compared through an empty stand-in so no read goes through NULL.
exprt string_handler::compare_str_or_none(
  const std::string &op,
  exprt &lhs,
  exprt &rhs,
  const nlohmann::json &element)
{
  expr2tc lhs_none = none_pointer_test(lhs);
  expr2tc rhs_none = none_pointer_test(rhs);
  if (
    (op != "Eq" && op != "NotEq") ||
    (is_nil_expr(lhs_none) && is_nil_expr(rhs_none)))
    return handle_string_comparison(op, lhs, rhs, element);

  const exprt empty = get_array_base_address(make_char_array_expr(
    {'\0', '\0'}, type_handler_.build_array(char_type(), 2)));
  auto stand_in = [&](exprt &operand, const expr2tc &is_none) {
    if (!is_nil_expr(is_none))
      operand = build_if(
        migrate_expr_back(is_none),
        build_typecast(empty, operand.type()),
        operand);
  };
  stand_in(lhs, lhs_none);
  stand_in(rhs, rhs_none);

  // Nil means the operands were rewritten to strcmp(a, b) and 0.
  const exprt folded = handle_string_comparison("Eq", lhs, rhs, element);
  expr2tc values2, lhs2, rhs2;
  if (folded.is_nil())
  {
    migrate_expr(lhs, lhs2);
    migrate_expr(rhs, rhs2);
    values2 = equality2tc(lhs2, rhs2);
  }
  else
    migrate_expr(folded, values2);

  // Equal when neither is None and the strings match, or when both are None.
  expr2tc same = values2;
  for (const expr2tc &is_none : {rhs_none, lhs_none})
    if (!is_nil_expr(is_none))
      same = and2tc(not2tc(is_none), same);
  if (!is_nil_expr(lhs_none) && !is_nil_expr(rhs_none))
    same = or2tc(and2tc(lhs_none, rhs_none), same);
  return migrate_expr_back(op == "Eq" ? same : not2tc(same));
}

exprt string_handler::get_array_base_address(const exprt &arr)
{
  if (arr.type().is_pointer())
    return arr;
  // `c ? "a" : "b"` addresses the chosen array, not an element of the choice,
  // which the solver cannot take the address of (#8784).
  if (arr.id() == "if")
    return build_if(
      arr.op0(),
      get_array_base_address(arr.op1()),
      get_array_base_address(arr.op2()));
  // arr is non-pointer (array) here; index2t source ok, address_of of a
  // non-constant/non-address_of expr is a valid address_of2t source.
  exprt index = build_index(arr, from_integer(0, index_type()));
  return build_address_of(index);
}

exprt string_handler::handle_string_concatenation_with_promotion(
  exprt &lhs,
  exprt &rhs,
  const nlohmann::json &left,
  const nlohmann::json &right)
{
  if (lhs.type().is_array() && !rhs.type().is_array())
  {
    // LHS is array, RHS is single char - promote RHS to string array
    const type2tc rhs_probe = python_expr::scalar_probe_type(rhs.type());
    if (is_signedbv_type(rhs_probe) || is_unsignedbv_type(rhs_probe))
    {
      typet string_type = type_handler_.build_array(char_type(), 2);
      exprt str_array = gen_zero(string_type);
      str_array.operands().at(0) = rhs;
      str_array.operands().at(1) = gen_zero(char_type()); // null terminator
      rhs = str_array;
    }
  }
  else if (!lhs.type().is_array() && rhs.type().is_array())
  {
    // RHS is array, LHS is single char - promote LHS to string array
    const type2tc lhs_probe = python_expr::scalar_probe_type(lhs.type());
    if (is_signedbv_type(lhs_probe) || is_unsignedbv_type(lhs_probe))
    {
      // Extract index/dereference to avoid nested dereferences
      exprt lhs_value = lhs;
      if (lhs.is_index())
      {
        symbolt &temp = converter_.create_tmp_symbol(
          nlohmann::json(), "$char_temp$", lhs.type(), gen_zero(lhs.type()));
        code_assignt assign(build_symbol(temp), lhs);
        converter_.add_instruction(assign);
        lhs_value = build_symbol(temp);
      }

      typet string_type = type_handler_.build_array(char_type(), 2);
      exprt str_array = gen_zero(string_type);
      str_array.operands().at(0) = lhs_value;
      str_array.operands().at(1) = gen_zero(char_type()); // null terminator
      lhs = str_array;
    }
  }

  return handle_string_concatenation(lhs, rhs, left, right);
}

exprt string_handler::ensure_null_terminated_string(exprt &e)
{
  return string_builder_->ensure_null_terminated_string(e);
}

exprt string_handler::handle_string_comparison(
  const std::string &op,
  exprt &lhs,
  exprt &rhs,
  const nlohmann::json &element)
{
  return converter_.handle_string_comparison(op, lhs, rhs, element);
}

exprt string_handler::handle_string_membership(
  exprt &lhs,
  exprt &rhs,
  const nlohmann::json &element)
{
  bool lhs_is_char_value = false;

  // Get the width of char type from config
  std::size_t char_width = config.ansi_c.char_width;

  // Check if lhs is a symbol holding a character value
  if (lhs.is_symbol())
  {
    const symbolt *sym = find_cached_symbol(lhs.get_string("identifier"));
    if (sym)
    {
      const typet &value_type = sym->get_value().type();
      if (
        is_bv_type(python_expr::scalar_probe_type(value_type)) &&
        bv_width(value_type) == char_width)
      {
        lhs_is_char_value = true;
      }
    }
  }

  // Use strchr for single character membership testing
  if (lhs_is_char_value)
  {
    symbolt *strchr_symbol = find_cached_c_function_symbol("c:@F@strchr");
    if (!strchr_symbol)
    {
      // Create strchr symbol if it doesn't exist
      symbolt new_symbol;
      new_symbol.name = "strchr";
      new_symbol.id = "c:@F@strchr";
      new_symbol.mode = "C";
      new_symbol.is_extern = true;

      const type2tc char_ptr = pointer_type2tc(char_type2());
      new_symbol.set_type(function_type2(char_ptr, {char_ptr, int_type2()}));

      symbol_table_.add(new_symbol);
      strchr_symbol = find_cached_c_function_symbol("c:@F@strchr");
    }

    exprt rhs_str = ensure_null_terminated_string(rhs);
    exprt rhs_addr = get_array_base_address(rhs_str);

    // lhs contains the character value (as void*), cast directly to int
    exprt char_as_int = build_typecast(lhs, int_type());

    // Call strchr(string, character)
    exprt strchr_call = build_call_expr(
      *strchr_symbol, gen_pointer_type(char_type()), {rhs_addr, char_as_int});
    strchr_call.location() = converter_.get_location_from_decl(element);

    // Check if result != NULL (character found). Both operands are synthetic
    // char* values (the strchr() result and a null constant), so build the
    // comparison in IREP2 (V.3).
    constant_exprt null_ptr(gen_pointer_type(char_type()));
    null_ptr.set_value("NULL");

    // V.3: build `strchr(...) != NULL` in IREP2 via the shared build_notequal
    // helper (#5576). The migrate round-trip drops the call operand's location,
    // so re-attach it.
    exprt not_equal = build_notequal(strchr_call, null_ptr);
    not_equal.op0().location() = strchr_call.location();
    return not_equal;
  }

  // Use strstr for substring membership testing
  exprt lhs_str = ensure_null_terminated_string(lhs);
  exprt rhs_str = ensure_null_terminated_string(rhs);

  // Obtain the actual array expression (handle both constants and symbols)
  auto get_array_expr = [this](const exprt &e) -> const exprt * {
    if (e.is_constant() && e.type().is_array())
      return &e;
    if (e.is_symbol())
    {
      const symbolt *sym = find_cached_symbol(e.identifier().as_string());
      if (
        sym && sym->get_value().is_constant() &&
        sym->get_value().type().is_array())
        return &sym->get_value();
    }
    return nullptr;
  };

  const exprt *needle_array = get_array_expr(lhs_str);
  const exprt *haystack_array = get_array_expr(rhs_str);
  auto try_extract_constant_chars_from_ast =
    [this](const nlohmann::json *node) -> std::optional<std::vector<BigInt>> {
    if (node == nullptr)
      return std::nullopt;
    std::string text;
    if (!extract_constant_string(*node, converter_, text))
      return std::nullopt;

    std::vector<BigInt> values;
    values.reserve(text.size());
    for (unsigned char ch : text)
      values.emplace_back(ch);
    return values;
  };

  const nlohmann::json *lhs_node = nullptr;
  const nlohmann::json *rhs_node = nullptr;
  if (
    element.contains("_type") && element["_type"] == "Compare" &&
    element.contains("left") && element.contains("comparators") &&
    element["comparators"].is_array() && !element["comparators"].empty())
  {
    lhs_node = &element["left"];
    rhs_node = &element["comparators"][0];
  }

  const auto contains_embedded_null =
    [](const exprt *array_expr) -> std::optional<bool> {
    if (array_expr == nullptr || !array_expr->type().is_array())
      return std::nullopt;

    const exprt::operandst &ops = array_expr->operands();
    if (ops.empty())
      return false;

    for (size_t i = 0; i + 1 < ops.size(); ++i)
    {
      if (!ops[i].is_constant())
        return std::nullopt;

      BigInt val = constant_int_value(ops[i]);
      if (val == 0)
        return true;
    }
    return false;
  };

  // Fully precise constant path (Python semantics, including embedded '\0').
  std::optional<std::vector<BigInt>> needle_values =
    extract_constant_char_values(needle_array);
  if (!needle_values.has_value())
    needle_values = try_extract_constant_chars_from_ast(lhs_node);

  std::optional<std::vector<BigInt>> haystack_values =
    extract_constant_char_values(haystack_array);
  if (!haystack_values.has_value())
    haystack_values = try_extract_constant_chars_from_ast(rhs_node);

  if (needle_values.has_value() && haystack_values.has_value())
  {
    // V.3: concrete-fold membership result built in IREP2.
    return migrate_expr_back(
      contains_subsequence(*haystack_values, *needle_values)
        ? gen_true_expr()
        : gen_false_expr());
  }

  // C strstr() is not null-aware for embedded '\0'. When one operand is
  // symbolic and the other is known to include embedded nulls, avoid an
  // unsound deterministic result.
  const std::optional<bool> needle_has_embedded_null =
    contains_embedded_null(needle_array);
  const std::optional<bool> haystack_has_embedded_null =
    contains_embedded_null(haystack_array);

  // If the needle is known and haystack is symbolic-but-bounded array,
  // try an explicit bounded membership formula before falling back to nondet.
  if (haystack_array == nullptr && needle_values.has_value())
  {
    if (
      std::optional<exprt> symbolic_membership =
        build_symbolic_membership_from_array(rhs_str, *needle_values))
    {
      symbolic_membership->location() =
        converter_.get_location_from_decl(element);
      return *symbolic_membership;
    }
  }

  if (
    (needle_array == nullptr && haystack_has_embedded_null == true) ||
    (haystack_array == nullptr && needle_has_embedded_null == true))
  {
    side_effect_expr_nondett nondet_contains(bool_type());
    nondet_contains.location() = converter_.get_location_from_decl(element);
    return nondet_contains;
  }

  // Get base addresses for C string functions
  exprt lhs_addr = get_array_base_address(lhs_str);
  exprt rhs_addr = get_array_base_address(rhs_str);

  // Find strstr symbol - returns pointer to first occurrence or NULL
  symbolt *strstr_symbol = find_cached_c_function_symbol("c:@F@strstr");
  if (!strstr_symbol)
    throw std::runtime_error("strstr function not found for 'in' operator");

  // Call strstr(haystack, needle) - in Python "needle in haystack"
  // haystack is rhs, needle is lhs
  exprt strstr_call = build_call_expr(
    *strstr_symbol, gen_pointer_type(char_type()), {rhs_addr, lhs_addr});
  strstr_call.location() = converter_.get_location_from_decl(element);

  // Check if result != NULL (substring found). Both operands are synthetic
  // char* values (the strstr() result and a null constant), so build the
  // comparison in IREP2 (V.3).
  constant_exprt null_ptr(gen_pointer_type(char_type()));
  null_ptr.set_value("NULL");

  // V.3: build `strstr(...) != NULL` in IREP2 via the shared build_notequal
  // helper (#5576, mirrors the strchr membership path above). The migrate
  // round-trip drops the call operand's location, so re-attach it.
  exprt not_equal = build_notequal(strstr_call, null_ptr);
  not_equal.op0().location() = strstr_call.location();
  return not_equal;
}

std::string
string_handler::ensure_string_function_symbol(const std::string &function_name)
{
  symbol_id func_id;
  func_id.set_prefix("c:");
  func_id.set_function(function_name);

  std::string func_symbol_id = func_id.to_string();

  // The operational-model library is linked before conversion runs, so a
  // registered model already has its body in the symbol table here. A missing
  // symbol therefore means the model is absent from the goto allowlist; fail
  // loudly rather than fabricate a body-less declaration that symex would
  // silently treat as an unconstrained nondet value. Models defined under
  // src/c2goto/library/python/ register automatically via
  // scripts/gen_python_c_models.py; external dependencies are listed in
  // python_c_extern_deps in src/c2goto/cprover_library.cpp.
  if (find_cached_symbol(func_symbol_id) == nullptr)
    throw std::runtime_error(
      "Python operational model '" + function_name +
      "' is dispatched but not registered (no body in the symbol table). "
      "Define it under src/c2goto/library/python/ or add it to "
      "python_c_extern_deps in src/c2goto/cprover_library.cpp.");

  return func_symbol_id;
}

symbolt *string_handler::find_cached_symbol(const std::string &symbol_id)
{
  auto cache_it = symbol_cache_.find(symbol_id);
  if (cache_it != symbol_cache_.end())
    return cache_it->second;

  symbolt *symbol = symbol_table_.find_symbol(symbol_id);
  if (symbol != nullptr)
    symbol_cache_.emplace(symbol_id, symbol);

  return symbol;
}

// A symbol's value is its last static assignment, which is the value a read
// sees only when the name is bound once and is not a parameter.
const symbolt *
string_handler::find_foldable_symbol(const std::string &symbol_id)
{
  const symbolt *symbol = find_cached_symbol(symbol_id);
  if (symbol == nullptr || symbol->get_value().is_nil())
    return nullptr;
  const std::string name = symbol->name.as_string();
  const std::string &function = converter_.get_current_func_name();
  const nlohmann::json &ast = converter_.get_ast_json();
  if (json_utils::has_multiple_assignments_in_scope(name, function, ast))
    return nullptr;
  const nlohmann::json decl = json_utils::find_var_decl(name, function, ast);
  return decl.value("_type", "") == "arg" ? nullptr : symbol;
}

symbolt *
string_handler::find_cached_c_function_symbol(const std::string &symbol_id)
{
  return find_cached_symbol(symbol_id);
}

static bool fold_constant_string(
  const nlohmann::json &node,
  python_converter &converter,
  std::string &out,
  unsigned depth);

// Python str.replace(old, new, count): replace up to `count` non-overlapping
// occurrences of `old` with `new`, scanning left to right; a negative `count`
// replaces every occurrence. Returns false for an empty `old` (Python inserts
// `new` between every character), so the caller defers to the runtime model
// (which still under-approximates split — see #5096).
static bool python_str_replace(
  const std::string &subject,
  const std::string &old_sub,
  const std::string &new_sub,
  long long count,
  std::string &out)
{
  if (old_sub.empty())
    return false;

  out.clear();
  std::size_t pos = 0;
  for (long long done = 0; count < 0 || done < count; ++done)
  {
    std::size_t hit = subject.find(old_sub, pos);
    if (hit == std::string::npos)
      break;
    out.append(subject, pos, hit - pos);
    out += new_sub;
    pos = hit + old_sub.size();
  }
  out.append(subject, pos, std::string::npos);
  return true;
}

// Resolve a join() iterable, following a single Name binding, to a literal
// list/tuple.
static bool resolve_join_iterable(
  const nlohmann::json &arg,
  python_converter &converter,
  nlohmann::json &seq)
{
  seq = arg;
  if (seq.contains("_type") && seq["_type"] == "Name" && seq.contains("id"))
  {
    const std::string id = seq["id"].get<std::string>();
    if (list_var_may_change(id, converter))
      return false;
    nlohmann::json decl = json_utils::get_var_value(
      id, converter.get_current_func_name(), converter.get_ast_json());
    if (decl.empty() || !decl.contains("value"))
      return false;
    seq = decl["value"];
  }
  return seq.contains("_type") &&
         (seq["_type"] == "List" || seq["_type"] == "Tuple") &&
         seq.contains("elts");
}

static bool is_runtime_list_iterable(const nlohmann::json &arg)
{
  const std::string type = arg.value("_type", "");
  if (type == "Name" || type == "BinOp")
    return true;
  if (type != "Call" || !arg.contains("func"))
    return false;
  const auto &func = arg["func"];
  if (func.value("_type", "") == "Name")
  {
    const std::string name = func.value("id", "");
    return name == "reversed" || name == "sorted" || name == "list";
  }
  return func.value("_type", "") == "Attribute" &&
         func.value("attr", "") == "split";
}

// Fold a constant string-valued method call: `sep.join([...])` over a literal
// list/tuple of constant strings, or `subject.replace(old, new[, count])`.
// Only positional, constant-foldable arguments are handled; anything else
// returns false so the caller falls back to the runtime string model (which
// still under-approximates split — see #5096).
static bool fold_string_method_call(
  const nlohmann::json &node,
  python_converter &converter,
  std::string &out,
  unsigned depth)
{
  const auto &func = node["func"];
  if (
    !func.contains("_type") || func["_type"] != "Attribute" ||
    !func.contains("attr") || !func.contains("value"))
    return false;

  // Keyword arguments are not folded.
  if (node.contains("keywords") && !node["keywords"].empty())
    return false;

  const std::string method = func["attr"].get<std::string>();
  const nlohmann::json &args = node["args"];

  if (method == "join")
  {
    std::string sep;
    if (
      args.size() != 1 ||
      !fold_constant_string(func["value"], converter, sep, depth + 1))
      return false;

    nlohmann::json seq;
    if (!resolve_join_iterable(args[0], converter, seq))
      return false;

    out.clear();
    bool first = true;
    for (const auto &elt : seq["elts"])
    {
      std::string piece;
      if (!fold_constant_string(elt, converter, piece, depth + 1))
        return false;
      if (!first)
        out += sep;
      out += piece;
      first = false;
    }
    return true;
  }

  if (method == "replace")
  {
    std::string subject, old_sub, new_sub;
    if (
      args.size() < 2 || args.size() > 3 ||
      !fold_constant_string(func["value"], converter, subject, depth + 1) ||
      !fold_constant_string(args[0], converter, old_sub, depth + 1) ||
      !fold_constant_string(args[1], converter, new_sub, depth + 1))
      return false;

    long long count = -1;
    if (
      args.size() == 3 && !json_utils::extract_constant_integer(
                            args[2],
                            converter.get_current_func_name(),
                            converter.get_ast_json(),
                            count))
      return false;

    return python_str_replace(subject, old_sub, new_sub, count, out);
  }

  return false;
}

// Recursively fold an AST node into a constant string: a string literal, a Name
// bound to such a value, a Python "+" concatenation, a "*" repetition, or a
// constant-foldable join()/replace() method call. Any non-constant operand
// yields false, so callers fall back to the runtime string model. `depth`
// bounds the recursion against degenerate ASTs.
static bool fold_constant_string(
  const nlohmann::json &node,
  python_converter &converter,
  std::string &out,
  unsigned depth)
{
  if (depth > 64 || !node.contains("_type"))
    return false;

  const auto &type = node["_type"];

  // String literal.
  if (type == "Constant" && node.contains("value") && node["value"].is_string())
  {
    out = node["value"].get<std::string>();
    return true;
  }

  // Name reference: resolve its declaration and fold the bound value.
  // Reassigned names are not foldable:
  // get_var_value returns the first binding, so defer to the runtime string
  // model.
  if (type == "Name" && node.contains("id"))
  {
    const std::string id = node["id"].get<std::string>();
    const std::string &func = converter.get_current_func_name();
    const nlohmann::json &ast = converter.get_ast_json();
    if (json_utils::has_multiple_assignments_in_scope(id, func, ast))
      return false;

    nlohmann::json decl = json_utils::get_var_value(id, func, ast);
    if (!decl.empty() && decl.contains("value"))
      return fold_constant_string(decl["value"], converter, out, depth + 1);
    return false;
  }

  // String concatenation: "a" + "b".
  if (
    type == "BinOp" && node.contains("op") && node["op"].contains("_type") &&
    node["op"]["_type"] == "Add" && node.contains("left") &&
    node.contains("right"))
  {
    std::string lhs, rhs;
    if (
      fold_constant_string(node["left"], converter, lhs, depth + 1) &&
      fold_constant_string(node["right"], converter, rhs, depth + 1))
    {
      out = lhs + rhs;
      return true;
    }
  }

  // String repetition: "ab" * n  or  n * "ab".
  if (
    type == "BinOp" && node.contains("op") && node["op"].contains("_type") &&
    node["op"]["_type"] == "Mult" && node.contains("left") &&
    node.contains("right"))
  {
    auto fold_repeat = [&](
                         const nlohmann::json &str_node,
                         const nlohmann::json &count_node) -> bool {
      std::string s;
      long long n = 0;
      if (
        !fold_constant_string(str_node, converter, s, depth + 1) ||
        !json_utils::extract_constant_integer(
          count_node,
          converter.get_current_func_name(),
          converter.get_ast_json(),
          n))
        return false;
      if (n <= 0)
      {
        out.clear();
        return true;
      }
      // Bound the materialized string so a large factor cannot exhaust memory;
      // beyond the cap, defer to the runtime model.
      constexpr unsigned long long max_len = 1ull << 16;
      if (
        static_cast<unsigned long long>(s.size()) *
          static_cast<unsigned long long>(n) >
        max_len)
        return false;
      out.clear();
      out.reserve(s.size() * static_cast<std::size_t>(n));
      for (long long i = 0; i < n; ++i)
        out += s;
      return true;
    };
    if (
      fold_repeat(node["left"], node["right"]) ||
      fold_repeat(node["right"], node["left"]))
      return true;
  }

  // Constant-foldable string method call: join()/replace().
  if (
    type == "Call" && node.contains("func") && node.contains("args") &&
    node["args"].is_array())
    return fold_string_method_call(node, converter, out, depth);

  return false;
}

bool string_handler::extract_constant_string(
  const nlohmann::json &node,
  python_converter &converter,
  std::string &out)
{
  return fold_constant_string(node, converter, out, 0);
}

exprt string_handler::handle_string_to_int(
  const exprt &string_obj,
  const exprt &base_arg,
  const locationt &location)
{
  // Ensure we have a null-terminated string
  exprt string_copy = string_obj;
  exprt str_expr = ensure_null_terminated_string(string_copy);

  // Get base address of the string
  exprt str_addr = get_array_base_address(str_expr);

  // Determine the base value (default is 10)
  exprt base_expr = base_arg;
  if (base_expr.is_nil())
  {
    // Default base is 10
    base_expr = from_integer(10, int_type());
  }
  else if (!is_bv_type(python_expr::scalar_probe_type(base_expr.type())))
  {
    // Cast base to int if needed
    base_expr = build_typecast(base_expr, int_type());
  }

  // Find the __python_int function symbol
  symbolt *int_symbol = find_cached_c_function_symbol("c:@F@__python_int");
  if (!int_symbol)
  {
    throw std::runtime_error("__python_int function not found in symbol table");
  }

  // int() of an invalid literal raises a catchable ValueError (#8705), as
  // float() does; the model's own assertion stays for unguarded callers.
  if (
    const symbolt *is_int =
      find_cached_c_function_symbol("c:@F@__python_str_is_int"))
  {
    exprt valid = build_call_expr(*is_int, bool_type(), {str_addr, base_expr});
    valid.location() = location;
    codet throw_code("expression");
    throw_code.operands().push_back(
      converter_.get_exception_handler().gen_exception_raise(
        "ValueError", "invalid literal for int()"));
    code_ifthenelset guard;
    guard.cond() = not_exprt(valid);
    guard.then_case() = throw_code;
    guard.location() = location;
    guard.location().property("skipped");
    converter_.add_instruction(guard);
  }

  // Call __python_int(str, base). The result is a 64-bit Python int (matching
  // the model's `long long` return); a 32-bit result type here would make the
  // assigned-to variable 32-bit and truncate a string pointer rebound through
  // it, e.g. `a, b = s.split('-'); a = int(a)` (#5159).
  exprt int_call = build_call_expr(
    *int_symbol,
    long_long_int_type(),
    {str_addr,
     base_expr,
     gen_boolean(!config.options.get_bool_option("int-encoding"))});
  int_call.location() = location;

  return int_call;
}

exprt string_handler::handle_string_to_int_base10(
  const exprt &string_obj,
  const locationt &location)
{
  // Convenience wrapper for base 10 conversion
  return handle_string_to_int(string_obj, nil_exprt(), location);
}

exprt string_handler::handle_int_conversion(
  const exprt &arg,
  const locationt &location)
{
  // Handle int() with different argument types

  // If argument is already an integer type, return as is
  const type2tc arg_probe = python_expr::scalar_probe_type(arg.type());
  if (is_signedbv_type(arg_probe) || is_unsignedbv_type(arg_probe))
  {
    return arg;
  }

  // If argument is a float, truncate to integer
  if (is_floatbv_type(arg_probe))
  {
    return build_typecast(arg, long_long_int_type());
  }

  // If argument is a boolean, convert to 0 or 1
  if (is_bool_type(arg_probe))
  {
    exprt result("if", int_type());
    result.copy_to_operands(arg);
    result.copy_to_operands(from_integer(1, int_type()));
    result.copy_to_operands(from_integer(0, int_type()));
    return result;
  }

  // If argument is a string or char array, use string conversion
  if (
    arg.type().is_array() && type_utils::is_char_integer(arg.type().subtype()))
  {
    return handle_string_to_int_base10(arg, location);
  }

  // A str pointer: char*, or the char(*)[N] of an Optional[str]
  if (arg.type().is_pointer() && type_utils::is_string_type(arg.type()))
    return handle_string_to_int(
      build_typecast(arg, pointer_typet(char_type())), nil_exprt(), location);

  if (type_handler_.is_tagged_scalar_type(arg.type()))
    return converter_.dynamic_type_handler_.build_numeric_conversion(
      arg, long_long_int_type(), location);

  // For other types, attempt a typecast
  return build_typecast(arg, int_type());
}

exprt string_handler::handle_int_conversion_with_base(
  const exprt &arg,
  const exprt &base,
  const locationt &location)
{
  // int() with explicit base only works with strings
  if (!arg.type().is_array() && !arg.type().is_pointer())
  {
    throw std::runtime_error("int() with base argument requires string input");
  }

  // Ensure base is an integer
  exprt base_expr = base;
  if (!is_bv_type(python_expr::scalar_probe_type(base_expr.type())))
  {
    base_expr = build_typecast(base_expr, int_type());
  }

  return handle_string_to_int(arg, base_expr, location);
}

exprt string_handler::handle_string_to_float(
  const exprt &string_obj,
  const locationt &location)
{
  // Ensure we have a null-terminated string and take its base address.
  exprt string_copy = string_obj;
  exprt str_expr = ensure_null_terminated_string(string_copy);
  exprt str_addr = get_array_base_address(str_expr);

  symbolt *float_symbol =
    find_cached_c_function_symbol("c:@F@__python_str_to_float");
  if (!float_symbol)
    throw std::runtime_error(
      "__python_str_to_float function not found in symbol table");

  // Call __python_str_to_float(str)
  exprt float_call = build_call_expr(*float_symbol, double_type(), {str_addr});
  float_call.location() = location;

  return float_call;
}

exprt string_handler::handle_string_is_float(
  const exprt &string_obj,
  const locationt &location)
{
  exprt string_copy = string_obj;
  exprt str_expr = ensure_null_terminated_string(string_copy);
  exprt str_addr = get_array_base_address(str_expr);

  symbolt *check_symbol =
    find_cached_c_function_symbol("c:@F@__python_str_is_float");
  if (!check_symbol)
    throw std::runtime_error(
      "__python_str_is_float function not found in symbol table");

  // Call __python_str_is_float(str)
  exprt check_call = build_call_expr(*check_symbol, bool_type(), {str_addr});
  check_call.location() = location;

  return check_call;
}

exprt string_handler::handle_chr_conversion(
  const exprt &codepoint_arg,
  const locationt &location)
{
  // Ensure the argument is an integer type
  exprt codepoint_expr = codepoint_arg;

  // If not already an integer, try to convert it
  const type2tc probe = python_expr::scalar_probe_type(codepoint_expr.type());
  if (!is_signedbv_type(probe) && !is_unsignedbv_type(probe))
  {
    // If it's a float, truncate to integer
    if (is_floatbv_type(probe))
      codepoint_expr = build_typecast(codepoint_expr, int_type());
    // If it's a boolean, convert to 0 or 1
    else if (is_bool_type(probe))
    {
      exprt result("if", int_type());
      result.copy_to_operands(codepoint_expr);
      result.copy_to_operands(from_integer(1, int_type()));
      result.copy_to_operands(from_integer(0, int_type()));
      codepoint_expr = result;
    }
    else
      throw std::runtime_error("chr() argument must be an integer");
  }

  // Cast to int type if it's a different integer width
  if (type_utils::scalar_kind(codepoint_expr.type()) != int_type2())
    codepoint_expr = build_typecast(codepoint_expr, int_type());

  // Find the __python_chr function symbol
  symbolt *chr_symbol = find_cached_c_function_symbol("c:@F@__python_chr");
  if (!chr_symbol)
    throw std::runtime_error("__python_chr function not found in symbol table");

  // Call __python_chr(codepoint)
  exprt chr_call =
    build_call_expr(*chr_symbol, pointer_typet(char_type()), {codepoint_expr});
  chr_call.location() = location;

  return chr_call;
}

exprt string_handler::handle_ord_conversion(
  const exprt &string_obj,
  const locationt &location)
{
  // Take the base address of the (null-terminated) string.
  exprt string_copy = string_obj;
  exprt str_expr = ensure_null_terminated_string(string_copy);
  exprt str_addr = get_array_base_address(str_expr);

  symbolt *ord_symbol = find_cached_c_function_symbol("c:@F@__python_ord");
  if (!ord_symbol)
    throw std::runtime_error("__python_ord function not found in symbol table");

  exprt ord_call =
    build_call_expr(*ord_symbol, long_long_int_type(), {str_addr});
  ord_call.location() = location;
  return ord_call;
}

// Whether @p value is a call to the builtin chr(), which returns one code point
// or raises, whatever bytes hold it (#7552). `*` counts a star import, which
// may rebind chr.
static bool
is_builtin_chr_call(const nlohmann::json &ast, const nlohmann::json &value)
{
  return value.value("_type", "") == "Call" &&
         value["func"].value("_type", "") == "Name" &&
         value["func"].value("id", "") == "chr" &&
         json_utils::count_name_bindings(ast, "chr") == 0 &&
         json_utils::count_name_bindings(ast, "*") == 0;
}

exprt string_handler::try_handle_len_string_fast_path(
  const nlohmann::json &call_json,
  const exprt &arg_expr)
{
  if (
    !call_json.contains("args") || !call_json["args"].is_array() ||
    call_json["args"].empty())
  {
    return nil_exprt();
  }

  const nlohmann::json &arg_json = call_json["args"][0];
  const std::string current_scope_id = converter_.get_current_func_name();
  if (len_cache_scope_id_ != current_scope_id)
  {
    // Explicit invalidation when scope changes.
    assignment_count_cache_.clear();
    assignment_has_augassign_cache_.clear();
    var_value_cache_.clear();
    len_cache_scope_id_ = current_scope_id;
  }

  if (
    exprt fast = try_len_fast_path_from_constant_arg(arg_json, arg_expr);
    !fast.is_nil())
    return fast;

  if (exprt fast = try_len_fast_path_from_name_arg(arg_json); !fast.is_nil())
    return fast;

  if (arg_expr.is_symbol())
  {
    symbolt *arg_symbol = converter_.find_symbol(
      to_symbol_expr(arg_expr).get_identifier().as_string());
    if (
      arg_symbol && arg_symbol->get_value().is_not_nil() &&
      arg_symbol->get_value().type().is_array() &&
      arg_symbol->get_value().is_constant())
    {
      const array_typet &arr_type =
        to_array_type(arg_symbol->get_value().type());
      if (
        type_utils::is_char_type(arr_type.subtype()) &&
        arr_type.size().is_constant())
      {
        BigInt sz;
        if (!to_integer(arr_type.size(), sz) && sz > 0)
          return from_integer(sz - 1, size_type());
      }
    }
  }

  if (exprt length = recorded_length(arg_json, arg_expr); !length.is_nil())
    return length;

  return type_or_parameter_length(call_json, arg_expr);
}

/// The length a char array's type gives @p arg_expr or, for a str parameter or
/// any char pointer of a program with non-ASCII text, its code points counted
/// at run time rather than the UTF-8 bytes strlen counts (#7552, #11690); nil
/// otherwise. A parameter's binding is not in the body, so the folds above
/// never apply to it.
exprt string_handler::type_or_parameter_length(
  const nlohmann::json &call_json,
  const exprt &arg_expr)
{
  if (exprt length = char_array_type_length(arg_expr); !length.is_nil())
    return length;
  // A folded `chr(233) + "a"` is an array whose type does not give the length.
  if (
    arg_expr.type().is_array() &&
    type_utils::is_char_integer(arg_expr.type().subtype()) &&
    converter_.has_non_ascii_str_literal())
  {
    exprt call = codepoint_length(get_array_base_address(arg_expr));
    call.location() = converter_.get_location_from_decl(call_json);
    return call;
  }
  if (
    arg_expr.is_code() || !arg_expr.type().is_pointer() ||
    !type_utils::is_char_storage(arg_expr.type().subtype()))
    return nil_exprt();
  const symbolt *param =
    arg_expr.is_symbol()
      ? converter_.find_symbol(
          to_symbol_expr(arg_expr).get_identifier().as_string())
      : nullptr;
  if (is_builtin_chr_call(converter_.get_ast_json(), call_json["args"][0]))
  {
    // Counting bytes gives 0 for chr(0) and 2 to 4 above 0x7F. The call is
    // still evaluated, for its range check.
    if (converter_.in_type_probe())
      return from_integer(1, size_type());
    if (converter_.can_emit_operand_statement())
    {
      converter_.hoist_side_effecting_operand(
        arg_expr, call_json["args"][0], "$chr_len$");
      return from_integer(1, size_type());
    }
  }
  if (
    !converter_.has_non_ascii_str_literal() && (!param || !param->is_parameter))
    return nil_exprt();
  exprt call = codepoint_length(arg_expr);
  call.location() = converter_.get_location_from_decl(call_json);
  return call;
}

exprt string_handler::codepoint_length(const exprt &str)
{
  symbolt *count_symbol =
    find_cached_c_function_symbol("c:@F@__python_str_codepoint_len");
  if (!count_symbol)
    throw std::runtime_error(
      "__python_str_codepoint_len function not found in symbol table");
  return build_call_expr(*count_symbol, size_type(), {str});
}

/// The length symbol recorded for the string @p arg_expr names, or nil. The
/// name-to-length map is filled in conversion order, not along paths, so it
/// only holds for a name bound once (#9955).
exprt string_handler::recorded_length(
  const nlohmann::json &arg_json,
  const exprt &arg_expr)
{
  // The symbol counts bytes, so it is the length only while a str index does.
  if (
    converter_.has_non_ascii_str_literal() || !arg_expr.is_symbol() ||
    arg_json.value("_type", "") != "Name" ||
    !is_single_binding(arg_json["id"].get<std::string>()))
    return nil_exprt();
  const auto &len_map = converter_.input_str_to_len_sym_;
  auto it = len_map.find(to_symbol_expr(arg_expr).get_identifier().as_string());
  if (it == len_map.end())
    return nil_exprt();
  const symbolt *len_sym = converter_.find_symbol(it->second);
  return len_sym ? build_typecast(build_symbol(*len_sym), size_type())
                 : nil_exprt();
}

// The length a char array's type gives @p arg_expr, or nil. An element of a
// numpy string array is NUL-padded to the array's width, so only strlen
// knows its length.
exprt string_handler::char_array_type_length(const exprt &arg_expr) const
{
  if (arg_expr.id() == "index" && arg_expr.op0().type().is_array())
    return nil_exprt();
  typet actual_type = arg_expr.type();
  if (actual_type.is_pointer())
    actual_type = actual_type.subtype();
  if (actual_type.id() == "symbol")
    actual_type = converter_.ns.follow(actual_type);
  if (actual_type.id() != "array")
    return nil_exprt();
  const array_typet &arr_type = to_array_type(actual_type);
  BigInt sz;
  if (
    type_utils::is_char_type(arr_type.subtype()) &&
    arr_type.size().is_constant() && !to_integer(arr_type.size(), sz) && sz > 0)
    return from_integer(sz - 1, size_type());
  return nil_exprt();
}

exprt string_handler::try_len_fast_path_from_constant_arg(
  const nlohmann::json &arg_json,
  const exprt &arg_expr)
{
  const std::string arg_type =
    (arg_json.contains("_type") && arg_json["_type"].is_string())
      ? arg_json["_type"].get<std::string>()
      : "";
  if (
    arg_type == "Constant" && arg_json.contains("value") &&
    arg_json["value"].is_string())
  {
    const std::string text = arg_json["value"].get<std::string>();
    return from_integer(BigInt(utf8_codepoint_count(text)), size_type());
  }
  if (
    arg_expr.is_constant() && arg_expr.type().is_array() &&
    type_utils::is_char_integer(arg_expr.type().subtype()))
  {
    if (auto len = constant_codepoint_len(arg_expr))
      return from_integer(*len, size_type());
  }
  return nil_exprt();
}

/// Whether @p var_name is bound exactly once in the current scope, by a plain
/// assignment, and by no function in it, so a value recorded at that binding
/// holds on every path.
bool string_handler::is_single_binding(const std::string &var_name)
{
  const std::string current_scope_id = converter_.get_current_func_name();
  const std::string cache_key = current_scope_id + "::" + var_name;
  int assign_count = 0;
  bool has_augassign = false;

  auto assign_count_it = assignment_count_cache_.find(cache_key);
  auto has_augassign_it = assignment_has_augassign_cache_.find(cache_key);
  if (
    assign_count_it != assignment_count_cache_.end() &&
    has_augassign_it != assignment_has_augassign_cache_.end())
  {
    assign_count = assign_count_it->second;
    has_augassign = has_augassign_it->second;
  }
  else
  {
    const nlohmann::json &ast = converter_.get_ast_json();
    if (current_scope_id.empty())
    {
      assign_count =
        count_name_assignments_in_node(ast["body"], var_name, has_augassign) +
        json_utils::rebinds_outer(ast["body"], var_name);
    }
    else
    {
      std::vector<std::string> function_path =
        json_utils::split_function_path(current_scope_id);
      nlohmann::json func_node =
        json_utils::find_function_by_path(ast, function_path);
      if (!func_node.empty() && func_node.contains("body"))
      {
        assign_count = count_name_assignments_in_node(
                         func_node["body"], var_name, has_augassign) +
                       json_utils::rebinds_outer(func_node["body"], var_name);
      }
    }

    assignment_count_cache_[cache_key] = assign_count;
    assignment_has_augassign_cache_[cache_key] = has_augassign;
  }

  return assign_count == 1 && !has_augassign;
}

// Whether @p value is `f"{k:c}"` for a code point k: one character, which may
// be a NUL that strlen does not count (#12784).
static bool is_char_fstring(const nlohmann::json &value)
{
  const auto field = [](const nlohmann::json &node, const char *key) {
    return node.is_object() && node.contains(key) ? node[key]
                                                  : nlohmann::json();
  };
  const nlohmann::json parts = field(value, "values");
  if (field(value, "_type") != "JoinedStr" || parts.size() != 1)
    return false;
  const nlohmann::json spec = field(field(parts[0], "format_spec"), "values");
  const nlohmann::json code = field(field(parts[0], "value"), "value");
  return field(parts[0], "conversion") == -1 && spec.size() == 1 &&
         field(spec[0], "value") == "c" && code.is_number_integer() &&
         code >= 0 && code <= 0x10FFFF;
}

// Whether @p var_name's only binding in @p ast is one character: a call to the
// builtin chr() or `f"{k:c}"`. The binding is read directly: get_var_value
// follows `b = a` to a's first binding, which need not be its only one.
static bool binds_only_one_char(
  const nlohmann::json &ast,
  const std::string &function,
  const std::string &var_name)
{
  const nlohmann::json decl =
    json_utils::find_var_decl(var_name, function, ast);
  return decl.contains("value") &&
         (is_builtin_chr_call(ast, decl["value"]) ||
          is_char_fstring(decl["value"])) &&
         json_utils::count_name_bindings(ast, var_name) == 1;
}

exprt string_handler::try_len_fast_path_from_name_arg(
  const nlohmann::json &arg_json)
{
  if (arg_json.value("_type", "") != "Name" || !arg_json.contains("id"))
    return nil_exprt();

  const std::string var_name = arg_json["id"].get<std::string>();
  const std::string cache_key =
    converter_.get_current_func_name() + "::" + var_name;
  if (!is_single_binding(var_name))
  {
    var_value_cache_.erase(cache_key);
    return nil_exprt();
  }

  auto const_string_len_from_symbol =
    [this](const std::string &name) -> std::optional<BigInt> {
    if (name != "__name__")
      return std::nullopt;

    std::string name_value;
    if (converter_.python_file() == converter_.main_python_filename())
      name_value = "__main__";
    else
    {
      const std::string &file = converter_.python_file();
      size_t last_slash = file.find_last_of("/\\");
      size_t last_dot = file.find_last_of(".");
      if (
        last_slash != std::string::npos && last_dot != std::string::npos &&
        last_dot > last_slash)
      {
        name_value = file.substr(last_slash + 1, last_dot - last_slash - 1);
      }
      else if (last_dot != std::string::npos)
        name_value = file.substr(0, last_dot);
      else
        name_value = file;
    }
    return BigInt(utf8_codepoint_count(name_value));
  };

  auto joinedstr_len =
    [&const_string_len_from_symbol](
      const nlohmann::json &joined) -> std::optional<BigInt> {
    if (!joined.contains("values") || !joined["values"].is_array())
      return std::nullopt;

    BigInt total = BigInt(0);
    for (const auto &part : joined["values"])
    {
      if (
        part["_type"] == "Constant" && part.contains("value") &&
        part["value"].is_string())
      {
        const std::string text = part["value"].get<std::string>();
        total += BigInt(utf8_codepoint_count(text));
        continue;
      }
      if (part["_type"] == "FormattedValue" && part.contains("value"))
      {
        // A format spec or !r/!a conversion changes the rendered length
        // (e.g. "{v:>20}" pads to 20); summing the raw value length would
        // be a wrong constant. Decline so len() stays symbolic.
        if (part.contains("format_spec") && !part["format_spec"].is_null())
          return std::nullopt;
        if (
          part.contains("conversion") && part["conversion"].is_number() &&
          part["conversion"].get<int>() != -1 &&
          part["conversion"].get<int>() != 's')
          return std::nullopt;
        const auto &value = part["value"];
        if (value["_type"] == "Name" && value.contains("id"))
        {
          if (
            auto len =
              const_string_len_from_symbol(value["id"].get<std::string>()))
          {
            total += *len;
            continue;
          }
        }
      }
      return std::nullopt;
    }
    return total;
  };

  nlohmann::json var_value;
  auto var_value_it = var_value_cache_.find(cache_key);
  if (var_value_it != var_value_cache_.end())
  {
    var_value = var_value_it->second;
  }
  else
  {
    var_value = json_utils::get_var_value(
      var_name, converter_.get_current_func_name(), converter_.get_ast_json());
    var_value_cache_[cache_key] = var_value;
  }

  if (!var_value.empty() && var_value.contains("value"))
  {
    const auto &value = var_value["value"];
    if (value.contains("_type") && value["_type"] == "JoinedStr")
    {
      if (auto len = joinedstr_len(value))
        return from_integer(*len, size_type());
    }
    if (
      value.contains("_type") && value["_type"] == "Constant" &&
      value.contains("value") && value["value"].is_string())
    {
      const std::string text = value["value"].get<std::string>();
      return from_integer(BigInt(utf8_codepoint_count(text)), size_type());
    }
  }

  if (binds_only_one_char(
        converter_.get_ast_json(),
        converter_.get_current_func_name(),
        var_name))
    return from_integer(1, size_type());

  return nil_exprt();
}

/// Whether @p receiver is a Name for a module the program imported, and no
/// binding in scope at the call @p use shadows it.
static bool names_imported_module(
  const python_converter &converter,
  const nlohmann::json &receiver,
  const nlohmann::json &use)
{
  return receiver.value("_type", "") == "Name" &&
         receiver.value("id", nlohmann::json()).is_string() &&
         !converter.get_imported_module_path(receiver["id"].get<std::string>())
            .empty() &&
         !converter.name_shadows_module(receiver, use);
}

exprt string_handler::read_tagged_str_receiver(
  const exprt &receiver,
  const std::string &method,
  const nlohmann::json &call_json)
{
  if (!converter_.get_type_handler().is_tagged_scalar_type(receiver.type()))
    return call_json["func"]["value"]["_type"] == "Attribute"
             ? converter_.guard_method_receiver(receiver, method, call_json)
             : receiver;

  const std::string refusal =
    "calling '" + method +
    "' on a dynamically-typed variable is not yet supported";
  if (!type_utils::is_str_only_method(method))
    throw std::runtime_error(refusal);
  return read_tagged_str(
    held_tagged_receiver(receiver, call_json, refusal),
    "AttributeError",
    "object has no attribute '" + method + "'",
    refusal,
    converter_.get_location_from_decl(call_json));
}

/// Whether @p e reads a member chain of a symbol, as `self.b` does: reading it
/// twice reads the same value.
static bool is_member_of_symbol(const exprt &e)
{
  if (e.is_symbol())
    return true;
  if (e.is_member() || e.id() == "dereference")
    return is_member_of_symbol(e.op0());
  return false;
}

exprt string_handler::held_tagged_receiver(
  const exprt &receiver,
  const nlohmann::json &call_json,
  const std::string &refusal)
{
  // The receiver is read twice, so one that is not a symbol, such as the
  // result of `f().strip()`, is first held in a temporary where the call is
  // evaluated. A type probe is discarded, so it only needs the type.
  if (is_member_of_symbol(receiver) || converter_.in_type_probe())
    return receiver;
  if (!converter_.can_emit_operand_statement())
    throw std::runtime_error(refusal);
  exprt held = converter_.store_call_result(
    receiver, converter_.get_location_from_decl(call_json), "tagged_recv");
  held = converter_.hoist_side_effecting_operand(
    held, call_json, "$tagged_recv$");
  if (!held.is_symbol())
    throw std::runtime_error(refusal);
  return held;
}

exprt string_handler::read_tagged_str_argument(
  const exprt &argument,
  const std::string &method,
  const locationt &location)
{
  if (!converter_.get_type_handler().is_tagged_scalar_type(argument.type()))
    return argument;

  const std::string refusal = "passing a dynamically-typed variable to '" +
                              method + "' is not yet supported";
  if (!argument.is_symbol())
    throw std::runtime_error(refusal);
  return read_tagged_str(
    argument,
    "TypeError",
    method + "() argument must be str",
    refusal,
    location);
}

exprt string_handler::read_tagged_str(
  const exprt &tagged,
  const std::string &exception,
  const std::string &message,
  const std::string &refusal,
  const locationt &location)
{
  const exprt str = build_typecast(
    build_member(tagged, "value", pointer_typet(empty_typet())),
    pointer_typet(char_type()));
  if (converter_.in_type_probe())
    return str;
  // In an and/or tail the guard goes to the operand's own block, which runs
  // only where the operand is evaluated, as for len().
  if (!converter_.can_emit_operand_statement())
    throw std::runtime_error(refusal);

  const exprt is_str = converter_.dynamic_type_handler_.build_isinstance_check(
    tagged, "str", false);
  converter_.emit_guarded_raise(
    build_not(is_str), exception, message, location);
  return str;
}

exprt string_handler::handle_string_attribute_call(
  const nlohmann::json &call_json)
{
  if (
    !call_json.contains("func") || !call_json["func"].contains("_type") ||
    call_json["func"]["_type"] != "Attribute" ||
    !call_json["func"].contains("attr"))
  {
    return nil_exprt();
  }

  const auto &func_json = call_json["func"];
  const auto &receiver_json = func_json["value"];
  const std::string method_name = func_json["attr"].get<std::string>();
  const nlohmann::json empty_json_array = nlohmann::json::array();
  const nlohmann::json &args =
    (call_json.contains("args") && call_json["args"].is_array())
      ? call_json["args"]
      : empty_json_array;
  const nlohmann::json &keywords =
    (call_json.contains("keywords") && call_json["keywords"].is_array())
      ? call_json["keywords"]
      : empty_json_array;

  // Calls on an imported module (e.g. torch.split, numpy.split) are not string
  // methods even though the attribute name overlaps with one (split, count,
  // ...). Defer to the regular dispatch so the module's operational model runs.
  //
  // Use get_imported_module_path() (non-empty only for a name actually present
  // in imported_modules) rather than is_imported_module(), which also returns
  // true when a model .py file merely exists. The latter would misfire for a
  // local variable that shares a module's name (e.g. a parameter named
  // `string`), wrongly diverting `string.lower()` away from the str handler.
  if (names_imported_module(converter_, receiver_json, call_json))
    return nil_exprt();

  std::optional<exprt> cached_receiver_expr;
  auto get_receiver_expr = [&]() -> exprt {
    if (!cached_receiver_expr.has_value())
      cached_receiver_expr = to_value_expr(
        read_tagged_str_receiver(
          converter_.get_expr(receiver_json), method_name, call_json),
        converter_.ns);
    return *cached_receiver_expr;
  };

  // Defer count/index to tuple/list handlers when the receiver is one.
  if (method_name == "count" || method_name == "index")
  {
    exprt recv = get_receiver_expr();
    if (
      converter_.get_tuple_handler().is_tuple_type(recv.type()) ||
      type_handler::is_list_type(recv.type()) ||
      (recv.type().is_pointer() &&
       type_handler::is_list_type(recv.type().subtype())))
      return nil_exprt();
  }

  // bytes.hex([sep[, bytes_per_sep]]): fold a constant bytes object to its
  // lowercase hex string (CPython: b"\x01\xab".hex() == "01ab"). str has no
  // .hex() method, so a "hex" attribute is unambiguously a bytes method. Bytes
  // are modelled as an int array; a str is a char array, so the subtype check
  // excludes strings. An optional one-character ASCII separator is inserted
  // between byte groups: a positive bytes_per_sep groups from the right, a
  // negative one from the left, and zero inserts none (CPython default is 1).
  if (method_name == "hex" && args.size() <= 2)
  {
    exprt recv = get_receiver_expr();
    if (recv.is_symbol())
    {
      const symbolt *s = converter_.find_symbol(
        to_symbol_expr(recv).get_identifier().as_string());
      if (s && !s->get_value().is_nil())
        recv = s->get_value();
    }
    const typet &rt = recv.type();
    if (rt.is_array() && !type_utils::is_char_integer(rt.subtype()))
    {
      // A non-constant separator or grouping size is not folded — control
      // falls through to the regular (unsupported) dispatch, never a wrong
      // verdict.
      std::string sep;
      long long group = 1;
      bool have_sep = false;
      bool foldable = true;
      if (!args.empty())
      {
        if (!extract_constant_string(args[0], converter_, sep))
          foldable = false;
        else
        {
          // A single non-ASCII character is multi-byte in UTF-8, so a length-1
          // separator is necessarily ASCII; this check subsumes CPython's
          // separate "sep must be ASCII" error.
          if (sep.size() != 1)
            throw std::runtime_error("bytes.hex(): sep must be length 1");
          have_sep = true;
          if (
            args.size() == 2 && !json_utils::extract_constant_integer(
                                  args[1],
                                  converter_.get_current_func_name(),
                                  converter_.get_ast_json(),
                                  group))
            foldable = false;
        }
      }
      if (foldable)
      {
        static const char digits[] = "0123456789abcdef";
        const std::size_t n = recv.operands().size();
        const bool from_left = group < 0;
        // Negate in the unsigned domain so LLONG_MIN does not overflow.
        const unsigned long long g =
          group < 0 ? 0ULL - static_cast<unsigned long long>(group)
                    : static_cast<unsigned long long>(group);
        std::string hex;
        hex.reserve(n * 3);
        for (std::size_t i = 0; i < n; ++i)
        {
          if (have_sep && g != 0 && i > 0)
          {
            const bool boundary = from_left ? (i % g == 0) : ((n - i) % g == 0);
            if (boundary)
              hex.push_back(sep[0]);
          }
          BigInt v;
          if (to_integer(recv.operands()[i], v)) // true == not constant
            throw std::runtime_error(
              "bytes.hex() is only supported on a constant bytes object");
          const unsigned byte = static_cast<unsigned>(v.to_int64() & 0xff);
          hex.push_back(digits[(byte >> 4) & 0xf]);
          hex.push_back(digits[byte & 0xf]);
        }
        return string_builder_->build_string_literal(hex);
      }
    }
  }

  // bytes.startswith(prefix) / bytes.endswith(suffix) over *literal* bytes
  // constructors `bytes([...])`. Both methods are otherwise routed through the
  // str strncmp/strlen machinery, which is wrong for the int-array bytes
  // representation (not null-terminated): endswith mis-computes its
  // from-the-end offset and a NUL byte truncates the length. The fold inspects
  // only the `bytes([const, ...])` AST syntax — so no symbolic, branch-merged,
  // or partially-evaluated value can ever reach it — and compares the byte
  // vectors directly. A str receiver, a variable/expression receiver, a tuple
  // or position argument, and `b"..."` literals all fall through to the
  // existing dispatch, sound and unchanged.
  if (
    (method_name == "startswith" || method_name == "endswith") &&
    args.size() == 1)
  {
    auto extract_bytes_literal =
      [](const nlohmann::json &n, std::vector<unsigned> &out) -> bool {
      // bytes([i0, i1, ...]) with constant ints in range(0, 256).
      if (!(n.is_object() && n.value("_type", std::string()) == "Call" &&
            n.contains("func") &&
            n["func"].value("_type", std::string()) == "Name" &&
            n["func"].value("id", std::string()) == "bytes" &&
            n.contains("args") && n["args"].is_array() &&
            n["args"].size() == 1 &&
            n["args"][0].value("_type", std::string()) == "List" &&
            n["args"][0].contains("elts") && n["args"][0]["elts"].is_array()))
        return false;
      out.clear();
      for (const auto &e : n["args"][0]["elts"])
      {
        if (!(e.is_object() && e.value("_type", std::string()) == "Constant" &&
              e.contains("value") && e["value"].is_number_unsigned()))
          return false;
        const unsigned long long v = e["value"].get<unsigned long long>();
        if (v > 255)
          return false; // out of range(0, 256): CPython raises ValueError
        out.push_back(static_cast<unsigned>(v));
      }
      return true;
    };

    std::vector<unsigned> recv_bytes;
    std::vector<unsigned> arg_bytes;
    if (
      extract_bytes_literal(receiver_json, recv_bytes) &&
      extract_bytes_literal(args[0], arg_bytes))
    {
      bool result = arg_bytes.size() <= recv_bytes.size();
      if (result)
      {
        const std::size_t off = (method_name == "endswith")
                                  ? recv_bytes.size() - arg_bytes.size()
                                  : 0;
        for (std::size_t i = 0; i < arg_bytes.size(); ++i)
          if (recv_bytes[off + i] != arg_bytes[i])
          {
            result = false;
            break;
          }
      }
      return migrate_expr_back(result ? gen_true_expr() : gen_false_expr());
    }
  }

  // bytes.find(sub) / bytes.rfind(sub): the index of the first (find) or last
  // (rfind) occurrence of sub in the receiver, or -1 if absent. Both methods
  // are otherwise routed through the str strncmp/strlen machinery, which is
  // wrong for the int-array bytes representation (a NUL byte truncates the
  // length). Fold over *literal* operands only: the receiver must be a
  // bytes([...]) constructor, and the argument either a bytes([...])
  // subsequence or a single integer byte. The match is purely syntactic (AST
  // only), so no symbolic, branch-merged, or partially-evaluated value can
  // reach the fold; a str receiver, a variable/expression receiver, and any
  // other form fall through to the existing dispatch, sound and unchanged.
  if ((method_name == "find" || method_name == "rfind") && args.size() == 1)
  {
    auto extract_bytes_literal =
      [](const nlohmann::json &n, std::vector<unsigned> &out) -> bool {
      // bytes([i0, i1, ...]) with constant ints in range(0, 256).
      if (!(n.is_object() && n.value("_type", std::string()) == "Call" &&
            n.contains("func") &&
            n["func"].value("_type", std::string()) == "Name" &&
            n["func"].value("id", std::string()) == "bytes" &&
            n.contains("args") && n["args"].is_array() &&
            n["args"].size() == 1 &&
            n["args"][0].value("_type", std::string()) == "List" &&
            n["args"][0].contains("elts") && n["args"][0]["elts"].is_array()))
        return false;
      out.clear();
      for (const auto &e : n["args"][0]["elts"])
      {
        if (!(e.is_object() && e.value("_type", std::string()) == "Constant" &&
              e.contains("value") && e["value"].is_number_unsigned()))
          return false;
        const unsigned long long v = e["value"].get<unsigned long long>();
        if (v > 255)
          return false;
        out.push_back(static_cast<unsigned>(v));
      }
      return true;
    };

    std::vector<unsigned> recv_bytes;
    if (extract_bytes_literal(receiver_json, recv_bytes))
    {
      // The argument is a bytes([...]) subsequence or a single integer byte
      // (CPython bytes.find accepts both); any other form falls through.
      std::vector<unsigned> sub_bytes;
      bool have_sub = extract_bytes_literal(args[0], sub_bytes);
      if (!have_sub)
      {
        const nlohmann::json &a = args[0];
        if (
          a.is_object() && a.value("_type", std::string()) == "Constant" &&
          a.contains("value") && a["value"].is_number_unsigned() &&
          a["value"].get<unsigned long long>() <= 255)
        {
          sub_bytes.assign(
            1, static_cast<unsigned>(a["value"].get<unsigned>()));
          have_sub = true;
        }
      }

      if (have_sub)
      {
        const std::size_t n = recv_bytes.size();
        const std::size_t m = sub_bytes.size();
        long long result = -1;
        auto matches_at = [&](std::size_t pos) {
          for (std::size_t i = 0; i < m; ++i)
            if (recv_bytes[pos + i] != sub_bytes[i])
              return false;
          return true;
        };
        if (m <= n)
        {
          // CPython: an empty sub matches at 0 (find) / n (rfind).
          if (method_name == "find")
          {
            for (std::size_t pos = 0; pos + m <= n; ++pos)
              if (matches_at(pos))
              {
                result = static_cast<long long>(pos);
                break;
              }
          }
          else // rfind, scan from the end
          {
            for (std::size_t pos = n - m + 1; pos-- > 0;)
              if (matches_at(pos))
              {
                result = static_cast<long long>(pos);
                break;
              }
          }
        }
        return from_integer(result, long_long_int_type());
      }
    }
  }

  // bytes.index(sub) / bytes.rindex(sub): like find/rfind but raise ValueError
  // when sub is absent (CPython). Both are otherwise routed through the str
  // strncmp/strlen machinery, wrong for the int-array bytes representation.
  // Fold over *literal* operands: the receiver must be a bytes([...])
  // constructor and the argument either a bytes([...]) subsequence or a single
  // integer byte. The match is purely syntactic (AST only), so no symbolic,
  // branch-merged, or partially-evaluated value can reach the fold; a str
  // receiver, a variable receiver, and any other form fall through to the
  // existing dispatch.
  if ((method_name == "index" || method_name == "rindex") && args.size() == 1)
  {
    auto extract_bytes_literal =
      [](const nlohmann::json &n, std::vector<unsigned> &out) -> bool {
      if (!(n.is_object() && n.value("_type", std::string()) == "Call" &&
            n.contains("func") &&
            n["func"].value("_type", std::string()) == "Name" &&
            n["func"].value("id", std::string()) == "bytes" &&
            n.contains("args") && n["args"].is_array() &&
            n["args"].size() == 1 &&
            n["args"][0].value("_type", std::string()) == "List" &&
            n["args"][0].contains("elts") && n["args"][0]["elts"].is_array()))
        return false;
      out.clear();
      for (const auto &e : n["args"][0]["elts"])
      {
        if (!(e.is_object() && e.value("_type", std::string()) == "Constant" &&
              e.contains("value") && e["value"].is_number_unsigned()))
          return false;
        const unsigned long long v = e["value"].get<unsigned long long>();
        if (v > 255)
          return false;
        out.push_back(static_cast<unsigned>(v));
      }
      return true;
    };

    std::vector<unsigned> recv_bytes;
    if (extract_bytes_literal(receiver_json, recv_bytes))
    {
      // The argument is a bytes([...]) subsequence or a single integer byte.
      std::vector<unsigned> sub_bytes;
      bool have_sub = extract_bytes_literal(args[0], sub_bytes);
      if (!have_sub)
      {
        const nlohmann::json &a = args[0];
        if (
          a.is_object() && a.value("_type", std::string()) == "Constant" &&
          a.contains("value") && a["value"].is_number_unsigned() &&
          a["value"].get<unsigned long long>() <= 255)
        {
          sub_bytes.assign(
            1, static_cast<unsigned>(a["value"].get<unsigned>()));
          have_sub = true;
        }
      }

      if (have_sub)
      {
        const std::size_t n = recv_bytes.size();
        const std::size_t m = sub_bytes.size();
        long long result = -1;
        auto matches_at = [&](std::size_t pos) {
          for (std::size_t i = 0; i < m; ++i)
            if (recv_bytes[pos + i] != sub_bytes[i])
              return false;
          return true;
        };
        if (m <= n)
        {
          if (method_name == "index")
          {
            for (std::size_t pos = 0; pos + m <= n; ++pos)
              if (matches_at(pos))
              {
                result = static_cast<long long>(pos);
                break;
              }
          }
          else // rindex, scan from the end
          {
            for (std::size_t pos = n - m + 1; pos-- > 0;)
              if (matches_at(pos))
              {
                result = static_cast<long long>(pos);
                break;
              }
          }
        }
        if (result < 0)
          return converter_.get_exception_handler().gen_exception_raise(
            "ValueError", "subsection not found");
        return from_integer(result, long_long_int_type());
      }
    }
  }

  // str.translate(str.maketrans(x, y[, z])): fold a constant string through a
  // constant translation table. CPython maps each x[i] to y[i] and deletes the
  // characters in z. Only the two/three-string maketrans form over constant
  // operands is modelled; a dict table or a non-constant operand falls through
  // to the regular (unsupported) dispatch.
  if (method_name == "translate" && args.size() == 1)
  {
    const nlohmann::json &mk = args[0];
    if (
      mk.is_object() && mk.value("_type", std::string()) == "Call" &&
      mk.contains("func") &&
      mk["func"].value("_type", std::string()) == "Attribute" &&
      mk["func"].value("attr", std::string()) == "maketrans" &&
      mk["func"].contains("value") &&
      mk["func"]["value"].value("_type", std::string()) == "Name" &&
      mk["func"]["value"].value("id", std::string()) == "str" &&
      mk.contains("args") && mk["args"].is_array())
    {
      const nlohmann::json &mkargs = mk["args"];
      std::string from_chars, to_chars, del_chars, recv;
      auto all_ascii = [](const std::string &s) {
        for (unsigned char ch : s)
          if (ch >= 0x80)
            return false;
        return true;
      };
      if (
        (mkargs.size() == 2 || mkargs.size() == 3) &&
        extract_constant_string(mkargs[0], converter_, from_chars) &&
        extract_constant_string(mkargs[1], converter_, to_chars) &&
        (mkargs.size() == 2 ||
         extract_constant_string(mkargs[2], converter_, del_chars)) &&
        extract_constant_string(receiver_json, converter_, recv) &&
        // The fold is byte-wise; restrict it to ASCII so a multi-byte UTF-8
        // sequence cannot be remapped/deleted one byte at a time (which would
        // corrupt the string). Non-ASCII operands fall through to the regular
        // (unsupported) dispatch — sound, never a wrong verdict.
        all_ascii(from_chars) && all_ascii(to_chars) && all_ascii(del_chars) &&
        all_ascii(recv))
      {
        if (from_chars.size() != to_chars.size())
          throw std::runtime_error(
            "str.maketrans() arguments must have equal length");
        std::string result;
        result.reserve(recv.size());
        for (char c : recv)
        {
          if (del_chars.find(c) != std::string::npos)
            continue;
          const std::size_t pos = from_chars.find(c);
          result.push_back(pos == std::string::npos ? c : to_chars[pos]);
        }
        return string_builder_->build_string_literal(result);
      }
    }
  }

  std::optional<locationt> cached_location;
  auto get_location = [&]() -> locationt {
    if (!cached_location.has_value())
      cached_location = converter_.get_location_from_decl(call_json);
    return *cached_location;
  };

  auto has_keyword_unpacking = [&]() -> bool {
    for (const auto &kw : keywords)
    {
      if (kw.contains("arg") && kw["arg"].is_null())
        return true;
    }
    return false;
  };

  string_call_utils::keyword_valuest keyword_values =
    string_call_utils::collect_keyword_values(method_name, keywords, false);
  if (
    std::optional<exprt> dispatched =
      string_method_dispatch::dispatch_decode_join_method(
        *this,
        method_name,
        call_json,
        receiver_json,
        args,
        keyword_values,
        converter_))
  {
    if (has_keyword_unpacking())
    {
      throw std::runtime_error(
        method_name +
        "() does not support keyword argument unpacking (**kwargs)");
    }
    return *dispatched;
  }

  if (
    std::optional<exprt> dispatched =
      string_method_dispatch::dispatch_no_arg_string_methods(
        *this,
        method_name,
        args,
        keyword_values,
        get_receiver_expr,
        get_location))
  {
    if (has_keyword_unpacking())
    {
      throw std::runtime_error(
        method_name +
        "() does not support keyword argument unpacking (**kwargs)");
    }
    return *dispatched;
  }

  if (
    std::optional<exprt> dispatched =
      string_method_dispatch::dispatch_one_arg_string_methods(
        *this,
        method_name,
        args,
        keyword_values,
        get_receiver_expr,
        get_location,
        converter_))
  {
    if (has_keyword_unpacking())
    {
      throw std::runtime_error(
        method_name +
        "() does not support keyword argument unpacking (**kwargs)");
    }
    return *dispatched;
  }

  if (
    std::optional<exprt> dispatched =
      string_method_dispatch::dispatch_search_string_methods(
        *this,
        method_name,
        call_json,
        receiver_json,
        args,
        keyword_values,
        get_receiver_expr,
        get_location,
        converter_))
  {
    if (has_keyword_unpacking())
    {
      throw std::runtime_error(
        method_name +
        "() does not support keyword argument unpacking (**kwargs)");
    }
    return *dispatched;
  }

  if (
    std::optional<exprt> dispatched =
      string_method_dispatch::dispatch_spacing_and_padding_methods(
        *this,
        method_name,
        args,
        keyword_values,
        get_receiver_expr,
        get_location,
        converter_))
  {
    if (has_keyword_unpacking())
    {
      throw std::runtime_error(
        method_name +
        "() does not support keyword argument unpacking (**kwargs)");
    }
    return *dispatched;
  }

  if (
    std::optional<exprt> dispatched =
      string_method_dispatch::dispatch_replace_method(
        *this,
        method_name,
        call_json,
        args,
        keyword_values,
        get_receiver_expr,
        get_location,
        converter_))
  {
    if (has_keyword_unpacking())
    {
      throw std::runtime_error(
        method_name +
        "() does not support keyword argument unpacking (**kwargs)");
    }
    return *dispatched;
  }

  if (
    std::optional<exprt> dispatched =
      string_method_dispatch::dispatch_count_method(
        *this,
        method_name,
        args,
        keyword_values,
        get_receiver_expr,
        get_location,
        converter_))
  {
    return *dispatched;
  }

  if (
    std::optional<exprt> dispatched =
      string_method_dispatch::dispatch_splitlines_method(
        *this,
        method_name,
        call_json,
        args,
        keyword_values,
        get_receiver_expr,
        get_location))
  {
    return *dispatched;
  }

  if (
    std::optional<exprt> dispatched =
      string_method_dispatch::dispatch_format_methods(
        *this,
        method_name,
        call_json,
        keyword_values,
        get_receiver_expr,
        get_location))
  {
    return *dispatched;
  }

  if (
    std::optional<exprt> dispatched =
      string_method_dispatch::dispatch_split_method(
        method_name,
        receiver_json,
        call_json,
        args,
        keyword_values,
        get_receiver_expr,
        converter_))
  {
    return *dispatched;
  }

  return nil_exprt();
}

exprt string_handler::convert_join_items(
  const nlohmann::json &elements,
  std::vector<exprt> &elem_exprs)
{
  // Raising here would drop the calls in the other elements, which CPython
  // evaluates before join() sees a bad item.
  const bool may_raise = !json_utils::ast_contains_call(elements);
  for (const auto &elem : elements)
  {
    exprt elem_expr = converter_.get_expr(elem);
    if (may_raise && is_non_str_join_item(elem, elem_expr.type()))
      return converter_.get_exception_handler().gen_exception_raise(
        "TypeError",
        "sequence item " + std::to_string(elem_exprs.size()) +
          ": expected str instance, " +
          (is_none_literal(elem)
             ? std::string("NoneType")
             : type_handler_.get_python_type_name(elem_expr.type())) +
          " found");
    ensure_string_array(elem_expr);
    elem_exprs.push_back(elem_expr);
  }
  return nil_exprt();
}

exprt string_handler::join_unfoldable_iterable(
  const exprt &separator,
  const nlohmann::json &call_json)
{
  // A list built at run time, such as s.split(" ") on a symbolic s, is read
  // by the runtime join model rather than left nondet.
  const nlohmann::json &list_arg = call_json["args"][0];
  exprt list_expr = is_runtime_list_iterable(list_arg) ||
                        list_arg.value("_type", "") == "Constant"
                      ? converter_.get_expr(list_arg)
                      : nil_exprt();
  if (string_builder::is_str_value(list_expr))
    return string_builder_->build_str_join_chars_call(separator, list_expr);
  if (type_handler::is_list_type(list_expr.type()))
  {
    // get_expr gives a call such as reversed(xs) as a statement; its result
    // must be bound before the join model can read it.
    if (list_expr.is_function_call())
    {
      symbolt &tmp = converter_.create_tmp_symbol(
        call_json, "$join_iterable$", list_expr.type(), exprt());
      code_declt decl(symbol_expr(tmp));
      decl.location() = converter_.get_location_from_decl(call_json);
      converter_.add_instruction(decl);
      code_function_callt call = to_code_function_call(to_code(list_expr));
      call.lhs() = symbol_expr(tmp);
      converter_.add_instruction(call);
      list_expr = symbol_expr(tmp);
    }
    return string_builder_->build_runtime_str_join_call(separator, list_expr);
  }

  // Iterable arg isn't a literal `List` and couldn't be folded (e.g.
  // a `sorted(...)`, list comprehension, or unannotated parameter).
  // Fall back to a sound nondet `char *` instead of aborting GOTO
  // conversion. Same pattern as PRs #4814 (splitlines), #4815
  // (partition/format), #4818..#4826 (str.* runtime models).
  log_debug(
    "python-string",
    "join() iterable arg not a foldable List literal: nondet fallback");
  return build_nondet_string_fallback(
    converter_.get_location_from_decl(call_json));
}

exprt string_handler::handle_str_join(const nlohmann::json &call_json)
{
  // Validate JSON structure: ensure we have the required keys
  if (!call_json.contains("args") || call_json["args"].empty())
    throw std::runtime_error("join() missing required argument: 'iterable'");
  if (call_json["args"].size() != 1)
    throw std::runtime_error("join() takes exactly one argument");

  if (!call_json.contains("func"))
    throw std::runtime_error("invalid join() call");

  const auto &func = call_json["func"];

  // Verify this is an Attribute call (method call syntax: obj.method())
  // and has the value (the separator object)
  if (
    !func.contains("_type") || func["_type"] != "Attribute" ||
    !func.contains("value"))
    throw std::runtime_error("invalid join() call");

  // Extract separator: for " ".join(l), func["value"] is the Constant " "
  exprt separator = converter_.get_expr(func["value"]);
  ensure_string_array(separator);

  // Get the list argument (the iterable to join)
  const nlohmann::json &list_arg = call_json["args"][0];

  // Resolve the list JSON node from either a Name reference or a direct List
  // literal
  const nlohmann::json *list_node = nullptr;
  nlohmann::json var_decl;

  if (
    list_arg.contains("_type") && list_arg["_type"] == "Name" &&
    list_arg.contains("id"))
  {
    std::string var_name = list_arg["id"].get<std::string>();

    // Look up the variable in the AST to get its initialization value
    var_decl = json_utils::find_var_decl(
      var_name, converter_.get_current_func_name(), converter_.get_ast_json());

    if (var_decl.empty())
      throw std::runtime_error(
        "NameError: name '" + var_name + "' is not defined");

    if (!var_decl.contains("value"))
    {
      // Variable is declared but its initialiser is opaque (e.g. an
      // unannotated parameter, or a function call result we cannot
      // fold). Dispatch to the runtime __python_str_join model with the
      // resolved list variable; it returns "" for an empty list and joins
      // element-by-element otherwise.
      log_debug(
        "python-string",
        "join() variable '{}' has no foldable initialiser: runtime dispatch",
        var_name);
      exprt list_expr = converter_.get_expr(list_arg);
      return string_builder_->build_runtime_str_join_call(separator, list_expr);
    }

    // If the list can change after initialisation (e.g.
    // new_lst = []; new_lst.append(w)), its declaration initialiser no longer
    // reflects the runtime contents, so the static fold below would join the
    // stale value -- an appended-to empty list folds to "" (#5163). Dispatch
    // to the runtime model, which reads the actual list object.
    if (list_var_may_change(var_name, converter_))
    {
      exprt list_expr = converter_.get_expr(list_arg);
      return string_builder_->build_runtime_str_join_call(separator, list_expr);
    }

    list_node = &var_decl["value"];
  }
  else if (is_list_or_tuple_literal(list_arg))
  {
    list_node = &list_arg;
  }

  // Handle split() calls: resolve the result to a JSON List at compile time
  nlohmann::json resolved_split_list;
  {
    const nlohmann::json *call_to_resolve = nullptr;
    if (
      list_node && list_node->contains("_type") &&
      (*list_node)["_type"] == "Call")
      call_to_resolve = list_node;
    else if (
      !list_node && list_arg.contains("_type") && list_arg["_type"] == "Call")
      call_to_resolve = &list_arg;

    if (
      call_to_resolve && call_to_resolve->contains("func") &&
      (*call_to_resolve)["func"].contains("_type") &&
      (*call_to_resolve)["func"]["_type"] == "Attribute" &&
      (*call_to_resolve)["func"].contains("attr") &&
      (*call_to_resolve)["func"]["attr"] == "split" &&
      (*call_to_resolve)["func"].contains("value"))
    {
      std::string input;
      if (
        extract_constant_string(
          (*call_to_resolve)["func"]["value"], converter_, input))
      {
        std::string sep;
        if (
          call_to_resolve->contains("args") &&
          !(*call_to_resolve)["args"].empty())
          extract_constant_string(
            (*call_to_resolve)["args"][0], converter_, sep);

        std::vector<std::string> parts;
        if (sep.empty())
        {
          const bool str_ws = !type_utils::is_bytes_value(
            converter_.get_expr((*call_to_resolve)["func"]["value"]).type());
          size_t i = python_char_utils::skip_spaces(input, 0, str_ws);
          while (i < input.size())
          {
            size_t start = i;
            while (i < input.size() &&
                   !python_char_utils::space_length_at(input, i, str_ws))
              i++;
            parts.push_back(input.substr(start, i - start));
            i = python_char_utils::skip_spaces(input, i, str_ws);
          }
        }
        else
        {
          size_t start = 0;
          while (true)
          {
            size_t pos = input.find(sep, start);
            if (pos == std::string::npos)
            {
              parts.push_back(input.substr(start));
              break;
            }
            parts.push_back(input.substr(start, pos - start));
            start = pos + sep.size();
          }
        }

        resolved_split_list["_type"] = "List";
        resolved_split_list["elts"] = nlohmann::json::array();
        for (const auto &part : parts)
        {
          nlohmann::json elem;
          elem["_type"] = "Constant";
          elem["value"] = part;
          resolved_split_list["elts"].push_back(elem);
        }
        list_node = &resolved_split_list;
      }
    }
  }

  if (
    !list_node || !list_node->contains("_type") ||
    ((*list_node)["_type"] != "List" && list_node != &list_arg) ||
    !list_node->contains("elts"))
  {
    return join_unfoldable_iterable(separator, call_json);
  }

  // Get the list elements from the AST
  const auto &elements = (*list_node)["elts"];

  // A Name variable whose declared initialiser is an empty list may still be
  // populated at runtime. The preprocessor lowers ''.join(<generator>) and
  // ''.join(<comprehension>) to `tmp = []` followed by appends, so folding
  // the empty initialiser here would wrongly yield "". An element that is not
  // a literal must be read where the list was built, not here, where
  // the names it refers to may since have been rebound. Dispatch both to the
  // runtime __python_str_join model, which reads the list's runtime contents
  // (and still returns "" for a genuinely empty list).
  if (list_arg.value("_type", "") == "Name" && !is_nonempty_constants(elements))
  {
    log_debug(
      "python-string",
      "join() iterable is a runtime-built list: runtime dispatch");
    exprt list_expr = converter_.get_expr(list_arg);
    return string_builder_->build_runtime_str_join_call(separator, list_expr);
  }

  // Edge case: empty list literal
  if (elements.empty())
  {
    if (type_utils::is_bytes_array(separator.type()))
      return exprt("array", type_handler_.get_typet("bytes", 0));
    typet empty_string_type = type_handler_.build_array(char_type(), 1);
    exprt empty_str = gen_zero(empty_string_type);
    empty_str.operands().at(0) = from_integer(0, char_type());
    return empty_str;
  }

  std::vector<exprt> elem_exprs;
  const exprt raise = convert_join_items(elements, elem_exprs);
  if (raise.is_not_nil())
    return raise;

  return join_items(separator, elem_exprs);
}

exprt string_handler::join_items(
  const exprt &separator,
  const std::vector<exprt> &items)
{
  // Edge case: single element returns the element itself (no separator)
  if (items.size() == 1)
    return items[0];

  // bytes are not NUL-terminated, so they are joined as bytes, not as str.
  if (type_utils::is_bytes_array(separator.type()))
  {
    exprt joined = items[0];
    for (size_t i = 1; i < items.size() && joined.is_not_nil(); ++i)
    {
      joined = converter_.build_bytes_concat(joined, separator);
      if (joined.is_not_nil())
        joined = converter_.build_bytes_concat(joined, items[i]);
    }
    if (joined.is_not_nil())
      return joined;
  }

  // Concatenate pairwise: concatenate_strings folds constant operands and
  // falls back to the runtime model for an element whose characters are not
  // known here (a parameter, a call result), which would otherwise be dropped.
  exprt joined = items[0];
  for (size_t i = 1; i < items.size(); ++i)
    joined = string_builder_->concatenate_strings(
      string_builder_->concatenate_strings(joined, separator), items[i]);

  return joined;
}

exprt string_handler::create_char_comparison_expr(
  const std::string &op,
  const exprt &lhs_char_value,
  const exprt &rhs_char_value,
  const exprt &lhs_source,
  const exprt &rhs_source) const
{
  // Create comparison expression with integer operands
  exprt comp_expr(converter_.get_op(op, bool_type()), bool_type());
  comp_expr.copy_to_operands(lhs_char_value, rhs_char_value);

  // Preserve location from original operands
  if (!lhs_source.location().is_nil())
    comp_expr.location() = lhs_source.location();
  else if (!rhs_source.location().is_nil())
    comp_expr.location() = rhs_source.location();

  return comp_expr;
}

exprt string_handler::handle_single_char_comparison(
  const std::string &op,
  exprt &lhs,
  exprt &rhs)
{
  // Dereference pointer to character if needed
  auto maybe_dereference = [](const exprt &expr) -> exprt {
    if (
      expr.type().is_pointer() &&
      is_bv_type(python_expr::scalar_probe_type(expr.type().subtype())))
    {
      exprt deref("dereference", expr.type().subtype());
      deref.copy_to_operands(expr);
      return deref;
    }
    return expr;
  };

  // Create comparison expression with location info
  auto create_comparison = [&](const exprt &left, const exprt &right) -> exprt {
    exprt comp_expr(converter_.get_op(op, bool_type()), bool_type());
    comp_expr.copy_to_operands(left, right);

    if (!lhs.location().is_nil())
      comp_expr.location() = lhs.location();
    else if (!rhs.location().is_nil())
      comp_expr.location() = rhs.location();

    return comp_expr;
  };

  exprt lhs_to_check = maybe_dereference(lhs);
  exprt rhs_to_check = maybe_dereference(rhs);

  // Try to get character values from the (potentially dereferenced) expressions
  exprt lhs_char_value =
    python_char_utils::get_char_value_as_int(lhs_to_check, false);
  exprt rhs_char_value =
    python_char_utils::get_char_value_as_int(rhs_to_check, false);

  // If both are valid character values, do the comparison
  if (!lhs_char_value.is_nil() && !rhs_char_value.is_nil())
    return create_char_comparison_expr(
      op, lhs_char_value, rhs_char_value, lhs, rhs);

  // Handle mixed cases: dereferenced pointer with valid character value
  if (lhs_to_check.id() == "dereference" && !rhs_char_value.is_nil())
  {
    exprt lhs_as_int = build_typecast(lhs_to_check, rhs_char_value.type());
    return create_comparison(lhs_as_int, rhs_char_value);
  }

  if (!lhs_char_value.is_nil() && rhs_to_check.id() == "dereference")
  {
    exprt rhs_as_int = build_typecast(rhs_to_check, lhs_char_value.type());
    return create_comparison(lhs_char_value, rhs_as_int);
  }

  return nil_exprt();
}