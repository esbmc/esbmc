#include <python-frontend/converter/converter_internal.h>
#include <python-frontend/function_call/expr.h>
#include <python-frontend/json_utils.h>
#include <python-frontend/python_expr_builder.h>
#include <python-frontend/python_annotation/python_annotation.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/python_expr_builder.h>
#include <python-frontend/lambda/python_lambda.h>
#include <python-frontend/numpy/numpy_call_expr.h>
#include <python-frontend/python-list/python_list.h>
#include <python-frontend/type/python_typechecking.h>
#include <util/base/encoding.h>
#include <python-frontend/string/string_handler.h>
#include <python-frontend/symbol_id.h>
#include <python-frontend/tuple/tuple_handler.h>
#include <python-frontend/type/type_handler.h>
#include <python-frontend/type/type_utils.h>
#include <irep2/irep2_utils.h>
#include <util/arith/arith_tools.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <util/message/message.h>
#include <util/irep/migrate.h>
#include <util/lang/python_types.h>
#include <util/irep/std_code.h>
#include <util/expr/symbolic_types.h>

#include <algorithm>
#include <functional>
#include <map>
#include <optional>
#include <set>

using namespace json_utils;

namespace
{
/// @p node's @p key, or JSON null when absent — a synthesised AST node need
/// not carry every field CPython's grammar does.
const nlohmann::json &field(const nlohmann::json &node, const char *key)
{
  static const nlohmann::json absent;
  const auto it = node.find(key);
  return it == node.end() ? absent : *it;
}

/// Adds @p name to @p out when it is a JSON string.
void insert_name(const nlohmann::json &name, std::set<std::string> &out)
{
  if (name.is_string())
    out.insert(name.get<std::string>());
}

/// Names @p target binds when used as an assignment/loop/with/except target.
void collect_bound_target(
  const nlohmann::json &target,
  std::set<std::string> &bound)
{
  if (!target.is_object())
  {
    insert_name(target, bound);
    return;
  }

  const std::string kind = target.value("_type", "");
  if (kind == "Name")
    insert_name(field(target, "id"), bound);
  else if (kind == "Starred")
    collect_bound_target(field(target, "value"), bound);
  else if (kind == "Tuple" || kind == "List")
  {
    for (const auto &elt : field(target, "elts"))
      collect_bound_target(elt, bound);
  }
}

/// AST node kinds that open a scope of their own.
const std::set<std::string> scope_kinds =
  {"FunctionDef", "AsyncFunctionDef", "Lambda", "ClassDef"};

/// Node kinds carrying a single binding target under "target".
const std::set<std::string> target_kinds =
  {"AugAssign", "AnnAssign", "NamedExpr", "For", "AsyncFor", "comprehension"};

/// Records what @p node binds in the scope being walked, or re-binds in an
/// outer one via `global`/`nonlocal` (@p rebound).
void collect_bindings(
  const std::string &kind,
  const nlohmann::json &node,
  std::set<std::string> &bound,
  std::set<std::string> &rebound)
{
  if (kind == "Global" || kind == "Nonlocal")
  {
    for (const auto &name : field(node, "names"))
      insert_name(name, rebound);
  }
  else if (kind == "Assign")
  {
    for (const auto &target : field(node, "targets"))
      collect_bound_target(target, bound);
  }
  else if (target_kinds.count(kind))
    collect_bound_target(field(node, "target"), bound);
  else if (kind == "ExceptHandler")
    collect_bound_target(field(node, "name"), bound);
  else if (kind == "alias")
    collect_bound_target(
      field(node, "asname").is_null() ? field(node, "name")
                                      : field(node, "asname"),
      bound);
  else if (kind == "arg")
    collect_bound_target(field(node, "arg"), bound);
}

/// Walks @p node accumulating every name it reads (@p loads), every name it
/// binds itself (@p bound), and the names it re-binds in an outer scope via
/// `global`/`nonlocal` (@p rebound). A nested scope is walked separately so
/// its own bindings do not mask an outer free name; only the names it leaves
/// free propagate into @p loads.
void collect_scope_names(
  const nlohmann::json &node,
  std::set<std::string> &loads,
  std::set<std::string> &bound,
  std::set<std::string> &rebound,
  bool is_scope_root = false);

void collect_nested_scope(
  const nlohmann::json &node,
  std::set<std::string> &loads)
{
  std::set<std::string> inner_loads, inner_bound, inner_rebound;
  collect_scope_names(node, inner_loads, inner_bound, inner_rebound, true);
  for (const std::string &name : inner_loads)
    if (inner_bound.count(name) == 0)
      loads.insert(name);
}

void collect_scope_names(
  const nlohmann::json &node,
  std::set<std::string> &loads,
  std::set<std::string> &bound,
  std::set<std::string> &rebound,
  bool is_scope_root)
{
  if (node.is_array())
  {
    for (const auto &item : node)
      collect_scope_names(item, loads, bound, rebound);
    return;
  }
  if (!node.is_object())
    return;

  const std::string kind = node.value("_type", "");

  if (!is_scope_root && scope_kinds.count(kind))
  {
    insert_name(field(node, "name"), bound);
    collect_nested_scope(node, loads);
    return;
  }

  if (kind == "Name")
    insert_name(field(node, "id"), loads);
  else
    collect_bindings(kind, node, bound, rebound);

  for (const auto &child : node.items())
    collect_scope_names(child.value(), loads, bound, rebound);
}

/// Names @p function_node reads from an enclosing scope.
std::set<std::string> free_variables(const nlohmann::json &function_node)
{
  std::set<std::string> loads, bound, rebound;
  collect_scope_names(function_node, loads, bound, rebound, true);

  std::set<std::string> free;
  for (const std::string &name : loads)
  {
    // A `global`/`nonlocal` name writes through to the outer binding; a
    // capture cell would fork it, so those keep the existing scope walk.
    if (bound.count(name) == 0 && rebound.count(name) == 0)
      free.insert(name);
  }
  return free;
}

/// How many times @p node's subtree writes each name, as an upper bound on the
/// writes an enclosing function performs. Inside a nested scope (@p nested)
/// only a `global`/`nonlocal` declaration counts: everything else a nested
/// scope binds -- its parameters above all -- is its own storage, not the
/// enclosing local a capture cell would freeze.
void count_bindings(
  const nlohmann::json &node,
  std::map<std::string, std::size_t> &writes,
  bool nested = false)
{
  if (node.is_array())
  {
    for (const auto &item : node)
      count_bindings(item, writes, nested);
    return;
  }
  if (!node.is_object())
    return;

  const std::string kind = node.value("_type", "");
  std::set<std::string> bound, rebound;
  collect_bindings(kind, node, bound, rebound);
  for (const std::string &name : nested ? rebound : bound)
    ++writes[name];

  const bool enters_scope = scope_kinds.count(kind) != 0;
  for (const auto &child : node.items())
    count_bindings(child.value(), writes, nested || enters_scope);
}

/// Whether every use of @p name in @p node is a direct call outside any nested
/// scope, so the function it names cannot run once the frame is gone.
bool only_called_in_frame(
  const nlohmann::json &node,
  const std::string &name,
  bool nested = false)
{
  if (node.is_array())
    return std::all_of(node.begin(), node.end(), [&](const auto &item) {
      return only_called_in_frame(item, name, nested);
    });
  if (!node.is_object())
    return true;

  const std::string kind = node.value("_type", "");
  if (kind == "Name" && node.value("id", "") == name)
    return false;
  const nlohmann::json &func = field(node, "func");
  const bool calls_name = !nested && kind == "Call" && func.is_object() &&
                          func.value("_type", "") == "Name" &&
                          func.value("id", "") == name;
  const bool enters_scope = nested || scope_kinds.count(kind) != 0;
  for (const auto &child : node.items())
    if (
      !(calls_name && child.key() == "func") &&
      !only_called_in_frame(child.value(), name, enters_scope))
      return false;
  return true;
}

/// Scalars and functions. A container (list/dict/str/instance) carries
/// per-symbol element-type metadata keyed by its own id, which a
/// differently-named cell would not inherit -- `c[0] += 1` over a captured
/// list would then be typed list+int and raise TypeError (regression/python/
/// closure_subscript_write). Those keep the scope walk, which already models
/// the common case of a closure called inside the defining frame. A function
/// arrives as a code pointer, or as `void *` from an unannotated parameter
/// such as a decorator's (#8419); it carries no such metadata.
bool is_cell_type(const typet &type)
{
  const type2tc probe = python_expr::scalar_probe_type(type);
  return is_bool_type(probe) || is_signedbv_type(probe) ||
         is_unsignedbv_type(probe) || is_floatbv_type(probe) ||
         is_fixedbv_type(probe) ||
         (type.is_pointer() && type.subtype().is_code()) ||
         python_expr::is_void_pointer(type) || type_utils::is_string_type(type);
}

/// Whether @p node, outside any nested scope, holds `return <lambda>`.
bool returned_by(const nlohmann::json &node, const nlohmann::json &lambda)
{
  if (node.is_array())
    return std::any_of(node.begin(), node.end(), [&](const auto &item) {
      return returned_by(item, lambda);
    });
  if (!node.is_object())
    return false;

  const std::string kind = node.value("_type", "");
  if (kind == "Return")
  {
    const nlohmann::json &value = field(node, "value");
    return value.is_object() && value.value("_type", "") == "Lambda" &&
           value.value("lineno", -1) == lambda.value("lineno", -2) &&
           value.value("col_offset", -1) == lambda.value("col_offset", -2);
  }
  if (scope_kinds.count(kind))
    return false;

  for (const auto &child : node.items())
    if (returned_by(child.value(), lambda))
      return true;
  return false;
}
} // namespace

code_blockt python_converter::create_capture_cells(
  const nlohmann::json &function_node,
  const symbol_id &id,
  const locationt &location)
{
  // Only a function nested directly in another function has an enclosing frame
  // to capture from. A top-level function would cut back to the module scope
  // (its globals need no cell), and a method's id carries an @C@ component the
  // cut would mis-split.
  if (
    current_func_name_.find("@F@") == std::string::npos ||
    !current_class_name_.empty())
    return code_blockt();
  // Called only within its frame, it reads the live enclosing local, which a
  // cell would poison once two calls of the frame bind different values.
  if (
    enclosing_function_node_ != nullptr &&
    only_called_in_frame(
      field(*enclosing_function_node_, "body"),
      function_node.value("name", "")))
    return code_blockt();

  const std::string func_id = id.to_string();
  return bind_capture_cells(
    free_variables(function_node),
    func_id.substr(0, func_id.rfind("@F@")),
    func_id,
    location);
}

void python_converter::capture_lambda_free_variables(
  const nlohmann::json &lambda_node,
  const std::string &lambda_id,
  const locationt &location)
{
  // A lambda is converted to a module-level function, so a free variable it
  // reads resolves to the enclosing function's local, which is gone once the
  // lambda is returned out of the frame (#8410). A lambda used inside the frame
  // keeps reading that local: a cell would be poisoned as soon as the function
  // runs twice with different values. can_emit_runtime_guard() would refuse
  // here, as converting_lambda_body_ is already set for the whole lambda.
  if (
    current_func_name_.empty() || !current_class_name_.empty() ||
    enclosing_function_node_ == nullptr || !current_block ||
    in_rhs_type_probe_ || in_contract_clause_ || in_lazy_operand_ ||
    !returned_by(field(*enclosing_function_node_, "body"), lambda_node))
    return;

  code_blockt bindings = bind_capture_cells(
    free_variables(lambda_node),
    create_symbol_id().to_string(),
    lambda_id,
    location);
  for (const exprt &binding : bindings.operands())
    add_instruction(binding);
}

code_blockt python_converter::bind_capture_cells(
  const std::set<std::string> &free_names,
  const std::string &enclosing_scope,
  const std::string &func_id,
  const locationt &location)
{
  code_blockt bindings;

  // A Python closure reads the enclosing binding, not a def-time copy, so the
  // cell is only faithful while nothing rebinds the name after the `def`. The
  // enclosing body may bind a local once (necessarily before the def -- a
  // later-only binding has no symbol yet, so the loop below skips it) and a
  // parameter not at all; anything more keeps the scope walk.
  std::map<std::string, std::size_t> writes;
  if (enclosing_function_node_ != nullptr)
    count_bindings(field(*enclosing_function_node_, "body"), writes);

  auto add_static = [&](
                      const std::string &sym_id,
                      const std::string &name,
                      const typet &type,
                      const exprt &init) {
    if (symbolt *existing = symbol_table_.find_symbol(sym_id))
      return symbol_expr(*existing);

    symbolt symbol =
      create_symbol(current_python_file, name, sym_id, location, type);
    symbol.lvalue = true;
    symbol.file_local = true;
    symbol.static_lifetime = true;
    symbol.set_value(migrate_expr(init));
    symbol_table_.add(symbol);
    return symbol_expr(*symbol_table_.find_symbol(sym_id));
  };

  for (const std::string &name : free_names)
  {
    symbolt *source = symbol_table_.find_symbol(enclosing_scope + "@" + name);
    if (source == nullptr || writes[name] > (source->is_parameter ? 0u : 1u))
      continue;

    const typet &cell_type = source->get_type();
    if (!is_cell_type(cell_type))
      continue;

    const std::string cell_id = func_id + "@" + name;
    const exprt cell =
      add_static(cell_id, name, cell_type, gen_zero(cell_type));
    const exprt is_bound = add_static(
      cell_id + "$bound", name + "$bound", bool_type(), gen_boolean(false));
    const exprt source_expr = symbol_expr(*source);

    exprt nondet("sideeffect", cell_type);
    nondet.statement("nondet");

    // A second instantiation that disagrees with the first must not overwrite
    // the cell: `a5 = make_adder(5); a7 = make_adder(7)` share one static
    // symbol, so proving a5(3) == 10 off a7's binding would be unsound.
    code_ifthenelset bind;
    bind.cond() =
      and_exprt(is_bound, not_exprt(equality_exprt(cell, source_expr)));
    bind.then_case() = code_assignt(cell, nondet);
    bind.else_case() = code_assignt(cell, source_expr);
    bind.location() = location;
    bind.location().property("skipped");
    bindings.copy_to_operands(bind);

    code_assignt mark(is_bound, gen_boolean(true));
    mark.location() = location;
    bindings.copy_to_operands(mark);
  }

  return bindings;
}

// A conversion call such as str("abc") yields its argument, so the argument's
// length sizes the target. A method call does not, so it falls through to size
// 0 -- the variable-length char[0] a non-literal argument already gives. Sizing
// by the argument made "x".replace("a", "z") a scalar char (#7376). Only a Call
// carries an array "args", so "func" is present here.
static bool sizes_target_by_first_argument(const nlohmann::json &value)
{
  return value.contains("args") && value["args"].is_array() &&
         value["args"].size() > 0 && value["args"][0].contains("value") &&
         value["args"][0]["value"].is_string() &&
         value["func"].value("_type", "") != "Attribute";
}

size_t python_converter::get_type_size(const nlohmann::json &ast_node)
{
  size_t type_size = 0;

  // Handle lambda functions - they don't have a meaningful size
  if (
    ast_node.contains("value") && ast_node["value"].contains("_type") &&
    ast_node["value"]["_type"] == "Lambda")
    return 0;

  if (ast_node.contains("value") && ast_node["value"].contains("value"))
  {
    // Handle bytes literals
    if (
      ast_node.contains("annotation") &&
      ast_node["annotation"].contains("id") &&
      ast_node["annotation"]["id"] == "bytes")
    {
      if (ast_node["value"].contains("encoded_bytes"))
      {
        const std::string &str =
          ast_node["value"]["encoded_bytes"].get<std::string>();
        std::vector<uint8_t> decoded = base64_decode(str);
        type_size = decoded.size();
      }
      else if (ast_node["value"]["value"].is_string())
      {
        // Direct bytes literal such as b'A'
        type_size = ast_node["value"]["value"].get<std::string>().size();
      }
    }
    else if (ast_node["value"]["value"].is_string())
      type_size = ast_node["value"]["value"].get<std::string>().size();
  }
  else if (sizes_target_by_first_argument(ast_node["value"]))
  {
    type_size = ast_node["value"]["args"][0]["value"].get<std::string>().size();
  }
  else if (
    ast_node["value"].contains("_type") && ast_node["value"]["_type"] == "List")
  {
    type_size = ast_node["value"]["elts"].size();
  }
  // Handle cases where size cannot be determined from AST structure
  else if (
    ast_node["value"].contains("value") &&
    ast_node["value"]["value"].is_string())
  {
    // Fallback for direct string values
    type_size = ast_node["value"]["value"].get<std::string>().size();
  }

  return type_size;
}

symbolt python_converter::create_return_temp_variable(
  const typet &return_type,
  const locationt &location,
  const std::string &func_name)
{
  static int temp_counter = 0;
  temp_counter++;

  symbol_id temp_sid = create_symbol_id();
  std::string temp_name =
    "return_value$_" + func_name + "$" + std::to_string(temp_counter);
  temp_sid.set_object(temp_name);

  symbolt temp_symbol;
  temp_symbol.id = temp_sid.to_string();
  temp_symbol.name = temp_sid.to_string();
  temp_symbol.set_type(migrate_type(return_type));
  temp_symbol.lvalue = true;
  temp_symbol.static_lifetime = false;
  temp_symbol.location = location;
  temp_symbol.mode = "Python";
  temp_symbol.module = location.get_file().as_string();
  temp_symbol.file_local = true;
  temp_symbol.is_extern = false;

  return temp_symbol;
}

bool python_converter::function_has_missing_return_paths(
  const nlohmann::json &function_node)
{
  const auto &body = function_node["body"];
  if (body.empty())
    return true;

  // Check if the last statement is a return
  const auto &last_stmt = body.back();
  if (last_stmt["_type"] == "Return")
    return false;

  // Check for if-else structures at the end
  if (last_stmt["_type"] == "If")
  {
    // Check if both if and else branches have returns
    bool if_has_return = false;
    bool else_has_return = false;

    // Check if branch
    if (!last_stmt["body"].empty())
    {
      const auto &if_last = last_stmt["body"].back();
      if_has_return = (if_last["_type"] == "Return");
    }

    // Check else branch
    if (last_stmt.contains("orelse") && !last_stmt["orelse"].empty())
    {
      const auto &else_last = last_stmt["orelse"].back();
      else_has_return = (else_last["_type"] == "Return");
    }

    return !(if_has_return && else_has_return);
  }

  return true; // No explicit return found
}

/// Constructors ("constructor" return type) and library/import models, whose
/// void calls exist only for side effects, are left as-is; a module the program
/// imports is promoted unless is_model_file() says it is a model (#10112). A
/// model annotated `-> None` is promoted as well, since a caller may bind its
/// result (`r = heapq.heapify(h)`, #10705).
/// Generators (functions containing `yield`) also have an empty return type
/// here but do NOT implicitly return None — calling one yields a generator
/// object — so they must not be promoted.
bool python_converter::returns_implicit_none(
  const nlohmann::json &function_node,
  const code_typet &type)
{
  if (!type.return_type().is_empty() || function_is_generator(function_node))
    return false;
  if (
    !is_loading_models &&
    !(is_importing_module && is_model_file(function_node)))
    return true;
  const nlohmann::json &annotation =
    resolve_return_annotation_node(function_node);
  return annotation.is_object() &&
         annotation.value("_type", "") == "Constant" &&
         annotation.contains("value") && annotation["value"].is_null();
}

bool python_converter::function_is_generator(
  const nlohmann::json &function_node)
{
  // A function is a generator iff its own body contains a `yield` / `yield
  // from` expression. Recurse through nested statement bodies but stop at
  // nested function/lambda scopes: a yield inside those belongs to the inner
  // generator, not this one.
  std::function<bool(const nlohmann::json &)> scan =
    [&](const nlohmann::json &node) -> bool {
    if (node.is_object())
    {
      auto it = node.find("_type");
      if (it != node.end() && it->is_string())
      {
        const std::string &kind = it->get_ref<const std::string &>();
        if (kind == "Yield" || kind == "YieldFrom")
          return true;
        if (
          kind == "FunctionDef" || kind == "AsyncFunctionDef" ||
          kind == "Lambda")
          return false;
      }
      for (const auto &child : node.items())
        if (scan(child.value()))
          return true;
    }
    else if (node.is_array())
    {
      for (const auto &child : node)
        if (scan(child))
          return true;
    }
    return false;
  };

  return scan(function_node["body"]);
}

/// Whether @p value is `|`, `&`, `^`, `<<` or `>>`, which Python defines for
/// ints and not for floats.
static bool is_bitwise_binop(const nlohmann::json &value)
{
  static const std::set<std::string> bitwise{
    "BitOr", "BitAnd", "BitXor", "LShift", "RShift"};
  return value["_type"] == "BinOp" &&
         bitwise.count(value["op"].value("_type", "")) != 0;
}

/// An arithmetic return is taken for a double, a bit operation or a sign on an
/// int literal (`-1`) for an int.
static void
note_expression_return(TypeFlags &flags, const nlohmann::json &value)
{
  if (value["_type"] == "UnaryOp")
  {
    const std::string op = value["op"].value("_type", "");
    const nlohmann::json &operand = value["operand"];
    if (
      (op == "USub" || op == "UAdd") && operand["_type"] == "Constant" &&
      !operand.contains("_bigint") && operand["value"].is_number_integer())
    {
      flags.has_int = true;
      return;
    }
  }
  (is_bitwise_binop(value) ? flags.has_int : flags.has_float) = true;
}

TypeFlags
python_converter::infer_types_from_returns(const nlohmann::json &function_body)
{
  TypeFlags flags;

  std::function<void(const nlohmann::json &)> scan = [&](
                                                       const nlohmann::json
                                                         &body) {
    for (const auto &stmt : body)
    {
      if (stmt["_type"] == "Return" && stmt["value"].is_null())
      {
        // Bare "return" (no value) is semantically "return None"
        flags.has_none = true;
      }
      else if (stmt["_type"] == "Return" && !stmt["value"].is_null())
      {
        const auto &val = stmt["value"];

        if (val["_type"] == "Constant")
        {
          const auto &constant_val = val["value"];
          // Bignum literal (issue #4642): tagged Constants carry `_bigint`
          // alongside a null `value`. Classify as int rather than None so
          // type inference still produces an int return type; the actual
          // overflow diagnostic fires later in get_literal.
          if (val.contains("_bigint"))
            flags.has_int = true;
          else if (constant_val.is_number_float())
            flags.has_float = true;
          else if (constant_val.is_number_integer())
            flags.has_int = true;
          else if (constant_val.is_boolean())
            flags.has_bool = true;
          else if (constant_val.is_null())
            flags.has_none = true;
          else
          {
            // A string/object/array return literal in an Any-typed function
            // cannot be folded into the numeric TypeFlags hierarchy. Don't
            // abort the whole conversion (issue #2848): skip this return so
            // any numeric sibling return still drives the inferred type, and
            // an all-non-numeric body falls back to the caller's default.
            std::string type_name = constant_val.is_string()   ? "string"
                                    : constant_val.is_object() ? "object"
                                    : constant_val.is_array()  ? "array"
                                                               : "unknown";
            log_debug(
              "python",
              "infer_types_from_returns: ignoring unsupported return literal "
              "of type '{}' for Any inference",
              type_name);
          }
        }
        else if (val["_type"] == "BinOp" || val["_type"] == "UnaryOp")
        {
          note_expression_return(flags, val);
        }
        else if (val["_type"] == "Call")
        {
          // For return <func_call>(), look up the called function's returns
          // to infer the value type being propagated through the call
          const auto &func = val["func"];
          bool resolved = false;
          if (func.contains("id") && ast_json)
          {
            std::string called_name = func["id"].get<std::string>();
            const auto &module_body = (*ast_json)["body"];
            for (const auto &item : module_body)
            {
              if (item["_type"] == "FunctionDef" && item["name"] == called_name)
              {
                // Scan the called function's return statements directly
                // (one level only to avoid infinite recursion)
                for (const auto &s : item["body"])
                {
                  if (
                    s["_type"] == "Return" && !s["value"].is_null() &&
                    s["value"]["_type"] == "Constant" &&
                    !s["value"]["value"].is_null())
                  {
                    const auto &cv = s["value"]["value"];
                    if (cv.is_number_float())
                      flags.has_float = true;
                    else if (cv.is_number_integer())
                      flags.has_int = true;
                    else if (cv.is_boolean())
                      flags.has_bool = true;
                    resolved = true;
                  }
                }
                break;
              }
            }
          }
          if (!resolved)
            flags.has_int = true; // Default to int for unresolvable calls
        }
        else if (val["_type"] == "Name")
        {
          // return <variable> — indicates a value return of unknown type
          flags.has_int = true;
        }
      }

      if (stmt.contains("body") && stmt["body"].is_array())
        scan(stmt["body"]);
      if (stmt.contains("orelse") && stmt["orelse"].is_array())
        scan(stmt["orelse"]);
    }
  };

  scan(function_body);
  return flags;
}

namespace
{
bool is_list_literal_value(const nlohmann::json &v)
{
  return v.is_object() && v.contains("_type") &&
         (v["_type"] == "List" || v["_type"] == "ListComp");
}

// Collect names bound to a list value within 'body': either assigned a list
// literal / comprehension, or annotated `list`/`List`. The comprehension
// desugaring runs before return-type inference, so a `return [..][1:]` reaches
// here as `return ESBMC_listcomp_0[1:]` with `ESBMC_listcomp_0: list = [...]`
// hoisted above it — the name must be tracked to recognise the list slice.
void collect_list_bound_names(
  const nlohmann::json &body,
  std::set<std::string> &names)
{
  if (!body.is_array())
    return;

  for (const auto &stmt : body)
  {
    if (!stmt.is_object())
      continue;

    const std::string st = stmt.value("_type", std::string());
    if (
      st == "Assign" && stmt.contains("value") &&
      is_list_literal_value(stmt["value"]) && stmt.contains("targets"))
    {
      for (const auto &tgt : stmt["targets"])
        if (tgt.is_object() && tgt.value("_type", std::string()) == "Name")
          names.insert(tgt.value("id", std::string()));
    }
    else if (st == "AnnAssign" && stmt.contains("target"))
    {
      const bool list_ann =
        stmt.contains("annotation") && stmt["annotation"].is_object() &&
        (stmt["annotation"].value("id", std::string()) == "list" ||
         stmt["annotation"].value("id", std::string()) == "List");
      const bool list_val =
        stmt.contains("value") && is_list_literal_value(stmt["value"]);
      const auto &tgt = stmt["target"];
      if (
        (list_ann || list_val) && tgt.is_object() &&
        tgt.value("_type", std::string()) == "Name")
        names.insert(tgt.value("id", std::string()));
    }

    for (const char *key : {"body", "orelse"})
      if (stmt.contains(key))
        collect_list_bound_names(stmt[key], names);
  }
}

// Return true if a return expression denotes a list value: a list literal /
// comprehension, a name bound to one, or a slice of either (a slice of a list
// is a list, whereas an index t[i] is an element). Used to keep an unannotated,
// list-returning function from defaulting its return type to scalar double,
// which would retype the returned list's elements and break list equality
// (humaneval_62).
bool return_value_is_list(
  const nlohmann::json &val,
  const std::set<std::string> &list_names)
{
  if (!val.is_object() || !val.contains("_type"))
    return false;

  const std::string t = val["_type"].get<std::string>();
  if (t == "List" || t == "ListComp")
    return true;
  if (t == "Name")
    return list_names.count(val.value("id", std::string())) > 0;
  if (
    t == "Subscript" && val.contains("slice") && val["slice"].is_object() &&
    val["slice"].value("_type", std::string()) == "Slice" &&
    val.contains("value"))
    return return_value_is_list(val["value"], list_names);

  return false;
}

// Return true if any return statement in 'body' returns a list value. Mirrors
// the body/orelse recursion of infer_types_from_returns so the two agree on the
// statement set being inspected.
bool body_returns_list_value(const nlohmann::json &body)
{
  std::set<std::string> list_names;
  collect_list_bound_names(body, list_names);

  std::function<bool(const nlohmann::json &)> check =
    [&](const nlohmann::json &b) -> bool {
    if (!b.is_array())
      return false;
    for (const auto &stmt : b)
    {
      if (!stmt.is_object())
        continue;
      if (
        stmt.value("_type", std::string()) == "Return" &&
        stmt.contains("value") && !stmt["value"].is_null() &&
        return_value_is_list(stmt["value"], list_names))
        return true;
      for (const char *key : {"body", "orelse"})
        if (stmt.contains(key) && check(stmt[key]))
          return true;
    }
    return false;
  };

  return check(body);
}

// The call's first argument, if it is an integer Constant.
std::optional<size_t> get_constant_int_arg0(const nlohmann::json &call)
{
  if (!call.contains("args") || call["args"].empty())
    return std::nullopt;

  const auto &arg0 = call["args"][0];
  if (!arg0.is_object() || arg0.value("_type", std::string()) != "Constant")
    return std::nullopt;

  if (!arg0.contains("value") || !arg0["value"].is_number_integer())
    return std::nullopt;

  return static_cast<size_t>(arg0["value"].get<long long>());
}

// The call's first argument's element count, if it is a List literal.
std::optional<size_t> get_list_arg0_size(const nlohmann::json &call)
{
  if (!call.contains("args") || call["args"].empty())
    return std::nullopt;

  const auto &arg0 = call["args"][0];
  if (!arg0.is_object() || arg0.value("_type", std::string()) != "List")
    return std::nullopt;

  if (!arg0.contains("elts"))
    return std::nullopt;

  return arg0["elts"].size();
}

// A statically-known byte length for a single return expression: a b"..."
// literal, nondet_bytes(N) or bytes(N) with a constant N, or a bytes([...])
// literal (sized by element count). Anything else (a variable, a slice, string
// decoding, ...) returns nullopt -- the fixed-size array representation for
// bytes needs a concrete size, and there is no general way to derive one from
// an arbitrary expression.
std::optional<size_t> try_get_constant_bytes_length(const nlohmann::json &val)
{
  if (val.is_object() && val.contains("encoded_bytes"))
    return base64_decode(val["encoded_bytes"].get<std::string>()).size();

  if (!val.is_object() || val.value("_type", std::string()) != "Call")
    return std::nullopt;

  if (
    !val.contains("func") || !val["func"].is_object() ||
    !val["func"].contains("id"))
    return std::nullopt;

  const std::string &callee = val["func"]["id"].get<std::string>();
  if (callee != "nondet_bytes" && callee != "bytes")
    return std::nullopt;

  if (auto len = get_constant_int_arg0(val))
    return len;

  if (callee == "bytes")
    return get_list_arg0_size(val);

  return std::nullopt;
}

// Updates `result`/`ambiguous` from a single statement, if it is a `Return`
// with a value. A value of unknown length makes the size ambiguous: sizing the
// return type from the other returns would truncate it.
static void record_bytes_return_length(
  const nlohmann::json &stmt,
  std::optional<size_t> &result,
  bool &ambiguous)
{
  if (
    stmt.value("_type", std::string()) != "Return" || !stmt.contains("value") ||
    stmt["value"].is_null())
    return;

  auto len = try_get_constant_bytes_length(stmt["value"]);
  if (!len || (result && *result != *len))
    ambiguous = true;
  else
    result = len;
}

// Every nested statement block reachable from `stmt`, stopping at a nested
// `def`, whose own returns belong to it.
static void for_each_nested_block(
  const nlohmann::json &stmt,
  const std::function<void(const nlohmann::json &)> &visit)
{
  for (const char *key : {"body", "orelse", "finalbody"})
    if (stmt.contains(key))
      visit(stmt[key]);
  if (stmt.contains("handlers") && stmt["handlers"].is_array())
    for (const auto &handler : stmt["handlers"])
      if (handler.is_object() && handler.contains("body"))
        visit(handler["body"]);
}

// The concrete bytes length for a `-> bytes` function, inferred from every
// return statement in 'body'. nullopt when a return has no statically known
// length, or when two returns disagree on it -- a fixed-size array cannot
// encode a length that varies at runtime, so the caller rejects the function
// cleanly rather than guessing a size.
std::optional<size_t> infer_bytes_return_size(const nlohmann::json &body)
{
  std::optional<size_t> result;
  bool ambiguous = false;

  std::function<void(const nlohmann::json &)> scan =
    [&](const nlohmann::json &b) {
      if (!b.is_array() || ambiguous)
        return;
      for (const auto &stmt : b)
      {
        if (!stmt.is_object() || ambiguous)
          continue;
        // A nested `def`'s own returns belong to it, not the enclosing
        // function; do not descend into its body.
        if (stmt.value("_type", std::string()) == "FunctionDef")
          continue;
        record_bytes_return_length(stmt, result, ambiguous);
        for_each_nested_block(stmt, scan);
      }
    };

  scan(body);
  return ambiguous ? std::nullopt : result;
}

// Resolve a `-> <return_type>` annotation not already special-cased by the
// caller's if/else chain (list/dict/str/Tuple/Callable/Optional/...). bytes
// needs the function's own body to infer a concrete array size (see
// infer_bytes_return_size); every other name defers entirely to
// type_handler::get_typet, exactly as before this function existed.
typet resolve_generic_return_type(
  const std::string &return_type,
  const nlohmann::json &function_node,
  const type_handler &type_handler_)
{
  if (return_type == "bytes")
  {
    std::optional<size_t> size = infer_bytes_return_size(function_node["body"]);
    if (!size)
      throw std::runtime_error(
        "cannot determine the length of a `-> bytes` return value for '" +
        function_node.value("name", std::string()) + "'");
    return type_handler_.get_typet("bytes", *size);
  }

  return type_handler_.get_typet(return_type);
}
} // namespace

// Return true if 'param_name' has any attribute written (x.attr = ...)
// anywhere in 'body' (recursive scan over nested blocks).
/// A subscripted annotation spelled with either of @p name or @p alt, e.g.
/// `Tuple[int, str]` -- the form that carries arguments, as opposed to a bare
/// `Tuple`.
static bool is_subscripted_as(
  const nlohmann::json &return_type,
  const nlohmann::json &node,
  const char *name,
  const char *alt = nullptr)
{
  if (node["_type"] != "Subscript")
    return false;
  return return_type == name || (alt && return_type == alt);
}

static bool param_is_mutated_in_body(
  const std::string &param_name,
  const nlohmann::json &body)
{
  if (!body.is_array())
    return false;

  for (const auto &stmt : body)
  {
    if (!stmt.is_object())
      continue;

    const std::string &stype =
      stmt.contains("_type") ? stmt["_type"].get<std::string>() : "";

    // x.attr = value  (plain assignment)
    if (stype == "Assign" && stmt.contains("targets"))
    {
      for (const auto &tgt : stmt["targets"])
      {
        if (
          tgt.contains("_type") && tgt["_type"] == "Attribute" &&
          tgt.contains("value") && tgt["value"].contains("_type") &&
          tgt["value"]["_type"] == "Name" && tgt["value"].contains("id") &&
          tgt["value"]["id"] == param_name)
          return true;
      }
    }
    // x.attr: T = value  (annotated assignment)
    else if (stype == "AnnAssign" && stmt.contains("target"))
    {
      const auto &tgt = stmt["target"];
      if (
        tgt.contains("_type") && tgt["_type"] == "Attribute" &&
        tgt.contains("value") && tgt["value"].contains("_type") &&
        tgt["value"]["_type"] == "Name" && tgt["value"].contains("id") &&
        tgt["value"]["id"] == param_name)
        return true;
    }

    // Recurse into nested blocks (if/while/for bodies, else branches)
    for (const char *key : {"body", "orelse", "handlers", "finalbody"})
    {
      if (stmt.contains(key) && stmt[key].is_array())
      {
        if (param_is_mutated_in_body(param_name, stmt[key]))
          return true;
      }
    }
  }
  return false;
}

// Collect the names of `self.<attr>` slots that `param_name` is stored
// into anywhere in `body` (recursive). When such an attribute is itself
// pointer-typed (see get_attributes_from_self / GitHub #4831), the
// parameter value used as the RHS must also be a pointer — otherwise the
// field-store creates a pointer/struct mismatch when downstream code
// reassigns the same attribute via a chained reference.
static void collect_self_attr_stores_of_param(
  const std::string &param_name,
  const nlohmann::json &body,
  std::vector<std::string> &out)
{
  if (!body.is_array())
    return;

  auto rhs_is_param = [&](const nlohmann::json &v) {
    return v.is_object() && v.value("_type", "") == "Name" &&
           v.contains("id") && v["id"] == param_name;
  };
  auto extract_self_attr = [](const nlohmann::json &t) -> std::string {
    if (
      t.is_object() && t.value("_type", "") == "Attribute" &&
      t.contains("value") && t["value"].is_object() &&
      t["value"].value("_type", "") == "Name" && t["value"].contains("id") &&
      t["value"]["id"] == "self" && t.contains("attr") && t["attr"].is_string())
      return t["attr"].get<std::string>();
    return "";
  };

  for (const auto &stmt : body)
  {
    if (!stmt.is_object())
      continue;

    const std::string &stype =
      stmt.contains("_type") ? stmt["_type"].get<std::string>() : "";

    // self.attr = param  (plain assignment)
    if (
      stype == "Assign" && stmt.contains("targets") && stmt.contains("value") &&
      rhs_is_param(stmt["value"]))
    {
      for (const auto &tgt : stmt["targets"])
      {
        const std::string name = extract_self_attr(tgt);
        if (!name.empty())
          out.push_back(name);
      }
    }
    // self.attr: T = param  (annotated assignment)
    else if (
      stype == "AnnAssign" && stmt.contains("target") &&
      stmt.contains("value") && rhs_is_param(stmt["value"]))
    {
      const std::string name = extract_self_attr(stmt["target"]);
      if (!name.empty())
        out.push_back(name);
    }

    // Recurse into nested blocks
    for (const char *key : {"body", "orelse", "handlers", "finalbody"})
    {
      if (stmt.contains(key) && stmt[key].is_array())
        collect_self_attr_stores_of_param(param_name, stmt[key], out);
    }
  }
}

/// True for `a, b = x` / `first, *rest = x`, which iterates `x`. Unpacking is
/// evidence that a parameter is a sequence, but on its own it says nothing
/// about the element type, so it is used only where the call sites agree on
/// one (see seed_unpacked_param_type).
static bool
node_unpacks_param(const std::string &param_name, const nlohmann::json &node)
{
  if (node.value("_type", "") != "Assign" || !node.contains("value"))
    return false;

  const nlohmann::json &value = node["value"];
  if (
    !value.is_object() || value.value("_type", "") != "Name" ||
    value.value("id", "") != param_name)
    return false;

  if (!node.contains("targets") || !node["targets"].is_array())
    return false;

  for (const auto &target : node["targets"])
  {
    const std::string kind =
      target.is_object() ? target.value("_type", "") : "";
    if (kind == "Tuple" || kind == "List")
      return true;
  }
  return false;
}

/// True if `node` anywhere within it unpacks `param_name`; the unpacking is
/// commonly guarded (`if xs: first, *rest = xs`), so this has to look inside
/// nested statements rather than only at the top level of the body.
static bool
body_unpacks_param(const std::string &param_name, const nlohmann::json &node)
{
  if (node.is_array())
  {
    for (const auto &child : node)
      if (body_unpacks_param(param_name, child))
        return true;
    return false;
  }

  if (!node.is_object())
    return false;

  if (node_unpacks_param(param_name, node))
    return true;

  // A nested function rebinds the name, so its body is not evidence here.
  const std::string kind = node.value("_type", "");
  if (kind == "FunctionDef" || kind == "AsyncFunctionDef" || kind == "Lambda")
    return false;

  for (const char *key : {"body", "orelse", "finalbody"})
    if (node.contains(key) && body_unpacks_param(param_name, node[key]))
      return true;
  return false;
}

static bool node_uses_param_as_list_like(
  const std::string &param_name,
  const nlohmann::json &node)
{
  if (!node.is_object())
    return false;

  if (node.contains("_type") && node["_type"].is_string())
  {
    const std::string node_type = node["_type"].get<std::string>();

    // x[i]
    if (
      node_type == "Subscript" && node.contains("value") &&
      node["value"].is_object() && node["value"].value("_type", "") == "Name" &&
      node["value"].value("id", "") == param_name)
      return true;

    if (node_type == "Call")
    {
      // len(x)
      if (
        node.contains("func") && node["func"].is_object() &&
        node["func"].value("_type", "") == "Name" &&
        node["func"].value("id", "") == "len" && node.contains("args") &&
        node["args"].is_array() && !node["args"].empty() &&
        node["args"][0].is_object() &&
        node["args"][0].value("_type", "") == "Name" &&
        node["args"][0].value("id", "") == param_name)
      {
        return true;
      }

      // x.append(...), x.pop(...), ...
      if (
        node.contains("func") && node["func"].is_object() &&
        node["func"].value("_type", "") == "Attribute" &&
        node["func"].contains("value") && node["func"]["value"].is_object() &&
        node["func"]["value"].value("_type", "") == "Name" &&
        node["func"]["value"].value("id", "") == param_name &&
        node["func"].contains("attr") && node["func"]["attr"].is_string())
      {
        const std::string attr = node["func"]["attr"].get<std::string>();
        if (
          attr == "append" || attr == "extend" || attr == "insert" ||
          attr == "pop" || attr == "remove" || attr == "clear" ||
          attr == "sort" || attr == "reverse")
          return true;
      }
    }
  }

  for (auto it = node.begin(); it != node.end(); ++it)
  {
    const auto &child = it.value();
    if (child.is_object())
    {
      if (node_uses_param_as_list_like(param_name, child))
        return true;
    }
    else if (child.is_array())
    {
      for (const auto &elem : child)
      {
        if (elem.is_object() && node_uses_param_as_list_like(param_name, elem))
          return true;
      }
    }
  }

  return false;
}

static bool param_is_list_like_in_body(
  const std::string &param_name,
  const nlohmann::json &body)
{
  if (!body.is_array())
    return false;

  for (const auto &stmt : body)
  {
    if (node_uses_param_as_list_like(param_name, stmt))
      return true;
  }

  return false;
}

// The pre-decay shape of a 2-D+ numpy array parameter, or nullopt for a
// non-numpy or rank <2 one. register_function_argument's own row-pointer
// decay (further down) keeps only the row shape, so this is captured ahead
// of that decay and recorded into numpy_param_shapes_ once the parameter's
// id is known. Split out to keep register_function_argument's own decision
// count down.
static std::optional<std::vector<std::size_t>> numpy_param_full_shape_of(
  bool numpy_array_param,
  const typet &arg_type,
  const type_handler &type_handler)
{
  if (!numpy_array_param || !arg_type.is_array())
    return std::nullopt;

  std::vector<int> dims = type_handler.get_array_type_shape(arg_type);
  if (dims.size() < 2)
    return std::nullopt;

  return std::vector<std::size_t>(dims.begin(), dims.end());
}

// True for a `np.array([...])` call node with a literal list argument whose
// shape `type_handler::get_typet` can already resolve.
static bool is_numpy_array_literal_call(const nlohmann::json &node)
{
  if (!node.is_object() || node.value("_type", "") != "Call")
    return false;

  const auto &func = node["func"];
  if (
    func.value("_type", "") != "Attribute" ||
    func.value("attr", "") != "array" || !func.contains("value") ||
    func["value"].value("id", "") != "np")
    return false;

  return node.contains("args") && node["args"].is_array() &&
         !node["args"].empty() && node["args"][0].value("_type", "") == "List";
}

// A literal: a constant, a negated one, a tuple of them, or a dtype name.
static bool is_literal_node(const nlohmann::json &node)
{
  const std::string kind = node.value("_type", "");
  if (kind == "Constant")
    return true;
  if (kind == "UnaryOp")
    return node["operand"].value("_type", "") == "Constant";
  if (kind == "Tuple")
    return std::all_of(
      node["elts"].begin(), node["elts"].end(), [](const auto &e) {
        return is_literal_node(e);
      });
  return kind == "Name" ||
         (kind == "Attribute" && node["value"].value("id", "") == "np");
}

// `np.zeros(3)`, `np.full((2, 2), 7)`, `np.arange(4)`...: a constructor other
// than np.array whose arguments are all literals.
static bool is_numpy_literal_constructor(const nlohmann::json &node)
{
  static const std::set<std::string> constructors = {
    "zeros", "ones", "full", "empty", "arange", "eye", "identity", "linspace"};
  if (!node.is_object() || node.value("_type", "") != "Call")
    return false;
  const auto &func = node["func"];
  if (
    func.value("_type", "") != "Attribute" ||
    func["value"].value("id", "") != "np" ||
    constructors.count(func.value("attr", "")) == 0)
    return false;
  for (const auto &arg : node.value("args", nlohmann::json::array()))
    if (!is_literal_node(arg))
      return false;
  for (const auto &kw : node.value("keywords", nlohmann::json::array()))
    if (!is_literal_node(kw["value"]))
      return false;
  return true;
}

// True when any element of `args` is not a literal Constant -- used for
// `np.arange(...)`, whose output length depends on every numeric argument
// given (start/stop/step), unlike the other constructors' single shape
// argument.
static bool numpy_arange_length_is_symbolic(const nlohmann::json &args)
{
  for (const auto &arg : args)
    if (arg.value("_type", "") != "Constant")
      return true;
  return false;
}

// True when `ctor_call` is `np.linspace(...)` and its length-determining
// `num` argument (3rd positional, or the `num=` keyword; literal 50 when
// neither is given) is not a literal Constant.
static bool numpy_linspace_length_is_symbolic(const nlohmann::json &ctor_call)
{
  if (ctor_call["args"].size() >= 3)
    return ctor_call["args"][2].value("_type", "") != "Constant";
  if (ctor_call.contains("keywords"))
    for (const auto &kw : ctor_call["keywords"])
      if (kw.value("arg", "") == "num")
        return kw["value"].value("_type", "") != "Constant";
  return false;
}

// True when `ctor_call`'s shape is not made entirely of literal Constants --
// e.g. `np.ones(n)` for a variable `n`, as opposed to `np.ones(3)`. The
// converter has no static value for such a shape, so a parameter fed this
// call cannot be typed as a concrete array. `arange`/`linspace` derive their
// output length from different arguments than the other constructors'
// single shape argument (args[0], a scalar for 1-D or a Tuple for 2-D+), so
// they are checked separately.
static bool numpy_ctor_shape_arg_is_symbolic(const nlohmann::json &ctor_call)
{
  if (!ctor_call.contains("args") || !ctor_call["args"].is_array())
    return false;

  const std::string ctor_name =
    ctor_call.contains("func") && ctor_call["func"].is_object()
      ? ctor_call["func"].value("attr", "")
      : "";
  if (ctor_name == "arange")
    return numpy_arange_length_is_symbolic(ctor_call["args"]);
  if (ctor_name == "linspace")
    return numpy_linspace_length_is_symbolic(ctor_call);

  if (ctor_call["args"].empty())
    return false;

  const nlohmann::json &shape_arg = ctor_call["args"][0];
  const std::string type = shape_arg.value("_type", "");
  if (type == "Constant")
    return false;
  if (type == "Tuple" && shape_arg.contains("elts"))
  {
    for (const auto &elt : shape_arg["elts"])
      if (elt.value("_type", "") != "Constant")
        return true;
    return false;
  }
  return true;
}

// Recursively collects every `Return` statement reachable in `body` without
// crossing into a nested function scope (FunctionDef/AsyncFunctionDef/
// Lambda) -- a return inside an if/try/for still belongs to the enclosing
// function, but one inside a nested def does not.
static void collect_reachable_returns(
  const nlohmann::json &body,
  std::vector<const nlohmann::json *> &out)
{
  if (!body.is_array())
    return;

  for (const auto &stmt : body)
  {
    if (!stmt.is_object())
      continue;

    const std::string type = stmt.value("_type", "");
    if (type == "Return")
    {
      out.push_back(&stmt);
      continue;
    }
    if (type == "FunctionDef" || type == "AsyncFunctionDef" || type == "Lambda")
      continue;

    for (const char *key : {"body", "orelse", "finalbody"})
      if (stmt.contains(key))
        collect_reachable_returns(stmt[key], out);

    if (stmt.contains("handlers"))
      for (const auto &handler : stmt["handlers"])
        if (handler.contains("body"))
          collect_reachable_returns(handler["body"], out);
  }
}

// `np.array(...)` returned by a user function on every reachable path:
// recognizes `def make(): return np.array([...])` at a call site like
// `process(make())`, the same shape try_infer_numpy_param_type already
// resolves for a literal or forwarded-parameter argument. Every Return
// reachable without crossing a nested function scope must return a supported
// array literal of the *same* shape; a branching function with divergent or
// unsupported shapes, or no return at all, is declined rather than guessing.
static bool numpy_array_literal_return(
  const nlohmann::json &func_def,
  nlohmann::json &out_literal_call,
  const type_handler &type_handler)
{
  std::vector<const nlohmann::json *> returns;
  collect_reachable_returns(func_def["body"], returns);
  if (returns.empty())
    return false;

  std::optional<typet> shape_type;
  const nlohmann::json *first_call = nullptr;
  for (const nlohmann::json *ret : returns)
  {
    if (
      !ret->contains("value") || !is_numpy_array_literal_call((*ret)["value"]))
      return false; // a reachable return without a fixed-shape literal:
                    // declined

    const nlohmann::json &call = (*ret)["value"];
    typet this_type = type_handler.get_typet(call["args"][0]);
    if (!shape_type)
    {
      shape_type = this_type;
      first_call = &call;
    }
    else if (*shape_type != this_type)
      return false; // divergent shapes across returns: declined
  }

  out_literal_call = *first_call;
  return true;
}

static bool is_number_literal(const nlohmann::json &node)
{
  const nlohmann::json &value =
    node.value("_type", "") == "UnaryOp" ? node["operand"] : node;
  return value.value("_type", "") == "Constant" && value.contains("value") &&
         value["value"].is_number();
}

// The function's only return when it is `a / 2` over a literal array, written
// inline or bound once to a local.
static const nlohmann::json *elementwise_return(const nlohmann::json &func_def)
{
  std::vector<const nlohmann::json *> returns;
  collect_reachable_returns(func_def["body"], returns);
  if (returns.size() != 1 || !returns[0]->contains("value"))
    return nullptr;
  const nlohmann::json &value = (*returns[0])["value"];
  return value.value("_type", "") == "BinOp" &&
             (is_number_literal(value["left"]) ||
              is_number_literal(value["right"]))
           ? &value
           : nullptr;
}

static typet with_element_type(const typet &type, const typet &element)
{
  if (!type.is_array())
    return element;
  array_typet array = to_array_type(type);
  array.subtype() = with_element_type(array.subtype(), element);
  return array;
}

static bool yields_float(const nlohmann::json &binop)
{
  const auto is_float = [](const nlohmann::json &node) {
    const nlohmann::json &value =
      node.value("_type", "") == "UnaryOp" ? node["operand"] : node;
    return value.contains("value") && value["value"].is_number_float();
  };
  return binop["op"].value("_type", "") == "Div" || is_float(binop["left"]) ||
         is_float(binop["right"]);
}

static void collect_call_sites(
  const nlohmann::json &node,
  const std::string &enclosing_function,
  std::vector<numpy_param_call_site> &out)
{
  if (node.is_array())
  {
    for (const auto &elem : node)
      collect_call_sites(elem, enclosing_function, out);
    return;
  }

  if (!node.is_object())
    return;

  if (node.value("_type", "") == "Call")
    out.push_back({&node, enclosing_function});

  std::string next_enclosing = enclosing_function;
  if (node.value("_type", "") == "FunctionDef" && node.contains("name"))
    next_enclosing = node["name"].get<std::string>();

  for (auto it = node.begin(); it != node.end(); ++it)
  {
    if (it.value().is_object() || it.value().is_array())
      collect_call_sites(it.value(), next_enclosing, out);
  }
}

// Finds a module-level `FunctionDef` node named `name`.
static const nlohmann::json *
find_function_def(const nlohmann::json &module_body, const std::string &name)
{
  for (const auto &stmt : module_body)
  {
    if (
      stmt.value("_type", "") == "FunctionDef" &&
      stmt.value("name", "") == name)
      return &stmt;
  }
  return nullptr;
}

static bool is_integer_valued(const nlohmann::json &value)
{
  if (!value.is_object())
    return false;
  if (value.value("_type", "") == "Constant")
    return value.contains("value") && value["value"].is_number_integer();
  static const std::set<std::string> integer_calls = {
    "nondet_int", "int", "len"};
  return value.value("_type", "") == "Call" &&
         value["func"].value("_type", "") == "Name" &&
         integer_calls.count(value["func"].value("id", "")) != 0;
}

// True when this single node binds `name` to a visibly integer value: an
// `int` annotation (parameter or variable), an integer literal,
// `nondet_int()`/`int()`/`len()`, or a `range` loop target.
static bool
statement_binds_integer(const std::string &name, const nlohmann::json &node)
{
  const std::string type = node.value("_type", "");
  if (type == "arg")
    return node.value("arg", "") == name && node.contains("annotation") &&
           node["annotation"].is_object() &&
           node["annotation"].value("id", "") == "int";
  if (type == "AnnAssign")
    return is_name(node["target"], name) &&
           node["annotation"].value("id", "") == "int";
  if (type == "For")
    return is_name(node["target"], name) &&
           node["iter"].value("_type", "") == "Call" &&
           node["iter"]["func"].value("id", "") == "range";
  if (type != "Assign" || !node.contains("targets"))
    return false;
  for (const auto &target : node["targets"])
    if (is_name(target, name) && is_integer_valued(node["value"]))
      return true;
  return false;
}

// True when anything in `node` binds `name` to an integer. Such a name
// indexes positions, never a mask.
static bool
binds_integer_index(const std::string &name, const nlohmann::json &node)
{
  if (node.is_object() && statement_binds_integer(name, node))
    return true;
  if (!node.is_object() && !node.is_array())
    return false;
  for (const auto &child : node)
    if (binds_integer_index(name, child))
      return true;
  return false;
}

// `a[idx]` with bare names on both sides, `param_name` being one of them and
// `idx` not visibly an integer.
static bool is_variable_index_subscript_of(
  const std::string &param_name,
  const nlohmann::json &node,
  const nlohmann::json &function)
{
  if (
    node.value("_type", "") != "Subscript" || !node.contains("value") ||
    !node.contains("slice") || node["value"].value("_type", "") != "Name" ||
    node["slice"].value("_type", "") != "Name")
    return false;
  const std::string index = node["slice"].value("id", "");
  return (node["value"].value("id", "") == param_name || index == param_name) &&
         !binds_integer_index(index, function);
}

// True when `param_name` is ever the *base* or the (bare-variable) *index*
// of a Subscript node anywhere in `node` -- i.e. it plays either role in an
// `a[mask]` pattern (fancy/boolean-mask indexing).
// Ordinary C-style array-to-pointer decay (pointer-to-element, or
// pointer-to-row for a 2-D array) erases enough shape information that a
// mask array is indistinguishable from a scalar pointer, so a parameter
// flagged here decays to pointer-to-*whole-array* instead (see
// register_function_argument), preserving its length/rank for the
// SUBSCRIPT converter to recognize.
static bool param_used_in_variable_index_subscript(
  const std::string &param_name,
  const nlohmann::json &node,
  const nlohmann::json &function)
{
  if (!node.is_object() && !node.is_array())
    return false;
  if (
    node.is_object() &&
    is_variable_index_subscript_of(param_name, node, function))
    return true;
  for (const auto &child : node)
    if (param_used_in_variable_index_subscript(param_name, child, function))
      return true;
  return false;
}

/// Element type a bare `list` parameter receives, taken from the call sites
/// that can be resolved statically. `list` alone carries no element type, so
/// a subscript of such a parameter otherwise reads as Any and neither
/// arithmetic nor equality on the result behaves (#7187). Every resolvable
/// call site must agree, so a second caller passing a different element type
/// cannot silently inherit the first one's.
/// The list literal a call argument denotes, directly or through the binding
/// of a Name. Returns false when the argument is not a statically resolvable
/// list.
static bool list_literal_for_call_arg(
  const nlohmann::json &arg,
  const std::string &enclosing_function,
  const nlohmann::json &ast,
  nlohmann::json &out)
{
  if (!arg.is_object())
    return false;

  out = arg;
  if (arg.value("_type", "") == "Name" && arg.contains("id"))
  {
    const nlohmann::json decl = json_utils::find_var_decl(
      arg["id"].get<std::string>(), enclosing_function, ast);
    if (
      !decl.is_object() || !decl.contains("value") ||
      !decl["value"].is_object())
      return false;
    out = decl["value"];
  }

  return out.value("_type", "") == "List";
}

/// Whether \p name appears in \p node, at least once, and only as an operand
/// of a single `==` or `!=`.
static bool
only_compared_for_equality(const nlohmann::json &node, const std::string &name)
{
  bool compared = false;
  std::function<bool(const nlohmann::json &)> walk =
    [&](const nlohmann::json &n) -> bool {
    if (!n.is_object() && !n.is_array())
      return true;
    if (n.is_object() && n.value("_type", "") == "Name")
      return n.value("id", "") != name;
    if (
      n.is_object() && n.value("_type", "") == "Compare" &&
      n["ops"].size() == 1 &&
      (n["ops"][0].value("_type", "") == "Eq" ||
       n["ops"][0].value("_type", "") == "NotEq"))
    {
      for (const nlohmann::json *side : {&n["left"], &n["comparators"][0]})
      {
        if (side->value("_type", "") == "Name" && side->value("id", "") == name)
          compared = true;
        else if (!walk(*side))
          return false;
      }
      return true;
    }
    return std::all_of(n.begin(), n.end(), walk);
  };
  return walk(node) && compared;
}

/// Refines one unannotated (Any) parameter to the list model when the body
/// or the call sites show it holds a list, and records the element type when
/// one is known.
void python_converter::refine_any_param_to_list(
  code_typet::argumentt &param_arg,
  const nlohmann::json &body,
  const std::string &func_name,
  size_t param_index)
{
  const std::string param_name = param_arg.get_base_name().as_string();
  if (param_name == "self" || param_name == "cls" || param_name.empty())
    return;
  if (!python_expr::is_void_pointer(param_arg.type()))
    return;

  const std::string param_id = param_arg.cmt_identifier().as_string();
  typet elem_type;
  // A list the annotator could not type, such as [10, "-"], is still a list
  // when every call passes a display, provided its elements get recorded.
  // Only an equality reads it through the recorded tags (#8898).
  const bool list_like =
    param_is_list_like(param_name, body, func_name, param_index, elem_type);
  if (
    !list_like &&
    (!only_compared_for_equality(body, param_name) ||
     !called_only_with_flat_list_displays(func_name, param_index)))
    return;
  const bool seeded = !param_id.empty() && seed_mixed_call_site_elements(
                                             param_id, func_name, param_index);
  if (!list_like && !seeded)
    return;

  param_arg.type() = type_handler_.get_list_type();

  if (param_id.empty())
    return;
  if (symbolt *param_sym = symbol_table_.find_symbol(param_id))
    python_expr::set_symbol_type_if_carried(*param_sym, param_arg.type());
  if (seeded)
    return;
  if (elem_type != typet())
    element_type_registry_.record(param_id, "", elem_type);
  else
    record_call_site_displays(param_id, func_name, param_index);
}

/// Records the element types of the list displays every call of \p func_name
/// passes as parameter \p param_index, such as `items` in k(*d) over
/// t([1, [[60, 10]]]), where each is an element of a list parameter (#8914).
void python_converter::record_call_site_displays(
  const std::string &param_id,
  const std::string &func_name,
  size_t param_index)
{
  std::vector<nlohmann::json> literals;
  bool direct = true;
  if (
    call_site_list_literals(func_name, param_index, literals, direct, 0) &&
    direct && !literals.empty() &&
    param_keeps_positions(func_name, param_index, true))
    record_literal_elements(param_id, literals, false);
}

/// Whether an unannotated parameter should be refined to the list model.
/// Body usage (`len(x)`, `x[i]`, a list mutator) is enough on its own.
/// Unpacking (`first, *rest = x`) shows the parameter is a sequence but not
/// what it holds, so it counts only when the call sites agree on an element
/// type -- without one the elements read back untyped, which turns the
/// unpacking's clean refusal into a wrong verdict (quixbugs powerset).
/// `elem_type` receives that agreed type, or stays nil.
bool python_converter::param_is_list_like(
  const std::string &param_name,
  const nlohmann::json &body,
  const std::string &func_name,
  size_t param_index,
  typet &elem_type) const
{
  if (param_is_list_like_in_body(param_name, body))
    return true;

  return body_unpacks_param(param_name, body) &&
         infer_list_elem_type_from_call_sites(
           func_name, param_index, elem_type);
}

/// Records the element type of a list-annotated parameter, so a subscript of
/// it reads at the right type. `list[T]` states it; a bare `list` has it
/// recovered from the call sites (#7187).
void python_converter::seed_list_param_element_type(
  const nlohmann::json &element,
  const symbol_id &id,
  const std::string &arg_id,
  size_t param_index)
{
  const nlohmann::json &annotation = element["annotation"];
  const std::string kind = annotation.value("_type", "");
  // Call sites mixing strings and numbers decide over an annotation the
  // annotator inferred from a first element.
  if (
    current_class_name_.empty() &&
    seed_mixed_call_site_elements(arg_id, id.get_function(), param_index))
    return;

  if (
    kind == "Subscript" && annotation.contains("value") &&
    annotation["value"].contains("id"))
  {
    const std::string container = annotation["value"]["id"].get<std::string>();
    if (container != "List" && container != "list")
      return;
    const typet elem_type = type_handler_.get_list_type(element).subtype();
    if (!elem_type.is_empty())
      element_type_registry_.record(arg_id, "", elem_type);
    return;
  }

  const std::string ann_id = annotation.value("id", "");
  if (
    kind != "Name" || (ann_id != "list" && ann_id != "List") ||
    !current_class_name_.empty())
    return;

  typet elem_type;
  if (
    infer_list_elem_type_from_call_sites(
      id.get_function(), param_index, elem_type))
    element_type_registry_.record(arg_id, "", elem_type);
}

static bool is_unsigned_constant(const nlohmann::json &node)
{
  return node.is_object() && node.value("_type", "") == "Constant" &&
         node.value("value", nlohmann::json()).is_number_unsigned();
}

static bool only_reads_fixed_positions(
  const nlohmann::json &node,
  const std::string &name,
  bool any_index = false);

/// Whether \p node reads one element of \p name at a non-negative constant
/// index, or at any index that leaves \p name alone when \p any_index, or
/// takes its length.
static bool reads_fixed_position(
  const nlohmann::json &node,
  const std::string &name,
  bool any_index)
{
  const std::string kind = node.value("_type", "");
  const nlohmann::json none = nlohmann::json::object();
  if (kind == "Subscript")
    return is_name(node.value("value", none), name) &&
           node.value("ctx", none).value("_type", "") == "Load" &&
           (any_index
              ? only_reads_fixed_positions(node["slice"], name, any_index)
              : is_unsigned_constant(node.value("slice", none)));
  const nlohmann::json args = node.value("args", nlohmann::json::array());
  return kind == "Call" && node.value("func", none).value("id", "") == "len" &&
         args.size() == 1 && is_name(args[0], name);
}

/// Whether every use of \p name in \p node reads one element at a
/// non-negative constant index (any index with \p any_index) or takes its
/// length. Such a list keeps the elements, and positions, its call sites gave
/// it, so a constant index names one of them.
static bool only_reads_fixed_positions(
  const nlohmann::json &node,
  const std::string &name,
  bool any_index)
{
  if (!node.is_object() && !node.is_array())
    return true;
  if (is_name(node, name))
    return false;
  if (node.is_object() && reads_fixed_position(node, name, any_index))
    return true;
  return std::all_of(node.begin(), node.end(), [&](const nlohmann::json &n) {
    return only_reads_fixed_positions(n, name, any_index);
  });
}

/// Whether \p name appears in \p node only as the callee of a direct call,
/// so the calls collect_call_sites finds are every way it receives arguments.
static bool
only_called_directly(const nlohmann::json &node, const std::string &name)
{
  if (!node.is_object() && !node.is_array())
    return true;
  if (is_name(node, name))
    return false;
  const bool is_call = node.is_object() && node.value("_type", "") == "Call";
  return std::all_of(node.items().begin(), node.items().end(), [&](auto item) {
    return (is_call && item.key() == "func" &&
            item.value().value("_type", "") == "Name") ||
           only_called_directly(item.value(), name);
  });
}

/// Whether the list parameter \p param_index of the module-level function
/// \p func_name keeps the positions its call sites pass: only direct calls
/// reach it, and its body only reads fixed positions of it, or with
/// \p any_index only reads its elements.
bool python_converter::param_keeps_positions(
  const std::string &func_name,
  size_t param_index,
  bool any_index) const
{
  const nlohmann::json *def = find_function_def((*ast_json)["body"], func_name);
  if (def == nullptr || (*def)["args"]["args"].size() <= param_index)
    return false;
  return only_called_directly(*ast_json, func_name) &&
         only_reads_fixed_positions(
           (*def)["body"],
           (*def)["args"]["args"][param_index].value("arg", ""),
           any_index);
}

/// Whether every call of \p func_name passes parameter \p param_index a list
/// display without nested lists, or such a display taken from a list
/// parameter's elements, and nothing else can reach the parameter: a
/// decorator may call it with anything. A nested list beside a scalar has no
/// element type a comparison can bound.
bool python_converter::called_only_with_flat_list_displays(
  const std::string &func_name,
  size_t param_index) const
{
  const nlohmann::json *def = find_function_def((*ast_json)["body"], func_name);
  if (
    def == nullptr || !def->value("decorator_list", nlohmann::json()).empty() ||
    !only_called_directly(*ast_json, func_name))
    return false;
  std::vector<numpy_param_call_site> call_sites;
  collect_call_sites(*ast_json, "", call_sites);
  bool called = false;
  for (const numpy_param_call_site &site : call_sites)
  {
    const nlohmann::json &call = *site.call;
    if (call.value("func", nlohmann::json()).value("id", "") != func_name)
      continue;
    const nlohmann::json &args = call["args"];
    if (
      args.size() <= param_index ||
      std::any_of(args.begin(), args.end(), [](const nlohmann::json &a) {
        return a.value("_type", "") == "Starred";
      }))
      return false;
    called = true;
  }
  std::vector<nlohmann::json> literals;
  bool direct = true;
  return called &&
         call_site_list_literals(func_name, param_index, literals, direct, 0) &&
         direct &&
         std::none_of(
           literals.begin(), literals.end(), [](const nlohmann::json &l) {
             return std::any_of(
               l["elts"].begin(), l["elts"].end(), [](const nlohmann::json &e) {
                 return e.value("_type", "") == "List";
               });
           });
}

/// Collects the values \p arg can be when it is an element `p[i]` of a
/// parameter p of \p enclosing_function that keeps what its call sites pass:
/// for a constant i, element i of each display passed for p, otherwise every
/// element (#8472).
bool python_converter::param_elements(
  const nlohmann::json &arg,
  const std::string &enclosing_function,
  std::vector<nlohmann::json> &out,
  bool &direct,
  unsigned depth) const
{
  const nlohmann::json *def =
    find_function_def((*ast_json)["body"], enclosing_function);
  if (depth > 3 || def == nullptr || arg.value("_type", "") != "Subscript")
    return false;
  const bool constant = is_unsigned_constant(arg["slice"]);
  const nlohmann::json &params = (*def)["args"]["args"];
  const auto param =
    std::find_if(params.begin(), params.end(), [&](const nlohmann::json &p) {
      return is_name(arg["value"], p.value("arg", ""));
    });
  const size_t index = std::distance(params.begin(), param);
  std::vector<nlohmann::json> outer;
  if (
    param == params.end() ||
    !param_keeps_positions(enclosing_function, index, !constant) ||
    !call_site_list_literals(enclosing_function, index, outer, direct, depth))
    return false;

  for (const nlohmann::json &l : outer)
    for (size_t i = 0; i < l["elts"].size(); ++i)
    {
      if (!constant || i == arg["slice"]["value"].get<size_t>())
        out.push_back(l["elts"][i]);
    }
  return true;
}

/// Collects the list literals passed as parameter \p param_index of
/// \p func_name: a list display, a name bound to one, or an element of a
/// parameter (param_elements) that is a display. \p direct stays true only
/// while every literal is a display at the call, which nothing can change
/// before the callee reads it. Reports whether every call site passes one.
bool python_converter::call_site_list_literals(
  const std::string &func_name,
  size_t param_index,
  std::vector<nlohmann::json> &out,
  bool &direct,
  unsigned depth) const
{
  std::vector<numpy_param_call_site> call_sites;
  collect_call_sites(*ast_json, "", call_sites);

  bool complete = true;
  for (const numpy_param_call_site &site : call_sites)
  {
    const nlohmann::json &call = *site.call;
    if (
      call.value("func", nlohmann::json()).value("id", "") != func_name ||
      call["args"].size() <= param_index)
      continue;
    const nlohmann::json &arg = call["args"][param_index];
    nlohmann::json literal;
    if (
      list_literal_for_call_arg(
        arg, site.enclosing_function, *ast_json, literal))
    {
      direct = direct && arg.value("_type", "") == "List";
      out.push_back(literal);
    }
    else
    {
      std::vector<nlohmann::json> elements;
      const bool displays =
        param_elements(
          arg, site.enclosing_function, elements, direct, depth + 1) &&
        std::all_of(
          elements.begin(), elements.end(), [](const nlohmann::json &e) {
            return e.value("_type", "") == "List";
          });
      if (displays)
        out.insert(out.end(), elements.begin(), elements.end());
      complete = displays && complete;
    }
  }
  return complete;
}

static bool is_starred(const nlohmann::json &node)
{
  return node.value("_type", "") == "Starred";
}

/// The list display \p call passes as element \p member of a tuple display
/// for its positional parameter \p index, or null.
static const nlohmann::json *
tuple_member_display(const nlohmann::json &call, size_t index, size_t member)
{
  const nlohmann::json &args = call["args"];
  if (
    !call["keywords"].empty() || args.size() <= index ||
    std::any_of(args.begin(), args.end(), is_starred) ||
    args[index].value("_type", "") != "Tuple")
    return nullptr;
  const nlohmann::json &elts = args[index]["elts"];
  if (
    elts.size() <= member ||
    std::any_of(elts.begin(), elts.end(), is_starred) ||
    elts[member].value("_type", "") != "List")
    return nullptr;
  return &elts[member];
}

/// Collects the list displays every call of the current module-level function
/// passes as element \p member of a tuple display for its parameter
/// \p param_name. Such a list is fresh, so when the body names the parameter
/// only once nothing can change its elements before that read.
bool python_converter::param_tuple_member_displays(
  const std::string &param_name,
  size_t member,
  std::vector<nlohmann::json> &out) const
{
  const std::string &func_name = current_function_name();
  const nlohmann::json *def = find_function_def((*ast_json)["body"], func_name);
  if (
    !current_class_name_.empty() || def == nullptr ||
    !(*def)["decorator_list"].empty() ||
    !only_called_directly(*ast_json, func_name) ||
    json_utils::count_name_nodes((*def)["body"], param_name) != 1)
    return false;
  const nlohmann::json &params = (*def)["args"]["args"];
  const auto param =
    std::find_if(params.begin(), params.end(), [&](const nlohmann::json &p) {
      return p.value("arg", "") == param_name;
    });
  if (param == params.end())
    return false;
  const size_t index = std::distance(params.begin(), param);

  std::vector<numpy_param_call_site> call_sites;
  collect_call_sites(*ast_json, "", call_sites);
  for (const numpy_param_call_site &site : call_sites)
  {
    const nlohmann::json &call = *site.call;
    if (call.value("func", nlohmann::json()).value("id", "") != func_name)
      continue;
    const nlohmann::json *display = tuple_member_display(call, index, member);
    if (display == nullptr)
      return false;
    out.push_back(*display);
  }
  return !out.empty();
}

/// Types an unannotated parameter that every call fills with an element of a
/// list parameter (param_elements) whose values are constants of one type,
/// such as `k` in `f(*d)` over calls passing `[[3, 1], 2]` (#8472).
void python_converter::refine_any_param_from_elements(
  code_typet::argumentt &param_arg,
  const std::string &func_name,
  size_t param_index)
{
  if (
    !python_expr::is_void_pointer(param_arg.type()) ||
    !only_called_directly(*ast_json, func_name))
    return;
  std::vector<numpy_param_call_site> call_sites;
  collect_call_sites(*ast_json, "", call_sites);
  std::vector<nlohmann::json> values;
  bool direct = true;
  for (const numpy_param_call_site &site : call_sites)
  {
    const nlohmann::json &call = *site.call;
    if (
      call.value("func", nlohmann::json()).value("id", "") == func_name &&
      call["args"].size() > param_index &&
      !param_elements(
        call["args"][param_index], site.enclosing_function, values, direct, 1))
      return;
  }

  std::optional<typet> agreed;
  for (const nlohmann::json &v : values)
  {
    if (v.value("_type", "") != "Constant" || v["value"].is_null())
      return;
    const typet t = v["value"].is_string() ? gen_pointer_type(char_type())
                                           : type_handler_.get_typet(v);
    if (agreed && *agreed != t)
      return;
    agreed = t;
  }
  if (!agreed)
    return;
  param_arg.type() = *agreed;
  if (symbolt *sym = symbol_table_.find_symbol(param_arg.cmt_identifier()))
    python_expr::set_symbol_type_if_carried(*sym, *agreed);
}

/// The element types of each literal, a nested display typed as the list
/// model's pointer. False when an element cannot be classified.
bool python_converter::literal_element_kinds(
  const std::vector<nlohmann::json> &literals,
  std::vector<std::vector<typet>> &kinds) const
{
  try
  {
    for (const nlohmann::json &literal : literals)
    {
      kinds.emplace_back();
      for (const auto &e : literal["elts"])
        kinds.back().push_back(
          e.value("_type", "") == "List" ? type_handler_.get_list_type()
                                         : type_handler_.get_typet(e));
    }
  }
  catch (...)
  {
    return false;
  }
  return true;
}

static std::vector<typet> pooled_kinds(const std::vector<std::vector<typet>> &k)
{
  std::vector<typet> pooled;
  for (const auto &literal : k)
    pooled.insert(pooled.end(), literal.begin(), literal.end());
  return pooled;
}

/// The nested list displays among \p literals' elements, at \p pos only when
/// given.
static std::vector<nlohmann::json> nested_lists(
  const std::vector<nlohmann::json> &literals,
  std::optional<size_t> pos)
{
  std::vector<nlohmann::json> inner;
  for (const nlohmann::json &literal : literals)
    for (size_t i = 0; i < literal["elts"].size(); ++i)
      if (
        (!pos || i == *pos) && literal["elts"][i].value("_type", "") == "List")
        inner.push_back(literal["elts"][i]);
  return inner;
}

/// Records one entry per position of \p kinds, every literal's shape, a list
/// position recursing under its own id. False when a nested list has no
/// exact element type.
bool python_converter::record_literal_positions(
  const std::string &id,
  const std::vector<nlohmann::json> &literals,
  const std::vector<typet> &kinds)
{
  auto elem_id = [&](size_t i) {
    return type_handler::is_list_type(kinds[i]) ? id + "$" + std::to_string(i)
                                                : "";
  };
  for (size_t i = 0; i < kinds.size(); ++i)
    if (
      type_handler::is_list_type(kinds[i]) &&
      !record_literal_elements(elem_id(i), nested_lists(literals, i), false))
      return false;
  for (size_t i = 0; i < kinds.size(); ++i)
    element_type_registry_.record(id, elem_id(i), kinds[i]);
  return true;
}

/// Records under \p id the element types of \p literals, the lists one
/// parameter or element position receives (#8472). Elements of one type
/// record it, a nested list recursing under its own id; strings mixed with
/// numbers record each type, read through the runtime tag. Otherwise, with
/// \p positional, literals of one shape record each position's type for a
/// constant index. Records nothing and returns false when no read is exact.
bool python_converter::record_literal_elements(
  const std::string &id,
  const std::vector<nlohmann::json> &literals,
  bool positional)
{
  std::vector<std::vector<typet>> kinds;
  if (!literal_element_kinds(literals, kinds))
    return false;
  const std::vector<typet> pooled = pooled_kinds(kinds);
  if (pooled.empty())
    return true;

  if (std::all_of(pooled.begin(), pooled.end(), [&](const typet &t) {
        return t == pooled[0] || (type_handler_.is_string_type(t) &&
                                  type_handler_.is_string_type(pooled[0]));
      }))
  {
    const std::string elem_id =
      type_handler::is_list_type(pooled[0]) ? id + "$elem" : "";
    if (
      !elem_id.empty() &&
      !record_literal_elements(elem_id, nested_lists(literals, {}), false))
      return false;
    element_type_registry_.record(id, elem_id, pooled[0]);
    return true;
  }

  if (mixes_str_and_number(pooled))
  {
    for (const typet &t : pooled)
      element_type_registry_.record(id, "", t);
    return true;
  }

  return positional &&
         std::all_of(
           kinds.begin(),
           kinds.end(),
           [&](const auto &k) { return k == kinds[0]; }) &&
         record_literal_positions(id, literals, kinds[0]);
}

/// Whether \p kinds are strings and numbers only, both present.
bool python_converter::mixes_str_and_number(
  const std::vector<typet> &kinds) const
{
  return element_type_registry::mixes_str_and_number(kinds) &&
         std::none_of(kinds.begin(), kinds.end(), type_handler::is_list_type);
}

/// When every call site passes parameter \p param_index of \p func_name a
/// list literal and together they mix strings and numbers, records their
/// element types for \p param_id, so the list's elements are read as tagged
/// scalars (#4797). Literals mixing a list with another type are recorded by
/// record_literal_elements, or, where no read is exact, as their bare element
/// types, which a read refuses (#8472). Reports whether it recorded anything.
bool python_converter::seed_mixed_call_site_elements(
  const std::string &param_id,
  const std::string &func_name,
  size_t param_index)
{
  std::vector<nlohmann::json> literals;
  bool direct = true;
  const bool complete =
    call_site_list_literals(func_name, param_index, literals, direct, 0);

  std::vector<std::vector<typet>> kinds;
  if (!literal_element_kinds(literals, kinds))
    return false;
  const std::vector<typet> pooled = pooled_kinds(kinds);
  const auto lists =
    std::count_if(pooled.begin(), pooled.end(), type_handler::is_list_type);
  if (lists != 0 && lists != (std::ptrdiff_t)pooled.size())
  {
    const bool positional =
      complete && direct && param_keeps_positions(func_name, param_index);
    if (!record_literal_elements(param_id, literals, positional))
      for (const typet &t : pooled)
        element_type_registry_.record(param_id, "", t);
    return true;
  }

  // A tagged read answers for any position, so the calls need not agree on
  // where the strings and numbers sit (#8472).
  if (!complete || !mixes_str_and_number(pooled))
    return false;
  if (
    direct && param_keeps_positions(func_name, param_index) &&
    std::all_of(
      kinds.begin(),
      kinds.end(),
      [&](const auto &k) { return k == kinds[0]; }) &&
    record_literal_positions(param_id, literals, kinds[0]))
  {
    positional_list_params_.insert(param_id);
    return true;
  }
  for (const typet &t : pooled)
    element_type_registry_.record(param_id, "", t);
  return true;
}

bool python_converter::infer_list_elem_type_from_call_sites(
  const std::string &func_name,
  size_t param_index,
  typet &out) const
{
  std::vector<numpy_param_call_site> call_sites;
  collect_call_sites(*ast_json, "", call_sites);

  bool found = false;
  typet resolved;
  for (const numpy_param_call_site &site : call_sites)
  {
    const nlohmann::json &call = *site.call;
    if (
      !call.contains("func") || !call["func"].is_object() ||
      call["func"].value("_type", "") != "Name" ||
      call["func"].value("id", "") != func_name || !call.contains("args") ||
      call["args"].size() <= param_index)
      continue;

    nlohmann::json literal;
    if (!list_literal_for_call_arg(
          call["args"][param_index],
          site.enclosing_function,
          *ast_json,
          literal))
      continue;

    python_list list_helper(const_cast<python_converter &>(*this), literal);
    const typet candidate = list_helper.infer_literal_element_type(literal);
    if (candidate == typet() || candidate.is_empty())
      continue;

    // Disagreeing call sites leave the parameter untyped rather than pick one.
    if (found && resolved != candidate)
      return false;
    resolved = candidate;
    found = true;
  }

  if (found)
    out = resolved;
  return found;
}

static std::optional<double> literal_number(const nlohmann::json &node)
{
  if (node.value("_type", "") == "UnaryOp" && node["op"]["_type"] == "USub")
  {
    const auto value = literal_number(node["operand"]);
    return value ? std::optional<double>(-*value) : std::nullopt;
  }
  if (
    node.value("_type", "") != "Constant" || !node["value"].is_number() ||
    node["value"].is_boolean())
    return std::nullopt;
  return node["value"].get<double>();
}

static std::string literal_kind(const nlohmann::json &node)
{
  const nlohmann::json &value = node.value("_type", "") == "UnaryOp"
                                  ? node["operand"]["value"]
                                  : node.value("value", nlohmann::json());
  if (value.is_boolean())
    return "bool";
  return value.is_number_integer() ? "int" : "float";
}

// A literal shape: an int or a tuple of them.
static std::optional<std::vector<long long>>
literal_shape(const nlohmann::json &node)
{
  std::vector<long long> shape;
  const nlohmann::json dims = node.value("_type", "") == "Tuple"
                                ? node["elts"]
                                : nlohmann::json::array({node});
  for (const auto &dim : dims)
  {
    if (
      dim.value("_type", "") != "Constant" || !dim["value"].is_number_integer())
      return std::nullopt;
    shape.push_back(dim["value"].get<long long>());
  }
  return shape;
}

using numpy_layout = std::pair<std::vector<long long>, std::string>;

// zeros/ones/empty(shape) and full(shape, fill).
static std::optional<numpy_layout>
filled_layout(const std::string &ctor, const nlohmann::json &args)
{
  const auto shape = args.empty() ? std::nullopt : literal_shape(args[0]);
  if (!shape || (ctor == "full" && args.size() < 2))
    return std::nullopt;
  return numpy_layout(*shape, ctor == "full" ? literal_kind(args[1]) : "float");
}

// eye(N[, M]) and identity(N).
static std::optional<numpy_layout>
square_layout(const std::string &ctor, const nlohmann::json &args)
{
  const auto n = args.empty() ? std::nullopt : literal_number(args[0]);
  const auto m = args.size() > 1 ? literal_number(args[1]) : n;
  if (!n || !m || (ctor == "identity" && args.size() > 1))
    return std::nullopt;
  return numpy_layout({(long long)*n, (long long)*m}, "float");
}

// arange([start,] stop[, step]).
static std::optional<numpy_layout> arange_layout(const nlohmann::json &args)
{
  std::vector<double> bounds;
  std::string kind = "int";
  for (const auto &arg : args)
  {
    const auto value = literal_number(arg);
    if (!value)
      return std::nullopt;
    bounds.push_back(*value);
    if (literal_kind(arg) == "float")
      kind = "float";
  }
  if (bounds.empty() || bounds.size() > 3)
    return std::nullopt;
  const double start = bounds.size() > 1 ? bounds[0] : 0.0;
  const double stop = bounds.size() > 1 ? bounds[1] : bounds[0];
  const double step = bounds.size() > 2 ? bounds[2] : 1.0;
  if (step == 0.0)
    return std::nullopt;
  const double count = std::ceil((stop - start) / step);
  return numpy_layout({count > 0 ? (long long)count : 0}, kind);
}

// The shape and element kind ("bool", "int" or "float") of a constructor
// with literal arguments, before any dtype= keyword.
static std::optional<numpy_layout>
literal_constructor_layout(const nlohmann::json &call)
{
  const std::string ctor = call["func"].value("attr", "");
  const nlohmann::json &args = call["args"];
  if (ctor == "zeros" || ctor == "ones" || ctor == "empty" || ctor == "full")
    return filled_layout(ctor, args);
  if (ctor == "eye" || ctor == "identity")
    return square_layout(ctor, args);
  if (ctor != "linspace")
    return arange_layout(args);
  const auto num = args.size() > 2 ? literal_number(args[2]) : 50.0;
  if (!num || args.size() < 2)
    return std::nullopt;
  return numpy_layout({(long long)*num}, "float");
}

static nlohmann::json zero_literal(
  const std::vector<long long> &shape,
  std::size_t axis,
  const std::string &kind)
{
  nlohmann::json list = {{"_type", "List"}, {"elts", nlohmann::json::array()}};
  for (long long i = 0; i < shape[axis]; ++i)
    list["elts"].push_back(
      axis + 1 < shape.size() ? zero_literal(shape, axis + 1, kind)
                              : nlohmann::json{
                                  {"_type", "Constant"},
                                  {"value",
                                   kind == "bool"  ? nlohmann::json(false)
                                   : kind == "int" ? nlohmann::json(0)
                                                   : nlohmann::json(0.0)}});
  return list;
}

// The array type of a literal np.array call, or of another constructor with
// literal arguments: the type of a literal of the same shape and dtype.
static bool stores_real_numbers(const numpy_dtypet &dtype)
{
  return dtype.kind != numpy_dtypet::kindt::complex &&
         dtype.kind != numpy_dtypet::kindt::string;
}

static typet
in_real_dtype(const typet &type, const std::optional<numpy_dtypet> &dtype)
{
  return dtype && stores_real_numbers(*dtype)
           ? with_element_type(type, dtype->element_type())
           : type;
}

static bool has_dtype_keyword(const nlohmann::json &call)
{
  const auto &keywords = call.value("keywords", nlohmann::json::array());
  return std::any_of(
    keywords.begin(), keywords.end(), [](const nlohmann::json &kw) {
      return kw.value("arg", "") == "dtype";
    });
}

std::optional<numpy_dtypet>
python_converter::constructor_keyword_dtype(const nlohmann::json &call) const
{
  for (const auto &kw : call.value("keywords", nlohmann::json::array()))
    if (kw.value("arg", "") == "dtype")
      return numpy_dtype_from_name(
        extract_numpy_dtype_name(kw["value"], *ast_json));
  return std::nullopt;
}

// A literal's type from its nesting alone: its leaves, which may be strings or
// complex numbers, say nothing about the storage of one element.
static typet literal_list_type(
  const nlohmann::json &list,
  const typet &element,
  const type_handler &types)
{
  if (list.value("_type", "") != "List" || list["elts"].empty())
    return element;
  return types.build_array(
    literal_list_type(list["elts"][0], element, types), list["elts"].size());
}

typet python_converter::literal_call_array_type(
  const nlohmann::json &call,
  const std::optional<numpy_dtypet> &dtype) const
{
  const nlohmann::json &list = call["args"][0];
  if (dtype && dtype->kind == numpy_dtypet::kindt::complex)
    return literal_list_type(list, dtype->element_type(), type_handler_);
  if (numpy_literal_call_is_complex(call))
    return literal_list_type(list, get_complex_struct_type(), type_handler_);
  if (
    const auto width = numpy_literal_string_width(call);
    width && (!dtype || !dtype->bits))
    return literal_list_type(
      list, type_handler_.build_array(char_type(), *width + 1), type_handler_);
  return in_real_dtype(
    type_handler_.get_typet(numpy_literal_with_dtype(call, *ast_json)), dtype);
}

std::optional<typet>
python_converter::literal_numpy_array_type(const nlohmann::json &call) const
{
  const std::optional<numpy_dtypet> dtype = constructor_keyword_dtype(call);
  if (is_numpy_array_literal_call(call))
    return literal_call_array_type(call, dtype);
  auto layout = literal_constructor_layout(call);
  if (!layout || layout->first.empty())
    return std::nullopt;
  for (long long dim : layout->first)
    if (dim <= 0)
      return std::nullopt;
  for (const auto &kw : call.value("keywords", nlohmann::json::array()))
    if (kw.value("arg", "") != "dtype")
      return std::nullopt;
  if (has_dtype_keyword(call) && (!dtype || !stores_real_numbers(*dtype)))
    return std::nullopt;
  return in_real_dtype(
    type_handler_.get_typet(zero_literal(layout->first, 0, layout->second)),
    dtype);
}

// `f(np.eye(2))`: a constructor written as an argument is bound to a name
// first, so it is an array rather than the list it converts to on its own.
nlohmann::json
python_converter::bind_numpy_constructor_argument(const nlohmann::json &arg)
{
  if (!is_numpy_literal_constructor(arg) || in_rhs_type_probe_)
    return arg;
  if (!can_emit_operand_statement())
    throw std::runtime_error(
      "TypeError: a numpy constructor called as an argument where nothing can "
      "be bound first, such as a loop condition, is not supported");
  return bind_to_fresh_name(arg, "ESBMC_constructor_arg_");
}

// `value` bound to a new name ahead of the current statement, and that name.
nlohmann::json python_converter::bind_to_fresh_name(
  const nlohmann::json &value,
  const std::string &prefix)
{
  nlohmann::json name = {
    {"_type", "Name"},
    {"id", prefix + std::to_string(++nditer_counter_)},
    {"ctx", {{"_type", "Store"}}}};
  copy_location_fields_from_decl(value, name);
  nlohmann::json bind = {
    {"_type", "Assign"},
    {"targets", nlohmann::json::array({name})},
    {"value", value}};
  copy_location_fields_from_decl(value, bind);
  emit_statement_into_current_block(bind);
  name["ctx"] = {{"_type", "Load"}};
  return name;
}

static const nlohmann::json *
sole_local_numpy_literal(const nlohmann::json &def, const std::string &name);

static bool any_return(
  const nlohmann::json &stmts,
  const std::function<bool(const nlohmann::json &)> &pred);

static const nlohmann::json *module_numpy_literal(
  const nlohmann::json &module_body,
  const std::string &name);

// The narrow scalar `array` holds @p depth subscripts down.
static std::optional<typet>
narrow_element_at_depth(const typet &array, std::size_t depth)
{
  typet element = array;
  for (; depth > 0; --depth)
  {
    if (!element.is_array())
      return std::nullopt;
    element = element.subtype();
  }
  const bool python_integer_width =
    is_signedbv_type(python_expr::scalar_probe_type(element)) &&
    to_signedbv_type(element).get_width() == 64;
  if (
    element.is_array() || !type_utils::is_numpy_scalar_type(element) ||
    python_integer_width)
    return std::nullopt;
  return element;
}

// `make()` returning `a / 2`: the result has a's shape and the promoted dtype.
static bool returns_are_synthesized(const nlohmann::json &function_node)
{
  const nlohmann::json &returns = function_node["returns"];
  return returns.is_null() || returns.value("_inferred_annotation", false);
}

// The narrow element a read of `a[i]` gives; nullopt for any other argument.
std::optional<typet> python_converter::numpy_narrow_read_type(
  const nlohmann::json &arg,
  const std::string &enclosing) const
{
  std::size_t depth = 0;
  const nlohmann::json *root = &arg;
  while (root->value("_type", "") == "Subscript")
  {
    if ((*root)["slice"].value("_type", "") == "Slice")
      return std::nullopt;
    ++depth;
    root = &(*root)["value"];
  }
  if (depth == 0 || root->value("_type", "") != "Name")
    return std::nullopt;
  const nlohmann::json &module_body = (*ast_json)["body"];
  const nlohmann::json *def =
    enclosing.empty() ? nullptr : find_function_def(module_body, enclosing);
  const std::string name = root->value("id", "");
  const nlohmann::json *literal = def ? sole_local_numpy_literal(*def, name)
                                      : module_numpy_literal(module_body, name);
  const std::optional<typet> array =
    literal ? literal_numpy_array_type(*literal) : std::nullopt;
  return array ? narrow_element_at_depth(*array, depth) : std::nullopt;
}

// A parameter every call passes a narrow element of the same dtype for keeps
// that dtype: a Python number would stop wrapping at its width.
std::optional<typet> python_converter::numpy_scalar_param_type(
  const std::string &func_name,
  std::size_t param_index) const
{
  std::vector<numpy_param_call_site> call_sites;
  collect_call_sites(*ast_json, "", call_sites);
  std::optional<typet> resolved;
  for (const numpy_param_call_site &site : call_sites)
  {
    const nlohmann::json &call = *site.call;
    if (
      call.value("func", nlohmann::json::object()).value("id", "") != func_name)
      continue;
    if (!call.contains("args") || call["args"].size() <= param_index)
      return std::nullopt;
    const auto read = numpy_narrow_read_type(
      call["args"][param_index], site.enclosing_function);
    if (!read || (resolved && *resolved != *read))
      return std::nullopt;
    resolved = read;
  }
  return resolved;
}

static std::optional<std::size_t>
parameter_index(const nlohmann::json &function_node, const std::string &name)
{
  const nlohmann::json &params = function_node["args"]["args"];
  std::optional<std::size_t> found;
  for (std::size_t i = 0; i < params.size(); ++i)
    if (params[i].value("arg", "") == name)
      found = i;
  return found;
}

std::optional<typet> python_converter::numpy_scalar_of_returned(
  const nlohmann::json &function_node,
  const nlohmann::json &value) const
{
  const std::string kind = value.value("_type", "");
  if (kind == "Name")
  {
    const auto index = parameter_index(function_node, value.value("id", ""));
    return index
             ? numpy_scalar_param_type(function_node.value("name", ""), *index)
             : std::nullopt;
  }
  if (kind == "BinOp" && value["op"].value("_type", "") != "Div")
    return numpy_scalar_of_binop(function_node, value);
  return kind == "Subscript" ? numpy_scalar_of_element(function_node, value)
                             : std::nullopt;
}

std::optional<typet> python_converter::numpy_scalar_of_binop(
  const nlohmann::json &function_node,
  const nlohmann::json &value) const
{
  const auto left = numpy_scalar_of_returned(function_node, value["left"]);
  const auto right = numpy_scalar_of_returned(function_node, value["right"]);
  if (left && right)
    return *left == *right ? left : std::nullopt;
  if (left && is_number_literal(value["right"]))
    return left;
  if (right && is_number_literal(value["left"]))
    return right;
  return std::nullopt;
}

std::optional<typet> python_converter::numpy_scalar_of_element(
  const nlohmann::json &function_node,
  const nlohmann::json &value) const
{
  std::size_t depth = 0;
  const nlohmann::json *root = &value;
  while (root->value("_type", "") == "Subscript")
  {
    if ((*root)["slice"].value("_type", "") == "Slice")
      return std::nullopt;
    ++depth;
    root = &(*root)["value"];
  }
  const auto index = parameter_index(function_node, root->value("id", ""));
  typet array;
  std::set<std::string> visiting;
  if (
    !index || !try_infer_numpy_param_type(
                function_node.value("name", ""), *index, array, visiting))
    return std::nullopt;
  return narrow_element_at_depth(array, depth);
}

void python_converter::record_numpy_scalar_return(
  const nlohmann::json &function_node,
  code_typet &type,
  symbolt &function)
{
  if (!returns_are_synthesized(function_node))
    return;
  const auto scalar = numpy_scalar_return_type(function_node);
  if (!scalar)
    return;
  type.return_type() = *scalar;
  python_expr::set_function_type(function, type);
  numpy_scalar_returns_[function_node.value("name", "")] = *scalar;
}

void python_converter::apply_numpy_scalar_param_type(
  const std::string &arg_name,
  bool numpy_array_param,
  const std::string &function,
  std::size_t index,
  typet &arg_type) const
{
  if (arg_name == "self" || arg_name == "cls" || numpy_array_param)
    return;
  if (const auto scalar = numpy_scalar_param_type(function, index))
    arg_type = *scalar;
}

std::optional<typet> python_converter::numpy_scalar_return_type(
  const nlohmann::json &function_node) const
{
  std::optional<typet> resolved;
  bool every_return_is_narrow = true;
  any_return(function_node["body"], [&](const nlohmann::json &value) {
    const auto scalar = value.is_object()
                          ? numpy_scalar_of_returned(function_node, value)
                          : std::nullopt;
    if (!scalar || (resolved && *resolved != *scalar))
      every_return_is_narrow = false;
    resolved = scalar;
    return false;
  });
  return every_return_is_narrow ? resolved : std::nullopt;
}

std::optional<typet> python_converter::numpy_elementwise_return_type(
  const nlohmann::json &func_def) const
{
  const nlohmann::json *binop = elementwise_return(func_def);
  if (!binop)
    return std::nullopt;
  const nlohmann::json &operand =
    is_number_literal((*binop)["left"]) ? (*binop)["right"] : (*binop)["left"];
  const nlohmann::json *source =
    operand.value("_type", "") == "Name"
      ? sole_local_numpy_literal(func_def, operand.value("id", ""))
      : (is_numpy_array_literal_call(operand) ? &operand : nullptr);
  std::optional<typet> type =
    source ? literal_numpy_array_type(*source) : std::nullopt;
  if (type && yields_float(*binop))
    return with_element_type(*type, double_type());
  return type;
}

std::optional<typet> python_converter::try_infer_numpy_array_arg_type(
  const nlohmann::json &arg,
  const nlohmann::json &module_body) const
{
  if (is_numpy_array_literal_call(arg) || is_numpy_literal_constructor(arg))
    return literal_numpy_array_type(arg);

  if (arg.value("_type", "") != "Call")
    return std::nullopt;

  const nlohmann::json &callee_func =
    arg.value("func", nlohmann::json::object());
  if (callee_func.value("_type", "") != "Name")
    return std::nullopt;

  const nlohmann::json *callee_def =
    find_function_def(module_body, callee_func.value("id", ""));
  nlohmann::json literal_call;
  if (callee_def == nullptr)
    return std::nullopt;
  if (!numpy_array_literal_return(*callee_def, literal_call, type_handler_))
    return numpy_elementwise_return_type(*callee_def);

  return literal_numpy_array_type(literal_call);
}

// `param_name.shape`/`.ndim`/`.size`/`.T`. Split out of
// uses_numpy_static_shape_op to keep its own decision count down.
static bool is_numpy_static_shape_attribute_of(
  const nlohmann::json &node,
  const std::string &param_name)
{
  if (
    node.value("_type", "") != "Attribute" || !node.contains("value") ||
    !is_name(node["value"], param_name))
    return false;

  static const std::set<std::string> shape_attrs = {
    "shape", "ndim", "size", "T"};
  return shape_attrs.count(node.value("attr", "")) != 0;
}

// `numpy.transpose(param_name)`/`numpy.sort(param_name)`/
// `numpy.argsort(param_name)` (module form) or
// `param_name.transpose()`/`.sort()`/`.argsort()` (method form). Split out
// of uses_numpy_static_shape_op to keep its own decision count down.
static bool is_numpy_static_shape_call_on(
  const nlohmann::json &node,
  const std::string &param_name)
{
  if (node.value("_type", "") != "Call" || !node.contains("func"))
    return false;

  const nlohmann::json &func = node["func"];
  if (func.value("_type", "") != "Attribute")
    return false;

  static const std::set<std::string> shape_ops = {
    "transpose", "sort", "argsort"};
  if (shape_ops.count(func.value("attr", "")) == 0)
    return false;

  if (
    node.contains("args") && !node["args"].empty() &&
    is_name(node["args"][0], param_name))
    return true;
  return func.contains("value") && is_name(func["value"], param_name);
}

// True when `node` (or, recursively, any of its descendants) reads one of
// the numpy metadata/methods that need a statically known shape --
// `.shape`/`.ndim`/`.size`/`.T` on `param_name`, or `numpy.transpose`/
// `numpy.sort`/`numpy.argsort` (module or method form) applied to it.
// Deliberately excludes `len()`: unlike the others, len(a) on a symbolic-
// shape parameter is already handled soundly elsewhere (it resolves to the
// dynamic list-size runtime call, not a static shape read), so rejecting it
// here would be a regression, not a fix -- see array_param_shape_symbolic_
// len_success.
static bool uses_numpy_static_shape_op(
  const nlohmann::json &node,
  const std::string &param_name)
{
  if (node.is_array())
  {
    for (const auto &elem : node)
      if (uses_numpy_static_shape_op(elem, param_name))
        return true;
    return false;
  }
  if (!node.is_object())
    return false;

  if (
    is_numpy_static_shape_attribute_of(node, param_name) ||
    is_numpy_static_shape_call_on(node, param_name))
    return true;

  for (auto it = node.begin(); it != node.end(); ++it)
    if (uses_numpy_static_shape_op(it.value(), param_name))
      return true;
  return false;
}

// True when some call site of `func_name` passes, as its `param_index`-th
// argument, a module-level name last bound to a numpy array constructor call
// (np.zeros/ones/full/array/...) whose shape isn't a literal -- the shape
// try_infer_numpy_param_type needs and cannot get -- *and* `func_name`'s own
// body reads that parameter's `.shape`/`.ndim`/`.size`/`.T` or passes it to
// `numpy.transpose`/`numpy.sort`/`numpy.argsort`. Declining to type such a
// parameter at all (register_function_argument's caller) previously left it
// as a plain `any_type()`, so those reads fell through to a generic runtime
// AttributeError with no indication the actual problem is a symbolic shape.
// If `call` invokes `func_name` by bare name with a `param_index`-th
// positional argument that is itself a `Name`, that name; nullopt otherwise.
// Split out of numpy_param_call_site_has_symbolic_shape to keep that
// function's own decision count down.
static std::optional<std::string> numpy_call_site_arg_name(
  const nlohmann::json &call,
  const std::string &func_name,
  size_t param_index)
{
  if (
    call.value("func", nlohmann::json::object()).value("_type", "") != "Name" ||
    call["func"].value("id", "") != func_name || !call.contains("args") ||
    call["args"].size() <= param_index)
    return std::nullopt;

  const nlohmann::json &arg = call["args"][param_index];
  if (arg.value("_type", "") != "Name")
    return std::nullopt;
  return arg.value("id", "");
}

// True when some top-level statement in `module_body` binds `arg_name` to a
// numpy array constructor call with a non-literal shape. Split out of
// numpy_param_call_site_has_symbolic_shape to keep that function's own
// decision count down.
bool python_converter::module_level_symbolic_ctor_binding(
  const nlohmann::json &module_body,
  const std::string &arg_name) const
{
  // Tracks the *last* module-level binding of `arg_name`, not merely any
  // historical one: `a = np.ones(n); a = np.ones(3)` must be judged by the
  // second, concrete-shaped assignment, since that is the value any later
  // read of `a` actually sees.
  bool last_binding_is_symbolic = false;
  bool found_binding = false;
  for (const auto &stmt : module_body)
  {
    const std::string stmt_type = stmt.value("_type", "");
    std::string target_name;
    if (
      stmt_type == "Assign" && stmt.contains("targets") &&
      !stmt["targets"].empty())
      target_name = stmt["targets"][0].value("id", "");
    else if (stmt_type == "AnnAssign" && stmt.contains("target"))
      target_name = stmt["target"].value("id", "");

    if (
      target_name == arg_name && stmt.contains("value") &&
      is_numpy_array_constructor_expr(stmt["value"]))
    {
      last_binding_is_symbolic =
        numpy_ctor_shape_arg_is_symbolic(stmt["value"]);
      found_binding = true;
    }
  }
  return found_binding && last_binding_is_symbolic;
}

const std::vector<numpy_param_call_site> &
python_converter::numpy_call_sites() const
{
  if (!numpy_call_sites_cached_)
  {
    collect_call_sites(*ast_json, "", numpy_call_sites_cache_);
    numpy_call_sites_cached_ = true;
  }
  return numpy_call_sites_cache_;
}

bool python_converter::numpy_param_call_site_has_symbolic_shape(
  const std::string &func_name,
  size_t param_index,
  const std::string &param_name) const
{
  const nlohmann::json &module_body = (*ast_json)["body"];

  const nlohmann::json *func_def = find_function_def(module_body, func_name);
  if (
    func_def == nullptr ||
    !uses_numpy_static_shape_op((*func_def)["body"], param_name))
    return false;

  for (const numpy_param_call_site &site : numpy_call_sites())
  {
    std::optional<std::string> arg_name =
      numpy_call_site_arg_name(*site.call, func_name, param_index);
    if (arg_name && module_level_symbolic_ctor_binding(module_body, *arg_name))
      return true;
  }
  return false;
}

// Throws when `numpy_array_param` is false (register_function_argument's own
// inference already failed) and some call site feeds this parameter from a
// numpy array constructor call with a non-literal shape. Split out of
// register_function_argument so its own `if` doesn't add another decision
// point to that function, already far over the complexity gate.
void python_converter::reject_if_symbolic_shape_param(
  bool numpy_array_param,
  const typet &arg_type,
  const std::string &func_name,
  size_t param_index,
  const std::string &arg_name) const
{
  if (
    numpy_array_param || arg_name == "self" || arg_name == "cls" ||
    (!python_expr::is_void_pointer(arg_type) &&
     !type_handler::is_list_type(arg_type)))
    return;

  if (
    numpy_param_call_site_has_symbolic_shape(func_name, param_index, arg_name))
    throw std::runtime_error(
      "TypeError: numpy array parameter shape must be concrete for "
      ".shape/.ndim/.size/transpose()/sort()/argsort()");
}

// Argument is a module-level variable: look for its defining
// `Assign`/`AnnAssign` among the module's top-level statements. The
// typechecking pre-pass rewrites plain `Assign` nodes to `AnnAssign`
// once it infers a type, so both forms need to be recognised.
static const nlohmann::json *module_numpy_literal(
  const nlohmann::json &module_body,
  const std::string &arg_name)
{
  for (const auto &stmt : module_body)
  {
    const std::string stmt_type = stmt.value("_type", "");
    std::string target_name;
    if (
      stmt_type == "Assign" && stmt.contains("targets") &&
      !stmt["targets"].empty())
      target_name = stmt["targets"][0].value("id", "");
    else if (stmt_type == "AnnAssign" && stmt.contains("target"))
      target_name = stmt["target"].value("id", "");

    const nlohmann::json value = stmt.value("value", nlohmann::json());
    if (
      target_name == arg_name && (is_numpy_array_literal_call(value) ||
                                  is_numpy_literal_constructor(value)))
      return &stmt["value"];
  }
  return nullptr;
}

static std::size_t
count_name_stores(const nlohmann::json &node, const std::string &name)
{
  if (node.is_array())
  {
    std::size_t stores = 0;
    for (const auto &child : node)
      stores += count_name_stores(child, name);
    return stores;
  }
  if (!node.is_object())
    return 0;
  const std::string kind = node.value("_type", "");
  if (
    (kind == "Global" || kind == "Nonlocal") && node.contains("names") &&
    std::find(node["names"].begin(), node["names"].end(), name) !=
      node["names"].end())
    return 2;
  std::size_t stores =
    (kind == "arg" && node.value("arg", "") == name) ||
    (kind == "Name" && node.value("id", "") == name && node.contains("ctx") &&
     node["ctx"].value("_type", "") != "Load");
  for (const auto &child : node)
    stores += count_name_stores(child, name);
  return stores;
}

// The `np.array([...])` call a local of `def` is bound to, when a top-level
// statement of its body is the only binding of that name, parameters
// included: any other could give the argument another shape.
static const nlohmann::json *
sole_local_numpy_literal(const nlohmann::json &def, const std::string &name)
{
  if (count_name_stores(def, name) != 1)
    return nullptr;
  for (const auto &stmt : def["body"])
  {
    const nlohmann::json *target = nullptr;
    if (stmt.value("_type", "") == "Assign" && stmt["targets"].size() == 1)
      target = &stmt["targets"][0];
    else if (stmt.value("_type", "") == "AnnAssign")
      target = &stmt["target"];
    const nlohmann::json value = stmt.value("value", nlohmann::json());
    if (
      target != nullptr && is_name(*target, name) &&
      (is_numpy_array_literal_call(value) ||
       is_numpy_literal_constructor(value)))
      return &stmt["value"];
  }
  return nullptr;
}

static void record_param_type(
  std::optional<typet> &resolved,
  const typet &candidate,
  const std::string &func_name,
  size_t param_index)
{
  if (resolved && *resolved != candidate)
    throw std::runtime_error(
      "TypeError: conflicting array shapes inferred for parameter " +
      std::to_string(param_index) + " of " + func_name +
      "() across call sites");
  resolved = candidate;
}

bool python_converter::try_infer_numpy_param_type(
  const std::string &func_name,
  size_t param_index,
  typet &out,
  std::set<std::string> &visiting) const
{
  const std::string key = func_name + "#" + std::to_string(param_index);
  if (!visiting.insert(key).second)
    return false;

  const nlohmann::json &module_body = (*ast_json)["body"];

  std::vector<numpy_param_call_site> call_sites;
  collect_call_sites(*ast_json, "", call_sites);

  // Every call site that resolves an array shape for this parameter must
  // agree: silently keeping only the first-found shape would let a later,
  // differently-shaped call site pass its full array through a parameter
  // typed for a smaller one -- unnoticed, not just truncated.
  std::optional<typet> resolved_type;
  auto record = [&](const typet &candidate) {
    record_param_type(resolved_type, candidate, func_name, param_index);
  };

  for (const numpy_param_call_site &site : call_sites)
  {
    const nlohmann::json &call = *site.call;
    if (
      call.value("func", nlohmann::json::object()).value("_type", "") !=
        "Name" ||
      call["func"].value("id", "") != func_name || !call.contains("args") ||
      call["args"].size() <= param_index)
      continue;

    const nlohmann::json &arg = call["args"][param_index];

    if (
      std::optional<typet> inferred_from_call =
        try_infer_numpy_array_arg_type(arg, module_body))
    {
      record(*inferred_from_call);
      continue;
    }

    if (arg.value("_type", "") != "Name")
      continue;

    const std::string arg_name = arg.value("id", "");

    if (site.enclosing_function.empty())
    {
      if (
        const nlohmann::json *literal =
          module_numpy_literal(module_body, arg_name))
        if (std::optional<typet> type = literal_numpy_array_type(*literal))
          record(*type);
      continue;
    }

    const nlohmann::json *enclosing_def =
      find_function_def(module_body, site.enclosing_function);
    if (enclosing_def == nullptr)
      continue;

    if (
      const nlohmann::json *literal =
        sole_local_numpy_literal(*enclosing_def, arg_name))
    {
      if (std::optional<typet> type = literal_numpy_array_type(*literal))
        record(*type);
      continue;
    }

    // Argument is a name local to the caller: if it is itself one of the
    // caller's own parameters, resolve that parameter recursively (the
    // "forwarded through an intermediate function" case).
    const nlohmann::json &enclosing_params = (*enclosing_def)["args"]["args"];
    for (size_t i = 0; i < enclosing_params.size(); i++)
    {
      if (enclosing_params[i].value("arg", "") == arg_name)
      {
        typet forwarded_type;
        if (
          try_infer_numpy_param_type(
            site.enclosing_function, i, forwarded_type, visiting))
          record(forwarded_type);
        break;
      }
    }
  }

  if (resolved_type)
  {
    out = *resolved_type;
    return true;
  }
  return false;
}

// A `nondet_bytes(N)`/`bytes(N)`/`bytes([...])` call's constant length, via
// the same resolver infer_bytes_return_size uses. nullopt for any other call
// shape (a slice, another function's return, a non-constant argument).
static std::optional<long long>
resolve_bytes_call_size(const nlohmann::json &call)
{
  if (auto len = try_get_constant_bytes_length(call))
    return static_cast<long long>(*len);
  return std::nullopt;
}

// The name an `Assign`/`AnnAssign` statement targets, or "" for any other
// statement kind or an unsupported (non-`Name`) target.
static std::string assignment_target_name(const nlohmann::json &stmt)
{
  const std::string stmt_type = stmt.value("_type", "");
  if (
    stmt_type == "Assign" && stmt.contains("targets") &&
    !stmt["targets"].empty())
    return stmt["targets"][0].value("id", "");
  if (stmt_type == "AnnAssign" && stmt.contains("target"))
    return stmt["target"].value("id", "");
  return "";
}

// Bindings of `name` in the scope whose statements are `node`. A nested
// function or class is a scope of its own and counts only for its name.
static std::size_t
count_scope_stores(const nlohmann::json &node, const std::string &name)
{
  if (!node.is_object() && !node.is_array())
    return 0;
  const std::string kind = node.is_object() ? node.value("_type", "") : "";
  if (scope_kinds.count(kind) != 0)
    return node.value("name", "") == name ? 1 : 0;
  if (kind == "Name")
  {
    const std::string ctx =
      node.contains("ctx") ? node["ctx"].value("_type", "") : "";
    return node.value("id", "") == name && ctx != "Load" ? 1 : 0;
  }
  std::size_t stores = 0;
  for (const auto &child : node)
    stores += count_scope_stores(child, name);
  return stores;
}

// Whether some scope declares `name` global or nonlocal, and so may rebind
// it from outside the scope that owns it.
static bool
declared_global_or_nonlocal(const nlohmann::json &node, const std::string &name)
{
  if (!node.is_object() && !node.is_array())
    return false;
  const std::string kind = node.is_object() ? node.value("_type", "") : "";
  if (kind == "Global" || kind == "Nonlocal")
  {
    for (const auto &declared : node["names"])
      if (declared == name)
        return true;
    return false;
  }
  for (const auto &child : node)
    if (declared_global_or_nonlocal(child, name))
      return true;
  return false;
}

// The function whose scope binds `name` for code in `enclosing_function`,
// "" for the module. nullopt when that cannot be read from the AST:
// `enclosing_function` is not a module-level function, or `name` is one of
// its parameters.
static std::optional<std::string> binding_function(
  const nlohmann::json &module_body,
  const std::string &enclosing_function,
  const std::string &name)
{
  if (enclosing_function.empty())
    return std::string();
  const nlohmann::json *def =
    find_function_def(module_body, enclosing_function);
  if (def == nullptr || !def->contains("args") || !def->contains("body"))
    return std::nullopt;
  for (const auto &param : (*def)["args"]["args"])
    if (param.value("arg", "") == name)
      return std::nullopt;
  return count_scope_stores((*def)["body"], name) != 0 ? enclosing_function
                                                       : std::string();
}

// The value of the one statement that binds `name` in the scope of
// `function`. nullptr when the name is bound more than once, by anything
// other than a top-level assignment, or may be rebound from another scope:
// the value would then depend on the path taken to the use.
static const nlohmann::json *single_assigned_value(
  const nlohmann::json &module_body,
  const std::string &function,
  const std::string &name)
{
  const nlohmann::json &body =
    function.empty() ? module_body
                     : (*find_function_def(module_body, function))["body"];
  if (
    count_scope_stores(body, name) != 1 ||
    declared_global_or_nonlocal(module_body, name))
    return nullptr;
  for (const auto &stmt : body)
    if (
      assignment_target_name(stmt) == name && stmt.contains("value") &&
      !stmt["value"].is_null())
      return &stmt["value"];
  return nullptr;
}

// The value `name` holds at `line` of the scope of `function`: that of the
// last top-level assignment above it. nullptr when the name is also bound in
// a nested block or from another scope, where the path decides. A negative
// `line` asks for the value of a name bound exactly once.
static const nlohmann::json *reaching_assigned_value(
  const nlohmann::json &module_body,
  const std::string &function,
  const std::string &name,
  int line)
{
  const nlohmann::json &body =
    function.empty() ? module_body
                     : (*find_function_def(module_body, function))["body"];
  if (declared_global_or_nonlocal(module_body, name))
    return nullptr;
  const nlohmann::json *reaching = nullptr;
  std::size_t assignments = 0;
  for (const auto &stmt : body)
  {
    if (
      assignment_target_name(stmt) != name || !stmt.contains("value") ||
      stmt["value"].is_null())
      continue;
    ++assignments;
    if (line < 0 || stmt.value("lineno", 0) < line)
      reaching = &stmt["value"];
  }
  const bool path_independent = count_scope_stores(body, name) == assignments &&
                                (line >= 0 || assignments == 1);
  return path_independent ? reaching : nullptr;
}

// The value of every assignment to `name` in the scope whose statements are
// `node`, whatever block it is in.
static void collect_assigned_values(
  const nlohmann::json &node,
  const std::string &name,
  std::vector<const nlohmann::json *> &out)
{
  if (!node.is_object() && !node.is_array())
    return;
  if (node.is_object() && scope_kinds.count(node.value("_type", "")) != 0)
    return;
  if (
    node.is_object() && assignment_target_name(node) == name &&
    node.contains("value") && !node["value"].is_null())
    out.push_back(&node["value"]);
  for (const auto &child : node)
    collect_assigned_values(child, name, out);
}

// The subscript a call argument denotes for code in `function`: the argument
// itself, or the value of the name it is, followed through single
// assignments. `function` becomes the scope the subscript is evaluated in.
static const nlohmann::json *resolve_view_subscript(
  const nlohmann::json &arg,
  const nlohmann::json &module_body,
  std::string &function,
  unsigned depth = 0)
{
  const std::string kind = arg.value("_type", "");
  if (kind == "Subscript")
    return &arg;
  if (kind != "Name" || depth > 8)
    return nullptr;
  const std::string name = arg.value("id", "");
  const std::optional<std::string> scope =
    binding_function(module_body, function, name);
  if (!scope)
    return nullptr;
  function = *scope;
  const nlohmann::json *value =
    single_assigned_value(module_body, function, name);
  return value == nullptr
           ? nullptr
           : resolve_view_subscript(*value, module_body, function, depth + 1);
}

// Returns (shape, elem_type) for a nested array type; nullopt when any
// dimension is not a constant or the type contains no array nesting.
static std::optional<std::pair<std::vector<std::size_t>, typet>>
array_type_shape_and_elem(const typet &arr_type)
{
  std::vector<std::size_t> shape;
  typet cur = arr_type;
  while (cur.is_array())
  {
    const array_typet &at = to_array_type(cur);
    if (!at.size().is_constant())
      return std::nullopt;
    shape.push_back(
      static_cast<std::size_t>(
        binary2integer(at.size().value().c_str(), false).to_int64()));
    cur = at.subtype();
  }
  if (shape.empty())
    return std::nullopt;
  return std::make_pair(shape, cur);
}

// Index of the parameter of `function_name` that `arg` forwards unchanged:
// a bare `Name` naming a parameter the function body never rebinds.
static std::optional<std::size_t> forwarded_param_index(
  const nlohmann::json &arg,
  const nlohmann::json &module_body,
  const std::string &function_name)
{
  const nlohmann::json *def = find_function_def(module_body, function_name);
  if (
    def == nullptr || arg.value("_type", "") != "Name" ||
    !def->contains("args") || !def->contains("body"))
    return std::nullopt;

  const std::string name = arg.value("id", "");
  std::set<std::string> loads, bound, rebound;
  collect_scope_names((*def)["body"], loads, bound, rebound);
  if (bound.count(name) != 0 || rebound.count(name) != 0)
    return std::nullopt;

  const nlohmann::json &params = (*def)["args"]["args"];
  for (std::size_t i = 0; i < params.size(); ++i)
    if (params[i].value("arg", "") == name)
      return i;
  return std::nullopt;
}

// `a[lo:hi:step]` on a 1-D array of `length` elements.
std::optional<python_converter::numpy_scalar_pointer_view_infot>
python_converter::slice_view_info(
  std::size_t length,
  const nlohmann::json &slice_node)
{
  const std::optional<std::size_t> len =
    python_frontend::literal_slice_length(length, slice_node);
  const std::optional<long long> step =
    python_frontend::literal_slice_step(slice_node);
  if (!len || !step || *step == 0)
    return std::nullopt;
  numpy_scalar_pointer_view_infot info{};
  info.length = *len;
  info.stride = *step;
  info.shape = {*len};
  if (*step != 1)
    info.strides = {*step};
  return info;
}

// A view whose extents and strides are only known where it is created.
python_converter::numpy_scalar_pointer_view_infot
python_converter::runtime_view_info(std::size_t rank)
{
  numpy_scalar_pointer_view_infot info{};
  info.stride = 1;
  info.shape.assign(rank, 0);
  info.strides.assign(rank, 1);
  info.shape_symbols.assign(rank, "?");
  info.stride_symbols.assign(rank, "?");
  return info;
}

// slice_view_info, or the run-time layout when a bound or the step is not a
// literal. nullopt for a literal zero step.
std::optional<python_converter::numpy_scalar_pointer_view_infot>
python_converter::slice_or_runtime_view_info(
  std::size_t length,
  const nlohmann::json &slice_node)
{
  if (
    std::optional<numpy_scalar_pointer_view_infot> info =
      slice_view_info(length, slice_node))
    return info;
  const std::optional<long long> step =
    python_frontend::literal_slice_step(slice_node);
  if (step && *step == 0)
    return std::nullopt;
  return runtime_view_info();
}

static bool is_index_node(const nlohmann::json &node)
{
  const std::string type = node.value("_type", "");
  return type == "Constant" || type == "UnaryOp" || type == "Name";
}

// `a[lo:hi:step, k]` on a rows x cols array: the selected rows of a column,
// one element every `step * cols`.
std::optional<python_converter::numpy_scalar_pointer_view_infot>
python_converter::column_view_info(
  std::size_t rows,
  std::size_t cols,
  const nlohmann::json &slice_node)
{
  if (
    !slice_node.contains("elts") || slice_node["elts"].size() != 2 ||
    slice_node["elts"][0].value("_type", "") != "Slice" ||
    !is_index_node(slice_node["elts"][1]))
    return std::nullopt;
  std::optional<numpy_scalar_pointer_view_infot> info =
    slice_view_info(rows, slice_node["elts"][0]);
  if (!info)
    return std::nullopt;
  info->stride *= static_cast<long long>(cols);
  info->strides = {info->stride};
  return info;
}

// `a[lo:hi:step]` on a rows x cols array: the selected rows.
std::optional<python_converter::numpy_scalar_pointer_view_infot>
python_converter::row_slice_view_info(
  std::size_t rows,
  std::size_t cols,
  const nlohmann::json &slice_node)
{
  std::optional<numpy_scalar_pointer_view_infot> info =
    slice_view_info(rows, slice_node);
  if (!info)
    return std::nullopt;
  info->stride *= static_cast<long long>(cols);
  info->shape = {info->length, cols};
  info->strides = {info->stride, 1};
  return info;
}

// Length, stride and shape of the view a subscript takes of an array of
// `src_shape`: a 1-D slice, or a row or a column of a 2-D array. nullopt for
// non-literal bounds and any other form.
std::optional<python_converter::numpy_scalar_pointer_view_infot>
python_converter::view_info_from_subscript(
  const std::vector<std::size_t> &src_shape,
  const nlohmann::json &slice_node)
{
  const std::string slice_type = slice_node.value("_type", "");
  if (slice_type == "Slice" && src_shape.size() == 1)
    return slice_or_runtime_view_info(src_shape[0], slice_node);
  if (src_shape.size() != 2)
    return std::nullopt;
  if (slice_type == "Slice")
  {
    if (
      std::optional<numpy_scalar_pointer_view_infot> rows =
        row_slice_view_info(src_shape[0], src_shape[1], slice_node))
      return rows;
    const std::optional<long long> step =
      python_frontend::literal_slice_step(slice_node);
    return step && *step == 0 ? std::nullopt
                              : std::make_optional(runtime_view_info(2));
  }
  if (slice_type == "Tuple")
    return column_view_info(src_shape[0], src_shape[1], slice_node);
  if (!is_index_node(slice_node))
    return std::nullopt;
  numpy_scalar_pointer_view_infot info{};
  info.length = src_shape[1];
  info.stride = 1;
  info.shape = {src_shape[1]};
  return info;
}

// The layout a parameter takes when two call sites pass `a` and `b`: theirs
// when they agree, the run-time one of their rank when they differ or are
// only known at the call site. nullopt when the element type or rank differ.
std::optional<
  std::pair<typet, python_converter::numpy_scalar_pointer_view_infot>>
python_converter::merge_view_layouts(
  const std::pair<typet, numpy_scalar_pointer_view_infot> &a,
  const std::pair<typet, numpy_scalar_pointer_view_infot> &b)
{
  const typet unknown;
  const typet &elem_type = a.first == unknown ? b.first : a.first;
  if (
    (a.first != unknown && b.first != unknown && a.first != b.first) ||
    a.second.readonly != b.second.readonly)
    return std::nullopt;
  if (
    !a.second.is_symbolic() && !b.second.is_symbolic() &&
    same_view_layout(a, b))
    return a;
  if (a.second.shape.size() != b.second.shape.size())
    return std::nullopt;
  numpy_scalar_pointer_view_infot merged =
    runtime_view_info(a.second.shape.size());
  merged.readonly = a.second.readonly;
  return std::make_pair(elem_type, merged);
}

bool python_converter::same_view_layout(
  const std::pair<typet, numpy_scalar_pointer_view_infot> &a,
  const std::pair<typet, numpy_scalar_pointer_view_infot> &b)
{
  return a.first == b.first && a.second.shape == b.second.shape &&
         a.second.stride == b.second.stride &&
         a.second.strides == b.second.strides;
}

// The argument a call passes for parameter `param_index` of `func_name`,
// positionally or by keyword. nullptr when the call is to another function
// or leaves the parameter to its default.
// The method `method` of the module-level class `cls`.
static const nlohmann::json *find_method_def(
  const nlohmann::json &module_body,
  const std::string &cls,
  const std::string &method)
{
  for (const auto &stmt : module_body)
    if (stmt.value("_type", "") == "ClassDef" && stmt.value("name", "") == cls)
      for (const auto &member : stmt["body"])
        if (
          member.value("_type", "") == "FunctionDef" &&
          member.value("name", "") == method)
          return &member;
  return nullptr;
}

// The definition a view callee names: `f` for a function, `C.m` for a
// method of a module-level class.
static const nlohmann::json *
find_callee_def(const nlohmann::json &module_body, const std::string &callee)
{
  const std::size_t dot = callee.find('.');
  return dot == std::string::npos
           ? find_function_def(module_body, callee)
           : find_method_def(
               module_body, callee.substr(0, dot), callee.substr(dot + 1));
}

static bool
is_module_class(const nlohmann::json &module_body, const std::string &name)
{
  for (const auto &stmt : module_body)
    if (stmt.value("_type", "") == "ClassDef" && stmt.value("name", "") == name)
      return true;
  return false;
}

// The class an instance expression of the module visibly belongs to:
// `C(...)`, or a module-level name bound once to it.
static std::string
receiver_class(const nlohmann::json &receiver, const nlohmann::json &body)
{
  const nlohmann::json *value = &receiver;
  if (receiver.value("_type", "") == "Name")
    value = single_assigned_value(body, "", receiver.value("id", ""));
  if (
    value == nullptr || value->value("_type", "") != "Call" ||
    (*value)["func"].value("_type", "") != "Name")
    return "";
  const std::string name = (*value)["func"].value("id", "");
  return is_module_class(body, name) ? name : "";
}

// `func` is `Class.method`, where `method` is a `@staticmethod` of the
// module-level `cls`, so the call passes no `self`.
static bool is_static_method_call(
  const nlohmann::json &func,
  const nlohmann::json &module_body,
  const std::string &cls,
  const std::string &method)
{
  if (
    func.value("_type", "") != "Attribute" ||
    func.value("attr", "") != method ||
    func["value"].value("_type", "") != "Name" || func["value"]["id"] != cls)
    return false;
  const nlohmann::json *def = find_method_def(module_body, cls, method);
  if (def == nullptr)
    return false;
  for (const auto &decorator : (*def)["decorator_list"])
    if (decorator.value("id", "") == "staticmethod")
      return true;
  return false;
}

// Whether `call` calls the callee `callee` names, and how many parameters
// the call does not pass: `self` for a method or a constructor.
static std::optional<std::size_t> callee_parameter_offset(
  const nlohmann::json &call,
  const nlohmann::json &module_body,
  const std::string &callee)
{
  const nlohmann::json &func = call.value("func", nlohmann::json::object());
  const std::size_t dot = callee.find('.');
  if (dot == std::string::npos)
    return func.value("_type", "") == "Name" && func.value("id", "") == callee
             ? std::make_optional<std::size_t>(0)
             : std::nullopt;
  const std::string cls = callee.substr(0, dot);
  const std::string method = callee.substr(dot + 1);
  if (
    method != "__init__" &&
    is_static_method_call(func, module_body, cls, method))
    return 0;
  const bool matches =
    method == "__init__"
      ? func.value("_type", "") == "Name" && func.value("id", "") == cls
      : func.value("_type", "") == "Attribute" &&
          func.value("attr", "") == method &&
          receiver_class(func["value"], module_body) == cls;
  return matches ? std::make_optional<std::size_t>(1) : std::nullopt;
}

static const nlohmann::json *call_site_argument(
  const nlohmann::json &call,
  const nlohmann::json &module_body,
  const std::string &func_name,
  std::size_t param_index)
{
  const std::optional<std::size_t> offset =
    callee_parameter_offset(call, module_body, func_name);
  if (!offset || param_index < *offset || !call.contains("args"))
    return nullptr;
  if (call["args"].size() > param_index - *offset)
    return &call["args"][param_index - *offset];
  const nlohmann::json *def = find_callee_def(module_body, func_name);
  if (
    def == nullptr || !call.contains("keywords") ||
    (*def)["args"]["args"].size() <= param_index)
    return nullptr;
  const std::string param =
    (*def)["args"]["args"][param_index].value("arg", "");
  for (const auto &keyword : call["keywords"])
    if (keyword.value("arg", "") == param)
      return &keyword["value"];
  return nullptr;
}

static std::string
view_param_key(const std::string &func_name, std::size_t param_index)
{
  return func_name + "#" + std::to_string(param_index);
}

// Whether `arg` forwards a parameter whose inference is already in progress:
// a recursive call, whose layout the other call sites determine.
static bool forwards_param_being_inferred(
  const nlohmann::json &arg,
  const nlohmann::json &module_body,
  const std::string &enclosing_function,
  const std::set<std::string> &visiting)
{
  const std::optional<std::size_t> forwarded =
    forwarded_param_index(arg, module_body, enclosing_function);
  return forwarded &&
         visiting.count(view_param_key(enclosing_function, *forwarded)) != 0;
}

// Element kind ("int" or "float") of the array a numpy constructor with
// literal arguments builds; "" when it is not read here. Only the keywords
// the conversion reflects in the array are accepted.
static std::string
filled_array_dtype(const std::string &ctor, const nlohmann::json &call)
{
  static const std::map<std::string, std::set<std::string>> keywords = {
    {"zeros", {"dtype"}},
    {"ones", {"dtype"}},
    {"linspace", {}},
    {"full", {"dtype"}},
    {"eye", {"dtype", "M", "k"}},
    {"identity", {"dtype"}}};
  const auto allowed = keywords.find(ctor);
  if (allowed == keywords.end())
    return "";
  for (const auto &kw : call.value("keywords", nlohmann::json::array()))
  {
    if (allowed->second.count(kw.value("arg", "")) == 0)
      return "";
    // `dtype=np.int64` and the like are not read here.
    if (kw.value("arg", "") == "dtype")
      return kw["value"].value("id", "");
  }
  if (ctor != "full")
    return "float";
  const nlohmann::json &fill =
    call["args"].size() == 2 ? call["args"][1] : nlohmann::json();
  if (!fill.is_object() || fill.value("_type", "") != "Constant")
    return "";
  return fill["value"].is_number_integer() ? "int"
         : fill["value"].is_number_float() ? "float"
                                           : "";
}

// Type of the array a numpy constructor other than `np.array` builds from
// literal arguments: `zeros`, `ones`, `arange`, `linspace`, `full`, `eye`
// and `identity`.
std::optional<typet> python_converter::numpy_filled_array_type(
  const nlohmann::json &value,
  const std::string &function) const
{
  if (
    const std::optional<typet> arange =
      numpy_arange_array_type(value, function))
    return arange;
  const std::optional<std::vector<std::size_t>> shape =
    numpy_filled_array_shape(value);
  if (!shape)
    return std::nullopt;
  const std::string dtype =
    filled_array_dtype(value["func"].value("attr", ""), value);
  if (dtype != "float" && dtype != "int")
    return std::nullopt;
  typet type = type_handler_.get_typet(dtype);
  for (auto dim = shape->rbegin(); dim != shape->rend(); ++dim)
    type = array_typet(type, from_integer(*dim, size_type()));
  return type;
}

static bool has_only_dtype_keyword(const nlohmann::json &call)
{
  const auto &keywords = call.value("keywords", nlohmann::json::array());
  return std::all_of(
    keywords.begin(), keywords.end(), [](const nlohmann::json &kw) {
      return kw.value("arg", std::string()) == "dtype";
    });
}

// Type of the array `np.arange` builds when bound to a name in `function`:
// that of the literal its constant arguments materialize to, read the way
// the conversion reads them.
std::optional<typet> python_converter::numpy_arange_array_type(
  const nlohmann::json &value,
  const std::string &function) const
{
  if (
    !is_numpy_array_constructor_expr(value) ||
    value["func"].value("attr", "") != "arange" ||
    !has_only_dtype_keyword(value))
    return std::nullopt;
  const std::optional<nlohmann::json> list =
    numpy_call_expr::arange_literal(value, function, *ast_json);
  if (!list || !list->contains("elts") || (*list)["elts"].empty())
    return std::nullopt;
  return type_handler_.get_typet(*list);
}

// Shape of the non-empty array such a constructor builds.
std::optional<std::vector<std::size_t>>
python_converter::numpy_filled_array_shape(const nlohmann::json &value) const
{
  static const std::set<std::string> filled = {
    "zeros", "ones", "linspace", "full", "eye", "identity"};
  if (!is_numpy_array_constructor_expr(value) || value["args"].empty())
    return std::nullopt;
  const std::string ctor = value["func"].value("attr", "");
  if (
    filled.count(ctor) == 0 ||
    ((ctor == "zeros" || ctor == "ones") && value["args"].size() != 1))
    return std::nullopt;
  const std::optional<std::vector<std::size_t>> shape =
    get_numpy_constructor_shape(value);
  const bool empty = !shape || shape->empty() ||
                     std::find(shape->begin(), shape->end(), 0) != shape->end();
  return empty ? std::nullopt : shape;
}

// Type of the array bound to `arr_name` where code in `function` reads it at
// `line`: a literal `np.array(...)`, a call to a function returning one,
// `np.zeros`/`np.ones`, or another name for such an array.
std::optional<typet> python_converter::numpy_literal_array_type(
  const std::string &arr_name,
  const std::string &function,
  int line,
  unsigned depth) const
{
  const nlohmann::json &module_body = (*ast_json)["body"];
  const std::optional<std::string> scope =
    binding_function(module_body, function, arr_name);
  // Code of another scope runs at a time the line does not order.
  const nlohmann::json *value =
    scope ? reaching_assigned_value(
              module_body, *scope, arr_name, *scope == function ? line : -1)
          : nullptr;
  if (value == nullptr)
    return std::nullopt;
  if (value->value("_type", "") == "Name")
    return depth > 8 ? std::nullopt
                     : numpy_literal_array_type(
                         value->value("id", ""),
                         *scope,
                         value->value("lineno", -1),
                         depth + 1);
  if (
    const std::optional<typet> type =
      try_infer_numpy_array_arg_type(*value, module_body))
    return type;
  return numpy_filled_array_type(*value, *scope);
}

// `view[lo:hi:step]` on a 1-D view with constant length and stride.
std::optional<python_converter::numpy_scalar_pointer_view_infot>
python_converter::subview_info(
  const numpy_scalar_pointer_view_infot &parent,
  const nlohmann::json &slice_node)
{
  if (slice_node.value("_type", "") != "Slice" || parent.shape.size() != 1)
    return std::nullopt;
  if (parent.is_symbolic())
    return runtime_view_info();
  std::optional<numpy_scalar_pointer_view_infot> info =
    slice_or_runtime_view_info(parent.length, slice_node);
  if (!info || info->is_symbolic())
    return info;
  info->stride *= parent.stride;
  info->strides.clear();
  if (info->stride != 1)
    info->strides = {info->stride};
  return info;
}

// `a.diagonal()` of a 2-D array: a read-only view stepping over a row and a
// column at a time.
std::optional<
  std::pair<typet, python_converter::numpy_scalar_pointer_view_infot>>
python_converter::infer_diagonal_view_layout(
  const nlohmann::json &call,
  const std::string &function) const
{
  const nlohmann::json &func = call["func"];
  if (
    func.value("_type", "") != "Attribute" ||
    func.value("attr", "") != "diagonal" || !call["args"].empty() ||
    !call.value("keywords", nlohmann::json::array()).empty() ||
    func["value"].value("_type", "") != "Name")
    return std::nullopt;
  const std::optional<typet> array_type = numpy_literal_array_type(
    func["value"].value("id", ""), function, call.value("lineno", -1));
  const auto shape_elem =
    array_type ? array_type_shape_and_elem(*array_type) : std::nullopt;
  if (!shape_elem || shape_elem->first.size() != 2)
    return std::nullopt;
  const std::vector<std::size_t> &shape = shape_elem->first;
  numpy_scalar_pointer_view_infot info{};
  info.length = std::min(shape[0], shape[1]);
  info.stride = static_cast<long long>(shape[1]) + 1;
  info.shape = {info.length};
  info.strides = {info.stride};
  info.readonly = true;
  return std::make_pair(shape_elem->second, info);
}

// Layout of a name bound to a view by assignments nested in blocks of its
// scope, as on the branches of an `if` or in a loop: what those views
// share, so the run-time layout when they differ.
std::optional<
  std::pair<typet, python_converter::numpy_scalar_pointer_view_infot>>
python_converter::infer_branch_bound_view_layout(
  const nlohmann::json &node,
  const std::string &function,
  std::set<std::string> &visiting,
  unsigned depth) const
{
  const nlohmann::json &module_body = (*ast_json)["body"];
  const std::string name = node.value("id", "");
  const std::optional<std::string> scope =
    node.value("_type", "") == "Name" && depth <= 8
      ? binding_function(module_body, function, name)
      : std::nullopt;
  if (!scope || declared_global_or_nonlocal(module_body, name))
    return std::nullopt;
  const nlohmann::json &body =
    scope->empty() ? module_body
                   : (*find_function_def(module_body, *scope))["body"];
  std::vector<const nlohmann::json *> values;
  collect_assigned_values(body, name, values);
  if (values.empty() || values.size() != count_scope_stores(body, name))
    return std::nullopt;
  std::optional<std::pair<typet, numpy_scalar_pointer_view_infot>> result;
  for (const nlohmann::json *value : values)
  {
    const auto layout =
      infer_numpy_view_layout(*value, *scope, visiting, depth + 1);
    result = layout && result ? merge_view_layouts(*result, *layout) : layout;
    if (!result)
      return std::nullopt;
  }
  return result;
}

// Element type and layout of the view `node` denotes for code in `function`:
// a parameter forwarded unchanged, or a subscript of a literal array or of
// another such view.
std::optional<
  std::pair<typet, python_converter::numpy_scalar_pointer_view_infot>>
python_converter::infer_numpy_view_layout(
  const nlohmann::json &node,
  const std::string &function,
  std::set<std::string> &visiting,
  unsigned depth) const
{
  const nlohmann::json &module_body = (*ast_json)["body"];
  if (
    const std::optional<std::size_t> forwarded =
      forwarded_param_index(node, module_body, function))
  {
    std::pair<typet, numpy_scalar_pointer_view_infot> result;
    if (!try_infer_numpy_view_param(
          function, *forwarded, result.first, result.second, visiting))
      return std::nullopt;
    return result;
  }
  if (node.value("_type", "") == "Call")
    return infer_diagonal_view_layout(node, function);

  std::string scope = function;
  const nlohmann::json *subscript =
    resolve_view_subscript(node, module_body, scope);
  if (subscript == nullptr)
    return infer_branch_bound_view_layout(node, function, visiting, depth);
  if (
    !subscript->contains("slice") ||
    (*subscript)["value"].value("_type", "") != "Name")
    return std::nullopt;
  const nlohmann::json &base = (*subscript)["value"];
  if (
    const std::optional<typet> arr_type = numpy_literal_array_type(
      base.value("id", ""), scope, subscript->value("lineno", -1)))
  {
    const auto shape_elem = array_type_shape_and_elem(*arr_type);
    if (!shape_elem)
      return std::nullopt;
    const std::optional<numpy_scalar_pointer_view_infot> info =
      view_info_from_subscript(shape_elem->first, (*subscript)["slice"]);
    if (!info)
      return std::nullopt;
    return std::make_pair(shape_elem->second, *info);
  }

  // A slice of the parameter being inferred, passed to the same function:
  // a 1-D view whose element type the other call sites give.
  if (
    forwards_param_being_inferred(base, module_body, scope, visiting) &&
    (*subscript)["slice"].value("_type", "") == "Slice")
    return std::make_pair(typet(), runtime_view_info());
  if (depth > 8)
    return std::nullopt;
  const auto parent = infer_numpy_view_layout(base, scope, visiting, depth + 1);
  if (!parent)
    return std::nullopt;
  const std::optional<numpy_scalar_pointer_view_infot> info =
    subview_info(parent->second, (*subscript)["slice"]);
  if (!info)
    return std::nullopt;
  return std::make_pair(parent->first, *info);
}

bool python_converter::try_infer_numpy_view_param(
  const std::string &func_name,
  std::size_t param_index,
  typet &out_elem_type,
  numpy_scalar_pointer_view_infot &out_info) const
{
  std::set<std::string> visiting;
  return try_infer_numpy_view_param(
    func_name, param_index, out_elem_type, out_info, visiting);
}

// `visiting` holds the parameters on the current forwarding path. Every call
// site must pass a view whose layout can be read and all must agree: a site
// left out would run the callee with another site's length.
bool python_converter::try_infer_numpy_view_param(
  const std::string &func_name,
  std::size_t param_index,
  typet &out_elem_type,
  numpy_scalar_pointer_view_infot &out_info,
  std::set<std::string> &visiting) const
{
  const std::string key = view_param_key(func_name, param_index);
  if (!visiting.insert(key).second)
    return false;
  const nlohmann::json &module_body = (*ast_json)["body"];
  std::vector<numpy_param_call_site> call_sites;
  collect_call_sites(*ast_json, "", call_sites);

  std::optional<std::pair<typet, numpy_scalar_pointer_view_infot>> result;
  bool analyzable = true;
  for (const numpy_param_call_site &site : call_sites)
  {
    const nlohmann::json *arg =
      call_site_argument(*site.call, module_body, func_name, param_index);
    if (
      arg == nullptr || forwards_param_being_inferred(
                          *arg, module_body, site.enclosing_function, visiting))
      continue;
    const auto candidate =
      infer_numpy_view_layout(*arg, site.enclosing_function, visiting);
    const auto merged =
      candidate && result ? merge_view_layouts(*result, *candidate) : candidate;
    analyzable = merged.has_value();
    if (!analyzable)
      break;
    result = merged;
  }

  visiting.erase(key);
  if (!analyzable || !result || result->first == typet())
    return false;
  out_elem_type = result->first;
  out_info = result->second;
  return true;
}

// `visited` guards against a name-aliasing cycle (e.g. `x = y` followed by
// `y = x` in the same scope): resolve_bytes_expr_size would otherwise recurse
// between the two assignments forever, since scope_body's statements are
// scanned in source order, not execution order, and can point at each other.
static std::optional<long long> resolve_bytes_expr_size(
  const nlohmann::json &expr,
  const nlohmann::json &scope_body,
  std::set<std::string> &visited)
{
  if (expr.value("_type", "") == "Call")
    return resolve_bytes_call_size(expr);

  if (expr.value("_type", "") != "Name" || !scope_body.is_array())
    return std::nullopt;

  const std::string name = expr.value("id", "");
  if (!visited.insert(name).second)
    return std::nullopt;

  for (const auto &stmt : scope_body)
    if (assignment_target_name(stmt) == name && stmt.contains("value"))
      return resolve_bytes_expr_size(stmt["value"], scope_body, visited);

  return std::nullopt;
}

static std::optional<long long> resolve_bytes_expr_size(
  const nlohmann::json &expr,
  const nlohmann::json &scope_body)
{
  std::set<std::string> visited;
  return resolve_bytes_expr_size(expr, scope_body, visited);
}

bool python_converter::infer_bytes_param_size_from_call_sites(
  const std::string &func_name,
  size_t param_index,
  long long &out_size) const
{
  std::set<std::string> visiting;
  return infer_bytes_param_size_from_call_sites(
    func_name, param_index, out_size, visiting);
}

// `arg` is a bare `Name` that did not resolve locally: if it names one of
// `enclosing_function`'s own parameters, resolve that parameter's bytes
// size recursively instead.
std::optional<long long> python_converter::resolve_forwarded_bytes_param_size(
  const nlohmann::json &arg,
  const nlohmann::json &module_body,
  const std::string &enclosing_function,
  std::set<std::string> &visiting) const
{
  const nlohmann::json *enclosing_def =
    find_function_def(module_body, enclosing_function);
  if (enclosing_def == nullptr || !enclosing_def->contains("args"))
    return std::nullopt;

  const std::string arg_name = arg.value("id", "");
  const nlohmann::json &enclosing_params = (*enclosing_def)["args"]["args"];
  for (size_t i = 0; i < enclosing_params.size(); ++i)
  {
    if (enclosing_params[i].value("arg", "") != arg_name)
      continue;

    long long forwarded_size = 0;
    if (
      infer_bytes_param_size_from_call_sites(
        enclosing_function, i, forwarded_size, visiting))
      return forwarded_size;
    return std::nullopt;
  }

  return std::nullopt;
}

std::optional<long long> python_converter::resolve_bytes_call_site_arg_size(
  const std::string &enclosing_function,
  const nlohmann::json &call,
  size_t param_index,
  const nlohmann::json &module_body,
  std::set<std::string> &visiting) const
{
  const nlohmann::json *scope_body = &module_body;
  if (!enclosing_function.empty())
  {
    const nlohmann::json *enclosing_def =
      find_function_def(module_body, enclosing_function);
    if (enclosing_def == nullptr || !enclosing_def->contains("body"))
      return std::nullopt;
    scope_body = &(*enclosing_def)["body"];
  }

  const nlohmann::json &arg = call["args"][param_index];
  if (std::optional<long long> size = resolve_bytes_expr_size(arg, *scope_body))
    return size;

  // Not resolvable locally: the argument may be forwarded through the
  // enclosing function's own bytes parameter (same idea as
  // try_infer_numpy_param_type's numpy-shape forwarding).
  if (enclosing_function.empty() || arg.value("_type", "") != "Name")
    return std::nullopt;

  return resolve_forwarded_bytes_param_size(
    arg, module_body, enclosing_function, visiting);
}

bool python_converter::infer_bytes_param_size_from_call_sites(
  const std::string &func_name,
  size_t param_index,
  long long &out_size,
  std::set<std::string> &visiting) const
{
  const std::string key = func_name + "#" + std::to_string(param_index);
  if (!visiting.insert(key).second)
    return false;

  std::vector<numpy_param_call_site> call_sites;
  collect_call_sites(*ast_json, "", call_sites);

  const nlohmann::json &module_body = (*ast_json)["body"];

  bool found = false;
  bool any_unresolved = false;
  long long resolved = 0;
  for (const numpy_param_call_site &site : call_sites)
  {
    const nlohmann::json &call = *site.call;
    if (
      call.value("func", nlohmann::json::object()).value("_type", "") !=
        "Name" ||
      call["func"].value("id", "") != func_name || !call.contains("args") ||
      call["args"].size() <= param_index)
      continue;

    std::optional<long long> size = resolve_bytes_call_site_arg_size(
      site.enclosing_function, call, param_index, module_body, visiting);

    if (!size)
    {
      // A call site whose size we cannot determine may disagree with a
      // resolvable one elsewhere, so track it instead of skipping it.
      any_unresolved = true;
      continue;
    }

    if (found && resolved != *size)
      return false;

    resolved = *size;
    found = true;
  }

  if (found && any_unresolved)
    return false;

  if (found)
    out_size = resolved;
  return found;
}

/// A `Callable` annotation with no `[[A], R]` signature, spelled either bare or
/// through `typing`. A subscripted one carries its return type and is usable.
static bool is_bare_callable_annotation(const nlohmann::json &ann)
{
  if (!ann.is_object())
    return false;
  const std::string kind = ann.value("_type", "");
  if (kind == "Name")
    return ann.value("id", "") == "Callable";
  if (kind == "Attribute")
    return ann.value("attr", "") == "Callable";
  return false;
}

/// The name a single AST node binds, or "" when it binds none.
static std::string bound_name(const nlohmann::json &node)
{
  const std::string kind = node.value("_type", "");
  if (kind == "FunctionDef" || kind == "AsyncFunctionDef" || kind == "ClassDef")
    return node.value("name", "");
  if (kind == "arg")
    return node.value("arg", "");
  if (kind == "alias")
    return node.contains("asname") && node["asname"].is_string()
             ? node["asname"].get<std::string>()
             : node.value("name", "");
  if (kind == "Name" && node.contains("ctx"))
    return node["ctx"].value("_type", "") == "Store" ? node.value("id", "")
                                                     : "";
  return "";
}

/// Whether `node` binds `name` (a parameter, nested definition, import or
/// assignment target), which would shadow the module-level function.
static bool binds_name(const nlohmann::json &node, const std::string &name)
{
  if (node.is_array())
    return std::any_of(node.begin(), node.end(), [&](const auto &child) {
      return binds_name(child, name);
    });
  if (!node.is_object())
    return false;
  if (bound_name(node) == name)
    return true;
  return std::any_of(node.begin(), node.end(), [&](const auto &child) {
    return binds_name(child, name);
  });
}

/// Whether \p value is a constant that is true, as a function is.
static bool is_truthy_constant(const nlohmann::json &value)
{
  if (value.value("_type", "") != "Constant" || value.contains("_bigint"))
    return false;
  const nlohmann::json &v = value["value"];
  return (v.is_boolean() && v.get<bool>()) ||
         (v.is_number_integer() && v.get<long long>() != 0) ||
         (v.is_number_float() && v.get<double>() != 0.0) ||
         (v.is_string() && !v.get<std::string>().empty());
}

/// The functions a body returns by name, through conditional expressions.
/// Empty when any return value is something else, other than one \p skip
/// accepts.
static std::vector<std::string> returned_function_names(
  const nlohmann::json &function_node,
  bool (*skip)(const nlohmann::json &) = nullptr)
{
  std::vector<nlohmann::json> values;
  collect_return_values(function_node["body"], values);
  std::vector<std::string> names;
  while (!values.empty())
  {
    const nlohmann::json value = values.back();
    values.pop_back();
    const std::string kind = value.value("_type", "");
    if (kind == "Name")
    {
      const std::string name = value["id"].get<std::string>();
      if (
        binds_name(function_node["args"], name) ||
        binds_name(function_node["body"], name))
        return {};
      names.push_back(name);
    }
    else if (kind == "IfExp")
    {
      values.push_back(value["body"]);
      values.push_back(value["orelse"]);
    }
    else if (!skip || !skip(value))
      return {};
  }
  return names;
}

bool python_converter::same_signature(const code_typet &a, const code_typet &b)
{
  if (
    a.return_type() != b.return_type() ||
    a.arguments().size() != b.arguments().size())
    return false;
  for (std::size_t i = 0; i < a.arguments().size(); ++i)
    if (a.arguments()[i].type() != b.arguments()[i].type())
      return false;
  return true;
}

static bool is_call_of(const nlohmann::json &node, const std::string &name)
{
  return node.is_object() && node.value("_type", "") == "Call" &&
         node["func"].value("_type", "") == "Name" &&
         node["func"].value("id", "") == name;
}

/// How many reads of `name` there are under `node`, and how many are calls.
/// `name += v` reads it through a Store target.
static std::pair<std::size_t, std::size_t>
count_calls(const nlohmann::json &node, const std::string &name)
{
  std::pair<std::size_t, std::size_t> n{0, 0};
  if (node.is_object())
  {
    const std::string kind = node.value("_type", "");
    n.first += kind == "Name" && node.value("id", "") == name &&
               node["ctx"].value("_type", "") == "Load";
    n.first += kind == "AugAssign" &&
               node["target"].value("_type", "") == "Name" &&
               node["target"].value("id", "") == name;
    n.second += is_call_of(node, name);
  }
  if (node.is_structured())
    for (const auto &child : node)
    {
      const auto sub = count_calls(child, name);
      n.first += sub.first;
      n.second += sub.second;
    }
  return n;
}

static bool only_called(const nlohmann::json &module, const std::string &name)
{
  const auto n = count_calls(module, name);
  return n.first == n.second;
}

/// How many results of calls of `name` under `node` are called at once or
/// bound to a name only ever called.
static std::size_t called_results(
  const nlohmann::json &node,
  const nlohmann::json &module,
  const std::string &name)
{
  std::size_t n = 0;
  if (node.is_object())
  {
    const std::string kind = node.value("_type", "");
    const bool assign = kind == "Assign" && node["targets"].size() == 1;
    const nlohmann::json &target =
      assign ? node["targets"][0] : node.value("target", nlohmann::json());
    n += kind == "Call" && is_call_of(node["func"], name);
    n += (assign || kind == "AnnAssign") && is_call_of(node["value"], name) &&
         target.value("_type", "") == "Name" &&
         only_called(module, target["id"].get<std::string>());
  }
  if (node.is_structured())
    for (const auto &child : node)
      n += called_results(child, module, name);
  return n;
}

/// Whether every read of `name` in `module` is a call whose result is only
/// called; true when there is none.
static bool results_only_called_or_unused(
  const nlohmann::json &module,
  const std::string &name)
{
  const auto n = count_calls(module, name);
  return n.first == n.second &&
         called_results(module, module, name) == n.second;
}

/// Whether the module function `name` is only ever called, and so is every
/// value it returns: a constant it returns is then never read as a value.
static bool
results_only_called(const nlohmann::json &module, const std::string &name)
{
  return count_calls(module, name).second > 0 &&
         results_only_called_or_unused(module, name);
}

/// The names `module` binds to the function `name` of a module spelled as one
/// of `spellings`, by `from m import name [as n]`. Returns nullopt when it may
/// read that function another way: a star import, or `m.name` after
/// `import m`.
static std::optional<std::set<std::string>> imported_function_names(
  const nlohmann::json &module,
  const std::set<std::string> &spellings,
  const std::string &name)
{
  std::set<std::string> names;
  bool imports_module = false, reads_name_attribute = false;
  std::vector<const nlohmann::json *> pending = {&module};
  while (!pending.empty())
  {
    const nlohmann::json &node = *pending.back();
    pending.pop_back();
    const std::string kind = node.is_object() ? node.value("_type", "") : "";
    if (
      kind == "ImportFrom" && node["module"].is_string() &&
      spellings.count(node["module"].get<std::string>()))
      for (const auto &alias : node["names"])
      {
        if (alias["name"] == "*")
          return std::nullopt;
        if (alias["name"] == name)
          names.insert(
            alias["asname"].is_string() ? alias["asname"].get<std::string>()
                                        : name);
      }
    if (kind == "Import")
      for (const auto &alias : node["names"])
        imports_module |= spellings.count(alias["name"].get<std::string>()) > 0;
    reads_name_attribute |=
      kind == "Attribute" && node.value("attr", "") == name;
    if (node.is_structured())
      for (const auto &child : node)
        pending.push_back(&child);
  }
  if (imports_module && reads_name_attribute)
    return std::nullopt;
  return names;
}

/// Whether the function `name` of the imported module being converted is only
/// ever called, in it and in every module that imports it, and so is every
/// value it returns (#10313). Its constant results then stand for functions
/// raising TypeError.
bool python_converter::imported_results_only_called(const std::string &name)
{
  std::set<std::string> spellings;
  for (const auto &[module, path] : imported_modules)
    if (path == current_python_file)
      spellings.insert(module);
  if (spellings.empty() || !results_only_called_or_unused(*ast_json, name))
    return false;
  std::vector<const nlohmann::json *> importers = {entry_ast_};
  for (const auto &[module, ast] : module_ast_pool_)
    if (!spellings.count(module))
      importers.push_back(&ast);
  std::size_t calls = count_calls(*ast_json, name).second;
  for (const nlohmann::json *importer : importers)
  {
    const auto names = imported_function_names(*importer, spellings, name);
    if (!names)
      return false;
    for (const std::string &local : *names)
    {
      if (!results_only_called_or_unused(*importer, local))
        return false;
      calls += count_calls(*importer, local).second;
    }
  }
  return calls > 0;
}

static bool same_node(const nlohmann::json &a, const nlohmann::json &b)
{
  for (const char *key :
       {"lineno", "col_offset", "end_lineno", "end_col_offset"})
    if (!a.contains(key) || !b.contains(key) || a[key] != b[key])
      return false;
  return a.value("_type", "") == b.value("_type", "");
}

/// Where a node sits in its parent: `parent[field]`, or `parent[field][index]`
/// when that field is a list.
struct node_slot
{
  const nlohmann::json *parent;
  std::string field;
  std::ptrdiff_t index;
};

/// The slots under \p node holding \p child, matched by source span: the
/// converter often works on a copy of a module's node.
static void slots_of(
  const nlohmann::json &node,
  const nlohmann::json &child,
  std::vector<node_slot> &slots)
{
  if (node.is_array())
  {
    for (const auto &item : node)
      slots_of(item, child, slots);
    return;
  }
  if (!node.is_object())
    return;
  for (const auto &item : node.items())
  {
    const nlohmann::json &value = item.value();
    if (value.is_object() && same_node(value, child))
      slots.push_back({&node, item.key(), -1});
    else if (value.is_array())
      for (std::size_t i = 0; i < value.size(); ++i)
        if (value[i].is_object() && same_node(value[i], child))
          slots.push_back({&node, item.key(), std::ptrdiff_t(i)});
    slots_of(value, child, slots);
  }
}

static const std::set<std::string> named_binders = {
  "FunctionDef",
  "AsyncFunctionDef",
  "ClassDef",
  "ExceptHandler",
  "MatchAs",
  "MatchStar"};

static bool binds(const nlohmann::json &node, const std::string &name)
{
  const std::string kind = node.value("_type", "");
  const auto names = [&](const char *key) {
    return node.contains(key) && node[key].is_string() && node[key] == name;
  };
  if (named_binders.count(kind))
    return names("name");
  if (kind == "Name")
    return names("id") && node["ctx"].value("_type", "") != "Load";
  if (kind == "alias")
    return node["asname"].is_null() ? names("name") : names("asname");
  return kind == "arg" && names("arg");
}

/// How many nodes under \p node bind \p name, in any scope.
static std::size_t
count_binders(const nlohmann::json &node, const std::string &name)
{
  std::size_t n = node.is_object() && binds(node, name);
  if (node.is_structured())
    for (const auto &child : node)
      n += count_binders(child, name);
  return n;
}

/// Whether \p name is a module def, bound nowhere else, that only calls its
/// positional parameter \p index, so an argument there is never read as a
/// value.
static bool parameter_only_called(
  const nlohmann::json &module,
  const std::string &name,
  std::size_t index)
{
  const nlohmann::json def = try_find_function(module["body"], name);
  if (def.empty() || count_binders(module, name) != 1)
    return false;
  const nlohmann::json &args = def["args"];
  if (!args["posonlyargs"].empty() || index >= args["args"].size())
    return false;
  return only_called_in_frame(
    def["body"], args["args"][index]["arg"].get<std::string>());
}

static bool argument_only_called(
  const nlohmann::json &module,
  const nlohmann::json &call,
  std::size_t index)
{
  const nlohmann::json &args = call["args"];
  const bool starred =
    std::any_of(args.begin(), args.end(), [](const nlohmann::json &arg) {
      return arg.value("_type", "") == "Starred";
    });
  return !starred && call["func"].value("_type", "") == "Name" &&
         parameter_only_called(
           module, call["func"]["id"].get<std::string>(), index);
}

/// Whether \p call calls a def that a top-level `from m import f` of a module
/// of the program binds, bound nowhere else here, and that def only calls its
/// positional parameter \p index.
bool python_converter::imported_argument_only_called(
  const nlohmann::json &call,
  std::size_t index) const
{
  const nlohmann::json &func = call["func"];
  if (func.value("_type", "") != "Name")
    return false;
  const std::string name = func["id"].get<std::string>();
  if (count_binders(*ast_json, name) != 1)
    return false;
  for (const auto &stmt : (*ast_json)["body"])
  {
    if (
      stmt.value("_type", "") != "ImportFrom" || stmt.value("level", 0) != 0 ||
      !stmt["module"].is_string())
      continue;
    const auto module =
      module_ast_pool_.find(stmt["module"].get<std::string>());
    for (const auto &alias : stmt["names"])
    {
      const bool binds_name = alias["asname"].is_string()
                                ? alias["asname"] == name
                                : alias["name"] == name;
      if (binds_name && module != module_ast_pool_.end())
      {
        nlohmann::json direct = call;
        direct["func"]["id"] = alias["name"];
        return argument_only_called(module->second, direct, index);
      }
    }
  }
  return false;
}

/// Whether \p stmt binds its value to a single name only ever called.
static bool
bound_name_only_called(const nlohmann::json &module, const nlohmann::json &stmt)
{
  const std::string kind = stmt.value("_type", "");
  const bool assign = kind == "Assign" && stmt["targets"].size() == 1;
  if (!assign && kind != "AnnAssign")
    return false;
  const nlohmann::json &target = assign ? stmt["targets"][0] : stmt["target"];
  return target.value("_type", "") == "Name" &&
         only_called(module, target["id"].get<std::string>());
}

bool python_converter::slot_only_called(const node_slot &slot)
{
  const nlohmann::json &parent = *slot.parent;
  const std::string kind = parent.value("_type", "");
  if (kind == "Call" && slot.field == "args")
    return argument_only_called(*ast_json, parent, slot.index) ||
           imported_argument_only_called(parent, slot.index);
  if (slot.index >= 0)
    return false;
  if (kind == "Call")
    return slot.field == "func";
  if (kind == "IfExp")
    return slot.field != "test" && ifexp_only_called(parent);
  return slot.field == "value" && current_python_file == main_python_file &&
         bound_name_only_called(*ast_json, parent);
}

/// Whether the value of the conditional expression \p ifexp is only ever
/// called: it is called at once, passed to a parameter its def only calls, or
/// bound to a name of the entry module that is only ever called.
bool python_converter::ifexp_only_called(const nlohmann::json &ifexp)
{
  std::vector<node_slot> slots;
  slots_of(*ast_json, ifexp, slots);
  return !slots.empty() &&
         std::all_of(slots.begin(), slots.end(), [&](const node_slot &slot) {
           return slot_only_called(slot);
         });
}

/// Whether a call of the module function `name` may fold to the constant it
/// returns. Not when it returns functions and its results are only called: a
/// constant it returns stands for a function raising TypeError.
bool python_converter::is_foldable_function(const std::string &name)
{
  if (try_find_function((*ast_json)["body"], name).empty())
    return false;
  const symbolt *fn =
    find_symbol(symbol_id(current_python_file, "", name).to_string());
  if (!fn || !is_code_type(migrate_symbol_type(*fn)))
    return true;
  const typet &returned = to_code_type(fn->get_type()).return_type();
  return !returned.is_pointer() || !returned.subtype().is_code() ||
         !results_only_called(*ast_json, name);
}

/// The signature the module functions \p names share, if any.
std::optional<code_typet>
python_converter::shared_signature(const std::vector<std::string> &names)
{
  std::optional<code_typet> signature;
  for (const std::string &name : names)
  {
    const symbolt *fn =
      find_symbol(symbol_id(current_python_file, "", name).to_string());
    if (!fn || !is_code_type(migrate_symbol_type(*fn)))
      return std::nullopt;
    const code_typet &fn_type = to_code_type(fn->get_type());
    if (!signature)
      signature = fn_type;
    else if (!same_signature(*signature, fn_type))
      return std::nullopt;
  }
  return signature;
}

typet python_converter::returned_function_type(
  const nlohmann::json &function_node)
{
  const auto signature =
    shared_signature(returned_function_names(function_node));
  return signature ? gen_pointer_type(*signature)
                   : type_handler_.get_typet(std::string("Callable"));
}

/// The return type of an unannotated function, inferred before its body is
/// converted. A module function that returns functions on some paths and true
/// constants on the others returns functions, when its results are only
/// called: calling a constant raises TypeError (#9824).
typet python_converter::unannotated_return_type(
  const nlohmann::json &function_node)
{
  const std::string name = function_node["name"].get<std::string>();
  if (
    !current_class_name_.empty() || current_func_name_ != name ||
    !(current_python_file == main_python_file
        ? results_only_called(*ast_json, name)
        : returned_function_names(function_node).empty() &&
            imported_results_only_called(name)))
    return infer_return_type_from_body(function_node["body"]);
  const auto signature = shared_signature(
    returned_function_names(function_node, is_truthy_constant));
  return signature ? gen_pointer_type(*signature)
                   : infer_return_type_from_body(function_node["body"]);
}

typet python_converter::named_return_type(
  const std::string &name,
  const nlohmann::json &return_node,
  const nlohmann::json &function_node)
{
  if (is_bare_callable_annotation(return_node))
    return returned_function_type(function_node);
  return resolve_generic_return_type(name, function_node, type_handler_);
}

/// Whether the parameter takes the Any (void*) default: no annotation at all,
/// a class of a module with no model (#9204), or a bare `Callable`, which is
/// worse than none.
static bool parameter_defaults_to_any(const nlohmann::json &element)
{
  if (!element.contains("annotation") || element["annotation"].is_null())
    return true;
  const nlohmann::json &annotation = element["annotation"];
  return annotation.value("unmodelled_class", false) ||
         is_bare_callable_annotation(annotation);
}

void python_converter::track_numpy_param(
  const std::string &arg_id,
  const std::optional<std::vector<std::size_t>> &numpy_param_full_shape,
  bool numpy_array_param,
  const typet &array_type)
{
  if (numpy_param_full_shape)
    numpy_param_shapes_[arg_id] = *numpy_param_full_shape;
  if (numpy_array_param && array_type.is_array())
    numpy_param_array_types_[arg_id] = array_type;

  // classify_numpy_method_call()'s dispatch_rewrite_methods (sort/transpose/
  // sum/.../.T, .../) only rewrites `a.<method>(...)` into the free-function
  // np.<method>(a, ...) shape for a receiver method_base_is_tracked_numpy_array
  // already recognises -- populated elsewhere for a local `np.array(...)`
  // variable's own symbol id, never for a parameter. Without this, a numpy
  // array parameter's method call falls through to the generic function-call
  // dispatch instead, which resolves "transpose" (etc.) as an unrelated
  // same-named symbol and raises a spurious "missing required positional
  // argument" TypeError.
  if (numpy_array_param)
    numpy_array_symbols_.insert(arg_id);
}

// True if 'param_name' is referenced anywhere within 'node'.
static bool
references_name(const nlohmann::json &node, const std::string &param_name)
{
  if (node.is_object())
  {
    if (
      node.value("_type", std::string()) == "Name" &&
      node.value("id", std::string()) == param_name)
      return true;
    for (auto it = node.begin(); it != node.end(); ++it)
      if (references_name(it.value(), param_name))
        return true;
  }
  else if (node.is_array())
  {
    for (const auto &elem : node)
      if (references_name(elem, param_name))
        return true;
  }
  return false;
}

// `value` is the parameter itself, or `+` between it and another parameter of
// `func_def`, which the function then returns as the tagged operation gives
// (#10343).
static bool returns_param_value(
  const nlohmann::json &value,
  const std::string &param_name,
  const nlohmann::json &func_def)
{
  auto is_param = [&](const nlohmann::json &node) {
    return node.value("_type", std::string()) == "Name" &&
           node.value("id", std::string()) == param_name;
  };
  if (is_param(value))
    return true;
  auto is_any_param = [&](const nlohmann::json &node) {
    if (node.value("_type", std::string()) != "Name")
      return false;
    for (const auto &arg : func_def["args"]["args"])
      if (arg.value("arg", std::string()) == node.value("id", std::string()))
        return true;
    return false;
  };
  return value.value("_type", std::string()) == "BinOp" &&
         value["op"].value("_type", std::string()) == "Add" &&
         is_any_param(value["left"]) && is_any_param(value["right"]) &&
         (is_param(value["left"]) || is_param(value["right"]));
}

// `node` names something `func_def` binds: a parameter, a local or itself.
static bool
names_own_binding(const nlohmann::json &node, const nlohmann::json &func_def)
{
  if (!node.is_structured())
    return false;
  if (
    node.is_object() && node.value("_type", std::string()) == "Name" &&
    count_bindings(func_def, node.value("id", std::string())) > 0)
    return true;
  for (const auto &child : node)
    if (names_own_binding(child, func_def))
      return true;
  return false;
}

// `func_def` is no generator and no `return` anywhere in it reads a name the
// function binds, so what it returns does not depend on its arguments.
static bool returns_ignore_arguments(
  const nlohmann::json &node,
  const nlohmann::json &func_def)
{
  if (!node.is_structured())
    return true;
  const std::string type = node.is_object() ? node.value("_type", "") : "";
  if (
    type == "Yield" || type == "YieldFrom" ||
    (type == "Return" &&
     names_own_binding(node.value("value", nlohmann::json()), func_def)))
    return false;
  for (const auto &child : node)
    if (!returns_ignore_arguments(child, func_def))
      return false;
  return true;
}

// A call of a plain module-level function whose result does not depend on
// its arguments, so passing it a tagged value leaves its type as it is.
static bool calls_argument_blind_function(
  const nlohmann::json &value,
  const nlohmann::json &module_body)
{
  if (
    value.value("_type", std::string()) != "Call" ||
    value["func"].value("_type", std::string()) != "Name")
    return false;
  const std::string name = value["func"].value("id", std::string());
  const nlohmann::json *def = find_function_def(module_body, name);
  return def != nullptr &&
         def->value("decorator_list", nlohmann::json::array()).empty() &&
         count_bindings(module_body, name) == 1 &&
         returns_ignore_arguments((*def)["body"], *def);
}

// `value` is `+` between the parameter and a str literal, which gives a str
// or raises TypeError whatever the parameter holds.
static bool
concatenates_str_literal(const nlohmann::json &value, const std::string &param)
{
  if (
    value.value("_type", std::string()) != "BinOp" ||
    value["op"].value("_type", std::string()) != "Add")
    return false;
  auto is_param = [&](const nlohmann::json &node) {
    return node.value("_type", std::string()) == "Name" &&
           node.value("id", std::string()) == param;
  };
  auto is_str = [](const nlohmann::json &node) {
    return node.value("_type", std::string()) == "Constant" &&
           node.contains("value") && node["value"].is_string();
  };
  return (is_param(value["left"]) && is_str(value["right"])) ||
         (is_str(value["left"]) && is_param(value["right"]));
}

// Safe as a `Compare` (always bool), as the parameter's own value, as a str
// concatenation with a literal, or as a call whose result does not depend on
// its arguments. Anything else, e.g. `v * 2`, may itself evaluate to a tagged
// value the fixed return type can't hold.
static bool return_value_safe_for_tagged_param(
  const nlohmann::json &value,
  const std::string &param_name,
  const nlohmann::json &func_def,
  const nlohmann::json &module_body)
{
  return !references_name(value, param_name) ||
         value.value("_type", std::string()) == "Compare" ||
         returns_param_value(value, param_name, func_def) ||
         concatenates_str_literal(value, param_name) ||
         calls_argument_blind_function(value, module_body);
}

// True if some `return` statement anywhere in 'body' would be unsafe once
// 'param_name' becomes a tagged parameter.
static bool any_return_unsafe_for_tagged_param(
  const nlohmann::json &body,
  const std::string &param_name,
  const nlohmann::json &func_def,
  const nlohmann::json &module_body)
{
  if (!body.is_array())
    return false;
  for (const auto &stmt : body)
  {
    if (!stmt.is_object())
      continue;
    if (
      stmt.value("_type", std::string()) == "Return" &&
      stmt.contains("value") && !stmt["value"].is_null() &&
      !return_value_safe_for_tagged_param(
        stmt["value"], param_name, func_def, module_body))
      return true;
    for (const char *key : {"body", "orelse"})
      if (
        stmt.contains(key) && any_return_unsafe_for_tagged_param(
                                stmt[key], param_name, func_def, module_body))
        return true;
  }
  return false;
}

// Counts the value-carrying returns in `body` that are the parameter's own
// value and those that are anything else.
static void count_param_returns(
  const nlohmann::json &body,
  const std::string &param_name,
  const nlohmann::json &func_def,
  size_t &bare,
  size_t &other)
{
  if (!body.is_array())
    return;
  for (const auto &stmt : body)
  {
    if (!stmt.is_object())
      continue;
    if (
      stmt.value("_type", std::string()) == "Return" &&
      stmt.contains("value") && !stmt["value"].is_null())
    {
      (returns_param_value(stmt["value"], param_name, func_def) ? bare
                                                                : other)++;
    }
    for (const char *key : {"body", "orelse"})
      if (stmt.contains(key))
        count_param_returns(stmt[key], param_name, func_def, bare, other);
  }
}

// Tagging `param_name` would leak into the fixed return type of `func_def`.
// Returning the parameter's own value is safe only when nothing else is
// returned and the parameter is never rebound, so the return type is simply
// what the tagged value or operation gives.
static bool tagged_param_return_unsafe(
  const nlohmann::json &func_def,
  const std::string &param_name,
  const nlohmann::json &module_body)
{
  if (!func_def.contains("body"))
    return false;
  if (
    any_return_unsafe_for_tagged_param(
      func_def["body"], param_name, func_def, module_body))
    return true;
  size_t bare = 0;
  size_t other = 0;
  count_param_returns(func_def["body"], param_name, func_def, bare, other);
  return bare > 0 && (other > 0 || count_bindings(func_def, param_name) > 1);
}

// `C.__init__` plus the same name for every module class that reaches it
// through bases and defines no `__init__` of its own, which a call to that
// class runs.
static std::vector<std::string> constructor_callees(
  const nlohmann::json &module_body,
  const std::string &callee)
{
  std::vector<std::string> callees = {callee};
  const std::string suffix = ".__init__";
  if (
    callee.size() <= suffix.size() ||
    callee.compare(callee.size() - suffix.size(), suffix.size(), suffix) != 0)
    return callees;
  std::set<std::string> reached = {
    callee.substr(0, callee.size() - suffix.size())};
  for (bool grew = true; grew;)
  {
    grew = false;
    for (const auto &stmt : module_body)
    {
      const std::string name = stmt.value("name", "");
      if (
        stmt.value("_type", "") != "ClassDef" || reached.count(name) ||
        find_method_def(module_body, name, "__init__") != nullptr)
        continue;
      for (const auto &base : stmt["bases"])
        if (base.value("_type", "") == "Name" && reached.count(base["id"]))
        {
          reached.insert(name);
          callees.push_back(name + suffix);
          grew = true;
          break;
        }
    }
  }
  return callees;
}

// A call with the function and class it sits in.
struct call_context
{
  const nlohmann::json *call;
  const nlohmann::json *function;
  std::string cls;
};

static void collect_call_contexts(
  const nlohmann::json &node,
  const nlohmann::json *function,
  const std::string &cls,
  std::vector<call_context> &out)
{
  if (node.is_array())
  {
    for (const auto &elem : node)
      collect_call_contexts(elem, function, cls, out);
    return;
  }
  if (!node.is_object())
    return;

  const std::string type = node.value("_type", "");
  if (type == "Call")
    out.push_back({&node, function, cls});
  if (type == "FunctionDef")
    function = &node;
  std::string next_cls = cls;
  if (type == "ClassDef")
  {
    function = nullptr;
    next_cls = node.value("name", "");
  }
  for (auto it = node.begin(); it != node.end(); ++it)
    if (it.value().is_object() || it.value().is_array())
      collect_call_contexts(it.value(), function, next_cls, out);
}

// The call is a statement of its function's own body, so it runs on every
// path. A conditional base constructor leaves the attributes it sets unset on
// the other paths, and a read of one would raise AttributeError.
static bool runs_on_every_path(const call_context &site)
{
  if (site.function == nullptr)
    return false;
  for (const auto &stmt : (*site.function)["body"])
    if (
      stmt.value("_type", "") == "Expr" && stmt.contains("value") &&
      &stmt["value"] == site.call)
      return true;
  return false;
}

static bool is_super_init_call(const nlohmann::json &call)
{
  const nlohmann::json &func = call.value("func", nlohmann::json());
  return func.value("attr", "") == "__init__" && func.contains("value") &&
         func["value"].value("_type", "") == "Call" &&
         func["value"]["func"].value("id", "") == "super";
}

static bool derives_from(
  const nlohmann::json &module_body,
  const std::string &cls,
  const std::string &base)
{
  for (const auto &stmt : module_body)
    if (stmt.value("_type", "") == "ClassDef" && stmt.value("name", "") == cls)
      for (const auto &parent : stmt["bases"])
        if (parent.value("_type", "") == "Name" && parent["id"] == base)
          return true;
  return false;
}

// What `super().__init__(...)` passes for parameter `param_index` of
// `base.__init__`, when the class around the call derives from `base`.
static const nlohmann::json *super_init_argument(
  const call_context &site,
  const nlohmann::json &module_body,
  const std::string &base,
  size_t param_index)
{
  if (
    !is_super_init_call(*site.call) || param_index < 1 ||
    !runs_on_every_path(site) || !derives_from(module_body, site.cls, base) ||
    site.call->value("args", nlohmann::json::array()).size() < param_index)
    return nullptr;
  return &(*site.call)["args"][param_index - 1];
}

// The argument `site` passes for parameter `param_index` of `callee`.
static const nlohmann::json *site_argument(
  const call_context &site,
  const nlohmann::json &module_body,
  const std::string &callee,
  size_t param_index)
{
  if (
    const nlohmann::json *arg =
      call_site_argument(*site.call, module_body, callee, param_index))
    return arg;
  const std::string suffix = ".__init__";
  const bool constructor =
    callee.size() > suffix.size() &&
    callee.compare(callee.size() - suffix.size(), suffix.size(), suffix) == 0;
  return constructor ? super_init_argument(
                         site,
                         module_body,
                         callee.substr(0, callee.size() - suffix.size()),
                         param_index)
                     : nullptr;
}

// `f` for a function, `C.m` for a method, as callee names are spelt.
static std::string callee_name_of(const call_context &site)
{
  const std::string name = site.function->value("name", "");
  return site.cls.empty() ? name : site.cls + "." + name;
}

// Tagging the parameter could leak into an already-fixed return type (e.g.
// `return v + v`).
static bool tagging_leaks_into_return(
  const nlohmann::json &module_body,
  const std::string &callee,
  const std::string &param_name)
{
  const nlohmann::json *func_def = find_callee_def(module_body, callee);
  return func_def != nullptr &&
         tagged_param_return_unsafe(*func_def, param_name, module_body);
}

// `body` binds `name` only by `from <module> import name`, where <module>
// is the one `module_file` holds.
static bool imports_by_own_name(
  const nlohmann::json &body,
  const std::string &name,
  const std::string &module_file,
  const std::unordered_map<std::string, std::string> &modules)
{
  if (dynamic_type_detail::count_bindings(body, name) != 1)
    return false;
  for (const auto &stmt : body)
  {
    if (stmt.value("_type", "") != "ImportFrom" || !stmt["module"].is_string())
      continue;
    const auto module = modules.find(stmt["module"].get<std::string>());
    if (module == modules.end() || module->second != module_file)
      continue;
    for (const auto &alias : stmt["names"])
      if (
        alias.value("name", "") == name &&
        alias.value("asname", nlohmann::json()).is_null())
        return true;
  }
  return false;
}

bool python_converter::entry_module_passes_tagged(
  const std::string &callee,
  size_t param_index) const
{
  if (
    entry_ast_ == nullptr || entry_ast_ == ast_json ||
    callee.find('.') != std::string::npos)
    return false;
  const nlohmann::json &body = (*entry_ast_)["body"];
  if (!imports_by_own_name(body, callee, current_python_file, imported_modules))
    return false;
  const nlohmann::json callables = kind_module_body(*entry_ast_);
  std::vector<call_context> sites;
  collect_call_contexts(body, nullptr, "", sites);
  for (const call_context &site : sites)
  {
    const nlohmann::json *arg =
      call_site_argument(*site.call, body, callee, param_index);
    if (arg == nullptr || arg->value("_type", "") != "Name")
      continue;
    const nlohmann::json &scope =
      site.function == nullptr ? body : (*site.function)["body"];
    if (
      dynamic_type_handler_.scope_assigns_divergent_literal_types(
        arg->value("id", ""), scope, callables))
      return true;
  }
  return false;
}

/// \p name is bound once in \p function to an element of its own parameter, as
/// a `for` loop over the parameter binds its target, and every call of
/// \p callee fills that parameter with lists mixing strings and numbers, so
/// the element is read as a tagged scalar (#8921).
bool python_converter::reads_mixed_param_element(
  const std::string &name,
  const nlohmann::json &function,
  const std::string &callee) const
{
  const nlohmann::json *value =
    count_bindings(function, name) == 1
      ? dynamic_type_detail::assigned_value_in(function, name)
      : nullptr;
  if (
    value == nullptr || value->value("_type", "") != "Subscript" ||
    (*value)["value"].value("_type", "") != "Name" ||
    (*value)["slice"].value("_type", "") != "Name")
    return false;
  const std::string list = (*value)["value"].value("id", "");
  const auto &params = function["args"]["args"];
  for (size_t i = 0; i < params.size(); ++i)
  {
    if (params[i].value("arg", "") != list)
      continue;
    std::vector<nlohmann::json> literals;
    std::vector<std::vector<typet>> kinds;
    bool direct = true;
    return count_bindings(function, list) == 1 &&
           call_site_list_literals(callee, i, literals, direct, 0) &&
           literal_element_kinds(literals, kinds) &&
           mixes_str_and_number(pooled_kinds(kinds));
  }
  return false;
}

/// \p callee names `inner` defined in module-level `outer` as
/// `outer@F@inner`: its parameter \p param_index is tagged when a call
/// `outer` makes passes a name bound to divergent literal kinds or to an
/// element of a list mixing strs and numbers.
bool python_converter::infer_nested_dynamic_param(
  const std::string &callee,
  const std::string &param_name,
  size_t param_index) const
{
  const std::size_t sep = callee.find("@F@");
  const std::string outer_name = callee.substr(0, sep);
  const std::string inner_name = callee.substr(sep + 3);
  const nlohmann::json &module_body = (*ast_json)["body"];
  const nlohmann::json *outer = find_function_def(module_body, outer_name);
  const nlohmann::json *inner =
    outer ? find_function_def((*outer)["body"], inner_name) : nullptr;
  if (
    inner == nullptr ||
    tagged_param_return_unsafe(*inner, param_name, module_body))
    return false;

  std::vector<call_context> sites;
  collect_call_contexts((*outer)["body"], outer, "", sites);
  const nlohmann::json callables = kind_module_body();
  return std::any_of(sites.begin(), sites.end(), [&](const call_context &site) {
    const nlohmann::json &call = *site.call;
    if (
      site.function != outer || call["func"].value("_type", "") != "Name" ||
      call["func"].value("id", "") != inner_name ||
      call["args"].size() <= param_index ||
      call["args"][param_index].value("_type", "") != "Name")
      return false;
    const std::string arg = call["args"][param_index].value("id", "");
    return dynamic_type_handler_.scope_assigns_divergent_literal_types(
             arg, (*outer)["body"], callables) ||
           reads_mixed_param_element(arg, *outer, outer_name);
  });
}

bool python_converter::try_infer_dynamic_param_type(
  const std::string &callee,
  const std::string &param_name,
  size_t param_index) const
{
  if (callee.find("@F@") != std::string::npos)
    return infer_nested_dynamic_param(callee, param_name, param_index);
  std::set<std::string> visiting;
  return infer_dynamic_param_forwarded(
    callee, param_name, param_index, visiting);
}

bool python_converter::infer_dynamic_param_forwarded(
  const std::string &callee,
  const std::string &param_name,
  size_t param_index,
  std::set<std::string> &visiting) const
{
  const nlohmann::json &module_body = (*ast_json)["body"];

  if (tagging_leaks_into_return(module_body, callee, param_name))
    return false;

  const std::string key = callee + "#" + std::to_string(param_index);
  if (!visiting.insert(key).second)
    return false;

  std::vector<call_context> call_sites;
  collect_call_contexts(module_body, nullptr, "", call_sites);
  const nlohmann::json callables = kind_module_body();

  // A parameter of the call's own function that is tagged in turn, or a local
  // bound to an element of one fed mixed lists.
  auto forwards_tagged_param =
    [&](const nlohmann::json &arg, const call_context &site) {
      const std::string name = arg.value("id", "");
      const auto &params = (*site.function)["args"]["args"];
      for (size_t i = 0; i < params.size(); ++i)
        if (params[i].value("arg", "") == name)
          return count_bindings(*site.function, name) <= 1 &&
                 infer_dynamic_param_forwarded(
                   callee_name_of(site), name, i, visiting);
      return reads_mixed_param_element(
        name, *site.function, callee_name_of(site));
    };

  auto diverges_at_site =
    [&](const nlohmann::json &value_node, const call_context &site) {
      if (value_node.value("_type", "") != "Name")
        return false;
      const nlohmann::json &scope_body =
        site.function == nullptr ? module_body : (*site.function)["body"];
      return dynamic_type_handler_.scope_assigns_divergent_literal_types(
               value_node.value("id", ""), scope_body, callables) ||
             (site.function != nullptr &&
              forwards_tagged_param(value_node, site));
    };

  bool tagged = false;
  for (const std::string &name : constructor_callees(module_body, callee))
    for (const call_context &site : call_sites)
    {
      const nlohmann::json *arg =
        site_argument(site, module_body, name, param_index);
      tagged = tagged || (arg != nullptr && diverges_at_site(*arg, site));
    }
  visiting.erase(key);
  return tagged || entry_module_passes_tagged(callee, param_index);
}

std::optional<typet> python_converter::try_infer_bytes_param_size(
  const std::string &arg_name,
  const typet &arg_type,
  const symbol_id &id,
  size_t param_index) const
{
  if (
    arg_name == "self" || arg_name == "cls" ||
    !type_utils::is_bytes_array(arg_type) ||
    !to_array_type(arg_type).size().is_constant() ||
    binary2integer(
      to_constant_expr(to_array_type(arg_type).size()).value().c_str(), true) !=
      0)
    return std::nullopt;

  long long inferred_size = 0;
  if (
    !infer_bytes_param_size_from_call_sites(
      id.get_function(), param_index, inferred_size) ||
    inferred_size <= 0)
    return std::nullopt;

  return type_handler_.get_typet("bytes", inferred_size);
}

// How view parameters name a callee: `f` for a function, `C.m` for a method.
std::string
python_converter::numpy_view_callee_name(const symbol_id &function) const
{
  const std::string &cls = function.get_class();
  if (cls.empty())
    return function.get_function();
  // The frontend names a class's `__init__` after the class.
  const std::string method =
    function.get_function() == cls ? "__init__" : function.get_function();
  return cls + "." + method;
}

// A parameter no numpy array was inferred for may receive a scalar-pointer
// view (ADR-NP-003 etapa 2): on success `arg_type` becomes a pointer to the
// element type and the view layout is returned.
std::optional<python_converter::numpy_scalar_pointer_view_infot>
python_converter::infer_numpy_view_param_type(
  const std::string &func_name,
  std::size_t param_index,
  const std::string &arg_name,
  bool numpy_array_param,
  typet &arg_type) const
{
  if (
    numpy_array_param || arg_name == "self" || arg_name == "cls" ||
    (!python_expr::is_void_pointer(arg_type) &&
     !type_handler::is_list_type(arg_type)))
    return std::nullopt;
  typet elem_type;
  numpy_scalar_pointer_view_infot info;
  if (!try_infer_numpy_view_param(func_name, param_index, elem_type, info))
    return std::nullopt;
  arg_type = gen_pointer_type(elem_type);
  return info;
}

void python_converter::register_numpy_view_param(
  const std::optional<numpy_scalar_pointer_view_infot> &view_param,
  const std::string &arg_id,
  const std::string &func_name,
  std::size_t param_index)
{
  const std::string key = func_name + "#" + std::to_string(param_index);
  // A caller converted earlier was told whether this parameter binds a view.
  const auto assumed = numpy_view_params_assumed_.find(key);
  if (
    assumed != numpy_view_params_assumed_.end() &&
    assumed->second != view_param.has_value())
    throw std::runtime_error(
      "TypeError: passing a numpy view to a function defined after its "
      "caller is not supported for this parameter");
  numpy_view_params_decided_.insert(key);
  if (!view_param)
    return;
  numpy_scalar_pointer_view_infot info = *view_param;
  info.source_id = arg_id;
  if (info.is_symbolic())
    declare_runtime_numpy_view_param(info, arg_id, key);
  numpy_pointer_view_info_[arg_id] = info;
  numpy_array_symbols_.insert(arg_id);
  numpy_view_param_symbols_.insert(arg_id);
  numpy_view_params_.insert(key);
}

// The element type and layout call sites give a parameter, inferred once.
const std::optional<
  std::pair<typet, python_converter::numpy_scalar_pointer_view_infot>> &
python_converter::inferred_numpy_view_param(
  const std::string &func_name,
  std::size_t param_index)
{
  const std::string key = func_name + "#" + std::to_string(param_index);
  auto cached = numpy_view_param_layouts_.find(key);
  if (cached != numpy_view_param_layouts_.end())
    return cached->second;
  std::pair<typet, numpy_scalar_pointer_view_infot> layout;
  const bool inferred =
    find_callee_def((*ast_json)["body"], func_name) != nullptr &&
    try_infer_numpy_view_param(
      func_name, param_index, layout.first, layout.second);
  return numpy_view_param_layouts_
    .emplace(key, inferred ? std::make_optional(layout) : std::nullopt)
    .first->second;
}

// Whether parameter `param_index` of `func_name` binds a view. For a function
// defined after the caller being converted this is what its call sites
// imply, which register_numpy_view_param confirms when it gets there.
bool python_converter::is_bound_numpy_view_param(
  const std::string &func_name,
  std::size_t param_index)
{
  const std::string key = func_name + "#" + std::to_string(param_index);
  if (numpy_view_params_decided_.count(key) != 0)
    return numpy_view_params_.count(key) != 0;
  const auto &layout = inferred_numpy_view_param(func_name, param_index);
  return numpy_view_params_assumed_.emplace(key, layout.has_value())
    .first->second;
}

// The view a call passes must have the element type its parameter was
// given: the callee reads the storage through a pointer of that type.
void python_converter::reject_numpy_view_argument_type_mismatch(
  const nlohmann::json &call)
{
  const std::string func_name = call["func"].value("id", "");
  for (std::size_t i = 0; i < call["args"].size(); ++i)
  {
    const nlohmann::json &arg = call["args"][i];
    if (
      arg.value("_type", "") != "Name" ||
      !is_bound_numpy_view_param(func_name, i))
      continue;
    const symbolt *symbol =
      symbol_table_.find_symbol(resolve_name_symbol_id(arg.value("id", "")));
    const auto &layout = inferred_numpy_view_param(func_name, i);
    if (symbol == nullptr || !layout)
      continue;
    typet type = ns.follow(symbol->get_type());
    while (type.is_pointer() || type.is_array())
      type = ns.follow(type.subtype());
    if (type != ns.follow(layout->first))
      throw std::runtime_error(
        "TypeError: passing a numpy view whose element type differs from "
        "the one inferred for the parameter is not supported");
  }
}

// The statics a caller writes the layout of a run-time view parameter to,
// one extent and one stride per axis. Created on first use, which may be a
// call converted before the callee.
const python_converter::numpy_runtime_view_layoutt &
python_converter::runtime_numpy_view_statics(
  const std::string &key,
  std::size_t rank)
{
  const auto existing = numpy_runtime_view_statics_.find(key);
  if (existing != numpy_runtime_view_statics_.end())
    return existing->second;
  const typet ll_type = signedbv_typet(64);
  locationt location;
  location.set_file(current_python_file);
  numpy_runtime_view_layoutt statics;
  for (std::size_t axis = 0; axis < rank; ++axis)
    for (std::vector<std::string> *ids : {&statics.extents, &statics.strides})
    {
      const std::string name =
        "$numpy_view_layout$" + key + "$" + std::to_string(axis) +
        (ids == &statics.extents ? "$extent" : "$stride");
      const std::string id = "py:" + current_python_file + "@" + name;
      symbolt symbol =
        create_symbol(current_python_file, name, id, location, ll_type);
      symbol.lvalue = true;
      symbol.file_local = true;
      symbol.static_lifetime = true;
      symbol.set_value(gen_zero(get_int64_type()));
      symbol_table_.add(symbol);
      ids->push_back(id);
    }
  return numpy_runtime_view_statics_.emplace(key, statics).first->second;
}

// A view parameter with a run-time layout reads it from the statics its
// caller sets right before the call. The callee copies them into locals on
// entry, so a nested call to itself leaves them intact.
void python_converter::declare_runtime_numpy_view_param(
  numpy_scalar_pointer_view_infot &info,
  const std::string &arg_id,
  const std::string &key)
{
  const symbolt &param = *symbol_table_.find_symbol(arg_id);
  const typet ll_type = signedbv_typet(64);
  numpy_runtime_view_layoutt locals;
  for (std::size_t axis = 0; axis < info.shape.size(); ++axis)
    for (std::vector<std::string> *ids : {&locals.extents, &locals.strides})
    {
      const std::string suffix =
        "$numpy_view$" + std::to_string(axis) +
        (ids == &locals.extents ? "$extent" : "$stride");
      symbolt symbol = create_symbol(
        current_python_file,
        param.name.as_string() + suffix,
        arg_id + suffix,
        param.location,
        ll_type);
      symbol.lvalue = true;
      symbol.file_local = true;
      symbol_table_.add(symbol);
      ids->push_back(arg_id + suffix);
    }
  info.shape_symbols = locals.extents;
  info.stride_symbols = locals.strides;
  numpy_runtime_view_locals_[key] = {arg_id, locals};
}

// Whether `symbol_id` names a local of `function_id` itself, not of a
// function nested in it.
static bool
is_local_of(const std::string &symbol_id, const std::string &function_id)
{
  const std::string prefix = function_id + "@";
  return symbol_id.rfind(prefix, 0) == 0 &&
         symbol_id.find('@', prefix.size()) == std::string::npos;
}

// Moves the declarations of `ids` out of the blocks nested in `code`.
static void hoist_nested_declarations(
  exprt &code,
  const std::set<std::string> &ids,
  exprt::operandst &out,
  bool outermost)
{
  if (code.id() != "code")
    return;
  if (code.statement() != "block")
  {
    for (exprt &operand : code.operands())
      hoist_nested_declarations(operand, ids, out, false);
    return;
  }
  exprt::operandst kept;
  for (exprt &operand : code.operands())
  {
    const bool declares =
      !outermost && operand.id() == "code" && operand.statement() == "decl" &&
      operand.operands().size() == 1 && operand.op0().is_symbol() &&
      ids.count(operand.op0().identifier().as_string()) != 0;
    if (declares)
      out.push_back(operand);
    else
    {
      hoist_nested_declarations(operand, ids, out, false);
      kept.push_back(operand);
    }
  }
  code.operands() = kept;
}

// Copies each run-time view layout the caller set into the callee's locals.
void python_converter::prepend_runtime_numpy_view_prologue(
  const std::string &function_id,
  exprt &function_body)
{
  exprt::operandst prologue;
  auto copy = [&](const std::string &local, const std::string &caller) {
    const exprt local_expr = symbol_expr(*symbol_table_.find_symbol(local));
    prologue.push_back(code_declt(local_expr));
    prologue.push_back(code_assignt(
      local_expr, symbol_expr(*symbol_table_.find_symbol(caller))));
  };
  for (const auto &[key, entry] : numpy_runtime_view_locals_)
  {
    const auto &[arg_id, locals] = entry;
    if (!is_local_of(arg_id, function_id))
      continue;
    const numpy_runtime_view_layoutt &statics =
      runtime_numpy_view_statics(key, locals.extents.size());
    for (std::size_t axis = 0; axis < locals.extents.size(); ++axis)
    {
      copy(locals.extents[axis], statics.extents[axis]);
      copy(locals.strides[axis], statics.strides[axis]);
    }
  }
  // Layout variables of the function's local view names, and those names
  // themselves when first bound inside a branch: a declaration there would
  // end the name's life with the branch.
  exprt::operandst declarations;
  for (const std::string &local : numpy_view_layout_locals_)
    if (is_local_of(local, function_id))
      declarations.push_back(
        code_declt(symbol_expr(*symbol_table_.find_symbol(local))));
  std::set<std::string> views;
  for (const auto &entry : numpy_view_layout_vars_)
    if (is_local_of(entry.first, function_id))
      views.insert(entry.first);
  hoist_nested_declarations(function_body, views, declarations, true);
  prologue.insert(prologue.begin(), declarations.begin(), declarations.end());
  function_body.operands().insert(
    function_body.operands().begin(), prologue.begin(), prologue.end());
}

// Declares each walrus target local to the function at the top of its body.
// A walrus binds through a plain assignment, which declares nothing, so a
// recursive call shared the caller's binding (#12986).
void python_converter::declare_walrus_locals(
  const std::string &function_id,
  exprt &function_body)
{
  exprt::operandst declarations;
  for (const std::string &local : walrus_locals_)
  {
    const symbolt *symbol = symbol_table_.find_symbol(local);
    if (symbol && !symbol->is_parameter && is_local_of(local, function_id))
      declarations.push_back(code_declt(symbol_expr(*symbol)));
  }
  function_body.operands().insert(
    function_body.operands().begin(), declarations.begin(), declarations.end());
}

static const char *const runtime_view_call_error =
  "TypeError: passing a numpy view whose layout is read at run time to a "
  "function is supported only where the call is what its statement "
  "evaluates first and its arguments are names of views and contain no "
  "calls";

static bool contains_call_node(const nlohmann::json &node)
{
  if (!node.is_object() && !node.is_array())
    return false;
  if (node.is_object() && node.value("_type", "") == "Call")
    return true;
  return std::any_of(node.begin(), node.end(), contains_call_node);
}

// The call of `x = f(...)`, `f(...)` or `return f(...)`; nullptr otherwise.
static const nlohmann::json *statement_level_call(const nlohmann::json &stmt)
{
  const std::string kind = stmt.value("_type", "");
  if (
    (kind != "Assign" && kind != "AnnAssign" && kind != "Expr" &&
     kind != "Return") ||
    !stmt.contains("value") || !stmt["value"].is_object() ||
    stmt["value"].value("_type", "") != "Call")
    return nullptr;
  return &stmt["value"];
}

// Stores the layout of the view `call` passes for run-time parameter
// `param_index` of the function it calls.
void python_converter::store_runtime_numpy_view_layout(
  const nlohmann::json &call,
  const std::string &func_name,
  std::size_t param_index,
  codet &target_block)
{
  const std::size_t rank =
    inferred_numpy_view_param(func_name, param_index)->second.shape.size();
  const nlohmann::json *arg =
    call_site_argument(call, (*ast_json)["body"], func_name, param_index);
  const numpy_scalar_pointer_view_infot *info =
    arg != nullptr && arg->value("_type", "") == "Name"
      ? find_numpy_pointer_view_info(arg->value("id", ""))
      : nullptr;
  if (info == nullptr || std::max<std::size_t>(info->shape.size(), 1) != rank)
    throw std::runtime_error(runtime_view_call_error);
  const numpy_runtime_view_layoutt &statics = runtime_numpy_view_statics(
    func_name + "#" + std::to_string(param_index), rank);
  auto store = [&](const std::string &id, const exprt &value) {
    code_assignt assign(symbol_expr(*symbol_table_.find_symbol(id)), value);
    assign.location() = get_location_from_decl(call);
    target_block.copy_to_operands(assign);
  };
  for (std::size_t axis = 0; axis < rank; ++axis)
  {
    store(statics.extents[axis], numpy_view_extent(*info, axis));
    store(statics.strides[axis], numpy_view_stride(*info, axis));
  }
}

// A statement-level call to a function that reads a parameter's layout at
// run time: the layout of each such argument is stored for the callee before
// the statement. Nothing may run between the stores and the call, so the
// arguments must be free of calls.
void python_converter::bind_runtime_numpy_view_arguments(
  const nlohmann::json &statement,
  codet &target_block)
{
  numpy_runtime_bound_call_ = nullptr;
  const nlohmann::json *call = statement_level_call(statement);
  const std::string callee = call ? numpy_view_callee_of(*call) : "";
  const std::vector<std::size_t> params = runtime_numpy_view_params(callee);
  if (params.empty())
    return;
  // The receiver is evaluated after the stores too.
  if (
    contains_call_node((*call)["args"]) ||
    contains_call_node((*call)["func"]) ||
    contains_call_node(call->value("keywords", nlohmann::json::array())))
    throw std::runtime_error(runtime_view_call_error);

  for (const std::size_t param_index : params)
    store_runtime_numpy_view_layout(*call, callee, param_index, target_block);
  numpy_runtime_bound_call_ = call;
}

// The parameters of `func_name` that bind a view with a run-time layout.
std::vector<std::size_t>
python_converter::runtime_numpy_view_params(const std::string &func_name)
{
  std::vector<std::size_t> params;
  const nlohmann::json *def =
    func_name.empty() ? nullptr
                      : find_callee_def((*ast_json)["body"], func_name);
  if (def == nullptr || !def->contains("args"))
    return params;
  for (std::size_t i = 0; i < (*def)["args"]["args"].size(); ++i)
  {
    const auto &layout = inferred_numpy_view_param(func_name, i);
    if (
      layout && layout->second.is_symbolic() &&
      is_bound_numpy_view_param(func_name, i))
      params.push_back(i);
  }
  return params;
}

void python_converter::reject_unbound_runtime_numpy_view_call(
  const nlohmann::json &call)
{
  // Conversion may hand over a copy of the statement, so the bound call is
  // recognised by its source position.
  const bool bound = numpy_runtime_bound_call_ != nullptr &&
                     call.value("lineno", -1) ==
                       numpy_runtime_bound_call_->value("lineno", -2) &&
                     call.value("col_offset", -1) ==
                       numpy_runtime_bound_call_->value("col_offset", -2);
  if (!bound && !runtime_numpy_view_params(numpy_view_callee_of(call)).empty())
    throw std::runtime_error(runtime_view_call_error);
}

// The callee view parameters name for `call`: a function, or a method or
// constructor of a module-level class; "" for any other call.
std::string python_converter::numpy_view_callee_of(const nlohmann::json &call)
{
  const nlohmann::json &func = call.value("func", nlohmann::json::object());
  if (const auto method = numpy_view_method_callee(call))
    return method->first;
  return func.value("_type", "") == "Name" ? func.value("id", "") : "";
}

/// `self` and `cls` name the receiver only inside a class (#9660).
static bool
names_class_receiver(const std::string &arg_name, const std::string &class_name)
{
  return (arg_name == "self" || arg_name == "cls") && !class_name.empty();
}

/// The type of the annotated parameter \p element. An Optional[dict] is a dict,
/// so that each operation on a dict takes it: None is one with no lists
/// (dict_argument).
typet python_converter::parameter_type(const nlohmann::json &element)
{
  const typet type = get_type_from_annotation(element["annotation"], element);
  if (!is_optional_dict(type))
    return type;
  return type.is_pointer() ? nullable_dict_pointee(type)
                           : dict_handler_->get_dict_struct_type();
}

size_t python_converter::register_function_argument(
  const nlohmann::json &element,
  code_typet &type,
  const symbol_id &id,
  const locationt &location,
  bool is_keyword_only)
{
  (void)is_keyword_only;

  // Extract the argument name and resolve its type from the annotation.
  // Special cases: `self` and `cls` are modelled as pointers to the current
  // class
  std::string arg_name = element["arg"].get<std::string>();
  typet arg_type;

  if (names_class_receiver(arg_name, current_class_name_))
    arg_type = gen_pointer_type(type_handler_.get_typet(current_class_name_));
  else
  {
    if (parameter_defaults_to_any(element))
    {
      // Python does not require type annotations; treat unannotated parameters
      // as Any (void*) to follow Python semantics. A bare `Callable` resolves
      // to a pointer whose code type returns void, so a call through the
      // parameter would carry no value -- Any is the better default (#7672).
      arg_type = any_type();
    }
    else
    {
      // The annotation may name a class defined later in the file; build it
      // first so the copy of its instance attributes below finds its symbol.
      code_blockt class_block;
      process_forward_reference(element["annotation"], class_block);
      arg_type = parameter_type(element);
    }
  }

  // A bare `bytes` annotation carries no length (Python's type syntax has no
  // way to spell one). Recover the real length from this parameter's call
  // sites, so concatenation and hash() inside the callee see the argument's
  // actual size. A generic bytes parameter with many different call-site
  // lengths, like int.from_bytes's, has no single inferable size, and
  // bytes_size_known stays false.
  bool bytes_size_known = false;
  if (
    std::optional<typet> inferred = try_infer_bytes_param_size(
      arg_name, arg_type, id, type.arguments().size()))
  {
    arg_type = *inferred;
    bytes_size_known = true;
  }

  // An unannotated (or bare `list`) parameter defaults to Any/PyListObject*,
  // which numpy arrays cannot pass through without an unsound reinterpret of
  // their raw bytes. If a call site resolvable from the AST feeds this
  // parameter a numpy array of a known shape, keep that concrete array type
  // instead so the parameter stays usable inside the callee (other call
  // sites are not cross-checked for consistency and may still be rejected
  // at the boundary if they mismatch).
  bool numpy_array_param = false;
  if (
    arg_name != "self" && arg_name != "cls" &&
    (python_expr::is_void_pointer(arg_type) ||
     type_handler::is_list_type(arg_type)))
  {
    typet inferred_array_type;
    std::set<std::string> visiting;
    if (
      try_infer_numpy_param_type(
        id.get_function(),
        type.arguments().size(),
        inferred_array_type,
        visiting))
    {
      arg_type = inferred_array_type;
      numpy_array_param = true;
    }
  }
  apply_numpy_scalar_param_type(
    arg_name,
    numpy_array_param,
    id.get_function(),
    type.arguments().size(),
    arg_type);
  reject_if_symbolic_shape_param(
    numpy_array_param,
    arg_type,
    id.get_function(),
    type.arguments().size(),
    arg_name);

  const std::string callee = numpy_view_callee_name(id);
  const std::optional<numpy_scalar_pointer_view_infot> view_param =
    infer_numpy_view_param_type(
      callee, type.arguments().size(), arg_name, numpy_array_param, arg_type);

  // Same idea, but for a parameter fed a dynamically-typed local variable.
  if (
    !numpy_array_param && arg_name != "self" && arg_name != "cls" &&
    python_expr::is_void_pointer(arg_type) &&
    try_infer_dynamic_param_type(callee, arg_name, type.arguments().size()))
  {
    arg_type = type_handler_.get_tagged_object_type();
  }

  // Arrays are converted to pointers so that the backend receives the same
  // representation regardless of how the parameter is declared: normally
  // pointer-to-element (or pointer-to-row for a 2-D array), matching C decay.
  // A numpy-inferred parameter playing either role in an `a[mask]` pattern
  // keeps pointer-to-*whole-array* instead: 1-D decay otherwise
  // erases the array length entirely (bool* looks identical to "pointer to
  // one bool"), and even for `a` itself, row-only decay would make a single
  // dereference yield one row instead of the full array the row-selection
  // model expects. This whole-array decay only applies to parameters typed
  // via the numpy inference above -- an array parameter typed some other way
  // (e.g. a `str` argument, itself a char array) must keep ordinary C decay,
  // since a bare-variable subscript of it (e.g. `s[i]` in a loop) is a
  // completely unrelated, extremely common pattern that must not be
  // mistaken for numpy mask indexing.
  std::optional<std::vector<std::size_t>> numpy_param_full_shape =
    numpy_param_full_shape_of(numpy_array_param, arg_type, type_handler_);
  const typet pre_decay_type = arg_type;

  // A `bytes` parameter with a resolved length stays array-by-value: it is
  // immutable, sized from the call site, and concatenation/hash() inside the
  // callee need the array type directly.
  // function_call_expr::build_positional_arguments passes such an argument
  // by value to match. A generic bytes parameter (e.g. int.from_bytes's)
  // still gets element-pointer decay, accepting callers of any length.
  if (arg_type.is_array() && !bytes_size_known)
  {
    bool used_in_variable_index_subscript = false;
    if (numpy_array_param)
    {
      const nlohmann::json *owning_function =
        find_function_def((*ast_json)["body"], id.get_function());
      used_in_variable_index_subscript =
        owning_function != nullptr &&
        param_used_in_variable_index_subscript(
          arg_name, (*owning_function)["body"], *owning_function);
    }

    arg_type = used_in_variable_index_subscript
                 ? gen_pointer_type(arg_type)
                 : gen_pointer_type(arg_type.subtype());
  }

  // Object-model migration (#3067/#4773): a class-typed parameter receives a
  // migrated `Class*` instance, and Python passes objects by reference. Type
  // the formal as `Class*` (like `self`) so the call signature matches the
  // pointer argument and mutations through the parameter are visible to the
  // caller. A by-value struct formal would mismatch the pointer argument and
  // produce a malformed call expression.
  if (is_user_class_struct_type(arg_type))
    arg_type = gen_pointer_type(arg_type);

  assert(arg_type != typet());

  code_typet::argumentt arg;
  arg.type() = arg_type;
  arg.cmt_base_name(arg_name);

  // Build a unique identifier for the parameter. The identifier mirrors the
  // scheme used elsewhere in the converter (function-id@parameter-name)
  std::string arg_id = id.to_string() + "@" + arg_name;
  arg.cmt_identifier(arg_id);
  arg.identifier(arg_id);
  arg.location() = get_location_from_decl(element);

  track_numpy_param(
    arg_id, numpy_param_full_shape, numpy_array_param, pre_decay_type);

  type.arguments().push_back(arg);
  size_t inserted_index = type.arguments().size() - 1;

  // Materialise a symbol for the parameter so that subsequent passes (e.g.
  // attribute access on instances) can resolve it.
  symbolt param_symbol = create_symbol(
    location.get_file().as_string(),
    arg_name,
    arg_id,
    arg.location(),
    arg_type);
  param_symbol.lvalue = true;
  param_symbol.is_parameter = true;
  param_symbol.file_local = true;
  param_symbol.static_lifetime = false;
  param_symbol.is_extern = false;
  symbol_table_.add(param_symbol);

  register_numpy_view_param(view_param, arg_id, callee, inserted_index);

  symbolt *stored_param = symbol_table_.find_symbol(arg_id);
  if (
    stored_param != nullptr && element.contains("annotation") &&
    !element["annotation"].is_null())
  {
    get_typechecker().cache_annotation_types(
      *stored_param, element["annotation"]);
    stored_param->is_set = type_utils::is_set_annotation(element["annotation"]);

    seed_list_param_element_type(element, id, arg_id, inserted_index);
    dict_handler_->seed_param_key_type(arg_id, element["annotation"]);
  }

  // If the parameter is class-typed (e.g. Foo), copy instance attributes from
  // the class’ synthetic `self` symbol so method bodies can access members via
  // this parameter.
  if (
    arg_name != "self" && arg_name != "cls" &&
    !type_handler_.is_tagged_scalar_type(arg_type))
  {
    typet base_type = arg_type.is_pointer() ? arg_type.subtype() : arg_type;
    if (base_type.id() == "symbol")
      base_type = ns.follow(base_type);

    if (base_type.is_struct())
    {
      const std::string class_name = class_name_of(base_type);

      symbol_id self_sid(
        location.get_file().as_string(), class_name, class_name);
      self_sid.set_object("self");

      copy_instance_attributes(self_sid.to_string(), arg_id);

      std::string normalized_key = create_normalized_self_key(class_name);
      copy_instance_attributes(normalized_key, arg_id);
    }
  }

  return inserted_index;
}

void python_converter::process_function_arguments(
  const nlohmann::json &function_node,
  code_typet &type,
  const symbol_id &id,
  const locationt &location)
{
  std::vector<size_t> positional_indices;
  std::vector<size_t> kwonly_indices;

  // Extract args node to avoid repeated access
  const nlohmann::json &args_node = function_node["args"];

  // Process regular arguments
  for (const nlohmann::json &element : args_node["args"])
  {
    size_t index =
      register_function_argument(element, type, id, location, false);
    positional_indices.push_back(index);
  }

  // Process keyword-only arguments (parameters after * separator)
  if (args_node.contains("kwonlyargs") && !args_node["kwonlyargs"].is_null())
  {
    for (const nlohmann::json &element : args_node["kwonlyargs"])
    {
      size_t index =
        register_function_argument(element, type, id, location, true);
      kwonly_indices.push_back(index);
    }
  }

  if (
    args_node.contains("defaults") && args_node["defaults"].is_array() &&
    !args_node["defaults"].empty() && !positional_indices.empty())
  {
    const auto &defaults = args_node["defaults"];
    size_t defaults_count = defaults.size();

    if (defaults_count <= positional_indices.size())
    {
      for (size_t i = 0; i < defaults_count; ++i)
      {
        size_t positional_index =
          positional_indices[positional_indices.size() - defaults_count + i];
        if (!defaults[i].is_null())
        {
          exprt default_expr = get_default_expr(defaults[i]);
          type.arguments()[positional_index].default_value() = default_expr;
          upgrade_param_type_from_default(
            type.arguments()[positional_index], default_expr);
        }
      }
    }
  }

  if (
    args_node.contains("kw_defaults") && args_node["kw_defaults"].is_array() &&
    args_node["kw_defaults"].size() == kwonly_indices.size())
  {
    const auto &kw_defaults = args_node["kw_defaults"];
    for (size_t i = 0; i < kw_defaults.size(); ++i)
    {
      if (!kw_defaults[i].is_null())
      {
        exprt default_expr = get_default_expr(kw_defaults[i]);
        type.arguments()[kwonly_indices[i]].default_value() = default_expr;
        upgrade_param_type_from_default(
          type.arguments()[kwonly_indices[i]], default_expr);
      }
    }
  }

  // Python object reference semantics: if a non-enum class parameter is
  // mutated inside the function (x.attr = ...), model it as a pointer so
  // that mutations are visible to the caller (same as 'self' for methods).
  if (!function_node.contains("body"))
    return;
  const nlohmann::json &body = function_node["body"];

  // Refine unannotated Any parameters to list model type when body usage
  // clearly matches list semantics (len(x), x[i], list mutator methods).
  // Excluded for the operational models, whose parameters are deliberately
  // typed and whose internals this must not disturb (github #6211). An
  // ordinary imported module is as much part of the program as the entry
  // file: leaving its parameters Any made len() over one run strlen rather
  // than the list model.
  if (!is_model_file(function_node))
  {
    for (auto &param_arg : type.arguments())
    {
      refine_any_param_from_elements(
        param_arg, id.get_function(), &param_arg - type.arguments().data());
      refine_any_param_to_list(
        param_arg,
        body,
        id.get_function(),
        &param_arg - type.arguments().data());
    }
  }

  for (auto &param_arg : type.arguments())
  {
    const std::string param_name = param_arg.get_base_name().as_string();
    if (param_name == "self" || param_name == "cls" || param_name.empty())
      continue;

    // Only applies to user-defined (non-enum) class-typed parameters.
    typet ptype = param_arg.type();
    if (ptype.id() == "symbol")
      ptype = ns.follow(ptype);
    if (!ptype.is_struct())
      continue;
    const std::string class_name = class_name_of(ptype);
    if (
      !json_utils::is_class(class_name, *ast_json) ||
      python_frontend::is_enum_class(class_name, *ast_json))
      continue;

    // Upgrade to pointer when (a) the function body mutates this parameter
    // (param.attr = ...), or (b) the parameter is stored into a `self.attr`
    // slot whose declared field type is itself a pointer — the field-store
    // would otherwise create a struct/pointer mismatch. (See GitHub #4831.)
    bool stored_to_ptr_attr = false;
    if (!current_class_name_.empty())
    {
      std::vector<std::string> stored_attrs;
      collect_self_attr_stores_of_param(param_name, body, stored_attrs);
      if (!stored_attrs.empty())
      {
        const symbolt *cls_sym =
          symbol_table_.find_symbol("tag-" + current_class_name_);
        if (cls_sym && is_struct_type(migrate_symbol_type(*cls_sym)))
        {
          const struct_typet &cs = to_struct_type(cls_sym->get_type());
          for (const std::string &a : stored_attrs)
          {
            if (cs.has_component(a) && cs.get_component(a).type().is_pointer())
            {
              stored_to_ptr_attr = true;
              break;
            }
          }
        }
      }
    }

    if (!param_is_mutated_in_body(param_name, body) && !stored_to_ptr_attr)
      continue;

    // Upgrade the parameter to a pointer and update the parameter symbol.
    typet ptr_type = gen_pointer_type(param_arg.type());
    param_arg.type() = ptr_type;
    const std::string param_id = param_arg.cmt_identifier().as_string();
    if (!param_id.empty())
    {
      symbolt *param_sym = symbol_table_.find_symbol(param_id);
      if (param_sym)
        param_sym->set_type(ptr_type);
    }
  }
}

void python_converter::validate_return_paths(
  const nlohmann::json &function_node,
  const code_typet &type,
  exprt &function_body)
{
  // Skip validation for void/None returns and constructors. A None-returning
  // function (none_type()) implicitly returns None when it falls off the end,
  // so a "missing" return path is correct Python, not a defect.
  if (
    type.return_type().is_empty() ||
    type.return_type().id() == typet::t_empty ||
    type_utils::is_none_type(type.return_type()) ||
    type.return_type().id() == "constructor" ||
    !function_has_missing_return_paths(function_node))
  {
    return;
  }

  locationt loc = get_location_from_decl(function_node);

  code_assertt missing_return_assert;
  // V.3: build the always-fail assert condition in IREP2.
  missing_return_assert.assertion() = migrate_expr_back(gen_false_expr());
  missing_return_assert.location() = loc;
  missing_return_assert.location().comment(
    "Missing return statement detected in function '" + current_func_name_ +
    "'");

  function_body.copy_to_operands(missing_return_assert);
}

/// Gives each RETURN of a string literal in \p node the pointer
/// \p return_type. A return converted before the function's return type was
/// known keeps the literal's array type, which a pointer return cannot hold.
void python_converter::decay_string_literal_returns(
  exprt &node,
  const typet &return_type) const
{
  if (!return_type.is_pointer())
    return;
  if (node.is_code() && to_code(node).get_statement() == "return")
  {
    code_returnt &ret = to_code_return(to_code(node));
    exprt &value = ret.return_value();
    if (
      !ret.has_return_value() || !value.type().is_array() ||
      !value.is_constant())
      return;
    const exprt address = string_literal_address(value);
    value = address.type() == return_type
              ? address
              : typecast_exprt(address, return_type);
    return;
  }
  Forall_operands (it, node)
    decay_string_literal_returns(*it, return_type);
}

typet python_converter::infer_return_type_from_body(const nlohmann::json &body)
{
  auto infer_constant_type = [](const nlohmann::json &constant_value) -> typet {
    if (constant_value.is_number_float())
      return double_type();
    if (constant_value.is_number_integer())
      return long_long_int_type();
    if (constant_value.is_boolean())
      return bool_type();
    if (constant_value.is_string())
      return gen_pointer_type(char_type());
    if (constant_value.is_null())
      return none_type();
    return empty_typet();
  };

  for (const auto &stmt : body)
  {
    if (stmt["_type"] == "Return" && !stmt["value"].is_null())
    {
      const auto &ret_val = stmt["value"];

      // `return self` in a method: surface the class's struct value type so
      // callers can assign to a `Class`-typed local. Without this, fallback
      // inference picks up `Class *` from `self` and the call-site assignment
      // becomes a pointer-to-struct mismatch that trips an assertion in
      // value_set::make_member on later member access. See GitHub #4514.
      if (
        ret_val["_type"] == "Name" && ret_val.contains("id") &&
        ret_val["id"] == "self" && !current_class_name_.empty())
        return type_handler_.get_typet(current_class_name_);

      // If returning a tuple, infer its type. This routine runs twice:
      // once before function body conversion (so return statements can
      // be typed in the right context), and once afterwards.
      // tuple_handler evaluates each element via get_expr, which aborts
      // on a Name that refers to a function-local variable not yet
      // declared in the symbol table. Restrict the pre-body call to
      // tuples whose elements are all Constants (or otherwise
      // resolvable without symbol lookup); for tuples containing
      // locals, leave the return type empty and let the post-body
      // second pass infer it. See #4807.
      if (ret_val["_type"] == "Tuple")
      {
        bool all_constant = true;
        if (ret_val.contains("elts") && ret_val["elts"].is_array())
        {
          for (const auto &elt : ret_val["elts"])
          {
            if (!elt.contains("_type") || elt["_type"] != "Constant")
            {
              all_constant = false;
              break;
            }
          }
        }
        if (all_constant)
          return tuple_handler_->get_tuple_expr(ret_val).type();
        // Fall through -- post-body inference will pick up the real
        // type once the local symbols have been declared.
      }

      // Constant returns (including strings)
      if (ret_val["_type"] == "Constant" && ret_val.contains("value"))
      {
        // Bignum literal (issue #4642): tagged Constant has null value but
        // the function genuinely returns an int. Use int rather than fall
        // through to the null → none branch in infer_constant_type.
        if (ret_val.contains("_bigint"))
          return long_long_int_type();
        typet inferred = infer_constant_type(ret_val["value"]);
        if (!inferred.is_empty())
          return inferred;
      }

      // Heuristic: return dict.get(key, default) -> infer from default literal.
      if (
        ret_val["_type"] == "Call" && ret_val.contains("func") &&
        ret_val["func"].contains("_type") &&
        ret_val["func"]["_type"] == "Attribute" &&
        ret_val["func"].contains("attr") && ret_val["func"]["attr"] == "get" &&
        ret_val.contains("args") && ret_val["args"].is_array() &&
        ret_val["args"].size() >= 2)
      {
        const auto &default_arg = ret_val["args"][1];
        if (
          default_arg.contains("_type") && default_arg["_type"] == "Constant" &&
          default_arg.contains("value"))
        {
          typet inferred = infer_constant_type(default_arg["value"]);
          if (!inferred.is_empty())
            return inferred;
        }
      }
    }
  }

  return empty_typet();
}

/// A default value is direct evidence of an unannotated parameter's type. A
/// function-pointer default enables indirect-call resolution (`def h(op=g)`);
/// a container default keeps len()/subscript off the string path, and unlike
/// the body-usage refinement below it holds inside an imported module too.
void python_converter::upgrade_param_type_from_default(
  code_typet::argumentt &param_arg,
  const exprt &default_expr)
{
  if (!python_expr::is_void_pointer(param_arg.type()))
    return;

  const typet &default_type = default_expr.type();
  const bool is_function_pointer =
    default_type.is_pointer() && default_type.subtype().is_code();
  if (!is_function_pointer && !type_handler::is_list_type(default_type))
    return;

  param_arg.type() = default_type;
  const std::string param_id = param_arg.cmt_identifier().as_string();
  if (param_id.empty())
    return;
  if (symbolt *param_sym = symbol_table_.find_symbol(param_id))
  {
    if (is_function_pointer)
      python_expr::set_function_type(*param_sym, default_type);
    else
      python_expr::set_symbol_type_if_carried(*param_sym, default_type);
  }
}

// `<name> = ...` as a plain, single-target Name assignment. Split out of
// find_numpy_ctor_value_assigned_to to keep its own decision count down.
static bool
is_simple_name_assign_to(const nlohmann::json &stmt, const std::string &name)
{
  return stmt.value("_type", "") == "Assign" && stmt.contains("targets") &&
         stmt["targets"].is_array() && stmt["targets"].size() == 1 &&
         stmt["targets"][0].is_object() &&
         stmt["targets"][0].value("_type", "") == "Name" &&
         stmt["targets"][0].value("id", "") == name;
}

// An `If` statement with a non-empty `orelse` arm -- the only shape
// find_numpy_ctor_value_assigned_to follows into both branches of. Split
// out to keep that function's own decision count down.
static bool is_if_else_with_both_arms(const nlohmann::json &stmt)
{
  return stmt.value("_type", "") == "If" && stmt.contains("body") &&
         stmt["body"].is_array() && stmt.contains("orelse") &&
         stmt["orelse"].is_array() && !stmt["orelse"].empty();
}

// True when `name` is assigned (as a plain single-target Name) anywhere in
// `block`, including inside a nested if/else. find_numpy_ctor_value_assigned_to
// uses this to tell "this if/else doesn't touch `name` at all, keep scanning
// past it" apart from "this if/else assigns `name` but the branches
// disagree or one doesn't assign it", which must stop the scan instead.
static bool block_assigns_name_anywhere(
  const nlohmann::json &block,
  const std::string &name)
{
  if (!block.is_array())
    return false;

  for (const auto &stmt : block)
  {
    if (!stmt.is_object())
      continue;
    if (is_simple_name_assign_to(stmt, name))
      return true;
    if (
      stmt.value("_type", std::string()) == "If" && stmt.contains("body") &&
      (block_assigns_name_anywhere(stmt["body"], name) ||
       (stmt.contains("orelse") &&
        block_assigns_name_anywhere(stmt["orelse"], name))))
      return true;
  }
  return false;
}

// The last direct assignment to `name` in `block[0..end)`, following into
// both arms of a trailing if/else so a branching function is handled the
// same as a straight-line one. Returns the assigned value node only when it
// is a numpy array constructor call (and, for an if/else, when *both* arms
// agree); nullptr for anything else, including a non-constructor assignment
// that would shadow an outer one -- the caller must not keep searching past
// that shadow.
const nlohmann::json *python_converter::find_numpy_ctor_value_assigned_to(
  const nlohmann::json &block,
  std::size_t end,
  const std::string &name) const
{
  if (!block.is_array() || end > block.size())
    return nullptr;

  for (std::size_t i = end; i-- > 0;)
  {
    const nlohmann::json &stmt = block[i];
    if (!stmt.is_object())
      continue;

    if (is_simple_name_assign_to(stmt, name))
    {
      if (
        !stmt.contains("value") || !stmt["value"].is_object() ||
        !is_numpy_array_constructor_expr(stmt["value"]))
        return nullptr;
      return &stmt["value"];
    }

    if (is_if_else_with_both_arms(stmt))
    {
      const nlohmann::json *then_value = find_numpy_ctor_value_assigned_to(
        stmt["body"], stmt["body"].size(), name);
      const nlohmann::json *else_value = find_numpy_ctor_value_assigned_to(
        stmt["orelse"], stmt["orelse"].size(), name);
      if (then_value && else_value)
        return then_value;
      if (
        block_assigns_name_anywhere(stmt["body"], name) ||
        block_assigns_name_anywhere(stmt["orelse"], name))
        return nullptr;
      // Neither arm touches `name` at all -- this if/else is unrelated,
      // keep scanning earlier statements in the outer block for it.
    }
  }
  return nullptr;
}

bool python_converter::block_assigns_numpy_array_to(
  const nlohmann::json &block,
  std::size_t end,
  const std::string &name) const
{
  return find_numpy_ctor_value_assigned_to(block, end, name) != nullptr;
}

bool python_converter::local_var_numpy_array_return(
  const nlohmann::json &func_def) const
{
  const nlohmann::json &body = func_def["body"];
  if (!body.is_array() || body.empty())
    return false;

  const nlohmann::json &last = body.back();
  if (
    !last.is_object() || last.value("_type", "") != "Return" ||
    !last.contains("value") || !last["value"].is_object() ||
    last["value"].value("_type", "") != "Name")
    return false;

  return block_assigns_numpy_array_to(
    body, body.size() - 1, last["value"].value("id", ""));
}

// The name `body`'s own trailing `return <Name>` returns, or nullopt for
// anything else (no trailing return, or a return of something other than a
// bare Name). Split out of reject_incompatible_numpy_local_return_branches
// and shared by nothing else only because local_var_numpy_array_return
// needs the finer-grained block_assigns_numpy_array_to instead -- this one
// just needs the name itself.
static std::optional<std::string>
get_directly_returned_name(const nlohmann::json &body)
{
  if (!body.is_array() || body.empty())
    return std::nullopt;

  const nlohmann::json &last = body.back();
  if (
    !last.is_object() || last.value("_type", "") != "Return" ||
    !last.contains("value") || !last["value"].is_object() ||
    last["value"].value("_type", "") != "Name")
    return std::nullopt;

  return last["value"].value("id", "");
}

// Throws when `then_value`/`else_value` (each a numpy array constructor call
// node, or nullptr) disagree on shape. Split out of
// reject_incompatible_numpy_local_return_branches to keep that function's
// own decision count down.
static void throw_if_branch_shapes_mismatch(
  const nlohmann::json *then_value,
  const nlohmann::json *else_value)
{
  // Conservatively compared by AST equality of the constructor's args,
  // ignoring source location (the same call spelled on two different
  // branch lines, e.g. `np.zeros(3)` on both arms, must not be treated as a
  // mismatch): a solid static shape-equivalence proof (e.g. np.zeros(3) vs
  // np.zeros((3,))) is out of scope here, and rejecting a same-shape pair
  // spelled differently is a false positive ESBMC can live with -- the
  // alternative is joining two differently-shaped concrete array types at
  // the branch merge, which crashes body conversion outright.
  if (
    then_value && else_value && then_value->contains("args") &&
    else_value->contains("args") &&
    !json_utils::ast_equal_ignoring_location(
      (*then_value)["args"], (*else_value)["args"]))
    throw std::runtime_error(
      "TypeError: numpy local array return requires the same shape "
      "across all branches");
}

void python_converter::reject_incompatible_numpy_local_return_branches(
  const nlohmann::json &func_def) const
{
  const nlohmann::json &body = func_def["body"];
  std::optional<std::string> name = get_directly_returned_name(body);
  if (!name)
    return;

  for (std::size_t i = body.size() - 1; i-- > 0;)
  {
    const nlohmann::json &stmt = body[i];
    if (!stmt.is_object() || stmt.value("_type", "") != "If")
      continue;
    if (!is_if_else_with_both_arms(stmt))
      return;

    throw_if_branch_shapes_mismatch(
      find_numpy_ctor_value_assigned_to(
        stmt["body"], stmt["body"].size(), *name),
      find_numpy_ctor_value_assigned_to(
        stmt["orelse"], stmt["orelse"].size(), *name));
    return;
  }
}

// The `returns` annotation get_function_definition's own dispatch should
// see: null when local_var_numpy_array_return's pattern applies (so the
// bogus numpy-model-derived list annotation never locks the return type),
// function_node["returns"] otherwise. Split out so the ternary it needs
// doesn't add a decision point to get_function_definition itself, which is
// already far over the complexity gate.
// `return x[i]` as the last statement, `x` a parameter a call site passes a
// numpy string or complex array for: the annotation of the element it returns.
const nlohmann::json *python_converter::numpy_element_annotation(
  const nlohmann::json &function_node) const
{
  static const nlohmann::json str_annotation = {
    {"_type", "Name"}, {"id", "str"}};
  static const nlohmann::json complex_annotation = {
    {"_type", "Name"}, {"id", "complex"}};
  const nlohmann::json &body = function_node["body"];
  if (
    is_loading_models || body.empty() ||
    body.back().value("_type", "") != "Return")
    return nullptr;
  const nlohmann::json &value = body.back()["value"];
  if (
    !value.is_object() || value.value("_type", "") != "Subscript" ||
    value["value"].value("_type", "") != "Name" ||
    value["slice"].value("_type", "") == "Slice")
    return nullptr;
  const nlohmann::json &params = function_node["args"]["args"];
  for (std::size_t i = 0; i < params.size(); ++i)
  {
    typet type;
    std::set<std::string> visiting;
    if (
      params[i].value("arg", "") != value["value"].value("id", "") ||
      !try_infer_numpy_param_type(
        function_node.value("name", ""), i, type, visiting))
      continue;
    if (type_utils::is_numpy_string_array(type))
      return &str_annotation;
    if (type.is_array() && is_complex_type(type.subtype()))
      return &complex_annotation;
  }
  return nullptr;
}

const nlohmann::json &python_converter::resolve_return_annotation_node(
  const nlohmann::json &function_node) const
{
  static const nlohmann::json null_return_annotation = nullptr;
  const nlohmann::json &returns = function_node["returns"];
  // A class of a module with no model says no more than no annotation.
  if (returns.is_object() && returns.value("unmodelled_class", false))
    return null_return_annotation;
  // A call through a function value reads a tagged value from each def the
  // preprocessor marked, so such a def returns one whatever it is annotated
  // (#13314).
  if (function_node.contains("esbmc_tagged_return"))
    return null_return_annotation;

  // Only bypass an annotation the annotator itself produced (absent, or
  // marked _inferred_annotation) -- an annotation the user actually wrote
  // (e.g. `def make() -> list:`) is authoritative and must not be silently
  // discarded even when the body happens to match the local-array-return
  // shape. A synthesized one also gives way to a tagged return (#8890).
  bool is_synthesized =
    returns.is_null() || returns.value("_inferred_annotation", false);
  if (is_synthesized)
    if (const nlohmann::json *element = numpy_element_annotation(function_node))
      return *element;
  if (
    is_synthesized &&
    (local_var_numpy_array_return(function_node) ||
     numpy_arithmetic_return(function_node) ||
     dynamic_type_handler_.detect_dynamic_return_type(function_node)))
    return null_return_annotation;
  return returns;
}

/// Whether the program, not the annotator, wrote `-> int`.
static bool is_written_int_annotation(const nlohmann::json &returns)
{
  return returns.is_object() && returns.value("id", "") == "int" &&
         !returns.value("_inferred_annotation", false);
}

/// Whether a return in \p stmts (nested blocks included) satisfies \p pred.
static bool any_return(
  const nlohmann::json &stmts,
  const std::function<bool(const nlohmann::json &)> &pred)
{
  for (const auto &s : stmts)
  {
    if (s["_type"] == "Return" && pred(s["value"]))
      return true;
    for (const char *key : {"body", "orelse", "finalbody"})
      if (s.contains(key) && s[key].is_array() && any_return(s[key], pred))
        return true;
    if (s.contains("handlers") && s["handlers"].is_array())
      for (const auto &h : s["handlers"])
        if (any_return(h["body"], pred))
          return true;
  }
  return false;
}

/// The `return` statements in \p node, those of nested scopes excluded.
static size_t count_returns(const nlohmann::json &node)
{
  if (node.is_array())
  {
    size_t count = 0;
    for (const auto &child : node)
      count += count_returns(child);
    return count;
  }
  if (!node.is_object())
    return 0;
  const std::string type = node.value("_type", "");
  if (
    type == "FunctionDef" || type == "AsyncFunctionDef" || type == "ClassDef" ||
    type == "Lambda")
    return 0;
  size_t count = type == "Return";
  for (const auto &child : node)
    count += count_returns(child);
  return count;
}

bool python_converter::is_numpy_param_operand(
  const nlohmann::json &node,
  const nlohmann::json &func_def) const
{
  if (!node.is_object() || node.value("_type", "") != "Name")
    return false;
  const nlohmann::json &params = func_def["args"]["args"];
  for (std::size_t i = 0; i < params.size(); ++i)
  {
    if (params[i].value("arg", "") != node.value("id", ""))
      continue;
    typet array_type;
    std::set<std::string> visiting;
    return try_infer_numpy_param_type(
      func_def.value("name", ""), i, array_type, visiting);
  }
  return false;
}

bool python_converter::is_numpy_arithmetic_node(
  const nlohmann::json &node,
  const nlohmann::json &func_def) const
{
  if (!node.is_object() || node.value("_type", "") != "BinOp")
    return false;
  for (const char *side : {"left", "right"})
    if (
      is_numpy_array_constructor_expr(node[side]) ||
      is_numpy_param_operand(node[side], func_def) ||
      sole_local_numpy_literal(func_def, node[side].value("id", "")) ||
      is_numpy_arithmetic_node(node[side], func_def))
      return true;
  return false;
}

// `(a * 2)[1]` is an element of it, which the annotator types from `2`.
bool python_converter::is_numpy_arithmetic_value(
  const nlohmann::json &node,
  const nlohmann::json &func_def) const
{
  return is_numpy_arithmetic_node(node, func_def) ||
         (node.is_object() && node.value("_type", "") == "Subscript" &&
          is_numpy_arithmetic_node(node["value"], func_def));
}

// `b = a * 2; return b`: the last binding of the returned name.
bool python_converter::is_numpy_arithmetic_binding(
  const nlohmann::json &node,
  const nlohmann::json &func_def) const
{
  if (!node.is_object() || node.value("_type", "") != "Name")
    return false;
  const std::string name = node.value("id", "");
  const nlohmann::json &body = func_def["body"];
  for (std::size_t i = body.size(); i-- > 0;)
  {
    const nlohmann::json &stmt = body[i];
    const bool annotated = stmt.value("_type", "") == "AnnAssign" &&
                           stmt["target"].value("id", "") == name;
    if (annotated || is_simple_name_assign_to(stmt, name))
      return is_numpy_arithmetic_value(stmt["value"], func_def);
  }
  return false;
}

bool python_converter::numpy_arithmetic_return(
  const nlohmann::json &func_def) const
{
  return any_return(func_def["body"], [&](const nlohmann::json &node) {
    return is_numpy_arithmetic_value(node, func_def) ||
           is_numpy_arithmetic_binding(node, func_def);
  });
}

// Bignum literals (#4642) carry `_bigint` with a null value; they are ints.
static bool is_none_return_value(const nlohmann::json &v)
{
  return v.is_null() || (v.value("_type", "") == "Constant" &&
                         v["value"].is_null() && !v.contains("_bigint"));
}

/// Whether a return in \p body yields None: a bare `return`, `return None`, or
/// a conditional expression with a None arm.
static bool returns_none(const nlohmann::json &body)
{
  return any_return(body, [&](const nlohmann::json &v) {
    return is_none_return_value(v) || (v.value("_type", "") == "IfExp" &&
                                       (is_none_return_value(v["body"]) ||
                                        is_none_return_value(v["orelse"])));
  });
}

/// The class every non-None return in \p body constructs (`return C()`), or
/// empty when some return yields anything else.
static std::string
constructed_return_class(const nlohmann::json &body, const nlohmann::json &ast)
{
  std::string cls;
  const bool other = any_return(body, [&](const nlohmann::json &v) {
    if (is_none_return_value(v))
      return false;
    const std::string name =
      v.value("_type", "") == "Call" ? v["func"].value("id", "") : "";
    if (!json_utils::is_class(name, ast) || (!cls.empty() && cls != name))
      return true;
    cls = name;
    return false;
  });
  return other ? std::string() : cls;
}

/// Whether \p body returns a str literal and, besides `return None`, nothing
/// else. A bare `return` builds no value of a str return type.
static bool returns_str_literal_or_none(const nlohmann::json &body)
{
  bool has_str = false;
  const bool other = any_return(body, [&](const nlohmann::json &v) {
    if (v.is_null())
      return true;
    if (is_none_return_value(v))
      return false;
    if (v.value("_type", "") != "Constant" || !v["value"].is_string())
      return true;
    has_str = true;
    return false;
  });
  return has_str && !other;
}

/// The return type a PEP 604 union annotation declares. `T | None` is typed
/// as a parameter's annotation is, so it agrees with `Optional[T]`: a list
/// is a pointer, NULL for None, and a scalar gets the Optional<T> struct. A
/// union without None is its widest scalar.
typet python_converter::union_return_type(
  const nlohmann::json &return_node,
  const nlohmann::json &function_node,
  bool &is_optional)
{
  if (type_utils::annotation_admits_none(return_node))
  {
    is_optional = true;
    return get_type_from_annotation(return_node, function_node);
  }
  TypeFlags flags = type_utils::extract_binop_union_types(return_node);
  if (!flags.has_float && !flags.has_int && !flags.has_bool)
    log_warning("Union with no recognized types, defaulting to pointer");
  return type_utils::select_widest_type(flags, any_type());
}

/// The Optional<T> type a function returns when it can return None but its
/// declared return type cannot hold it, or an empty type (#8016). Python does
/// not enforce annotations, so `-> int` with a `return None` path is Optional
/// too.
typet python_converter::optional_return_type(
  const nlohmann::json &function_node,
  const typet &declared)
{
  // An inferred return (flagged by the annotator) and `-> None` (an empty
  // declared type) count as unannotated.
  const nlohmann::json &returns =
    function_node.value("returns", nlohmann::json());
  const bool unannotated = !returns.is_object() ||
                           returns.value("_inferred_annotation", false) ||
                           declared.is_empty();
  if (
    !returns_none(function_node["body"]) &&
    !type_utils::annotation_admits_none(returns))
    return typet();
  // A list is a pointer, NULL for None, as Optional[list] declares it.
  if (type_handler::is_list_type(declared))
    return declared;
  if (!unannotated)
    return type_handler_.build_optional_type(declared);

  // Unannotated: the value returns decide T.
  // None or an instance: a C*, NULL for None, as Optional[C] declares it.
  const std::string cls =
    constructed_return_class(function_node["body"], *ast_json);
  if (!cls.empty())
    return gen_pointer_type(symbol_typet("tag-" + cls));
  // None or str literals: NULL for None, as Optional[str] declares it.
  if (returns_str_literal_or_none(function_node["body"]))
    return gen_pointer_type(type_handler_.get_typet(std::string("str")));
  // None or functions of one signature: a function pointer, NULL for None.
  const std::vector<std::string> functions =
    returned_function_names(function_node, is_none_return_value);
  if (!functions.empty())
    if (const auto signature = shared_signature(functions))
      return gen_pointer_type(*signature);
  const TypeFlags flags = infer_types_from_returns(function_node["body"]);
  if (!flags.has_int && !flags.has_float && !flags.has_bool)
    return typet();
  return type_handler_.build_optional_type(
    type_utils::select_widest_type(flags, long_long_int_type()));
}

// Names through which a program can reach any function without naming it.
static bool is_dynamic_lookup(const nlohmann::json &node)
{
  static const std::set<std::string> lookups = {
    "globals", "locals", "vars", "eval", "exec"};
  const std::string type = node.value("_type", "");
  if (type == "Name")
    return lookups.count(node.value("id", "")) != 0;
  if (type != "Call" || node["func"].value("id", "") != "getattr")
    return false;
  const nlohmann::json &args = node["args"];
  return args.size() < 2 || !args[1].contains("value") ||
         !args[1]["value"].is_string();
}

// Conservative and syntactic: any string in the AST equal to @p name, other
// than a definition's own name, may reach it -- a Name, an attribute, an
// import alias, a string constant such as getattr's -- and so does a dynamic
// lookup.
static bool json_mentions(const nlohmann::json &node, const std::string &name)
{
  if (node.is_string())
    return node.get_ref<const std::string &>() == name;
  if (!node.is_structured())
    return false;
  if (node.is_object() && is_dynamic_lookup(node))
    return true;
  const std::string type = node.is_object() ? node.value("_type", "") : "";
  const bool is_def =
    type == "FunctionDef" || type == "AsyncFunctionDef" || type == "ClassDef";
  for (auto it = node.begin(); it != node.end(); ++it)
    if (!(is_def && it.key() == "name") && json_mentions(it.value(), name))
      return true;
  return false;
}

// Options that name a function on the command line, or select functions by
// their contracts, rather than in the program.
static bool options_name_functions()
{
  static const char *const named[] = {
    "function",
    "enforce-contract",
    "replace-call-with-contract",
    "enforce-all-contracts",
    "replace-all-contracts"};
  return std::any_of(std::begin(named), std::end(named), [](const char *o) {
    return !config.options.get_option(o).empty();
  });
}

// A dunder is called implicitly, a decorator may call or register what it
// wraps and an option may name a function on the command line, so none of
// them needs the name to appear in the program.
bool python_converter::function_may_be_called(
  const nlohmann::json &function_node) const
{
  const std::string name = function_node["name"].get<std::string>();
  if (
    options_name_functions() ||
    (name.size() > 4 && name.rfind("__", 0) == 0 &&
     name.compare(name.size() - 2, 2, "__") == 0) ||
    !function_node.value("decorator_list", nlohmann::json::array()).empty())
    return true;
  std::vector<const nlohmann::json *> programs = {entry_ast_, ast_json};
  if (extra_asts_)
    for (const nlohmann::json &extra : *extra_asts_)
      programs.push_back(&extra);
  for (const auto &module : module_ast_pool_)
    programs.push_back(&module.second);
  return std::any_of(
    programs.begin(), programs.end(), [&](const nlohmann::json *ast) {
      return ast && json_mentions(*ast, name);
    });
}

// A Python local belongs to its whole function, but a declaration emitted
// where the local is first assigned scopes it to that block, which then ends
// with its DEAD. Moves the declaration of each local first assigned in a
// nested block to the top of the body; one carrying a value becomes an
// assignment where it was. Temporaries, named with a '$', stay block-scoped.
static void collect_nested_local_decls(
  exprt &code,
  bool nested,
  std::vector<codet> &hoisted,
  std::set<irep_idt> &seen,
  const std::unordered_set<std::string> &kept)
{
  for (exprt &op : code.operands())
  {
    if (op.id() != "code")
      continue;
    codet &stmt = to_code(op);
    // An exception handler must start with its caught object's declaration,
    // which exception lowering reads, so only the try body is entered.
    if (stmt.get_statement() == "cpp-catch")
    {
      collect_nested_local_decls(stmt.op0(), true, hoisted, seen, kept);
      continue;
    }
    if (stmt.get_statement() != "decl")
    {
      collect_nested_local_decls(stmt, true, hoisted, seen, kept);
      continue;
    }
    const exprt &var = stmt.op0();
    if (
      !nested || !var.is_symbol() ||
      (id2string(var.identifier()).find('$') != std::string::npos &&
       !kept.count(id2string(var.identifier()))))
      continue;
    if (seen.insert(var.identifier()).second)
    {
      code_declt decl(var);
      decl.location() = stmt.location();
      hoisted.push_back(decl);
    }
    if (stmt.operands().size() > 1)
    {
      code_assignt assign(var, stmt.op1());
      assign.location() = stmt.location();
      op = assign;
    }
    else
      op = code_skipt();
  }
}

exprt python_converter::hoist_local_declarations(exprt body) const
{
  if (body.id() != "code" || to_code(body).get_statement() != "block")
    return body;
  std::vector<codet> hoisted;
  std::set<irep_idt> seen;
  for (const exprt &op : body.operands())
    if (
      op.id() == "code" && to_code(op).get_statement() == "decl" &&
      op.op0().is_symbol())
      seen.insert(op.op0().identifier());
  collect_nested_local_decls(body, false, hoisted, seen, spine_slots_);
  exprt::operandst &ops = body.operands();
  ops.insert(ops.begin(), hoisted.begin(), hoisted.end());
  return body;
}

// A function whose body cannot be converted must not stop the conversion of
// a program that never refers to it (#8391). Its body becomes the failing
// assertion an unmodelled function gets at its call sites, and then an
// assumption that ends the path. A function the program may call keeps the
// conversion error, as do model bodies, where a failure is a frontend bug.
exprt python_converter::get_function_body_or_unsupported(
  const nlohmann::json &function_node)
{
  // A failure leaves the conversion context wherever it was thrown; put back
  // what the enclosing code reads after this function's definition.
  auto context = std::tie(
    current_block,
    current_func_name_,
    current_class_name_,
    current_element_type,
    current_func_return_type_,
    ternary_return_target_,
    scope_stack_,
    global_declarations,
    local_loads,
    enclosing_function_node_,
    pending_captures_,
    current_lhs,
    lhs_store_target_,
    asserted_test_,
    is_converting_lhs,
    is_converting_rhs,
    is_right,
    converting_defaults_,
    converting_lambda_body_,
    in_rhs_type_probe_,
    in_scratch_probe_,
    in_contract_clause_,
    in_lazy_operand_,
    build_static_lists,
    base_ctor_called);
  const auto saved =
    std::apply([](const auto &...v) { return std::make_tuple(v...); }, context);
  try
  {
    return hoist_local_declarations(
      get_block(function_node["body"], /*is_function_body=*/true));
  }
  catch (const std::runtime_error &e)
  {
    if (is_loading_models || function_may_be_called(function_node))
      throw;
    context = saved;
    const std::string name = function_node["name"].get<std::string>();
    log_warning(
      "Cannot convert the body of function '{}': {}; any call to it fails",
      name,
      e.what());
    locationt location = get_location_from_decl(function_node);
    location.user_provided(true);
    location.comment("Unsupported function '" + name + "' is reached");
    // Not the constant false: CFG cleanup treats an assertion of that as
    // the end of the function and drops the assume, so the caller would
    // carry on with an unconstrained result.
    const exprt never = not_exprt(true_exprt());
    code_assertt reached(never);
    reached.location() = location;
    code_blockt body;
    body.copy_to_operands(reached, code_assumet(never));
    return body;
  }
}

/// Records a function whose return statements give an arithmetic result,
/// which infer_types_from_returns takes for a double whatever the operands are.
void python_converter::note_guessed_return(const nlohmann::json &function_node)
{
  std::function<bool(const nlohmann::json &)> arithmetic =
    [&](const nlohmann::json &body) {
      return std::any_of(body.begin(), body.end(), [&](const auto &stmt) {
        const std::string kind = stmt["_type"];
        const bool returns_expression = kind == "Return" &&
                                        !stmt["value"].is_null() &&
                                        ((stmt["value"]["_type"] == "BinOp" &&
                                          !is_bitwise_binop(stmt["value"])) ||
                                         stmt["value"]["_type"] == "UnaryOp");
        return returns_expression ||
               (stmt.contains("body") && stmt["body"].is_array() &&
                arithmetic(stmt["body"])) ||
               (stmt.contains("orelse") && stmt["orelse"].is_array() &&
                arithmetic(stmt["orelse"]));
      });
    };
  if (arithmetic(function_node["body"]))
    guessed_return_functions_.insert(function_node["name"].get<std::string>());
}

/// The return type of a function annotated `-> Any`, inferred from its
/// returns.
typet python_converter::any_return_type(const nlohmann::json &function_node)
{
  note_guessed_return(function_node);
  // Any says no more than no annotation: an int on one path and a str on
  // another give a tagged value, not the int the flags pick (#13476).
  if (dynamic_type_handler_.detect_dynamic_return_type(function_node))
    return type_handler_.get_tagged_object_type();

  // Infer type from return statements
  TypeFlags flags = infer_types_from_returns(function_node["body"]);
  if (
    !flags.has_float && !flags.has_int && !flags.has_bool &&
    body_returns_list_value(function_node["body"]))
  {
    // No scalar type could be inferred but the body returns a list whose
    // element type is unknown. Defaulting to scalar double would retype the
    // returned list's elements and break equality against, e.g., an int
    // list (humaneval_62). Use a generic list type, as an explicit
    // `-> list` annotation would.
    return type_handler_.get_list_type();
  }

  if (!flags.has_float && !flags.has_int && !flags.has_bool)
    log_warning("Default to double since no type could be inferred");
  return type_utils::select_widest_type(flags, double_type());
}

// Some `return` in `body` adds a tagged parameter and one that is tagged or a
// str, which gives a tagged value whatever the return annotation was inferred
// as (#10343).
static bool returns_sum_of_tagged_params(
  const nlohmann::json &body,
  const code_typet &type,
  const type_handler &types)
{
  // 2 for a tagged parameter, 1 for a str one, 0 for anything else, so that a
  // product of 2 or more is a tagged value added to a tagged value or a str.
  auto rank = [&](const nlohmann::json &node) {
    for (const auto &arg : type.arguments())
      if (
        node.value("_type", std::string()) == "Name" &&
        node.value("id", std::string()) == arg.get_base_name().as_string())
        return 2 * types.is_tagged_scalar_type(arg.type()) +
               types.is_string_type(arg.type());
    return 0;
  };
  for (const auto &stmt : body)
  {
    const nlohmann::json &value = stmt.value("value", nlohmann::json());
    if (
      stmt.value("_type", std::string()) == "Return" && value.is_object() &&
      value.value("_type", std::string()) == "BinOp" &&
      value["op"].value("_type", std::string()) == "Add" &&
      rank(value["left"]) * rank(value["right"]) >= 2)
      return true;
    for (const char *key : {"body", "orelse"})
      if (
        stmt.contains(key) && stmt[key].is_array() &&
        returns_sum_of_tagged_params(stmt[key], type, types))
        return true;
  }
  return false;
}

static void tag_sum_of_tagged_params_return(
  const nlohmann::json &body,
  code_typet &type,
  const type_handler &types)
{
  if (returns_sum_of_tagged_params(body, type, types))
    type.return_type() = types.get_tagged_object_type();
}

void python_converter::get_function_definition(
  const nlohmann::json &function_node)
{
  reject_incompatible_numpy_local_return_branches(function_node);

  // Function return type
  code_typet type;
  const nlohmann::json &return_node =
    resolve_return_annotation_node(function_node);

  // Tracks annotations that already encode Optional (e.g. Optional[T] or
  // T | None). When true, the later body_has_none_return pass must not
  // re-wrap the return type as Optional<existing-type>.
  bool annotation_is_optional = false;

  // Determine return type
  if (return_node.is_null())
  {
    // Detects a genuine int/str return divergence, so the function gets a
    // tagged return type instead of the post-hoc scan below narrowing to
    // whichever branch it sees first.
    type.return_type() =
      dynamic_type_handler_.detect_dynamic_return_type(function_node)
        ? type_handler_.get_tagged_object_type()
        : empty_typet();
  }
  else if (return_node["_type"] == "Constant" && return_node["value"].is_null())
  {
    type.return_type() = empty_typet();
  }
  else if (return_node.contains("id") || return_node["_type"] == "Subscript")
  {
    const nlohmann::json &return_type = (return_node["_type"] == "Subscript")
                                          ? return_node["value"]["id"]
                                          : return_node["id"];

    if (return_type == "Any")
      type.return_type() = any_return_type(function_node);
    else if (return_type == "Union")
    {
      // Extract Union member types
      TypeFlags flags = type_utils::extract_union_types(return_node["slice"]);
      type.return_type() = type_utils::select_widest_type(flags, any_type());

      if (!flags.has_float && !flags.has_int && !flags.has_bool)
        log_warning("Union with no recognized types, defaulting to pointer");
    }
    else if (return_type == "list" || return_type == "List")
    {
      type.return_type() = type_handler_.get_list_type();
    }
    else if (return_type == "dict" || return_type == "Dict")
    {
      type.return_type() = dict_handler_->get_dict_struct_type();
    }
    else if (return_type == "str" || return_type == "string")
    {
      // String return types should be pointers, not arrays
      type.return_type() = gen_pointer_type(char_type());
    }
    else if (is_subscripted_as(return_type, return_node, "Tuple", "tuple"))
    {
      type.return_type() =
        tuple_handler_->get_tuple_type_from_annotation(return_node);
    }
    else if (is_subscripted_as(return_type, return_node, "Callable"))
    {
      // A function returning a callable is the general shape of #6640: the
      // caller binds the result to a variable and calls through it, so the
      // return type has to carry the signature. The generic `Callable`
      // pointer has an empty return type, which leaves every such call nondet.
      type.return_type() = get_callable_type(return_node, function_node);
    }
    else if (is_subscripted_as(return_type, return_node, "Optional"))
    {
      // Optional[T]: delegate to the annotation handler, which builds either
      // an Optional<T> struct (for primitive T) or a T* pointer (for str /
      // class T, where None is encoded as NULL). The previous fallthrough to
      // get_typet("Optional") returned a bare pointer_type() (unsignedbv),
      // which the later body_has_none_return pass then re-wrapped as
      // Optional<unsignedbv> — a struct unrelated to the annotated T.
      type.return_type() = get_type_from_annotation(return_node, function_node);
      annotation_is_optional = true;
    }
    else
    {
      type.return_type() = named_return_type(
        return_type.get<std::string>(), return_node, function_node);
    }
  }
  else if (return_node["_type"] == "BinOp")
  {
    type.return_type() =
      union_return_type(return_node, function_node, annotation_is_optional);
  }
  else if (return_node["_type"] == "Tuple")
  {
    // Handle tuple return types such as (int, str)
    // TODO: we must still handle tuple types!
    type.return_type() = type_handler_.get_typet(std::string("tuple"));
  }
  else if (return_node["_type"] == "Constant" || return_node["_type"] == "Str")
  {
    std::string type_string =
      type_utils::remove_quotes(return_node["value"].get<std::string>());
    if (type_string == "str" || type_string == "string")
      type.return_type() = gen_pointer_type(char_type());
    else
      type.return_type() = type_handler_.get_typet(type_string);
  }
  else
    throw std::runtime_error("Return type undefined");

  // Setup function context
  const std::string caller_func_name = current_func_name_;

  locationt location = get_location_from_decl(function_node);

  current_element_type = type.return_type();
  std::string func_name = function_node["name"].get<std::string>();

  // __init__() is renamed to Classname()
  if (func_name == "__init__")
  {
    func_name = current_class_name_;
    type.return_type() = typet("constructor");
  }

  // If we are inside another function, create a nested name
  if (!caller_func_name.empty())
  {
    current_func_name_ = caller_func_name + "@F@" + func_name;
  }
  else
  {
    current_func_name_ = func_name;
  }

  scope_stack_.push_back("@F@" + func_name);
  // The body's `global` declarations end with it. A method, or a function
  // converted at its first call, left them to the code converted after it.
  const std::vector<std::string> saved_globals = global_declarations;

  symbol_id id = create_symbol_id();

  std::string module_name =
    current_python_file.substr(0, current_python_file.find_last_of("."));

  // Process function arguments
  process_function_arguments(function_node, type, id, location);
  tag_sum_of_tagged_params_return(function_node["body"], type, type_handler_);

  // Closure capture (#6256): the cells must exist before the body is
  // converted, so a free variable resolves to the cell rather than walking out
  // to the enclosing frame's local.
  code_blockt captures = create_capture_cells(function_node, id, location);

  const nlohmann::json *enclosing_node = enclosing_function_node_;
  enclosing_function_node_ = &function_node;

  // Stage 1 object-model migration (#3067): a function returning a user-defined
  // class instance returns a *reference* (pointer) to the heap object, matching
  // CPython and the pointer representation already used for locals, parameters
  // and `self`. Returning by value copied the struct out of the callee frame,
  // which (a) breaks identity/aliasing across the call (`y = f(x); y.v = 1`
  // would not be observed through `x`) and (b) forces a pointer->value
  // dereference on `return self`/`return param` that crashes the SMT backend
  // with a sort mismatch. None is encoded as a NULL pointer, so such a return
  // is already nullable and must not be re-wrapped in Optional below.
  //
  // Skip @overload stubs: each carries a single-class annotation (`-> Foo`),
  // but the overload set is polymorphic — the effective return type is resolved
  // per call site from the argument types. Migrating a stub to one Class* loses
  // the alternatives and overrides that call-site resolution (e.g. a
  // `Literal["bar"] -> Bar` overload would be mis-typed as `Foo*`, #3057). The
  // real implementation (a union return) is typed `void*` and never reaches
  // this branch. The same migration is applied below to a return type recovered
  // by post-annotation inference (e.g. `return self`).
  auto migrate_user_class_return = [&](typet &t) -> bool {
    if (
      is_user_class_struct_type(t) &&
      !json_utils::has_overload_decorator(function_node))
    {
      t = gen_pointer_type(t);
      return true;
    }
    return false;
  };
  if (migrate_user_class_return(type.return_type()))
    current_element_type = type.return_type();

  // Create and register function symbol
  symbolt symbol = create_symbol(
    module_name, current_func_name_, id.to_string(), location, type);
  symbol.lvalue = true;
  symbol.is_extern = false;
  symbol.file_local = false;

  symbolt *added_symbol = symbol_table_.move_symbol_to_context(symbol);

  bool already_optional =
    annotation_is_optional || is_user_class_pointer(type.return_type()) ||
    type_handler_.is_tagged_scalar_type(type.return_type()) ||
    type_utils::is_optional_struct(type.return_type());
  if (!already_optional)
  {
    const typet optional_type =
      optional_return_type(function_node, type.return_type());
    if (!optional_type.id().empty())
    {
      type.return_type() = optional_type;
      current_element_type = optional_type;
      python_expr::set_function_type(*added_symbol, type);
    }
  }

  // For unannotated functions, attempt AST-based return inference before body
  // conversion so return expressions are typed in the right context.
  if (type.return_type().is_empty())
  {
    typet inferred_type = unannotated_return_type(function_node);
    // Stage 1 object-model migration (#3067): an unannotated function whose
    // body returns a user class instance (e.g. `return self` in __getitem__,
    // #4514) is inferred to the value struct here — apply the same Cls* ->
    // reference migration as the annotated path, so the declared return type
    // matches the pointer the body actually returns. Without this, the callee
    // returns a `Cls*` (self/param) while its declared return type is the value
    // struct, and the assignment binds a pointer into a struct slot, tripping
    // value-set's make_member assertion at the field read.
    migrate_user_class_return(inferred_type);
    if (!inferred_type.is_empty())
    {
      type.return_type() = inferred_type;
      current_element_type = inferred_type;
      python_expr::set_function_type(*added_symbol, type);
    }
  }

  record_numpy_scalar_return(function_node, type, *added_symbol);

  // Save function return type for use in get_return_statements
  typet saved_func_return_type = current_func_return_type_;
  current_func_return_type_ = type.return_type();
  const typet saved_func_dict_value_type = current_func_dict_value_type_;
  current_func_dict_value_type_ = dict_annotation_value_type(return_node);
  const bool saved_func_annotated_int = current_func_annotated_int_;
  current_func_annotated_int_ = is_written_int_annotation(return_node);
  const bool saved_func_single_return = current_func_single_return_;
  current_func_single_return_ = count_returns(function_node["body"]) == 1;

  // Nondet stub functions (nondet_int/char/bool/float/str/complex and their
  // __VERIFIER_nondet_* aliases) are intercepted at their call sites by
  // function_call_expr::build_nondet_call(), so a direct call never runs this
  // body. Some reference stubs — notably SV-COMP's _sv_verifier.py — implement
  // them with constructs the frontend cannot model (a function-local
  // `import sys`, sys.float_info, generator expressions); converting those
  // bodies used to abort() in converter_expr (a core dump) as soon as the
  // module was imported. Return the stub's type suffix (e.g. "int") so we can
  // synthesise a safe body instead of converting the real one; "" otherwise.
  auto nondet_stub_suffix = [](const std::string &name) -> std::string {
    for (const std::string_view prefix : {"__VERIFIER_nondet_", "nondet_"})
    {
      if (name.rfind(prefix, 0) == 0)
      {
        const std::string suffix = name.substr(prefix.size());
        if (
          suffix == "int" || suffix == "char" || suffix == "bool" ||
          suffix == "float" || suffix == "str" || suffix == "complex")
          return suffix;
      }
    }
    return "";
  };

  const std::string nondet_suffix = nondet_stub_suffix(func_name);

  exprt function_body;
  if (!nondet_suffix.empty())
  {
    // The stub can be passed as a first-class value and called indirectly
    // through a function pointer (SV-COMP's `nondet_list(nondet_int)` /
    // `nondet_dict(...)`); in that case symex resolves the pointer to this
    // symbol and needs a real, pointable body. An empty body makes
    // function-pointer resolution dereference an incomplete callee and crash.
    // Synthesise `return NONDET(natural_type)` and pin the declared return
    // type to match, mirroring build_nondet_call's per-type value.
    typet natural_type =
      (nondet_suffix == "str")    ? gen_pointer_type(char_type())
      : (nondet_suffix == "char") ? char_type()
                                  : type_handler_.get_typet(nondet_suffix);

    type.return_type() = natural_type;
    python_expr::set_function_type(*added_symbol, type);

    exprt nondet_value("sideeffect", natural_type);
    nondet_value.statement("nondet");
    code_returnt return_stmt;
    return_stmt.return_value() = nondet_value;
    code_blockt block;
    block.copy_to_operands(return_stmt);
    function_body = block;
  }
  else
  {
    // Process function body. Mark it as a function body (not a conditional one)
    // so straight-line retyping (#4770/#4774) is permitted on the function's
    // own unconditional statements — see the retype gate in get_var_assign.
    function_body = get_function_body_or_unsupported(function_node);
    prepend_runtime_numpy_view_prologue(id.to_string(), function_body);
    declare_walrus_locals(id.to_string(), function_body);
    clear_presence_flags(type, function_body);
  }

  // Restore saved function return type (for nested function defs)
  current_func_return_type_ = saved_func_return_type;
  current_func_dict_value_type_ = saved_func_dict_value_type;
  current_func_annotated_int_ = saved_func_annotated_int;
  current_func_single_return_ = saved_func_single_return;

  // If return type is empty/unannotated, try to infer from return statements
  if (type.return_type().is_empty())
  {
    typet inferred_type = infer_return_type_from_body(function_node["body"]);
    if (!inferred_type.is_empty())
    {
      type.return_type() = inferred_type;
      // Left legacy: no test in the suite reaches this arm, and its guard
      // re-runs the same infer_return_type_from_body the arm 90 lines above
      // already ran, so it is a C-Dead candidate rather than a conversion
      // (docs/roadmap/scope-python-irep2.md §11.4).
      added_symbol->set_type(type);
    }
  }

  // If return type is still empty, scan the converted GOTO body for RETURN
  // instructions with typed values. This handles indirect calls through
  // function-pointer parameters (e.g., "return op(1,1)" where op defaults
  // to a typed function pointer).
  if (type.return_type().is_empty())
  {
    // First, the original top-level scan: a function with a fall-through
    // `return` at the body's top level (e.g. an early `return -1` sentinel
    // inside an `if`, followed by `return bin(...)` at the end) is typed from
    // that top-level return -- the dominant exit. Picking a nested branch's
    // type instead would narrow a heterogeneous function to the wrong branch
    // and collapse the call-site cross-type `==` fold to constant False
    // (GitHub #5157).
    auto top_level_return_type = [&]() -> std::optional<typet> {
      for (const auto &instr : function_body.operands())
      {
        if (!instr.is_code() || to_code(instr).get_statement() != "return")
          continue;
        const code_returnt &ret = to_code_return(to_code(instr));
        if (ret.has_return_value() && !ret.return_value().type().is_empty())
          return ret.return_value().type();
      }
      return std::nullopt;
    };

    // Fallback: when every `return` is nested inside a conditional (so the
    // top-level scan finds nothing), recurse to find a typed RETURN. Otherwise
    // an all-nested body (e.g. `if c: return s.split() else: return s.split()`)
    // leaves the return type empty -> void -> the value is stripped by
    // remove_returns and the call site reads nondet.
    std::function<std::optional<typet>(const exprt &)> nested_return_type =
      [&](const exprt &node) -> std::optional<typet> {
      if (node.is_code() && to_code(node).get_statement() == "return")
      {
        const code_returnt &ret = to_code_return(to_code(node));
        if (ret.has_return_value() && !ret.return_value().type().is_empty())
          return ret.return_value().type();
      }
      for (const auto &op : node.operands())
      {
        if (std::optional<typet> found = nested_return_type(op))
          return found;
      }
      return std::nullopt;
    };

    std::optional<typet> ret_type = top_level_return_type();
    if (!ret_type)
      ret_type = nested_return_type(function_body);
    if (ret_type)
    {
      type.return_type() = *ret_type;
      python_expr::set_function_type(*added_symbol, type);
      decay_string_literal_returns(function_body, *ret_type);
    }
  }

  // Inject runtime checks for annotated parameters
  if (type_assertions_enabled())
    get_typechecker().inject_parameter_type_assertions(
      function_node, id, type, function_body);

  // Python semantics: a user function with no value-returning path implicitly
  // returns None. Model such a function as returning none_type() and append an
  // explicit `return None`, so a caller that binds the result (`x = f()`) gets
  // a defined None value rather than a nondet slot — matching the already-
  // correct `return None` path (issue #5914).
  if (returns_implicit_none(function_node, type))
  {
    type.return_type() = none_type();
    python_expr::set_function_type(*added_symbol, type);

    code_returnt implicit_none;
    implicit_none.return_value() = gen_zero(none_type());
    implicit_none.location() = get_location_from_decl(function_node);
    function_body.copy_to_operands(implicit_none);
  }

  // Add ESBMC_Hide label for models/imports
  if (is_loading_models || is_importing_module)
  {
    code_labelt esbmc_hide;
    esbmc_hide.set_label("__ESBMC_HIDE");
    esbmc_hide.code() = code_skipt();
    function_body.operands().insert(
      function_body.operands().begin(), esbmc_hide);
  }

  // Validate return paths
  validate_return_paths(function_node, type, function_body);

  added_symbol->set_value(function_body);

  pending_captures_ = std::move(captures);
  enclosing_function_node_ = enclosing_node;

  global_declarations = saved_globals;
  scope_stack_.pop_back();

  // Restore caller function name
  current_func_name_ = caller_func_name;
}
