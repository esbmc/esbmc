#include <python-frontend/model_path.h>
#include <python-frontend/converter/converter_internal.h>
#include <python-frontend/math/convert_float_literal.h>
#include <python-frontend/function_call/expr.h>
#include <python-frontend/json_utils.h>
#include <python-frontend/consteval/python_consteval.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/numpy/numpy_random.h>
#include <python-frontend/python_expr_builder.h>
#include <python-frontend/python-dict/python_dict_handler.h>
#include <python-frontend/python_annotation/python_annotation.h>
#include <python-frontend/exception/python_exception_handler.h>
#include <python-frontend/lambda/python_lambda.h>
#include <python-frontend/python-list/python_list.h>
#include <python-frontend/python-list/list_type_inference.h>
#include <python-frontend/type/python_typechecking.h>
#include <python-frontend/math/python_math.h>
#include <python-frontend/string/string_builder.h>
#include <python-frontend/string/string_handler.h>
#include <python-frontend/symbol_id.h>
#include <python-frontend/tuple/tuple_handler.h>
#include <python-frontend/dynamic_type/dynamic_type_handler.h>
#include <python-frontend/dynamic_type/literal_divergence.h>
#include <python-frontend/type/type_handler.h>
#include <python-frontend/type/type_utils.h>
#include <irep2/irep2_utils.h>
#include <util/arith/arith_tools.h>
#include <util/arith/mp_arith.h>
#include <util/expr/base_type.h>
#include <util/arith/bitvector.h>
#include <util/lang/c_expr2string.h>
#include <util/lang/c_sizeof.h>
#include <util/lang/c_typecast.h>
#include <util/lang/c_types.h>
#include <util/config/config.h>
#include <util/base/encoding.h>
#include <util/expr/expr_util.h>
#include <util/irep/irep.h>
#include <util/message/message.h>
#include <util/irep/migrate.h>
#include <util/lang/python_types.h>
#include <util/irep/std_code.h>
#include <util/expr/string_constant.h>
#include <util/expr/symbolic_types.h>

#include <algorithm>
#include <array>
#include <functional>
#include <numeric>
#include <stdexcept>

using namespace json_utils;
using python_expr::scalar_probe_type;
using python_frontend::contains_cpp_throw;
using python_frontend::has_bool_type;

namespace
{
codet raise_statement(const exprt &raise, const locationt &location)
{
  codet code("expression");
  code.copy_to_operands(raise);
  code.location() = location;
  code.op0().location() = location;
  return code;
}

// An unmodelled call yields a nondet of no type; its value is unknown.
bool is_untyped_nondet(const exprt &e)
{
  return e.type().is_empty() && e.statement() == "nondet";
}

// @p value as a condition, or the raise evaluating it always ends in (#9838).
exprt condition_or_raise(
  const exprt &value,
  const std::function<exprt(const exprt &)> &to_condition)
{
  const exprt *raise = python_frontend::raised_condition(value);
  return raise ? *raise : to_condition(value);
}

// `lhs = value`, or the raise that evaluating @p value always ends in.
codet assign_or_raise(
  const exprt &lhs,
  const exprt &value,
  const locationt &location)
{
  if (const exprt *raise = python_frontend::raised_condition(value))
    return raise_statement(*raise, location);
  code_assignt assign(lhs, value);
  if (is_untyped_nondet(value))
    assign.rhs().type() = lhs.type();
  assign.location() = location;
  return assign;
}

// True when reassigning a value of type rhs to a variable currently typed lhs
// crosses the numeric<->string boundary, which a single GOTO symbol cannot
// represent in place.
bool is_incompatible_scalar_string_retype(
  const type_handler &th,
  const typet &lhs,
  const typet &rhs)
{
  return (th.is_numeric_scalar_type(lhs) && th.is_string_type(rhs)) ||
         (th.is_string_type(lhs) && th.is_numeric_scalar_type(rhs));
}

// Whether the rebinding needs a fresh symbol. An int rebound to a float would
// otherwise promote the shared symbol in place, so reads before the rebind see
// a float (#8402). That case is taken only on the unconditional spine: an alias
// made in a conditional body is dropped at the join, where the in-place
// promotion is still needed.
bool is_scalar_retype(
  const type_handler &th,
  const typet &lhs,
  const typet &rhs,
  bool on_spine)
{
  return is_incompatible_scalar_string_retype(th, lhs, rhs) ||
         (on_spine && is_bv_type(scalar_probe_type(lhs)) &&
          is_floatbv_type(scalar_probe_type(rhs)));
}

using python_frontend::is_literal_int_node;
using python_frontend::literal_int_value;

bool has_runtime_slice_axis(const nlohmann::json &subscript)
{
  if (!subscript.contains("slice") || !subscript["slice"].is_object())
    return false;
  const nlohmann::json &slice = subscript["slice"];
  std::vector<nlohmann::json> axes;
  if (slice.value("_type", "") == "Tuple" && slice.contains("elts"))
    axes.assign(slice["elts"].begin(), slice["elts"].end());
  else
    axes.push_back(slice);
  for (const nlohmann::json &axis : axes)
  {
    if (axis.value("_type", "") != "Slice")
      continue;
    for (const char *key : {"lower", "upper", "step"})
      if (
        axis.contains(key) && !axis[key].is_null() &&
        !literal_int_value(axis[key]))
        return true;
  }
  return false;
}

std::optional<std::size_t> positive_literal_slice_length(
  const nlohmann::json &slice,
  std::size_t source_len)
{
  if (slice.value("_type", "") != "Slice")
    return std::nullopt;
  const std::optional<long long> step =
    python_frontend::literal_slice_step(slice);
  if (!step || *step < 0)
    return std::nullopt;
  return python_frontend::literal_slice_length(source_len, slice);
}

std::optional<std::pair<std::string, nlohmann::json>>
declared_name_slice_source(
  const nlohmann::json &arg,
  const std::string &function_name,
  const nlohmann::json &ast)
{
  if (
    !arg.is_object() || arg.value("_type", "") != "Name" ||
    !arg.contains("id") || !arg["id"].is_string())
    return std::nullopt;

  nlohmann::json decl =
    json_utils::find_var_decl(arg["id"].get<std::string>(), function_name, ast);
  if (!decl.contains("value") || !decl["value"].is_object())
    return std::nullopt;

  const nlohmann::json &value = decl["value"];
  if (
    value.value("_type", "") != "Subscript" || !value.contains("value") ||
    !value["value"].is_object() ||
    value["value"].value("_type", "") != "Name" || !value.contains("slice") ||
    !value["slice"].is_object())
    return std::nullopt;

  return std::make_pair(value["value"].value("id", ""), value["slice"]);
}

std::vector<long long>
subscript_indices_from_root(const nlohmann::json &node, std::string &root_name)
{
  if (!node.is_object())
    return {};

  if (node.value("_type", "") == "Name" && node.contains("id"))
  {
    root_name = node["id"].get<std::string>();
    return {};
  }

  if (
    node.value("_type", "") != "Subscript" || !node.contains("value") ||
    !node.contains("slice"))
    return {};

  std::vector<long long> indices =
    subscript_indices_from_root(node["value"], root_name);
  if (root_name.empty())
    return {};

  std::optional<long long> index = literal_int_value(node["slice"]);
  if (!index)
  {
    root_name.clear();
    return {};
  }

  indices.push_back(*index);
  return indices;
}

bool is_numpy_transpose_call_node(const nlohmann::json &node)
{
  return node.value("_type", "") == "Call" && node.contains("func") &&
         node["func"].is_object() &&
         node["func"].value("_type", "") == "Attribute" &&
         node["func"].value("attr", "") == "transpose";
}

bool is_numpy_axis_permutation_call_node(const nlohmann::json &node)
{
  if (
    node.value("_type", "") != "Call" || !node.contains("func") ||
    !node["func"].is_object() || node["func"].value("_type", "") != "Attribute")
    return false;

  const std::string attr = node["func"].value("attr", "");
  return attr == "swapaxes" || attr == "moveaxis";
}

bool is_numpy_transpose_view_call_node(const nlohmann::json &node)
{
  return is_numpy_transpose_call_node(node) ||
         is_numpy_axis_permutation_call_node(node);
}

bool is_numpy_shape_only_view_call_node(const nlohmann::json &node)
{
  const std::string attr = node.contains("func") && node["func"].is_object()
                             ? node["func"].value("attr", "")
                             : "";
  return attr == "reshape" || attr == "squeeze" || attr == "expand_dims" ||
         attr == "broadcast_to";
}

std::vector<std::size_t>
numpy_shape_from_type(const namespacet &ns, typet source_type)
{
  if (source_type.is_pointer())
    source_type = ns.follow(source_type.subtype());

  std::vector<std::size_t> shape;
  while (source_type.is_array())
  {
    const array_typet &array_type = to_array_type(source_type);
    const exprt &size = array_type.size();
    if (!size.is_constant())
      return {};
    shape.push_back(
      static_cast<std::size_t>(
        binary2integer(to_constant_expr(size).value().c_str(), false)
          .to_uint64()));
    source_type = ns.follow(array_type.subtype());
  }
  return shape;
}

std::optional<std::vector<std::size_t>>
numpy_raw_shape_sequence(const nlohmann::json &shape_arg)
{
  if (shape_arg.value("_type", "") == "Constant")
  {
    std::optional<long long> dim = literal_int_value(shape_arg);
    if (!dim || *dim < 0)
      return std::nullopt;
    return std::vector<std::size_t>{static_cast<std::size_t>(*dim)};
  }

  if (!shape_arg.contains("elts"))
    return std::nullopt;

  std::vector<std::size_t> shape;
  for (const auto &dim_node : shape_arg["elts"])
  {
    std::optional<long long> dim = literal_int_value(dim_node);
    if (!dim || *dim < 0)
      return std::nullopt;
    shape.push_back(static_cast<std::size_t>(*dim));
  }
  return shape;
}

std::optional<std::vector<std::size_t>>
numpy_literal_array_shape(const nlohmann::json &node)
{
  if (!node.contains("elts") || !node["elts"].is_array())
    return std::nullopt;

  std::vector<std::size_t> shape{node["elts"].size()};
  if (node["elts"].empty())
    return shape;

  const nlohmann::json &first = node["elts"][0];
  if (
    !first.is_object() ||
    (first.value("_type", "") != "List" && first.value("_type", "") != "Tuple"))
    return shape;

  std::optional<std::vector<std::size_t>> row_shape =
    numpy_literal_array_shape(first);
  if (!row_shape)
    return std::nullopt;

  for (std::size_t i = 1; i < node["elts"].size(); ++i)
  {
    const nlohmann::json &row = node["elts"][i];
    if (!row.is_object() || row.value("_type", "") != first.value("_type", ""))
      return std::nullopt;
    if (numpy_literal_array_shape(row) != row_shape)
      return std::nullopt;
  }

  shape.insert(shape.end(), row_shape->begin(), row_shape->end());
  return shape;
}

static bool get_numpy_constructor_call(
  const nlohmann::json &node,
  std::string &ctor,
  const nlohmann::json *&args)
{
  if (
    !node.is_object() || node.value("_type", "") != "Call" ||
    !node.contains("func") || !node["func"].is_object() ||
    node["func"].value("_type", "") != "Attribute" || !node.contains("args") ||
    !node["args"].is_array())
    return false;

  ctor = node["func"].value("attr", "");
  args = &node["args"];
  return true;
}

static std::optional<std::vector<std::size_t>>
numpy_shape_from_shape_arg(const nlohmann::json &args)
{
  if (args.empty())
    return std::nullopt;
  return numpy_raw_shape_sequence(args[0]);
}

static const nlohmann::json *
numpy_keyword_value(const nlohmann::json &node, const std::string &name)
{
  if (!node.contains("keywords") || !node["keywords"].is_array())
    return nullptr;

  for (const auto &kw : node["keywords"])
    if (
      kw.is_object() && kw.value("arg", std::string()) == name &&
      kw.contains("value"))
      return &kw["value"];
  return nullptr;
}

static std::optional<std::vector<std::size_t>> numpy_eye_or_identity_shape(
  const nlohmann::json &node,
  const nlohmann::json &args,
  bool has_cols_arg)
{
  if (args.empty())
    return std::nullopt;

  std::optional<long long> rows = literal_int_value(args[0]);
  if (!rows || *rows < 0)
    return std::nullopt;

  long long cols = *rows;
  const nlohmann::json *cols_arg =
    has_cols_arg ? numpy_keyword_value(node, "M") : nullptr;
  if (has_cols_arg && !cols_arg && args.size() > 1)
    cols_arg = &args[1];
  if (cols_arg)
  {
    std::optional<long long> parsed_cols = literal_int_value(*cols_arg);
    if (!parsed_cols || *parsed_cols < 0)
      return std::nullopt;
    cols = *parsed_cols;
  }

  return std::vector<std::size_t>{
    static_cast<std::size_t>(*rows), static_cast<std::size_t>(cols)};
}

static std::optional<std::vector<std::size_t>>
numpy_linspace_shape(const nlohmann::json &args)
{
  if (args.size() < 3)
    return std::vector<std::size_t>{50};

  std::optional<long long> num = literal_int_value(args[2]);
  if (!num || *num < 0)
    return std::nullopt;
  return std::vector<std::size_t>{static_cast<std::size_t>(*num)};
}

std::optional<std::vector<std::size_t>>
numpy_constructor_shape(const nlohmann::json &node)
{
  std::string ctor;
  const nlohmann::json *args = nullptr;
  if (!get_numpy_constructor_call(node, ctor, args))
    return std::nullopt;

  if (ctor == "array")
    return args->empty() ? std::nullopt : numpy_literal_array_shape((*args)[0]);

  if (ctor == "zeros" || ctor == "ones" || ctor == "full" || ctor == "empty")
    return numpy_shape_from_shape_arg(*args);

  if (ctor == "eye" || ctor == "identity")
    return numpy_eye_or_identity_shape(node, *args, ctor == "eye");

  if (ctor == "linspace")
    return numpy_linspace_shape(*args);

  return std::nullopt;
}

nlohmann::json numpy_constant_index_node(const std::size_t value)
{
  return {{"_type", "Constant"}, {"value", static_cast<long long>(value)}};
}

nlohmann::json numpy_name_load_node(const std::string &name)
{
  return {{"_type", "Name"}, {"id", name}, {"ctx", {{"_type", "Load"}}}};
}

nlohmann::json
numpy_subscript_node(nlohmann::json value, const std::size_t index)
{
  return {
    {"_type", "Subscript"},
    {"value", std::move(value)},
    {"slice", numpy_constant_index_node(index)},
    {"ctx", {{"_type", "Load"}}}};
}

nlohmann::json numpy_subscript_node(
  const std::string &root_name,
  const std::vector<std::size_t> &indices)
{
  nlohmann::json node = numpy_name_load_node(root_name);
  for (const std::size_t index : indices)
    node = numpy_subscript_node(std::move(node), index);
  return node;
}

// `a[:, j]` column-select shape specifically: axis 0 a full slice, axis 1
// a literal int. converter_expr.cpp's SUBSCRIPT/Tuple dispatch only calls
// build_column_select when is_full_slice_node(idx_nodes[0]) holds -- the
// reverse order, `a[j, :]`, is a row-select-then-chained-slice instead
// (list.index(array, idx_nodes[0]) followed by list.index(current,
// idx_nodes[1])), a different shape this function must not also match, or
// should_rebuild_cached_numpy_row_subscript_rhs forces a fresh conversion
// for it too and current_lhs ends up retyped to a pointer mid-chain by
// try_build_row_pointer_view before the outer `[:]` is ever applied.
bool is_column_select_slice_node(const nlohmann::json &slice)
{
  if (
    slice.value("_type", "") != "Tuple" || !slice.contains("elts") ||
    slice["elts"].size() != 2)
    return false;

  return is_full_slice_node(slice["elts"][0]) &&
         is_literal_int_node(slice["elts"][1]);
}

bool has_non_null_value(const nlohmann::json &node)
{
  return node.contains("value") && !node["value"].is_null();
}

void set_dict_literal_element_type(
  const nlohmann::json &ast_node,
  python_dict_handler &dict_handler,
  typet &element_type)
{
  if (
    has_non_null_value(ast_node) &&
    dict_handler.is_dict_literal(ast_node["value"]))
    element_type = dict_handler.get_dict_struct_type();
}

// A `dp[i] = v` / `dp[i] += v` shape. Such an assignment writes an element,
// not the container, so container-level bookkeeping must sit it out.
bool assignment_target_is_subscript(const nlohmann::json &ast_node)
{
  auto is_subscript = [](const nlohmann::json &t) {
    return t.is_object() && t.value("_type", "") == "Subscript";
  };
  return (ast_node.contains("targets") && ast_node["targets"].is_array() &&
          !ast_node["targets"].empty() &&
          is_subscript(ast_node["targets"][0])) ||
         (ast_node.contains("target") && is_subscript(ast_node["target"]));
}

static bool is_array_into_scalar(const typet &lhs_type, const typet &rhs_type)
{
  return rhs_type.is_array() && !lhs_type.is_array() && !lhs_type.is_pointer();
}

// The lvalue a constructor call on the RHS builds its instance into. A None
// list slot holds no object to build into: the instance is built apart, and
// the store replaces the slot with it.
static exprt *constructor_target(
  const nlohmann::json &ast_node,
  exprt &lhs,
  bool is_ctor_call)
{
  const bool into_none_slot = is_ctor_call &&
                              type_utils::is_none_type(lhs.type()) &&
                              assignment_target_is_subscript(ast_node);
  return into_none_slot ? nullptr : &lhs;
}

static bool emit_list_element_replacement(
  python_converter &converter,
  const nlohmann::json &ast_node,
  const exprt &lhs,
  const exprt &rhs,
  codet &target_block)
{
  if (!assignment_target_is_subscript(ast_node))
    return false;
  python_list list(converter, ast_node);
  const std::optional<exprt> replacement =
    list.build_element_replacement(lhs, rhs, ast_node);
  if (replacement)
    target_block.copy_to_operands(*replacement);
  return replacement.has_value();
}

bool is_same_name_assignment(
  const nlohmann::json &target,
  const nlohmann::json &ast_node)
{
  if (target.value("_type", "") != "Name" || !has_non_null_value(ast_node))
    return false;

  const nlohmann::json &value = ast_node["value"];
  return value.value("_type", "") == "Name" &&
         target.value("id", "") == value.value("id", "");
}

std::string short_symbol_name(std::string id)
{
  const std::size_t at = id.rfind('@');
  if (at != std::string::npos && at + 1 < id.size())
    return id.substr(at + 1);
  return id;
}

bool same_numpy_storage_id(const std::string &lhs, const std::string &rhs)
{
  return lhs == rhs || short_symbol_name(lhs) == short_symbol_name(rhs);
}

// A view local to another function is out of scope at this rebind; with the
// short-name match above, its parameter source can collide with a global.
bool is_local_to_other_function(
  const std::string &id,
  const std::string &current_function)
{
  // The function path of a nested function's local is outer@F@inner.
  const std::size_t marker = id.find("@F@");
  if (marker == std::string::npos)
    return false;
  const std::size_t path_begin = marker + 3;
  return id.substr(path_begin, id.rfind('@') - path_begin) != current_function;
}

bool should_detach_numpy_pointer_views_for_assignment(
  const nlohmann::json &target,
  const nlohmann::json &ast_node)
{
  return target.value("_type", "") == "Name" &&
         !is_same_name_assignment(target, ast_node);
}

bool ast_imports_numpy_module(const nlohmann::json &ast)
{
  if (!ast.is_object() || !ast.contains("body") || !ast["body"].is_array())
    return false;

  for (const auto &stmt : ast["body"])
  {
    if (
      !stmt.is_object() || stmt.value("_type", std::string()) != "Import" ||
      !stmt.contains("names") || !stmt["names"].is_array())
      continue;

    for (const auto &alias : stmt["names"])
      if (
        alias.is_object() && alias.value("_type", std::string()) == "alias" &&
        alias.value("name", std::string()) == "numpy")
        return true;
  }

  return false;
}

// RAII bump of the get_block() nesting depth, and optionally the function-body
// or loop-body depth. Depth 1 is an unconditional top-level (module) statement;
// anything deeper is nested in a function or a conditional body. Straight-line
// retyping (#4770/#4774) is sound on the unconditional spine (module body plus
// enclosing function bodies): exactly block_nesting_ == function_body_depth_
// + 1. loop_body_depth_ counts enclosing while/for bodies: a loop target
// variable leaks past the loop in Python (so its retype must not be reverted at
// the body's join), so dynamic retyping is refused inside a loop body and left
// to the existing fallback, matching the pre-#5716 behaviour.
struct block_nesting_guard
{
  unsigned &depth;
  unsigned *fb_depth;
  unsigned *loop_depth;
  explicit block_nesting_guard(
    unsigned &d,
    unsigned *fb = nullptr,
    unsigned *loop = nullptr)
    : depth(d), fb_depth(fb), loop_depth(loop)
  {
    ++depth;
    if (fb_depth)
      ++*fb_depth;
    if (loop_depth)
      ++*loop_depth;
  }
  ~block_nesting_guard()
  {
    --depth;
    if (fb_depth)
      --*fb_depth;
    if (loop_depth)
      --*loop_depth;
  }
};

// RAII snapshot/restore of the dynamic-retyping alias map across a conditional
// body. A numeric<->string reassignment inside an if/while/for/try body retypes
// the variable so in-body reads observe the new type (sound: there is no join
// before the body ends). On body exit the alias map is reverted so the
// post-join view keeps the variable's pre-conditional type — the branch-taken
// retype must not leak across the control-flow join (see
// retype_str_cond_gated). Inactive on the unconditional spine, where retypes
// persist for the whole body.
struct retype_alias_scope_guard
{
  std::unordered_map<std::string, std::string> &aliases;
  std::unordered_map<std::string, std::string> saved;
  bool active;
  retype_alias_scope_guard(
    std::unordered_map<std::string, std::string> &a,
    bool act)
    : aliases(a), active(act)
  {
    if (active)
      saved = aliases;
  }
  ~retype_alias_scope_guard()
  {
    if (active)
      aliases = std::move(saved);
  }
};

// A str literal stored on a symbol is what folds read as the name's value. One
// assigned inside a conditional or loop body is only that body's literal past
// its end, and on a loop's next iteration no earlier literal holds, so drop
// the body's literals when it ends, and all of them when a loop starts (#8413).
struct str_value_scope_guard
{
  contextt &symbols;
  std::unordered_set<std::string> &ids;
  std::unordered_set<std::string> outer;
  bool active;
  str_value_scope_guard(
    contextt &s,
    std::unordered_set<std::string> &i,
    bool act,
    bool is_loop)
    : symbols(s), ids(i), active(act)
  {
    if (is_loop)
      forget();
    outer.swap(ids);
  }
  ~str_value_scope_guard()
  {
    if (active)
      forget();
    ids.merge(outer);
  }
  void forget()
  {
    for (const std::string &id : ids)
    {
      symbolt *symbol = symbols.find_symbol(id);
      if (
        symbol && symbol->get_value().is_constant() &&
        type_utils::is_string_type(symbol->get_value().type()))
        symbol->set_value(nil_exprt());
    }
    ids.clear();
  }
};

// A tuple literal's type differs from an annotated Optional[tuple]'s payload
// in tag spelling only; match it so the store is wrapped (#9843).
exprt coerce_to_optional_payload(
  tuple_handler &tuples,
  const exprt &value,
  const typet &target,
  const locationt &location,
  codet &block)
{
  if (!type_utils::is_optional_struct(target))
    return value;
  return tuples.coerce_to_tuple_type(
    value,
    to_struct_type(target).get_component("value").type(),
    location,
    block);
}

} // namespace

std::optional<std::vector<std::size_t>>
python_converter::get_numpy_constructor_shape(const nlohmann::json &node) const
{
  if (!is_numpy_array_constructor_expr(node))
    return std::nullopt;
  return numpy_constructor_shape(node);
}

// External linkage: shared with numpy_call_expr.cpp (declared in
// python_converter.h) so both can verify a Name/Attribute receiver actually
// resolves to the imported numpy module.
bool is_imported_numpy_module_alias(
  const nlohmann::json &ast,
  const std::string &name)
{
  if (
    name.empty() || !ast.is_object() || !ast.contains("body") ||
    !ast["body"].is_array())
    return false;

  for (const auto &stmt : ast["body"])
  {
    if (
      !stmt.is_object() || stmt.value("_type", std::string()) != "Import" ||
      !stmt.contains("names") || !stmt["names"].is_array())
      continue;

    for (const auto &alias : stmt["names"])
    {
      if (
        !alias.is_object() || alias.value("_type", std::string()) != "alias" ||
        alias.value("name", std::string()) != "numpy")
        continue;

      const nlohmann::json &asname = alias.value("asname", nlohmann::json());
      const std::string bound_name =
        asname.is_null() ? std::string("numpy") : asname.get<std::string>();
      if (bound_name == name)
        return true;
    }
  }

  return false;
}

// Converts a scalar RHS whose kind differs from the LHS's, returning whether
// it did; both must run before Case 6, whose width alignment retypes the RHS
// in place.
// Case 5 (P19): a real RHS into a complex LHS is promoted. A complex struct is
// 128-bit and a float 64-bit, so width alignment would otherwise corrupt the
// float by assigning it the struct type. Handles z = 1.0, z = n, z = True.
// Case 5b: a bool into an int or float LHS is a value conversion; retyped,
// the constant `true` is read as a number and aborts in binary2integer.
static bool convert_scalar_rhs(const typet &lhs_type, exprt &rhs)
{
  const typet rhs_type = rhs.type();
  const type2tc rhs_kind = scalar_probe_type(rhs_type);
  const type2tc lhs_kind = scalar_probe_type(lhs_type);
  const bool rhs_is_real = type_utils::is_number_type(rhs_kind);
  const bool lhs_is_real = type_utils::is_number_type(lhs_kind);

  if (is_complex_type(lhs_type) && !is_complex_type(rhs_type) && rhs_is_real)
  {
    rhs = promote_to_complex(rhs);
    return true;
  }
  if (is_bool_type(rhs_kind) && lhs_is_real && !is_bool_type(lhs_kind))
  {
    rhs = typecast_exprt(rhs, lhs_type);
    return true;
  }

  // Lower None to nondet to prevent invalid typecasts to primitive types
  // (#8132).
  if (type_utils::is_none_type(rhs_type) && lhs_is_real)
  {
    auto loc = rhs.location();
    rhs = side_effect_expr_nondett(lhs_type);
    rhs.location() = loc;
    return true;
  }

  return false;
}

void python_converter::adjust_statement_types(exprt &lhs, exprt &rhs) const
{
  typet &lhs_type = lhs.type();
  typet &rhs_type = rhs.type();

  // Case 0: assigning a migrated class pointer (`Class*`) into a by-value
  // class lvalue (`Class`). After the object-model migration a class
  // parameter/return is a pointer, but a struct field declared with the class
  // type is still by-value (e.g. `self.value: Tile`). Dereference the pointer
  // so the field receives the pointee struct rather than the address; without
  // this the GOTO carries a `struct = pointer` assignment that crashes SMT
  // encoding. Guarded by pointee/lvalue struct identity so genuine pointer
  // fields are untouched.
  if (rhs_type.is_pointer())
  {
    const typet lhs_follow = ns.follow(lhs_type);
    if (lhs_follow.is_struct() && ns.follow(rhs_type.subtype()) == lhs_follow)
    {
      // V.3: build the deref in IREP2 (byte-identical round-trip; the helper
      // restores the exact result type and falls back to legacy for dyn-array
      // pointees).
      rhs = python_expr::build_dereference(rhs, lhs_type);
      return;
    }
  }

  const type2tc lhs_kind = scalar_probe_type(lhs_type);
  const type2tc rhs_kind = scalar_probe_type(rhs_type);

  // Case 1: Promote RHS integer constant to float if LHS expects a float
  if (is_floatbv_type(lhs_kind) && rhs.is_constant() && is_bv_type(rhs_kind))
  {
    try
    {
      // Convert binary string value to integer
      BigInt value(python_expr::constant_int_value(rhs));

      // Create a float literal string (e.g., "42.0")
      std::string rhs_float = integer2string(value) + ".0";

      // Replace RHS with a float expression
      convert_float_literal(rhs_float, rhs);

      // Update the symbol table entry for RHS if needed
      update_symbol(rhs);
    }
    catch (const std::exception &e)
    {
      log_error(
        "adjust_statement_types: Failed to promote integer to float: {}",
        e.what());
    }
  }
  // Case 2: For Python assignments, if RHS is float but LHS is integer,
  // promote LHS to float to maintain Python's dynamic typing semantics
  else if (is_floatbv_type(rhs_kind) && is_bv_type(lhs_kind))
  {
    // Update LHS variable type to match RHS float type
    lhs.type() = rhs_type;

    // Update symbol table if LHS is a symbol
    if (lhs.is_symbol())
      update_symbol(lhs);
  }
  // Case 3: Handles Python's / operator by promoting operands to floats
  // to ensure floating-point division, preventing division by zero, and
  // setting the result type to floatbv.
  else if (
    (rhs.id() == "/" || rhs.id() == "ieee_div") && rhs.operands().size() == 2)
  {
    auto &ops = rhs.operands();
    exprt &lhs_op = ops[0];
    exprt &rhs_op = ops[1];

    // Promote both operands to IEEE float (double precision) to match Python
    // semantics
    const typet float_type =
      double_type(); // Python default float is double-precision

    // Handle constant operands
    const type2tc lhs_op_kind = scalar_probe_type(lhs_op.type());
    if (lhs_op.is_constant() && is_bv_type(lhs_op_kind))
      math_handler_.promote_int_to_float(lhs_op, float_type);
    // For non-constant operands, create explicit typecast
    else if (!is_floatbv_type(lhs_op_kind))
      lhs_op = typecast_exprt(lhs_op, float_type);

    const type2tc rhs_op_kind = scalar_probe_type(rhs_op.type());
    if (rhs_op.is_constant() && is_bv_type(rhs_op_kind))
      math_handler_.promote_int_to_float(rhs_op, float_type);
    else if (!is_floatbv_type(rhs_op_kind))
      rhs_op = typecast_exprt(rhs_op, float_type);

    // For in-place division (like x /= y), ensure LHS variable is promoted to
    // float
    lhs.type() = float_type;
    if (lhs.is_symbol())
      update_symbol(lhs);

    // Update the division expression type and operator ID
    rhs.type() = float_type;
    rhs.id(python_frontend::map_operator("div", float_type));
  }
  // Case 4: Special case for IEEE division results - ensure LHS is float
  else if (rhs.id() == "ieee_div" && !is_floatbv_type(lhs_kind))
  {
    // For any IEEE division result assigned to an integer variable,
    // promote the variable to float to avoid truncation
    const typet float_type = double_type();
    lhs.type() = float_type;

    if (lhs.is_symbol())
      update_symbol(lhs);

    // Ensure RHS type is also float
    if (!is_floatbv_type(rhs_kind))
      rhs.type() = float_type;
  }
  // Cases 5 and 5b: see convert_scalar_rhs.
  else if (convert_scalar_rhs(lhs_type, rhs))
    return;
  // Case 6: Align bit-widths between LHS and RHS if they differ. Never
  // "align" a tuple struct against a non-tuple: demoting the LHS symbol to
  // the scalar's type corrupts already-emitted tuple member reads (see the
  // fresh-alias gate in get_var_assign). Nor a tagged slot: get_var_assign
  // boxes the value into its fields (#8974).
  else if (
    !type_handler_.is_tagged_scalar_type(lhs_type) &&
    lhs_type.width() != rhs_type.width() &&
    tuple_handler_->is_tuple_type(lhs_type) ==
      tuple_handler_->is_tuple_type(rhs_type))
  {
    try
    {
      const int lhs_width = type_handler_.get_type_width(lhs_type);
      const int rhs_width = type_handler_.get_type_width(rhs_type);

      if (lhs_width > rhs_width)
      {
        // Promote RHS to LHS type
        rhs_type = lhs_type;
        if (rhs.is_symbol())
          update_symbol(rhs);
      }
      else
      {
        // Promote LHS to RHS type
        lhs_type = rhs_type;
        if (lhs.is_symbol())
          update_symbol(lhs);
      }
    }
    catch (const std::exception &e)
    {
      log_error(
        "adjust_statement_types: Failed to parse type widths: {}", e.what());
    }
  }
}
/// True when @p spelling names the built-in @p lower / @p upper and no
/// user-defined class of that name shadows it.
static bool names_builtin(
  const std::string &spelling,
  const char *lower,
  const char *upper,
  const nlohmann::json &ast)
{
  if (spelling != lower && spelling != upper)
    return false;
  return !json_utils::is_class(spelling, ast);
}

static bool is_scalar_pointee(const typet &ptr)
{
  const type2tc sub = scalar_probe_type(ptr.subtype());
  return type_utils::is_number_type(sub) || is_fixedbv_type(sub);
}

/// The type of a Subscript annotation whose base names it only partly, or an
/// empty type.
typet python_converter::subscript_annotation_type(
  const std::string &base,
  const nlohmann::json &var_node)
{
  // Preserve concrete tuple element types for Tuple[...] annotations instead
  // of resolving to the typing.Tuple class type.
  if (base == "Tuple" || base == "tuple")
    return get_type_from_annotation(var_node["annotation"], var_node);

  // Optional[T] takes the type a function returning it has: T* for a
  // reference T (NULL for None), the Optional<T> struct for a scalar one. The
  // bare "Optional" placeholder cannot hold None.
  if (base != "Optional")
    return typet();
  typet t = get_type_from_annotation(var_node["annotation"], var_node);
  return t.is_struct() || (t.is_pointer() && !is_scalar_pointee(t)) ? t
                                                                    : typet();
}

std::pair<std::string, typet>
python_converter::extract_type_info(const nlohmann::json &var_node)
{
  typet var_typet;
  std::string var_type_str("");

  if (var_node.contains("annotation") && !var_node["annotation"].is_null())
  {
    // Get type from annotation node
    size_t type_size = get_type_size(var_node);
    const auto &ann = var_node["annotation"];

    if (ann.contains("_type") && ann["_type"] == "Subscript")
    {
      if (ann.contains("value") && ann["value"].contains("id"))
        var_type_str = ann["value"]["id"];
      // Handle annotations written as ``typing.Tuple[...]`` (or any aliased
      // typing module): the Subscript base is an Attribute, not a Name.
      else if (
        ann.contains("value") && ann["value"].contains("_type") &&
        ann["value"]["_type"] == "Attribute" && ann["value"].contains("attr"))
        var_type_str = ann["value"]["attr"];

      if (
        typet t = subscript_annotation_type(var_type_str, var_node);
        !t.id().empty())
        return {var_type_str, t};
    }
    else if (
      ann.contains("_type") && ann["_type"] == "Attribute" &&
      ann.contains("attr"))
      var_type_str = ann["attr"];
    else if (ann.contains("id"))
      var_type_str = var_node["annotation"]["id"];
    else if (ann.contains("_type") && ann["_type"] == "BinOp")
    {
      // Handle union types (e.g., re.Match[str] | None)
      // Use get_type_from_annotation which has proper union handling
      var_typet = get_type_from_annotation(ann, var_node);
      return {var_type_str, var_typet};
    }

    if (var_type_str.empty())
      return {var_type_str, var_typet};

    // A spelled `Callable[[A], R]` keeps its signature, so a call through the
    // variable recovers R. A bare one -- what the annotation pass infers for a
    // variable bound to a function value -- resolves to a pointer whose code
    // type returns void, leaving that call nondet: worse than no annotation at
    // all, since an unannotated binding takes the callee's own return type. So
    // defer to the RHS instead (#6640).
    if (var_type_str == "Callable")
      return {
        var_type_str,
        ann.contains("slice") ? get_callable_type(ann, var_node) : typet()};

    // User-defined classes named "list"/"List" or "dict"/"Dict" take priority
    // over the built-in types when used as a plain Name annotation.
    if (names_builtin(var_type_str, "dict", "Dict", *ast_json))
      var_typet = dict_handler_->get_dict_struct_type();
    else if (names_builtin(var_type_str, "list", "List", *ast_json))
      var_typet = type_handler_.get_list_type();
    else
      var_typet = named_annotation_type(ann, var_type_str, type_size);
  }

  return {var_type_str, var_typet};
}

exprt python_converter::create_lhs_expression(
  const nlohmann::json &target,
  symbolt *lhs_symbol,
  const locationt &location)
{
  exprt lhs;
  const auto &target_type = target["_type"];

  if (target_type == "Attribute" || target_type == "Subscript")
  {
    is_converting_lhs = true;
    const nlohmann::json *saved_store_target = lhs_store_target_;
    lhs_store_target_ = &target;
    lhs = get_expr(target);
    lhs_store_target_ = saved_store_target;
    is_converting_lhs = false;
  }
  else
    lhs = symbol_expr(*lhs_symbol);

  lhs.location() = location;
  return lhs;
}

/// Box plain @p rhs into tagged slot @p lhs. None is held by the slot's None
/// flag alone, which the store has set (#10350).
void python_converter::box_into_tagged_slot(
  const exprt &rhs,
  const locationt &location,
  const exprt &lhs,
  codet &target_block)
{
  if (
    type_utils::is_none_type(rhs.type()) &&
    none_flag_of_attribute(lhs).is_not_nil())
    return;
  dynamic_type_handler_.assign_to_lvalue(rhs, location, lhs, target_block);
}

/// A tagged value stored into an untagged attribute slot would overrun or
/// misread the object. The other direction (an untagged value into a
/// tagged slot) is a plain box, handled later in get_var_assign.
void python_converter::reject_one_sided_tagged_store(
  const exprt &lhs,
  const exprt &rhs) const
{
  if (
    lhs.is_member() && !type_handler_.is_tagged_scalar_type(lhs.type()) &&
    type_handler_.is_tagged_scalar_type(rhs.type()))
    throw std::runtime_error(
      "storing into an attribute that is dynamically typed only on one side "
      "is not yet supported");
}

/// A list element that may be a string or a number is read as a tagged
/// scalar; the variable it is stored in becomes one too, whatever type an
/// annotation (or the loop lowering's inferred one) gave it (#4797).
void python_converter::adopt_tagged_element(
  symbolt *lhs_symbol,
  exprt &lhs,
  const exprt &rhs)
{
  if (
    !lhs_symbol || !type_handler_.is_tagged_scalar_type(rhs.type()) ||
    type_handler_.is_tagged_scalar_type(lhs_symbol->get_type()))
    return;
  lhs_symbol->set_type(migrate_type(rhs.type()));
  lhs.type() = rhs.type();
}

/// A str rebound to a str of another length holds a char*: a char array fits
/// one length only, and retyping it would reinterpret the stores already
/// emitted at the old length.
void python_converter::adopt_array_type(
  symbolt &lhs_symbol,
  exprt &lhs,
  exprt &rhs)
{
  const typet &held = lhs_symbol.get_type();
  typet type = rhs.type();
  if (
    lhs_symbol.get_value().is_not_nil() && held != type &&
    type_utils::is_string_type(held) && held.is_array() &&
    type_utils::is_string_type(type) && type.is_array())
  {
    type = gen_pointer_type(char_type());
    rhs = string_handler_.get_array_base_address(rhs);
  }
  python_expr::set_symbol_type(lhs_symbol, type);
  lhs.type() = type;
}

bool python_converter::annotation_yields_to_rhs(
  const nlohmann::json &ast_node,
  const exprt &rhs) const
{
  const bool inferred = ast_node.value("_inferred_annotation", false);
  // A scalar guessed before an imported callee was retyped from its call
  // sites, e.g. `a = heappop(h)` on a heap of tuples (#8359).
  if (inferred && tuple_handler_->is_tuple_type(rhs.type()))
    return true;
  // CPython does not apply the annotation: a tuple keeps its own shape, as
  // the loop unrolling writes `x: tuple[int] = item` for each item. Only on
  // the straight-line spine, where no path skips the retype.
  if (
    block_nesting_ == function_body_depth_ + 1 &&
    tuple_handler_->is_tuple_type(rhs.type()) &&
    ast_node["annotation"].value("_type", std::string()) == "Subscript" &&
    ast_node["annotation"]["value"].value("id", std::string()) == "tuple")
    return true;

  return ast_node["annotation"].value("id", std::string()) == "Any" &&
         (inferred || ast_node.value("esbmc_synthesized", false) ||
          !json_utils::is_imported_from(*ast_json, "typing", "Any"));
}

/// The user class whose instance a value of @p type is, or "".
std::string python_converter::user_class_of(const typet &type)
{
  const typet &raw = type.is_pointer() ? type.subtype() : type;
  // A class defined later in the module has no symbol yet.
  if (raw.is_symbol() && !ns.lookup(raw))
    return "";
  const typet &held = ns.follow(raw);
  if (!held.is_struct())
    return "";
  const std::string name = class_name_of(held);
  return json_utils::is_class(name, *ast_json) ? name : "";
}

/// An attribute is typed by the class of the instance it first holds, so
/// storing an instance of an unrelated class would read one class's storage
/// as the other's (#8461). A method call through it resolves against that
/// class, so a subclass that overrides one is refused too (#10352).
void python_converter::reject_attribute_class_change(
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &ast_node,
  bool is_ctor_call)
{
  if (!lhs.is_member())
    return;
  const std::string held = user_class_of(lhs.type());
  const std::string assigned =
    is_ctor_call
      ? get_typechecker().get_constructor_name(ast_node["value"]["func"])
      : user_class_of(rhs.type());
  if (held.empty() || !json_utils::is_class(assigned, *ast_json))
    return;
  if (type_handler_.class_derives_from(assigned, held))
  {
    const std::string method =
      json_utils::overridden_method((*ast_json)["body"], assigned, held);
    if (method.empty())
      return;
    throw std::runtime_error(
      "unsupported: attribute '" + lhs.component_name().as_string() +
      "' holds a '" + held + "' and is assigned a '" + assigned +
      "', which overrides '" + method +
      "'; a method call through the attribute would run the '" + held +
      "' one");
  }
  throw std::runtime_error(
    "unsupported: attribute '" + lhs.component_name().as_string() +
    "' holds a '" + held + "' and is assigned a '" + assigned +
    "'; an attribute holding instances of unrelated classes is not modelled");
}

/// A constructor stored into a list slot builds its instance at the class the
/// slot already holds, and element reads keep that class, so a slot given an
/// instance of another class, a subclass included, would be read as the old
/// one.
void python_converter::reject_list_slot_class_change(
  const exprt &lhs,
  const nlohmann::json &ast_node,
  bool is_ctor_call)
{
  if (!is_ctor_call || !python_list::is_element_store_target(lhs))
    return;
  const std::string held = user_class_of(lhs.type());
  const std::string assigned =
    get_typechecker().get_constructor_name(ast_node["value"]["func"]);
  if (
    held.empty() || held == assigned ||
    !json_utils::is_class(assigned, *ast_json))
    return;
  throw std::runtime_error(
    "unsupported: a list element holding a '" + held + "' is assigned a new '" +
    assigned +
    "'; constructing another class into a list element is not "
    "modelled");
}

/// An attribute keeps the scalar type it first holds, so storing a value its
/// type cannot hold (an int attribute given a float or a str) would convert
/// it rather than rebind it (#8381). An int into a float attribute is exact.
void python_converter::reject_attribute_scalar_change(
  const exprt &lhs,
  const exprt &rhs)
{
  if (!lhs.is_member())
    return;
  auto kind = [](const typet &t) -> std::string {
    if (type_utils::is_string_type(t))
      return "str";
    const type2tc probe = scalar_probe_type(t);
    if (is_floatbv_type(probe))
      return "float";
    if (is_bv_type(probe))
      return "int";
    return "";
  };
  const std::string held = kind(lhs.type());
  const std::string assigned = kind(rhs.type());
  if (
    held.empty() || assigned.empty() || held == assigned ||
    (held == "float" && assigned == "int"))
    return;
  throw std::runtime_error(
    "unsupported: attribute '" + lhs.component_name().as_string() +
    "' holds a " + held + " and is assigned a " + assigned +
    "; an attribute whose type changes is not modelled");
}

// Every assignment to a name takes the symbol's final type, so a reassigned
// str literal of another length cannot share one fixed-size array once a read
// may run past a join: retype the name to char*, as a conditional expression's
// str is, and decay the rhs. On the straight-line spine, while the earlier
// literal is still stored, reads fold and the array is kept.
void python_converter::retype_resized_str(
  symbolt &symbol,
  exprt &lhs,
  exprt &rhs)
{
  auto is_char_array = [](const typet &t) {
    return t.is_array() && type_utils::is_char_storage(t.subtype());
  };
  const bool may_join = block_nesting_ != function_body_depth_ + 1 ||
                        !symbol.get_value().is_constant();
  if (
    !rhs.is_constant() || is_class_object(rhs) || !is_char_array(rhs.type()) ||
    !is_char_array(symbol.get_type()))
    return;
  // A read in another scope may be converted before the literal that resizes
  // the array.
  if (
    (may_join && rhs.type() != symbol.get_type() &&
     str_assigned_symbols_.count(symbol.id.as_string())) ||
    (rebound_across_scopes(symbol) &&
     !binds_only_literals(
       scope_statements(symbol), symbol.name.as_string(), rhs.type())))
  {
    symbol.set_type(gen_pointer_type(char_type()));
    symbol.set_value(nil_exprt());
    lhs.type() = symbol.get_type();
    rhs = string_handler_.get_array_base_address(rhs);
  }
}

/// Assigns the str variable \p rhs: the literal it holds, if only that.
void python_converter::read_str_variable(
  const nlohmann::json &ast_node,
  symbolt &symbol,
  exprt &lhs,
  exprt &rhs)
{
  const symbolt *source = symbol_table_.find_symbol(rhs.identifier());
  if (!source)
    return;
  const bool decays = lhs.type().is_pointer() && rebound_across_scopes(symbol);
  const exprt &value = source->get_value();
  if (value.is_constant() && value.type().is_array())
  {
    rhs = value;
    // An attribute keeps its class's char * field, to which the store decays
    // the literal (#13046).
    if (!decays && lhs.id() != "member")
    {
      symbol.set_type(migrate_type(rhs.type()));
      lhs.type() = rhs.type();
    }
  }
  if (decays && rhs.type().is_array())
    rhs =
      string_handler_.get_array_base_address(detach_argument(ast_node, rhs));
}

// Retyping a str that may be None to char* would lose the NULL that stands
// for None, so the str is stored at the declared type instead (#9090).
bool python_converter::store_optional_str(
  symbolt *lhs_symbol,
  const exprt &lhs,
  exprt &rhs)
{
  if (
    !lhs_symbol || !lhs.is_symbol() ||
    !type_utils::is_optional_str_pointer(lhs.type()) ||
    !type_utils::is_string_type(rhs.type()) || rhs.type() == lhs.type())
    return false;
  // A call writes its result through its return destination.
  if (rhs.is_function_call())
    return true;
  if (rhs.type().is_array())
    rhs = string_handler_.get_array_base_address(rhs);
  rhs = typecast_exprt(rhs, lhs.type());
  set_assigned_value(*lhs_symbol, rhs);
  return true;
}

// `x = x.method()` built its receiver as `&x` while `x` held the struct.
void python_converter::pass_reference_receiver(
  exprt &rhs,
  const exprt &lhs,
  const typet &old_lhs_type)
{
  if (
    !is_user_class_struct_type(old_lhs_type) ||
    !is_user_class_pointer(lhs.type()) || !rhs.is_code() ||
    rhs.statement() != "function_call")
    return;
  for (exprt &arg : to_code_function_call(to_code(rhs)).arguments())
    if (
      arg.is_address_of() && arg.op0().is_symbol() &&
      arg.op0().identifier() == lhs.identifier())
      arg = lhs;
}

// Indexing a str yields a bare char; a variable holding its string as a char
// array takes it as the one-character string (#9446).
static exprt char_as_string(const exprt &rhs, const typet &target)
{
  if (
    !target.is_array() || !type_utils::is_char_integer(target.subtype()) ||
    !type_utils::is_char_integer(rhs.type()))
    return rhs;
  exprt str = gen_zero(target);
  if (str.operands().size() < 2)
    return rhs;
  str.operands()[0] = rhs;
  return str;
}

void python_converter::adopt_none_rhs(
  symbolt &lhs_symbol,
  exprt &lhs,
  exprt &rhs)
{
  // None/Optional unification (#4796), step C: when the lvalue is already a
  // class reference (`Class*` — a migrated instance), keep that type and
  // store a typed NULL, so a later `x = Class(...)` construction allocates
  // a properly-sized object. Retyping it to none_type() (pointer-to-bool)
  // would shrink the pointee and corrupt the allocation.
  // An Optional[dict] keeps its dict pointer type the same way.
  if (keeps_pointer_type_on_none(lhs.type()))
  {
    // A call stores its NULL result through its return destination.
    if (!rhs.is_function_call())
      rhs = typecast_exprt(rhs, lhs.type());
  }
  // A call's None result is wrapped into the Optional once the call is
  // built (wrap_call_result_in_optional).
  else if (
    !rhs.is_function_call() || !type_utils::is_optional_struct(lhs.type()))
  {
    // Adjust pointer_type() to pointer_typet(empty_typet())
    lhs_symbol.set_type(migrate_type(rhs.type()));
    lhs.type() = rhs.type();
  }
}

/// The type of the value @p rhs stores: a call statement's return type.
static const typet &stored_type(const exprt &rhs)
{
  if (rhs.is_code() && rhs.statement() == "function_call")
    return to_code_type(to_code_function_call(to_code(rhs)).function().type())
      .return_type();
  return rhs.type();
}

// An Optional[T] struct holds a scalar or a dict and a None flag. A str, or
// a pointer a called function is declared to return, stored into it would be
// read back as a T (#10738). Another expression of pointer type may still be
// typed by its later lowering.
static void reject_optional_pointer_store(
  const exprt &lhs,
  const exprt &rhs,
  const namespacet &ns)
{
  const typet &type = stored_type(rhs);
  const bool returned_pointer = rhs.is_code() && type.is_pointer();
  if (
    !type_utils::is_optional_struct(lhs.type()) ||
    type_utils::is_none_type(type) ||
    !(returned_pointer || type_utils::is_string_type(type)))
    return;
  const typet &value = to_struct_type(lhs.type()).get_component("value").type();
  if (ns.follow(type) != ns.follow(value))
    throw std::runtime_error(
      "unsupported: a variable that holds an Optional value is assigned a "
      "str or a value of unknown type");
}

// A str stored on another path keeps the variable's array type, which
// cannot hold a function.
static void refuse_function_into_str(
  const symbolt *lhs_symbol,
  const exprt &lhs,
  const exprt &rhs)
{
  const typet &stored =
    rhs.type().is_pointer() ? rhs.type().subtype() : rhs.type();
  if (lhs.type().is_array() && stored.is_code())
    throw std::runtime_error(
      "unsupported: '" + (lhs_symbol ? lhs_symbol->name.as_string() : "") +
      "' holds a str or a function depending on the path");
}

// An attribute holds a bytes value as a pointer to its elements. A local
// array, such as the slice in `self.b = b"abcde"[1:3]` or a bytes local of
// the method, dies with its scope, so the attribute points to a copy that
// outlives it (#13426). Bytes are immutable, so the copy is not observable.
exprt python_converter::outliving_bytes_store(
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &ast_node,
  codet &target_block)
{
  // A slice with bounds known only at run time has no size to allocate.
  if (
    !lhs.is_member() || !lhs.type().is_pointer() ||
    type_handler::is_list_type(lhs.type()) || !rhs.is_symbol() ||
    !type_utils::is_bytes_array(rhs.type()) ||
    !to_array_type(rhs.type()).size().is_constant())
    return rhs;
  const symbolt *local = symbol_table_.find_symbol(rhs.identifier());
  const symbolt *alloca_func = symbol_table_.find_symbol("c:@F@__ESBMC_alloca");
  if (!local || local->static_lifetime || !alloca_func)
    return rhs;

  const typet &array_type = rhs.type();
  const pointer_typet ptr_type(array_type);
  const locationt location = get_location_from_decl(ast_node);
  symbolt &copy =
    create_tmp_symbol(ast_node, "$bytes_copy$", ptr_type, exprt());
  code_declt decl(symbol_expr(copy));
  decl.location() = location;
  target_block.copy_to_operands(decl);

  // sizeof(T) lets goto_convert type the allocated object as the array.
  exprt size("sizeof", size_type());
  size.copy_to_operands(type_exprt(array_type), c_sizeof(array_type, ns));
  code_function_callt alloc_call;
  alloc_call.function() = symbol_expr(*alloca_func);
  alloc_call.lhs() = symbol_expr(copy);
  alloc_call.arguments().push_back(size);
  alloc_call.type() = ptr_type;
  alloc_call.location() = location;
  target_block.copy_to_operands(alloc_call);

  const exprt copied =
    python_expr::build_dereference(symbol_expr(copy), array_type);
  code_assignt fill(copied, rhs);
  fill.location() = location;
  target_block.copy_to_operands(fill);
  return copied;
}

void python_converter::handle_assignment_type_adjustments(
  symbolt *lhs_symbol,
  exprt &lhs,
  exprt &rhs,
  const std::string &lhs_type,
  const nlohmann::json &ast_node,
  bool is_ctor_call)
{
  reject_attribute_class_change(lhs, rhs, ast_node, is_ctor_call);
  reject_list_slot_class_change(lhs, ast_node, is_ctor_call);
  reject_attribute_scalar_change(lhs, rhs);
  reject_optional_pointer_store(lhs, rhs, ns);
  // get_var_assign boxes the value into a tagged slot's fields.
  if (
    lhs.is_member() && type_handler_.is_tagged_scalar_type(lhs.type()) &&
    !type_handler_.is_tagged_scalar_type(rhs.type()))
    return;
  const bool has_annotation =
    ast_node.contains("annotation") && !ast_node["annotation"].is_null();

  if (settle_target_type(lhs_symbol, lhs, rhs, ast_node))
    return;

  rhs = wrap_stored_if_optional(rhs, lhs.type());

  rhs = char_as_string(rhs, lhs.type());

  // Assigning to a struct member (self.attr = value): an unannotated parameter
  // is typed as the any-type carrier (void*, i.e. a pointer whose subtype is
  // empty) but holds an integer value round-tripped as (int*)n. Writing that
  // into a non-pointer integer field aborts with2t's type-compat assertion.
  // Cast the any-type RHS to the member's declared integer type, recovering the
  // integer. Restricted to the empty-subtype carrier (matching is_any_ptr in
  // converter_binop): a genuine pointer value (None, a class instance, a list)
  // is left untouched so it is not silently reinterpreted as an integer, and a
  // float member (which would need a bit-reinterpretation) is left unchanged.
  if (
    lhs.id() == "member" && python_expr::is_void_pointer(rhs.type()) &&
    is_bv_type(scalar_probe_type(lhs.type())))
  {
    rhs = typecast_exprt(rhs, lhs.type());
    return;
  }

  // The converse: a bool is narrower than an any-type member, so storing it
  // uncast writes one byte of the slot and leaves the others nondeterministic.
  if (
    lhs.is_member() && python_expr::is_void_pointer(lhs.type()) &&
    has_bool_type(rhs))
  {
    rhs = typecast_exprt(rhs, lhs.type());
    return;
  }

  refuse_function_into_str(lhs_symbol, lhs, rhs);

  // Handle assignment of function to function pointer variable
  if (
    lhs.type().is_pointer() && lhs.type().subtype().is_code() &&
    rhs.type().is_code() && rhs.is_symbol())
  {
    rhs = address_of_exprt(rhs);
    if (lhs_symbol && !is_ctor_call)
      lhs_symbol->set_value(migrate_expr(rhs));
    return;
  }

  // When a variable is assigned a function pointer returned from a
  // higher-order lambda call (e.g. `inner = outer(5)` or `inner:int =
  // outer(5)`), override any incorrect annotation (void*, int, …) with the
  // concrete function pointer type so the subsequent indirect call resolves
  // correctly instead of crashing in to_code_type.
  if (
    lhs_symbol && !is_ctor_call && rhs.type().is_pointer() &&
    rhs.type().subtype().is_code() &&
    !(lhs.type().is_pointer() && lhs.type().subtype().is_code()))
  {
    lhs_symbol->set_type(migrate_type(rhs.type()));
    lhs.type() = rhs.type();
  }

  // Handle lambda assignments
  if (lambda_handler_->is_lambda_assignment(ast_node) && rhs.is_symbol())
  {
    lambda_handler_->handle_lambda_assignment(lhs_symbol, lhs, rhs);
    return;
  }
  // Handle tuple assignments with generic tuple annotation
  else if (
    lhs_symbol && is_empty_type(migrate_symbol_type(*lhs_symbol)) &&
    rhs.type().id() == "struct")
  {
    if (tuple_handler::is_tuple_type(rhs.type()))
    {
      // Update symbol type from empty to concrete tuple type.
      lhs_symbol->set_type(migrate_type(rhs.type()));
      lhs.type() = rhs.type();
      lhs_symbol->set_value(migrate_expr(rhs));
    }
  }
  else if (lhs_symbol)
  {
    // Handle explicit Any-typed annotation assignments
    // Only applies when the user explicitly wrote `from typing import Any`
    // and annotated `x: Any = value`.
    // Preprocessor-generated AnnAssign nodes
    // with Any annotation are excluded.
    // Constructor calls must fall through to the regular ctor machinery:
    // returning early here would emit no constructor call at all, leaving a
    // nil assignment that crashes the SMT encoder.
    if (
      ast_node.contains("_type") && ast_node["_type"] == "AnnAssign" &&
      !ast_node.value("_inferred_annotation", false) &&
      !ast_node.value("esbmc_synthesized", false) && has_annotation &&
      ast_node["annotation"].contains("id") &&
      ast_node["annotation"]["id"] == "Any" && lhs.type().is_pointer() &&
      !is_ctor_call && !rhs.type().is_code() &&
      json_utils::is_imported_from(*ast_json, "typing", "Any"))
    {
      if (rhs.type().is_array())
      {
        rhs = python_expr::cast_to(
          string_handler_.get_array_base_address(rhs), lhs.type());
      }
      else if (rhs.type().is_struct() && lhs_symbol->get_value().is_nil())
      {
        // A struct value (e.g. a tuple read out of a dict) cannot round-trip
        // through the void* cast below — every later component access would
        // misread. Any is not a constraint, so adopt the rhs type. Only on
        // the first binding: a re-annotation (`x: Any = 5; ...; x: Any =
        // (1, 2)`) must not retype uses already emitted at the old type.
        lhs_symbol->set_type(migrate_type(rhs.type()));
        lhs.type() = rhs.type();
      }
      else if (!rhs.type().is_pointer() && !rhs.type().is_empty())
      {
        if (is_floatbv_type(scalar_probe_type(rhs.type())))
        {
          unsigned width =
            static_cast<const bv_typet &>(rhs.type()).get_width();
          exprt bitcast("bitcast", unsignedbv_typet(width));
          bitcast.copy_to_operands(rhs);
          rhs = bitcast;
        }
        rhs = typecast_exprt(rhs, lhs.type());
      }
      if (!rhs.type().is_empty() && !is_ctor_call)
        lhs_symbol->set_value(migrate_expr(rhs));
      return;
    }
    retype_resized_str(*lhs_symbol, lhs, rhs);
    // Handle string-to-string variable assignments
    if (lhs_type == "str" && rhs.is_symbol())
      read_str_variable(ast_node, *lhs_symbol, lhs, rhs);
    // Array to pointer decay
    else if (lhs.type().id().empty() && rhs.type().is_array())
    {
      // TODO: This case is used to infer an unknown type.
      // Should we model it uniformly using char* ?
      const typet &element_type = to_array_type(rhs.type()).subtype();
      typet pointer_type = gen_pointer_type(element_type);
      lhs_symbol->set_type(pointer_type);
      lhs.type() = pointer_type;
      rhs = string_handler_.get_array_base_address(rhs);
    }
    else if (
      lhs.type().is_pointer() && rhs.type().is_array() &&
      !type_handler::is_list_type(lhs.type()))
    {
      // Array to pointer typecast
      // skip the list type until the list is moved to symex
      // TODO: remove list condition
      rhs = string_handler_.get_array_base_address(rhs);
    }
    // String and list type size adjustments
    else if (
      lhs_type == "str" || lhs_type == "chr" || lhs_type == "ord" ||
      lhs_type == "list" || rhs.type().is_array() ||
      type_handler::is_list_type(rhs.type()))
    {
      if (!rhs.type().is_empty())
      {
        // An RHS typed any_type() (void*) means "type unknown" — e.g. an
        // instance attribute of a class the scanner could not resolve — not
        // "the object is a void*". Demoting a list-annotated LHS to void*
        // makes the for-loop lowering fall back to the array protocol (raw
        // __ESBMC_get_object_size + pointer indexing), which aborts symex on
        // the PyListObj struct (#4805). Keep the annotated list type and
        // cast the RHS instead.
        if (
          type_handler::is_list_type(lhs.type()) &&
          python_expr::is_void_pointer(rhs.type()))
        {
          rhs = typecast_exprt(rhs, lhs.type());
        }
        else
        {
          // Prevent type change from scalar (int/float/bool) to string/array
          // when a prior declaration exists with the scalar type, as this
          // creates a type inconsistency in the GOTO program. A void-typed
          // symbol (annotation pass could not infer, e.g. a tuple-unpack
          // target) holds no prior scalar, so adopting the array type is the
          // only consistent choice (#5571).
          bool is_incompatible =
            rhs.type().is_array() &&
            !is_array_type(migrate_symbol_type(*lhs_symbol)) &&
            !is_pointer_type(migrate_symbol_type(*lhs_symbol)) &&
            !lhs_symbol->get_type().id().empty() &&
            !is_empty_type(migrate_symbol_type(*lhs_symbol)) &&
            !lhs_symbol->get_type().is_nil() &&
            migrate_symbol_type(*lhs_symbol) != type_handler_.get_list_type2();
          if (!is_incompatible)
          {
            reject_numpy_array_retype(*lhs_symbol, rhs.type());
            reject_bytes_resize(*lhs_symbol, rhs.type());
            reject_number_to_list_retype(*lhs_symbol, rhs.type());
            reject_list_to_str_retype(*lhs_symbol, rhs.type());
            adopt_array_type(*lhs_symbol, lhs, rhs);
          }
        }
      }
    }
    else if (type_utils::is_none_type(rhs.type()))
      adopt_none_rhs(*lhs_symbol, lhs, rhs);
    // No annotation or an inferred Any: propagate rhs type to lhs. An "Any"
    // annotation counts as inferred when flagged by the annotation pass,
    // when the preprocessor marked it as synthesized (e.g. the items()-loop
    // value variable `v: Any = ESBMC_vals_N[i]`), or when the module never
    // imports typing.Any (then no top-level user annotation can be a live
    // Any). Without this, the declared void* overrides a concrete rhs type —
    // a tuple dict-value read then misfolds every component access (#5444
    // latent item).
    else if (
      (!has_annotation || annotation_yields_to_rhs(ast_node, rhs)) &&
      !rhs.type().is_empty() && lhs.type() != rhs.type() &&
      !rhs.type().is_code() && !python_expr::is_void_pointer(rhs.type()) &&
      // Never re-type a tuple-struct symbol to a non-tuple in place — it
      // corrupts already-emitted tuple member reads (see the fresh-alias
      // gate in get_var_assign, which handles such rebinds on the
      // straight-line spine); elsewhere keep the struct type.
      !(tuple_handler_->is_tuple_type(lhs_symbol->get_type()) &&
        !tuple_handler_->is_tuple_type(rhs.type())))
    {
      reject_tuple_retype_off_spine(*lhs_symbol, rhs.type());
      const typet old_lhs_type = lhs.type();
      lhs_symbol->set_type(migrate_type(rhs.type()));
      lhs.type() = rhs.type();
      pass_reference_receiver(rhs, lhs, old_lhs_type);
    }

    // Legacy: migrate_expr drops the `value` that marks a class object
    // (`x = int`), and isinstance folds on it
    // (docs/roadmap/scope-python-irep2.md §10.4).
    if (!rhs.type().is_empty() && !is_ctor_call)
      set_assigned_value(*lhs_symbol, rhs);
  }
}

bool python_converter::settle_target_type(
  symbolt *lhs_symbol,
  exprt &lhs,
  exprt &rhs,
  const nlohmann::json &ast_node)
{
  // Don't rewrite lhs_symbol's type for a subscript target.
  if (assignment_target_is_subscript(ast_node))
    return true;
  if (!lhs_symbol)
    return false;
  if (binds_runtime_class(ast_node, rhs))
  {
    rhs = as_class_value(rhs);
    lhs_symbol->set_type(migrate_type(rhs.type()));
    lhs.type() = rhs.type();
    class_object_names_.erase(lhs_symbol->id);
    return true;
  }
  if (
    type_handler::is_class_value_type(lhs_symbol->get_type()) &&
    as_class_value(rhs).is_nil())
    throw std::runtime_error(
      "Unsupported: a variable holding a class rebound to a value that is not "
      "one");
  return store_optional_str(lhs_symbol, lhs, rhs);
}

// Whether `value` names classes only: a class, or a conditional between
// such; each class it names is appended to `classes`.
static bool names_classes(
  const nlohmann::json &value,
  const nlohmann::json &ast,
  std::vector<std::string> &classes)
{
  if (value.value("_type", "") == "IfExp")
    return names_classes(value["body"], ast, classes) &&
           names_classes(value["orelse"], ast, classes);
  if (value.value("_type", "") != "Name")
    return false;
  const std::string id = value["id"];
  if (!type_utils::is_type_identifier(id) && !json_utils::is_class(id, ast))
    return false;
  classes.push_back(id);
  return true;
}

// The variable a plain assignment `x = v` or `x: T = v` binds, else nullptr.
static const nlohmann::json *assigned_name(const nlohmann::json &node)
{
  const std::string kind = node.value("_type", "");
  const nlohmann::json *target =
    kind == "AnnAssign"                               ? &node["target"]
    : kind == "Assign" && node["targets"].size() == 1 ? &node["targets"][0]
                                                      : nullptr;
  return target && (*target)["_type"] == "Name" && node.contains("value") &&
             !node["value"].is_null()
           ? target
           : nullptr;
}

// How many assignments `name = <classes>` there are under `node`.
static size_t class_assignments(
  const nlohmann::json &node,
  const std::string &name,
  const nlohmann::json &ast,
  std::vector<std::string> &classes)
{
  size_t n = 0;
  const nlohmann::json *target =
    node.is_object() ? assigned_name(node) : nullptr;
  if (
    target && (*target)["id"] == name &&
    names_classes(node["value"], ast, classes))
    ++n;
  for (const auto &child : node)
    if (child.is_structured())
      n += class_assignments(child, name, ast, classes);
  return n;
}

bool python_converter::binds_runtime_class(
  const nlohmann::json &ast_node,
  const exprt &rhs)
{
  const nlohmann::json &target =
    ast_node.contains("targets") ? ast_node["targets"][0] : ast_node["target"];
  if (target.value("_type", "") != "Name" || as_class_value(rhs).is_nil())
    return false;
  // Every binding of the name must assign classes, so that it holds one on
  // every path; each class gets its id now, before any read of the name.
  const std::string name = target["id"];
  const size_t bindings = count_bindings(*ast_json, name);
  std::vector<std::string> classes;
  if (class_assignments(*ast_json, name, *ast_json, classes) != bindings)
    return false;
  for (const std::string &c : classes)
    class_value(c);
  // A class on one path of several: a conditional, a value that already is
  // one, or a name bound more than once.
  return rhs.id() == "if" || type_handler::is_class_value_type(rhs.type()) ||
         bindings > 1;
}

void python_converter::set_assigned_value(symbolt &symbol, const exprt &rhs)
{
  const bool literal = rhs.is_constant() && !is_class_object(rhs);
  symbol.set_value(
    literal && rebound_across_scopes(symbol) ? nil_exprt() : rhs);
  if (literal && type_utils::is_string_type(rhs.type()))
  {
    str_valued_symbols_.insert(symbol.id.as_string());
    str_assigned_symbols_.insert(symbol.id.as_string());
  }
  else
    str_valued_symbols_.erase(symbol.id.as_string());
  if (is_class_object(rhs))
    class_object_names_[symbol.id] = rhs.get_string("value");
  else
    class_object_names_.erase(symbol.id);
}

void python_converter::handle_array_unpacking(
  const nlohmann::json &ast_node,
  const nlohmann::json &target,
  exprt &rhs,
  codet &target_block)
{
  const auto &targets = target["elts"];

  for (size_t i = 0; i < targets.size(); i++)
  {
    if (targets[i]["_type"] != "Name")
    {
      throw std::runtime_error(
        "Array unpacking only supports simple names, not " +
        targets[i]["_type"].get<std::string>());
    }

    std::string var_name = targets[i]["id"].get<std::string>();
    symbol_id var_sid = create_symbol_id();
    var_sid.set_object(var_name);

    symbolt *var_symbol = find_symbol(var_sid.to_string());

    if (!var_symbol)
    {
      locationt loc = get_location_from_decl(targets[i]);
      typet elem_type = rhs.type().subtype();

      symbolt new_symbol = create_symbol(
        loc.get_file().as_string(),
        var_name,
        var_sid.to_string(),
        loc,
        elem_type);
      new_symbol.lvalue = true;
      new_symbol.file_local = true;
      new_symbol.is_extern = false;
      var_symbol = symbol_table_.move_symbol_to_context(new_symbol);
    }

    // Create subscript: rhs[i]. V.3: IREP2 index access (exact round-trip of
    // index_exprt); this path runs only when rhs is array-typed (see the
    // is_array() guard at the call site), so the index2t source precondition
    // holds.
    expr2tc rhs2;
    migrate_expr(rhs, rhs2);
    exprt subscript = migrate_expr_back(index2tc(
      migrate_type(rhs.type().subtype()), rhs2, from_integer(i, size_type2())));

    code_assignt assign(symbol_expr(*var_symbol), subscript);
    assign.location() = get_location_from_decl(ast_node);
    target_block.copy_to_operands(assign);
  }
}

void python_converter::handle_list_literal_unpacking(
  const nlohmann::json &ast_node,
  const nlohmann::json &target,
  codet &target_block)
{
  const auto &value_node = ast_node["value"];
  const auto &elements = value_node["elts"];
  const auto &targets = target["elts"];

  // Find starred target (if any)
  int star_idx = -1;
  for (size_t i = 0; i < targets.size(); i++)
  {
    if (targets[i]["_type"] == "Starred")
    {
      star_idx = static_cast<int>(i);
      break;
    }
  }

  if (star_idx < 0)
  {
    // No starred target: strict size check
    if (elements.size() != targets.size())
    {
      throw std::runtime_error(
        "Cannot unpack list: expected " + std::to_string(targets.size()) +
        " values, got " + std::to_string(elements.size()));
    }
  }
  else
  {
    size_t non_star_count = targets.size() - 1;
    if (elements.size() < non_star_count)
    {
      throw std::runtime_error(
        "Cannot unpack list: not enough values (expected at least " +
        std::to_string(non_star_count) + ", got " +
        std::to_string(elements.size()) + ")");
    }
  }

  size_t before_star =
    (star_idx >= 0) ? static_cast<size_t>(star_idx) : targets.size();
  size_t after_star =
    (star_idx >= 0) ? targets.size() - static_cast<size_t>(star_idx) - 1 : 0;

  // Assign targets before the star
  for (size_t i = 0; i < before_star; i++)
  {
    is_converting_rhs = true;
    // A call is a statement until it is turned into the value it returns
    exprt elem_expr = to_value_expr(get_expr(elements[i]), ns);
    is_converting_rhs = false;

    if (targets[i]["_type"] != "Name")
    {
      unpack_nested_target(ast_node, targets[i], elem_expr, target_block);
      continue;
    }

    std::string var_name = targets[i]["id"].get<std::string>();
    symbol_id var_sid = create_symbol_id();
    var_sid.set_object(var_name);

    symbolt *var_symbol = find_symbol(var_sid.to_string());

    if (!var_symbol)
    {
      locationt loc = get_location_from_decl(targets[i]);

      symbolt new_symbol = create_symbol(
        loc.get_file().as_string(),
        var_name,
        var_sid.to_string(),
        loc,
        elem_expr.type());
      new_symbol.lvalue = true;
      new_symbol.file_local = true;
      new_symbol.is_extern = false;
      var_symbol = symbol_table_.move_symbol_to_context(new_symbol);
    }

    code_assignt assign(symbol_expr(*var_symbol), elem_expr);
    assign.location() = get_location_from_decl(ast_node);
    target_block.copy_to_operands(assign);
  }

  // Handle starred target: collect remaining elements into a list
  if (star_idx >= 0)
  {
    const auto &starred_node = targets[static_cast<size_t>(star_idx)];
    const auto &star_value = starred_node["value"];

    if (star_value["_type"] != "Name")
    {
      throw std::runtime_error(
        "Starred unpacking only supports simple names, not " +
        star_value["_type"].get<std::string>());
    }

    // Build a synthetic list JSON node with the starred elements
    nlohmann::json star_list_node = value_node;
    star_list_node["_type"] = "List";
    star_list_node["elts"] = nlohmann::json::array();
    for (size_t j = before_star; j < elements.size() - after_star; j++)
      star_list_node["elts"].push_back(elements[j]);

    python_list star_list(*this, star_list_node);
    exprt list_expr = star_list.get();

    std::string var_name = star_value["id"].get<std::string>();
    symbol_id var_sid = create_symbol_id();
    var_sid.set_object(var_name);

    symbolt *var_symbol = find_symbol(var_sid.to_string());

    if (!var_symbol)
    {
      locationt loc = get_location_from_decl(star_value);

      symbolt new_symbol = create_symbol(
        loc.get_file().as_string(),
        var_name,
        var_sid.to_string(),
        loc,
        list_expr.type());
      new_symbol.lvalue = true;
      new_symbol.file_local = true;
      new_symbol.is_extern = false;
      var_symbol = symbol_table_.move_symbol_to_context(new_symbol);
    }

    code_assignt assign(symbol_expr(*var_symbol), list_expr);
    assign.location() = get_location_from_decl(ast_node);
    target_block.copy_to_operands(assign);
  }

  // Assign targets after the star (from the end)
  for (size_t i = 0; i < after_star; i++)
  {
    size_t target_idx = static_cast<size_t>(star_idx) + 1 + i;
    size_t elem_idx = elements.size() - after_star + i;

    is_converting_rhs = true;
    // A call is a statement until it is turned into the value it returns
    exprt elem_expr = to_value_expr(get_expr(elements[elem_idx]), ns);
    is_converting_rhs = false;

    if (targets[target_idx]["_type"] != "Name")
    {
      unpack_nested_target(
        ast_node, targets[target_idx], elem_expr, target_block);
      continue;
    }

    std::string var_name = targets[target_idx]["id"].get<std::string>();
    symbol_id var_sid = create_symbol_id();
    var_sid.set_object(var_name);

    symbolt *var_symbol = find_symbol(var_sid.to_string());

    if (!var_symbol)
    {
      locationt loc = get_location_from_decl(targets[target_idx]);

      symbolt new_symbol = create_symbol(
        loc.get_file().as_string(),
        var_name,
        var_sid.to_string(),
        loc,
        elem_expr.type());
      new_symbol.lvalue = true;
      new_symbol.file_local = true;
      new_symbol.is_extern = false;
      var_symbol = symbol_table_.move_symbol_to_context(new_symbol);
    }

    code_assignt assign(symbol_expr(*var_symbol), elem_expr);
    assign.location() = get_location_from_decl(ast_node);
    target_block.copy_to_operands(assign);
  }
}

// Whether an assignment's value has a type known without building it, so
// get_var_assign need not build it once more to probe its type.
bool python_converter::rhs_skips_type_probe(const nlohmann::json &value) const
{
  const std::string kind = value.value("_type", std::string());
  // A typed-list operation (#10451) builds a list or an int.
  return dict_handler_->is_dict_literal(value) || kind == "List" ||
         kind == "ListComp" || python_list::is_typed(value) ||
         python_list::reads_typed(value);
}

exprt python_converter::get_rhs_with_dict_resolution(
  const nlohmann::json &ast_node,
  const typet &target_type)
{
  if (
    !type_utils::is_dict_subscript(ast_node["value"]) ||
    call_dict_value_type(ast_node["value"]["value"]))
    return get_expr(ast_node["value"]);

  // A type probe keeps only the subscript's type, so what building it plants
  // -- a list display's elements, calls included -- is discarded rather than
  // planted ahead of the real build (#12981).
  const auto value_expr = [&]() {
    return in_rhs_type_probe_ ? probe_expr(ast_node["value"])
                              : get_expr(ast_node["value"]);
  };

  // Check if we need special dict subscript handling for typed variables
  // Including list type and dict type
  const type2tc target_kind = scalar_probe_type(target_type);
  if (
    !is_bv_type(target_kind) && !is_bool_type(target_kind) &&
    !type_handler::is_list_type(target_type) &&
    !dict_handler_->is_dict_type(target_type))
  {
    return value_expr();
  }

  const typet base_type = probe_expr(ast_node["value"]["value"]).type();
  if (!dict_handler_->is_dict_type(base_type))
    return value_expr();

  exprt dict_expr = get_expr(ast_node["value"]["value"]);
  return dict_handler_->handle_dict_subscript(
    dict_expr,
    ast_node["value"]["slice"],
    target_type,
    !type_handler::is_list_type(target_type) &&
      !dict_handler_->is_dict_type(target_type) &&
      is_call_bound_dict(ast_node["value"]["value"]));
}

std::string
python_converter::resolve_name_symbol_id(const std::string &name) const
{
  // A NumPy array rebound to another shape lives in its retype slot, which
  // holds the metadata of the live binding.
  const auto live_id = [this](const std::string &id) {
    const auto alias = retype_aliases_.find(id);
    return alias != retype_aliases_.end() &&
               numpy_array_symbols_.count(alias->second) != 0
             ? alias->second
             : id;
  };
  symbol_id sid = create_symbol_id();
  sid.set_object(name);
  if (symbol_table_.find_symbol(sid.to_string()) != nullptr)
    return live_id(sid.to_string());

  sid.set_function("");
  if (symbol_table_.find_symbol(sid.to_string()) != nullptr)
    return live_id(sid.to_string());

  return "";
}

bool python_converter::is_numpy_random_generator_call(
  const nlohmann::json &call) const
{
  if (
    !call.is_object() || call.value("_type", "") != "Call" ||
    !call.contains("func") || !call["func"].is_object() ||
    call["func"].value("_type", "") != "Attribute" ||
    !call["func"].contains("value") || !call["func"]["value"].is_object() ||
    call["func"]["value"].value("_type", "") != "Name" ||
    !call["func"]["value"].contains("id") ||
    !call["func"]["value"]["id"].is_string())
    return false;
  const std::string id =
    resolve_name_symbol_id(call["func"]["value"]["id"].get<std::string>());
  return numpy_random_generator_states_.count(id) != 0;
}

std::string
python_converter::numpy_random_state_id(const nlohmann::json &call) const
{
  if (is_numpy_random_generator_call(call))
  {
    const std::string id =
      resolve_name_symbol_id(call["func"]["value"]["id"].get<std::string>());
    return numpy_random_generator_states_.at(id);
  }
  if (numpy_random::is_random_call(call, *ast_json))
    return "$numpy_random_module_state$" +
           std::to_string(numpy_random_module_state_version_);
  return {};
}

void python_converter::reset_numpy_random_module_state()
{
  ++numpy_random_module_state_version_;
}

void python_converter::update_numpy_random_generator_binding(
  const exprt &lhs,
  const nlohmann::json &rhs_node)
{
  if (!lhs.is_symbol())
    return;
  const std::string lhs_id = lhs.identifier().as_string();
  if (numpy_random::is_generator_constructor(rhs_node, *ast_json))
  {
    numpy_random_generator_states_[lhs_id] = "$numpy_generator_" + lhs_id;
    return;
  }
  if (rhs_node.value("_type", "") == "Name")
  {
    const std::string rhs_id = resolve_name_symbol_id(rhs_node.value("id", ""));
    auto it = numpy_random_generator_states_.find(rhs_id);
    if (it != numpy_random_generator_states_.end())
    {
      numpy_random_generator_states_[lhs_id] = it->second;
      return;
    }
  }
  numpy_random_generator_states_.erase(lhs_id);
}

std::string
python_converter::root_name_from_subscript(const nlohmann::json &node) const
{
  if (!node.is_object() || !node.contains("_type"))
    return "";

  if (node["_type"] == "Name" && node.contains("id"))
    return node["id"].get<std::string>();

  if (node["_type"] == "Subscript" && node.contains("value"))
    return root_name_from_subscript(node["value"]);

  if (node["_type"] == "Attribute" && node.contains("value"))
    return root_name_from_subscript(node["value"]);

  return "";
}

static bool json_contains_slice_node(const nlohmann::json &node)
{
  if (!node.is_object() && !node.is_array())
    return false;

  if (node.is_object())
  {
    if (node.value("_type", "") == "Slice")
      return true;

    for (auto it = node.begin(); it != node.end(); ++it)
      if (json_contains_slice_node(it.value()))
        return true;
  }
  else
  {
    for (const auto &elem : node)
      if (json_contains_slice_node(elem))
        return true;
  }

  return false;
}

static bool json_literal_contains_boolean(const nlohmann::json &node)
{
  if (!node.is_object() && !node.is_array())
    return false;

  if (node.is_object())
  {
    if (
      node.value("_type", "") == "Constant" && node.contains("value") &&
      node["value"].is_boolean())
      return true;

    for (auto it = node.begin(); it != node.end(); ++it)
      if (json_literal_contains_boolean(it.value()))
        return true;
  }
  else
  {
    for (const auto &elem : node)
      if (json_literal_contains_boolean(elem))
        return true;
  }

  return false;
}

// `.shape[i]` indexes the plain int tuple `.shape` returns, never the
// array's own data -- it must never be tracked as a numpy view/alias
// (root_name_from_subscript drills through any Attribute to its base Name,
// so without this guard `shape_0 = a.shape[0]` registers shape_0 as a view
// copy of `a` itself). Split out of is_basic_numpy_view_subscript to keep
// that function's own decision count down.
static bool is_shape_attribute_value(const nlohmann::json &subscript_value)
{
  return subscript_value.is_object() &&
         subscript_value.value("_type", "") == "Attribute" &&
         subscript_value.value("attr", "") == "shape";
}

bool python_converter::is_basic_numpy_view_subscript(
  const nlohmann::json &node) const
{
  if (
    !node.is_object() || node.value("_type", "") != "Subscript" ||
    !node.contains("value") || !node.contains("slice"))
    return false;

  auto is_boolean_mask_index = [&](const nlohmann::json &idx) {
    nlohmann::json value = idx;
    if (idx.value("_type", "") == "Name" && idx.contains("id"))
    {
      nlohmann::json decl =
        json_utils::find_var_decl(idx["id"], current_func_name_, *ast_json);
      if (decl.contains("value") && decl["value"].is_object())
        value = decl["value"];
    }

    if (
      value.value("_type", "") != "Call" || !value.contains("func") ||
      !value["func"].is_object() ||
      value["func"].value("_type", "") != "Attribute" ||
      value["func"].value("attr", "") != "array" || !value.contains("args") ||
      !value["args"].is_array() || value["args"].empty())
      return false;

    return json_literal_contains_boolean(value["args"][0]);
  };

  auto is_basic_index = [&](const nlohmann::json &idx) {
    if (is_boolean_mask_index(idx))
      return false;
    const std::string type = idx.value("_type", "");
    return type == "Constant" || type == "UnaryOp" || type == "Name" ||
           type == "Slice";
  };

  const nlohmann::json &slice = node["slice"];
  if (slice.value("_type", "") == "Tuple" && slice.contains("elts"))
  {
    for (const auto &idx : slice["elts"])
      if (!is_basic_index(idx))
        return false;
    return true;
  }

  return is_basic_index(slice);
}

bool python_converter::is_tracked_numpy_view_subscript(
  const nlohmann::json &node) const
{
  return node.is_object() && node.contains("value") &&
         !is_shape_attribute_value(node["value"]) &&
         is_basic_numpy_view_subscript(node);
}

bool python_converter::is_numpy_array_constructor_expr(
  const nlohmann::json &node) const
{
  if (
    !node.is_object() || node.value("_type", "") != "Call" ||
    !node.contains("func") || !node["func"].is_object() ||
    node["func"].value("_type", "") != "Attribute" ||
    !node["func"].contains("value") || !node["func"]["value"].is_object() ||
    node["func"]["value"].value("_type", "") != "Name")
    return false;

  const std::string module_name = node["func"]["value"].value("id", "");
  if (!is_imported_numpy_module_alias(*ast_json, module_name))
    return false;

  static const std::set<std::string> constructors = {
    "array",
    "zeros",
    "ones",
    "full",
    "empty",
    "arange",
    "eye",
    "identity",
    "linspace"};
  return constructors.count(node["func"].value("attr", "")) != 0;
}

// a.<method>(...) on a tracked numpy array is only ever resolved as numpy
// when it takes the `np.<method>(a, ...)`-shaped AST a module-form call
// would have produced: name lookup has no other route to the numpy
// operational model for a method call. Centralised here so every call site
// that converts a Call node (assignment RHS, or any other expression
// context) shares one recogniser instead of growing its own copy that can
// drift out of sync with the constructor/method lists above.
static bool is_method_call_node_shape(const nlohmann::json &call_node)
{
  return call_node.is_object() && call_node.value("_type", "") == "Call" &&
         call_node.contains("func") && call_node["func"].is_object() &&
         call_node["func"].value("_type", "") == "Attribute" &&
         call_node["func"].contains("value");
}

bool python_converter::method_base_is_imported_module(
  const std::string &method_base_name) const
{
  return method_base_name == "np" || method_base_name == "numpy" ||
         (!method_base_name.empty() && is_imported_module(method_base_name));
}

// A method name like sum()/max()/min() is not exclusive to numpy (e.g.
// Decimal.max(), a plain module-level function called through an aliased
// import); only rewrite when the receiver is actually a tracked numpy
// array.
bool python_converter::method_base_is_tracked_numpy_array(
  const std::string &method_base_name) const
{
  if (method_base_name.empty())
    return false;
  const std::string method_base_id = resolve_name_symbol_id(method_base_name);
  return !method_base_id.empty() &&
         numpy_array_symbols_.count(method_base_id) != 0;
}

// `v[1].sum()`: a reducer over a subscript of a numpy array or view, read
// as np.sum(v[1]); without the rewrite the method resolves to nothing and
// its value is a placeholder.
bool python_converter::is_numpy_subscript_reducer_receiver(
  const nlohmann::json &method_base,
  const std::string &method_name) const
{
  static const std::set<std::string> reducers = {
    "sum", "mean", "min", "max", "prod", "std", "var", "argmin", "argmax"};
  if (
    method_base.value("_type", "") != "Subscript" ||
    reducers.count(method_name) == 0)
    return false;
  const std::string root = root_name_from_subscript(method_base);
  return method_base_is_tracked_numpy_array(root) ||
         find_numpy_pointer_view_info(root) != nullptr;
}

std::tuple<bool, std::string, nlohmann::json, bool, bool>
python_converter::classify_numpy_method_call(
  const nlohmann::json &call_node) const
{
  if (!is_method_call_node_shape(call_node))
    return {false, "", nlohmann::json(), false, false};

  const std::string method_name = call_node["func"].value("attr", "");
  const nlohmann::json &method_base = call_node["func"]["value"];
  const std::string method_base_name =
    method_base.value("_type", "") == "Name" && method_base.contains("id")
      ? method_base["id"].get<std::string>()
      : std::string();

  // transpose()/reshape()/ravel() are view-like (see is_numpy_view_copy_expr,
  // which handles them separately); flatten()/sum()/mean()/min()/max()/
  // prod()/std()/var() are not, but the method form still needs the same
  // np.<name>(a, ...)-shaped rewrite to dispatch to the existing
  // np.<name>() handler.
  static const std::set<std::string> dispatch_rewrite_methods = {
    "transpose",
    "reshape",
    "ravel",
    "flatten",
    "sum",
    "mean",
    "min",
    "max",
    "prod",
    "std",
    "var",
    "diagonal",
    "argmin",
    "argmax",
    "argsort",
    "searchsorted"};

  // `np.eye(3).transpose()`: the receiver is itself a raw Call (a
  // constructor, or a user function returning an array), not a Name bound
  // to an already-tracked numpy array -- method_base_is_tracked_numpy_array
  // can't recognise it at all. Every dispatch-rewrite method above is
  // eligible for the rewrite itself: numpy_call_expr::
  // try_hoist_call_arg_for_view_method either resolves the raw Call
  // argument (transpose/flatten/ravel/sum/mean/min/max/argsort/
  // searchsorted, whose Name-argument dispatch resolves through descriptor
  // materialization and so also sees a temp that exists only in the GOTO
  // IR), or -- for the rest, whose Name-argument dispatch walks the
  // *source* AST instead (reshape's own resolve_numpy_var, prod/std/var/
  // argmin/argmax's literal-only fallback, diagonal's pointer-view
  // construction, none of which can see such a temp) -- raises a clean
  // diagnostic rather than falling through to the pre-existing generic
  // runtime-call fallback, which silently produced a wrong NONDET value
  // for this shape (see numpy_call_expr.cpp for the full rationale).
  //
  // sum/max/min/mean and friends are not numpy-exclusive names: `Foo()` is
  // syntactically the same Call shape as a plain function call, so without
  // this guard `Foo().sum()` (a user class defining its own `sum` method)
  // would be rewritten to `np.sum(Foo())` and never reach `Foo.sum`
  // (issue caught in review). Excluding a call whose callee names a known
  // class keeps the exact ambiguous case out while still allowing a plain
  // function call (`make().sum()`) through -- get()'s own dispatch still
  // declines/throws for a call that materialize/hoist can't resolve to a
  // concrete array either way, so this is a precision improvement, not a
  // soundness requirement on its own.
  const bool receiver_is_call_to_known_class =
    method_base.value("_type", "") == "Call" && method_base.contains("func") &&
    method_base["func"].is_object() &&
    method_base["func"].value("_type", std::string()) == "Name" &&
    json_utils::is_class(
      method_base["func"].value("id", std::string()), *ast_json);
  const bool receiver_is_raw_call_view_method =
    method_base.value("_type", "") == "Call" &&
    !receiver_is_call_to_known_class &&
    dispatch_rewrite_methods.count(method_name) != 0;

  const bool receiver_is_rewritable =
    !method_base_is_imported_module(method_base_name) &&
    (method_base_is_tracked_numpy_array(method_base_name) ||
     receiver_is_raw_call_view_method ||
     is_numpy_subscript_reducer_receiver(method_base, method_name));

  const bool supported_dispatch_rewrite_method =
    receiver_is_rewritable && dispatch_rewrite_methods.count(method_name) != 0;
  const bool supported_copy_method =
    receiver_is_rewritable && method_name == "copy";

  return {
    true,
    method_name,
    method_base,
    supported_copy_method,
    supported_dispatch_rewrite_method};
}

nlohmann::json python_converter::build_numpy_method_rewrite_node(
  const nlohmann::json &call_node,
  const std::string &method_name,
  const nlohmann::json &method_base) const
{
  std::string numpy_alias = "np";
  for (const auto &entry : imported_modules)
  {
    if (entry.second == "numpy")
    {
      numpy_alias = entry.first;
      break;
    }
  }

  nlohmann::json module_name;
  module_name["_type"] = "Name";
  module_name["id"] = numpy_alias;
  module_name["ctx"] = {{"_type", "Load"}};
  copy_location_fields_from_decl(call_node, module_name);

  nlohmann::json rewritten;
  rewritten["_type"] = "Call";
  rewritten["func"] = {
    {"_type", "Attribute"},
    {"value", module_name},
    {"attr", method_name},
    {"ctx", {{"_type", "Load"}}}};
  rewritten["args"] = nlohmann::json::array({method_base});
  if (call_node.contains("args") && call_node["args"].is_array())
    for (const auto &arg : call_node["args"])
      rewritten["args"].push_back(arg);
  rewritten["keywords"] = call_node.value("keywords", nlohmann::json::array());
  // numpy.reshape(a, newshape, order='C') has no split-dimension form
  // (a third positional argument is `order`, not another dimension);
  // only the method form a.reshape(d1, d2, ...) is equivalent to
  // a.reshape((d1, d2, ...)). Mark this rewrite so the reshape handler
  // can tell the two shapes apart and reject a genuine
  // np.reshape(a, 2, 3) call instead of silently accepting it.
  rewritten["_numpy_method_form"] = true;
  copy_location_fields_from_decl(call_node, rewritten);
  copy_location_fields_from_decl(call_node, rewritten["func"]);
  return rewritten;
}

std::optional<nlohmann::json> python_converter::rewrite_numpy_method_call_node(
  const nlohmann::json &call_node) const
{
  const auto
    [is_method_call,
     method_name,
     method_base,
     supported_copy_method,
     supported_dispatch_rewrite_method] = classify_numpy_method_call(call_node);
  if (!is_method_call)
    return std::nullopt;

  if (supported_copy_method)
  {
    // `b = v.copy()` is modelled as the assignment `b = v`, which copies an
    // array; a view is a pointer, so it needs a real copy of its elements.
    if (
      method_base.value("_type", "") == "Name" &&
      find_numpy_pointer_view_info(method_base.value("id", "")) != nullptr)
      return build_numpy_method_rewrite_node(call_node, "copy", method_base);

    nlohmann::json copied = method_base;
    copied["_numpy_copy_method"] = true;
    return copied;
  }

  if (!supported_dispatch_rewrite_method)
    return std::nullopt;

  return build_numpy_method_rewrite_node(call_node, method_name, method_base);
}

bool python_converter::is_numpy_view_copy_call_node(
  const nlohmann::json &node) const
{
  if (
    node.value("_type", "") != "Call" || !node.contains("func") ||
    !node["func"].is_object() || node["func"].value("_type", "") != "Attribute")
    return false;

  static const std::set<std::string> view_functions = {
    "transpose",
    "swapaxes",
    "moveaxis",
    "reshape",
    "ravel",
    "diagonal",
    "squeeze",
    "expand_dims",
    "broadcast_to"};
  return view_functions.count(node["func"].value("attr", "")) != 0;
}

bool python_converter::is_numpy_view_copy_expr(const nlohmann::json &node) const
{
  if (!node.is_object())
    return false;

  if (is_tracked_numpy_view_subscript(node))
    return true;

  if (
    node.value("_type", "") == "Attribute" && node.value("attr", "") == "T" &&
    node.contains("value"))
    return !root_name_from_subscript(node["value"]).empty();

  if (!is_numpy_view_copy_call_node(node))
    return false;

  if (node.contains("args") && node["args"].is_array() && !node["args"].empty())
    return !root_name_from_subscript(node["args"][0]).empty();

  return node["func"].contains("value") &&
         !root_name_from_subscript(node["func"]["value"]).empty();
}

std::string python_converter::root_name_from_numpy_view_copy_expr(
  const nlohmann::json &node) const
{
  if (!node.is_object())
    return "";

  if (is_tracked_numpy_view_subscript(node))
    return root_name_from_subscript(node["value"]);

  if (
    node.value("_type", "") == "Attribute" && node.value("attr", "") == "T" &&
    node.contains("value"))
    return root_name_from_subscript(node["value"]);

  if (is_numpy_view_copy_call_node(node))
  {
    if (
      node.contains("args") && node["args"].is_array() && !node["args"].empty())
      return root_name_from_subscript(node["args"][0]);

    if (node["func"].contains("value"))
      return root_name_from_subscript(node["func"]["value"]);
  }

  return "";
}

bool python_converter::is_tracked_numpy_view_name_node(
  const nlohmann::json &node)
{
  if (node.value("_type", "") != "Name" || !node.contains("id"))
    return false;

  const std::string id = resolve_name_symbol_id(node["id"].get<std::string>());
  // is_tracked_numpy_view_id alone misses pointer-backed views (row/column/
  // diagonal/ravel/slice, ADR-NP-003 etapa 2): those are never registered in
  // numpy_view_copy_sources_, so escape detection has to check
  // numpy_pointer_view_info_ here too, or `row = a[0]; consume(row)` escapes
  // undetected.
  return !id.empty() && (is_tracked_numpy_view_id(id) ||
                         numpy_pointer_view_info_.count(id) != 0);
}

bool python_converter::is_basic_numpy_view_subscript_escape(
  const nlohmann::json &node)
{
  if (!is_tracked_numpy_view_subscript(node))
    return false;

  const std::string root_name = root_name_from_subscript(node["value"]);
  if (root_name.empty())
    return false;

  const std::string root_id = resolve_name_symbol_id(root_name);
  if (root_id.empty())
    return false;

  bool root_is_numpy_view_source = numpy_array_symbols_.count(root_id) != 0 ||
                                   is_tracked_numpy_view_id(root_id);
  if (!root_is_numpy_view_source)
  {
    const symbolt *root_symbol = symbol_table_.find_symbol(root_id);
    if (root_symbol != nullptr)
    {
      const namespacet ns(symbol_table_);
      const typet root_type = ns.follow(root_symbol->get_type());
      root_is_numpy_view_source =
        root_type.is_array() ||
        (root_type.is_pointer() && ns.follow(root_type.subtype()).is_array());
    }
  }
  if (!root_is_numpy_view_source)
    return false;

  const exprt probe = probe_expr(node);
  return !contains_cpp_throw(probe) && probe.type().is_array();
}

exprt python_converter::convert_into_block(
  const nlohmann::json &node,
  code_blockt &block)
{
  code_blockt *saved_block = std::exchange(current_block, &block);
  try
  {
    exprt converted = get_expr(node);
    current_block = saved_block;
    return converted;
  }
  catch (...)
  {
    current_block = saved_block;
    throw;
  }
}

// Whether `node` holds a dict comprehension.
static bool contains_dict_comprehension(const nlohmann::json &node)
{
  if (node.is_object() && node.value("_type", "") == "DictComp")
    return true;
  return node.is_structured() &&
         std::any_of(node.begin(), node.end(), contains_dict_comprehension);
}

// The variables a walrus in @p node binds, as they are before it runs.
void python_converter::save_walrus_targets(
  const nlohmann::json &node,
  std::vector<symbolt> &saved) const
{
  if (node.is_object() && node.value("_type", "") == "NamedExpr")
  {
    const std::string id =
      resolve_name_symbol_id(node["target"].value("id", ""));
    if (const symbolt *symbol = symbol_table_.find_symbol(id))
      saved.push_back(*symbol);
  }
  if (node.is_structured())
    for (const auto &child : node)
      save_walrus_targets(child, saved);
}

exprt python_converter::probe_rhs_type(
  const nlohmann::json &value,
  const std::function<exprt()> &convert)
{
  code_blockt dropped;
  code_blockt *saved_block = current_block;
  // A walrus records the element types of the value it binds, and retypes its
  // target, which the operands before it must still read as it was (#13230).
  std::optional<element_type_registry> saved_types;
  std::vector<symbolt> targets;
  if (contains_named_expr(value))
  {
    current_block = &dropped;
    saved_types = element_type_registry_;
    save_walrus_targets(value, targets);
  }
  // A dict comprehension plants its loop, and the calls in it, which the real
  // build then runs a second time (#13312).
  else if (contains_dict_comprehension(value))
    current_block = &dropped;
  const bool saved_probe = std::exchange(in_rhs_type_probe_, true);
  const auto restore = [&] {
    current_block = saved_block;
    in_rhs_type_probe_ = saved_probe;
    if (saved_types)
      element_type_registry_ = std::move(*saved_types);
    for (const symbolt &target : targets)
      if (symbolt *symbol = symbol_table_.find_symbol(target.id))
      {
        symbol->set_type(target.get_type());
        symbol->set_value(target.get_value());
      }
  };
  exprt probed;
  try
  {
    probed = convert();
  }
  catch (...)
  {
    restore();
    throw;
  }
  restore();
  return probed;
}

exprt python_converter::probe_expr(const nlohmann::json &node)
{
  code_blockt scratch_block;
  code_blockt *saved_block = current_block;
  exprt *saved_lhs = current_lhs;
  const bool saved_scratch_probe = in_scratch_probe_;
  current_block = &scratch_block;
  current_lhs = nullptr;
  in_scratch_probe_ = true;
  exprt probe;
  try
  {
    probe = get_expr(node);
  }
  catch (...)
  {
    current_block = saved_block;
    current_lhs = saved_lhs;
    in_scratch_probe_ = saved_scratch_probe;
    throw;
  }
  current_block = saved_block;
  current_lhs = saved_lhs;
  in_scratch_probe_ = saved_scratch_probe;
  return probe;
}

bool python_converter::contains_tracked_numpy_view_object(
  const nlohmann::json &node)
{
  const std::string node_type = node.value("_type", "");
  if (
    node_type == "GeneratorExp" || node_type == "ListComp" ||
    node_type == "SetComp" || node_type == "DictComp")
    return false;

  if (is_tracked_numpy_view_name_node(node))
    return true;

  if (is_basic_numpy_view_subscript_escape(node))
    return true;

  if (
    node_type == "Subscript" && node.contains("value") &&
    node.contains("slice") && !json_contains_slice_node(node["slice"]) &&
    contains_tracked_numpy_view_name(node["value"]))
    return contains_tracked_numpy_view_name(node["slice"]);

  for (auto it = node.begin(); it != node.end(); ++it)
    if (contains_tracked_numpy_view_name(it.value()))
      return true;

  return false;
}

bool python_converter::contains_tracked_numpy_view_name(
  const nlohmann::json &node)
{
  if (node.is_object())
    return contains_tracked_numpy_view_object(node);

  if (!node.is_array())
    return false;

  for (const auto &elem : node)
    if (contains_tracked_numpy_view_name(elem))
      return true;

  return false;
}

void python_converter::reject_numpy_view_mutating_method_call(
  const nlohmann::json &node)
{
  if (
    !node.is_object() || node.value("_type", "") != "Call" ||
    !node.contains("func") || !node["func"].is_object() ||
    node["func"].value("_type", "") != "Attribute" ||
    !node["func"].contains("value"))
    return;

  static const std::set<std::string> mutating_methods = {"fill", "sort"};
  if (mutating_methods.count(node["func"].value("attr", "")) == 0)
    return;

  const std::string root_name = root_name_from_subscript(node["func"]["value"]);
  if (root_name.empty())
    return;

  const std::string root_id = resolve_name_symbol_id(root_name);
  if (root_id.empty())
    return;

  if (
    numpy_view_copy_sources_.count(root_id) != 0 ||
    numpy_pointer_view_info_.count(root_id) != 0)
    throw std::runtime_error(
      "TypeError: writing through a copied numpy view is not supported");
}

bool python_converter::is_tracked_numpy_view_id(
  const std::string &symbol_id) const
{
  return numpy_view_copy_sources_.count(symbol_id) != 0;
}

// The first target of an Assign node, or a null node when it has none.
static const nlohmann::json &first_assign_target(const nlohmann::json &ast_node)
{
  static const nlohmann::json none;
  return ast_node.contains("targets") && ast_node["targets"].is_array() &&
             !ast_node["targets"].empty()
           ? ast_node["targets"][0]
           : none;
}

void python_converter::reject_nonconstant_numpy_view_write(
  const nlohmann::json &target) const
{
  if (!target.is_object() || target.value("_type", "") != "Subscript")
    return;
  std::string constant_root;
  subscript_indices_from_root(target, constant_root);
  if (!constant_root.empty())
    return;

  const std::string root_name = root_name_from_subscript(target);
  const std::string root_id = resolve_name_symbol_id(root_name);
  if (!root_id.empty() && is_tracked_numpy_view_id(root_id))
    throw std::runtime_error(
      "TypeError: writing through a numpy view with a non-constant index is "
      "not supported");
}

std::optional<std::vector<std::size_t>>
python_converter::get_empty_numpy_literal_slice_shape(
  const nlohmann::json &arg) const
{
  auto source = declared_name_slice_source(arg, current_function_name(), ast());
  if (!source)
    return std::nullopt;

  const std::string source_id = resolve_name_symbol_id(source->first);
  if (source_id.empty() || numpy_array_symbols_.count(source_id) == 0)
    return std::nullopt;

  std::optional<std::vector<std::size_t>> source_shape =
    get_numpy_nditer_logical_shape(source_id);
  if (!source_shape || source_shape->empty())
    return std::nullopt;

  std::optional<std::size_t> length =
    positive_literal_slice_length(source->second, source_shape->front());
  if (!length || *length != 0)
    return std::nullopt;

  std::vector<std::size_t> empty_shape = *source_shape;
  empty_shape.front() = 0;
  return empty_shape;
}

std::optional<std::vector<nlohmann::json>>
python_converter::build_numpy_nditer_logical_elements(
  const nlohmann::json &arg) const
{
  if (
    !arg.is_object() || arg.value("_type", "") != "Name" ||
    !arg.contains("id") || !arg["id"].is_string())
    return std::nullopt;

  const std::string root_name = arg["id"].get<std::string>();
  const std::string root_id = resolve_name_symbol_id(root_name);
  if (root_id.empty())
    return std::nullopt;

  std::optional<std::vector<std::size_t>> shape =
    get_numpy_nditer_logical_shape(root_id);
  if (!shape || shape->empty())
    return std::nullopt;

  std::vector<nlohmann::json> result;
  std::vector<std::size_t> indices(shape->size(), 0);
  std::function<void(std::size_t)> append_elements = [&](std::size_t axis) {
    if (axis == shape->size())
    {
      result.push_back(numpy_subscript_node(root_name, indices));
      return;
    }

    for (std::size_t i = 0; i < (*shape)[axis]; ++i)
    {
      indices[axis] = i;
      append_elements(axis + 1);
    }
  };
  append_elements(0);
  return result;
}

std::optional<exprt> python_converter::build_numpy_descriptor_materialized_list(
  const nlohmann::json &arg,
  const bool nested)
{
  if (
    std::optional<exprt> runtime_list =
      python_list(*this, arg).try_build_symbolic_view_list(arg, nested))
    return runtime_list;

  auto materialized = build_numpy_descriptor_materialized_elements(
    arg,
    "TypeError: numpy.ndarray.tolist() currently supports rank 1 or 2 arrays");
  if (!materialized)
    return std::nullopt;

  const std::vector<std::size_t> &shape = materialized->first;
  // tolist() gives Python numbers, whatever the array's dtype.
  std::vector<exprt> elems = materialized->second;
  for (exprt &element : elems)
    if (is_complex64_type(element.type()))
      element = make_complex(
        complex_part(element, "real"), complex_part(element, "imag"));
    else if (type_utils::is_numpy_scalar_type(element.type()))
      element = typecast_exprt(
        element,
        is_floatbv_type(scalar_probe_type(element.type()))
          ? double_type()
          : long_long_int_type());

  nlohmann::json list_node{
    {"_type", "List"}, {"elts", nlohmann::json::array()}};
  python_list list(*this, list_node);
  if (!nested || shape.size() == 1)
    return list.build_list_from_exprs(elems);

  std::function<exprt(std::size_t, std::size_t &)> build_nested =
    [&](std::size_t axis, std::size_t &offset) -> exprt {
    if (axis + 1 == shape.size())
    {
      const auto first = elems.begin() + static_cast<std::ptrdiff_t>(offset);
      offset += shape[axis];
      const auto last = elems.begin() + static_cast<std::ptrdiff_t>(offset);
      return list.build_list_from_exprs(std::vector<exprt>(first, last));
    }

    std::vector<exprt> children;
    children.reserve(shape[axis]);
    for (std::size_t i = 0; i < shape[axis]; ++i)
      children.push_back(build_nested(axis + 1, offset));
    return list.build_list_from_exprs(children);
  };

  std::size_t offset = 0;
  return build_nested(0, offset);
}

// Reads through a view's pointer are copied into named temporaries so that the
// element list can be used inside larger expressions without leaving a
// dereference in them.
exprt python_converter::hoist_numpy_element(const exprt &element)
{
  if (current_block == nullptr)
    return element;
  symbolt &tmp =
    create_tmp_symbol(locationt(), "$view_elem$", element.type(), exprt());
  const exprt tmp_expr = symbol_expr(tmp);
  code_declt decl(tmp_expr);
  current_block->copy_to_operands(decl);
  current_block->copy_to_operands(code_assignt(tmp_expr, element));
  return tmp_expr;
}

// N-D strided view: read each element through its own stride vector.
std::vector<exprt> python_converter::read_strided_view_elements(
  const exprt &base,
  const std::vector<long long> &strides,
  const std::vector<std::size_t> &shape)
{
  const namespacet ns(symbol_table_);
  const typet pointer_type = ns.follow(base.type());
  std::vector<exprt> elems;
  std::vector<std::size_t> index(shape.size(), 0);
  std::size_t count = 1;
  for (std::size_t dim : shape)
    count *= dim;
  for (; count > 0; --count)
  {
    long long delta = 0;
    for (std::size_t axis = 0; axis < index.size(); ++axis)
      delta += static_cast<long long>(index[axis]) * strides[axis];
    exprt element_ptr = python_expr::build_add(
      base, from_integer(delta, size_type()), pointer_type);
    elems.push_back(hoist_numpy_element(
      python_expr::build_dereference(
        element_ptr, ns.follow(pointer_type.subtype()))));
    for (std::size_t axis = index.size(); axis-- > 0;)
    {
      if (++index[axis] < shape[axis])
        break;
      index[axis] = 0;
    }
  }
  return elems;
}

// A 1-D view with one stride, or a rank-3+ subarray view that points at rows
// of the source and is read through a scalar pointer over its storage.
std::vector<exprt> python_converter::read_contiguous_view_elements(
  exprt base,
  std::size_t count,
  long long stride,
  const std::vector<std::size_t> &shape)
{
  const namespacet ns(symbol_table_);
  typet base_type = ns.follow(base.type());
  typet elem_type = ns.follow(base_type.subtype());
  if (elem_type.is_array())
  {
    while (elem_type.is_array())
      elem_type = ns.follow(to_array_type(elem_type).subtype());
    base_type = pointer_typet(elem_type);
    base = python_expr::build_typecast(base, base_type);
    count = 1;
    for (std::size_t dim : shape)
      count *= dim;
    stride = 1;
  }
  std::vector<exprt> elems;
  elems.reserve(count);
  for (std::size_t i = 0; i < count; ++i)
  {
    exprt element_ptr = python_expr::build_add(
      base,
      from_integer(static_cast<long long>(i) * stride, size_type()),
      base_type);
    elems.push_back(hoist_numpy_element(
      python_expr::build_dereference(element_ptr, elem_type)));
  }
  return elems;
}

std::optional<std::pair<std::vector<std::size_t>, std::vector<exprt>>>
python_converter::build_numpy_descriptor_materialized_elements(
  const nlohmann::json &arg,
  const std::string &unsupported_rank_error)
{
  if (
    !arg.is_object() || arg.value("_type", "") != "Name" ||
    !arg.contains("id") || !arg["id"].is_string())
    return std::nullopt;

  const std::string root_id =
    resolve_name_symbol_id(arg["id"].get<std::string>());
  std::optional<std::vector<std::size_t>> shape =
    get_numpy_nditer_logical_shape(root_id);
  if (!shape)
  {
    if (auto empty_shape = get_empty_numpy_literal_slice_shape(arg))
      return std::make_pair(*empty_shape, std::vector<exprt>{});
    return std::nullopt;
  }
  if (shape->empty())
    throw std::runtime_error(unsupported_rank_error);

  if (
    auto pointer_it = numpy_pointer_view_info_.find(root_id);
    pointer_it != numpy_pointer_view_info_.end())
  {
    const symbolt *symbol = symbol_table_.find_symbol(root_id);
    if (symbol == nullptr)
      return std::nullopt;

    const namespacet ns(symbol_table_);
    const typet pointer_type = ns.follow(symbol->get_type());
    if (!pointer_type.is_pointer())
      return std::nullopt;

    reject_symbolic_numpy_view(pointer_it->second);
    const exprt base = symbol_expr(*symbol);
    return std::make_pair(
      *shape,
      pointer_it->second.strides.empty()
        ? read_contiguous_view_elements(
            base, pointer_it->second.length, pointer_it->second.stride, *shape)
        : read_strided_view_elements(base, pointer_it->second.strides, *shape));
  }

  std::optional<std::vector<nlohmann::json>> element_nodes =
    build_numpy_nditer_logical_elements(arg);
  if (!element_nodes)
    return std::nullopt;

  std::vector<exprt> elems;
  elems.reserve(element_nodes->size());
  for (const nlohmann::json &node : *element_nodes)
    elems.push_back(get_expr(node));

  return std::make_pair(*shape, elems);
}

static exprt build_numpy_descriptor_array_value(
  const std::vector<std::size_t> &shape,
  const std::vector<exprt> &elems,
  const typet &elem_type,
  type_handler &type_handler)
{
  typet result_type = elem_type;
  for (auto dim = shape.rbegin(); dim != shape.rend(); ++dim)
    result_type = type_handler.build_array(result_type, *dim);

  exprt value = gen_zero(result_type);
  std::size_t next = 0;
  std::function<void(exprt &, std::size_t)> fill =
    [&](exprt &node, std::size_t axis) {
      for (exprt &child : node.operands())
      {
        if (axis + 1 == shape.size())
          child = elems[next++];
        else
          fill(child, axis + 1);
      }
    };
  fill(value, 0);
  return value;
}

std::optional<exprt>
python_converter::build_numpy_descriptor_materialized_array(
  const nlohmann::json &arg,
  const std::vector<std::size_t> *reshape_to)
{
  if (!reshape_to)
    if (
      std::optional<exprt> runtime_copy =
        python_list(*this, arg).try_copy_symbolic_view(arg))
      return runtime_copy;

  auto materialized = build_numpy_descriptor_materialized_elements(
    arg,
    "TypeError: numpy descriptor materialization currently supports rank 1 "
    "or 2 arrays");
  if (!materialized)
    return std::nullopt;

  std::optional<typet> empty_elem_type;
  if (materialized->second.empty())
  {
    const std::string root_id =
      resolve_name_symbol_id(arg["id"].get<std::string>());
    empty_elem_type = get_numpy_descriptor_element_type(root_id);
    if (!empty_elem_type)
      return std::nullopt;
  }

  const typet &elem_type = materialized->second.empty()
                             ? *empty_elem_type
                             : materialized->second.front().type();
  return materialize_numpy_elements(
    arg,
    reshape_to ? *reshape_to : materialized->first,
    materialized->second,
    elem_type);
}

exprt python_converter::materialize_numpy_elements(
  const nlohmann::json &location_node,
  const std::vector<std::size_t> &shape,
  const std::vector<exprt> &elems,
  const typet &elem_type)
{
  numpy_result_is_fresh_copy_ = true;
  exprt value =
    build_numpy_descriptor_array_value(shape, elems, elem_type, type_handler_);

  symbolt &tmp = create_tmp_symbol(
    location_node, "$numpy_descriptor_copy$", value.type(), value);
  exprt tmp_expr = symbol_expr(tmp);
  code_declt decl(tmp_expr);
  decl.operands().push_back(value);
  if (current_block != nullptr)
    current_block->copy_to_operands(decl);
  return tmp_expr;
}

std::optional<std::vector<std::size_t>>
python_converter::get_numpy_nditer_logical_shape(
  const std::string &root_id) const
{
  // A 2-D+ numpy array parameter: its own symbol type lost the outer
  // dimension to the C-ABI row-pointer decay (register_function_argument),
  // so the full shape must come from here rather than the fallback below,
  // which would otherwise read the decayed (1-D) type instead.
  if (
    auto param_it = numpy_param_shapes_.find(root_id);
    param_it != numpy_param_shapes_.end())
    return param_it->second;

  if (
    auto pointer_it = numpy_pointer_view_info_.find(root_id);
    pointer_it != numpy_pointer_view_info_.end())
  {
    reject_symbolic_numpy_view(pointer_it->second);
    return pointer_it->second.shape.empty()
             ? std::vector<std::size_t>{pointer_it->second.length}
             : pointer_it->second.shape;
  }

  // Fallback: no registered pointer view entry for this
  // id (this also covers a plain ndarray and a view-copy tracked only via
  // numpy_view_copy_sources_, both of which still carry their own concrete
  // array_typet). Derive shape straight from that type, the same way every
  // view branch above eventually does for its source. This is what lets
  // .tolist()/.any()/.all() reuse the exact same descriptor materialization
  // path for a bare `np.array(...)` instead of needing one of their own.
  if (numpy_array_symbols_.count(root_id) == 0)
    return std::nullopt;

  const symbolt *plain = symbol_table_.find_symbol(root_id);
  if (plain == nullptr)
    return std::nullopt;

  const namespacet ns(symbol_table_);
  std::vector<std::size_t> shape =
    numpy_shape_from_type(ns, ns.follow(plain->get_type()));
  if (shape.empty())
    return std::nullopt;
  return shape;
}

std::optional<typet> python_converter::get_numpy_descriptor_element_type(
  const std::string &root_id) const
{
  const symbolt *symbol = symbol_table_.find_symbol(root_id);
  if (symbol == nullptr)
    return std::nullopt;

  const namespacet ns(symbol_table_);
  typet current = ns.follow(symbol->get_type());
  if (current.is_pointer())
    return ns.follow(current.subtype());

  while (current.is_array())
    current = ns.follow(to_array_type(current).subtype());

  return current;
}

bool python_converter::is_numpy_readonly_view_arg(
  const nlohmann::json &arg) const
{
  if (
    !arg.is_object() || arg.value("_type", "") != "Name" ||
    !arg.contains("id") || !arg["id"].is_string())
    return false;

  const std::string root_id =
    resolve_name_symbol_id(arg["id"].get<std::string>());
  if (root_id.empty())
    return false;

  if (
    auto pointer_it = numpy_pointer_view_info_.find(root_id);
    pointer_it != numpy_pointer_view_info_.end())
    return pointer_it->second.readonly;

  return false;
}

void python_converter::reject_numpy_view_identity_query(
  const nlohmann::json &node)
{
  if (!node.is_object())
    return;

  if (node.value("_type", "") == "Attribute")
  {
    const std::string attr = node.value("attr", "");
    if (attr == "base" || attr == "owndata")
    {
      const std::string root_name = node.contains("value")
                                      ? root_name_from_subscript(node["value"])
                                      : std::string();
      const std::string root_id =
        root_name.empty() ? std::string() : resolve_name_symbol_id(root_name);
      if (
        !root_id.empty() && (numpy_array_symbols_.count(root_id) != 0 ||
                             is_tracked_numpy_view_id(root_id)))
      {
        throw std::runtime_error(
          "TypeError: numpy view identity is not supported");
      }
    }

    if (node.contains("value"))
      reject_numpy_view_identity_query(node["value"]);
    return;
  }

  if (
    node.value("_type", "") == "Call" && node.contains("func") &&
    node["func"].is_object() && node["func"].value("_type", "") == "Attribute")
  {
    const std::string attr = node["func"].value("attr", "");
    if (attr != "shares_memory" && attr != "may_share_memory")
      return;

    const nlohmann::json &func = node["func"];
    if (
      !func.contains("value") || !func["value"].is_object() ||
      func["value"].value("_type", "") != "Name" ||
      !is_imported_numpy_module_alias(*ast_json, func["value"].value("id", "")))
      return;

    throw std::runtime_error("TypeError: numpy view identity is not supported");
  }
}

// dict_handler_ intercepts a Dict-literal assignment before the generic
// List/Tuple/Dict escape check further down the caller ever runs, so a
// copied-view escape into a dict literal (named or inline, e.g.
// {"row": x[0]}) has to be caught here too, or the view ends up embedded in
// the dict's runtime representation in a way that crashes SMT encoding
// instead of producing a diagnostic (mismatched sort widths in
// z3_convt::mk_eq).
void python_converter::reject_copied_numpy_view_in_container(
  const nlohmann::json &ast_node,
  const std::set<std::string> &container_types)
{
  if (!ast_node.contains("value") || !ast_node["value"].is_object())
    return;

  const nlohmann::json &value_node = ast_node["value"];
  if (
    container_types.count(value_node.value("_type", "")) == 0 ||
    !contains_tracked_numpy_view_name(value_node))
    return;

  throw std::runtime_error(
    "TypeError: storing a copied numpy view in a container is not "
    "supported");
}

std::optional<nlohmann::json> python_converter::select_return_value_for_call(
  const nlohmann::json &call_node) const
{
  if (
    !call_node.is_object() || call_node.value("_type", "") != "Call" ||
    !call_node.contains("func") ||
    call_node["func"].value("_type", "") != "Name" ||
    !call_node.contains("args") || !call_node["args"].is_array() ||
    (call_node.contains("keywords") && !call_node["keywords"].empty()))
    return std::nullopt;

  const std::string func_name = call_node["func"]["id"].get<std::string>();
  const nlohmann::json func_node =
    json_utils::try_find_function((*ast_json)["body"], func_name);
  if (
    func_node.empty() || !func_node.contains("body") ||
    !func_node["body"].is_array() || !func_node.contains("args") ||
    !func_node["args"].contains("args") ||
    !func_node["args"]["args"].is_array())
    return std::nullopt;

  const nlohmann::json &params = func_node["args"]["args"];
  if (params.size() != call_node["args"].size())
    return std::nullopt;

  auto is_trivial_arg = [](const nlohmann::json &node) {
    return node.value("_type", "") == "Name" ||
           node.value("_type", "") == "Constant";
  };
  for (const auto &arg : call_node["args"])
    if (!is_trivial_arg(arg))
      return std::nullopt;

  auto param_index =
    [&](const std::string &name) -> std::optional<std::size_t> {
    for (std::size_t i = 0; i < params.size(); ++i)
      if (params[i].value("arg", "") == name)
        return i;
    return std::nullopt;
  };

  auto bool_constant = [&](const nlohmann::json &node) -> std::optional<bool> {
    if (
      node.value("_type", "") == "Constant" && node.contains("value") &&
      node["value"].is_boolean())
      return node["value"].get<bool>();

    if (node.value("_type", "") == "Name" && node.contains("id"))
    {
      std::optional<std::size_t> idx =
        param_index(node["id"].get<std::string>());
      if (!idx)
        return std::nullopt;
      const nlohmann::json &arg = call_node["args"][*idx];
      if (
        arg.value("_type", "") == "Constant" && arg.contains("value") &&
        arg["value"].is_boolean())
        return arg["value"].get<bool>();
    }

    return std::nullopt;
  };

  struct return_scan_result
  {
    bool invalid = false;
    bool found = false;
    nlohmann::json value;
  };

  std::function<return_scan_result(const nlohmann::json &)> scan =
    [&](const nlohmann::json &body) -> return_scan_result {
    for (const auto &stmt : body)
    {
      if (stmt.value("_type", "") == "Return")
      {
        if (!stmt.contains("value") || stmt["value"].is_null())
          return {true, false, nlohmann::json()};
        return {false, true, stmt["value"]};
      }

      if (stmt.value("_type", "") == "If")
      {
        std::optional<bool> test_value = bool_constant(stmt["test"]);
        if (!test_value)
          return {true, false, nlohmann::json()};

        const nlohmann::json &chosen =
          *test_value ? stmt["body"] : stmt["orelse"];
        if (chosen.is_array())
        {
          return_scan_result ret = scan(chosen);
          if (ret.invalid || ret.found)
            return ret;
        }
        continue;
      }

      return {true, false, nlohmann::json()};
    }

    return {};
  };

  return_scan_result result = scan(func_node["body"]);
  if (result.invalid || !result.found)
    return std::nullopt;
  return result.value;
}

/// A call through a parameter that a substitution turned from @p node into
/// @p out, a call of a def bound once in @p ast, is a direct call. It needs
/// no check that it reaches a def returning a tagged value, so drop its mark.
static void drop_direct_call_mark(
  nlohmann::json &out,
  const nlohmann::json &node,
  const nlohmann::json &ast)
{
  if (
    out.contains("esbmc_tagged_call") && out["func"] != node["func"] &&
    out["func"].value("_type", "") == "Name" &&
    !json_utils::try_find_function(ast["body"], out["func"]["id"]).empty() &&
    count_bindings(ast, out["func"]["id"]) == 1)
    out.erase("esbmc_tagged_call");
}

nlohmann::json python_converter::substitute_call_arguments(
  const nlohmann::json &node,
  const nlohmann::json &call_node) const
{
  if (
    !call_node.is_object() || call_node.value("_type", "") != "Call" ||
    !call_node.contains("func") ||
    call_node["func"].value("_type", "") != "Name" ||
    !call_node.contains("args") || !call_node["args"].is_array())
    return node;

  const std::string func_name = call_node["func"]["id"].get<std::string>();
  const nlohmann::json func_node =
    json_utils::try_find_function((*ast_json)["body"], func_name);
  if (
    func_node.empty() || !func_node.contains("args") ||
    !func_node["args"].contains("args") ||
    !func_node["args"]["args"].is_array())
    return node;

  const nlohmann::json &params = func_node["args"]["args"];
  if (node.is_object())
  {
    if (node.value("_type", "") == "Name" && node.contains("id"))
    {
      const std::string name = node["id"].get<std::string>();
      for (std::size_t i = 0; i < params.size() && i < call_node["args"].size();
           ++i)
        if (params[i].value("arg", "") == name)
          return call_node["args"][i];
    }

    nlohmann::json out = node;
    for (auto it = out.begin(); it != out.end(); ++it)
      it.value() = substitute_call_arguments(it.value(), call_node);
    drop_direct_call_mark(out, node, *ast_json);
    return out;
  }

  if (node.is_array())
  {
    nlohmann::json out = nlohmann::json::array();
    for (const auto &elem : node)
      out.push_back(substitute_call_arguments(elem, call_node));
    return out;
  }

  return node;
}

// Recursively checks that every Name leaf in `node` satisfies `name_is_safe`
// -- used to decide whether a return expression built around a call (e.g.
// `np.transpose(a)`) is safe to substitute wholesale: substitute_call_arguments
// only ever rewrites a Name matching a parameter, so anything else it would
// leave untouched (a module alias, a literal) must resolve correctly in the
// caller's own scope for the substituted tree to mean the same thing there.
static bool expr_only_references_safe_names(
  const nlohmann::json &node,
  const std::function<bool(const std::string &)> &name_is_safe)
{
  if (node.is_object())
  {
    if (node.value("_type", "") == "Name" && node.contains("id"))
      return name_is_safe(node["id"].get<std::string>());
    for (auto it = node.begin(); it != node.end(); ++it)
      if (!expr_only_references_safe_names(it.value(), name_is_safe))
        return false;
    return true;
  }
  if (node.is_array())
  {
    for (const auto &elem : node)
      if (!expr_only_references_safe_names(elem, name_is_safe))
        return false;
  }
  return true;
}

// Resolves call_node to its callee's FunctionDef node, or an empty json when
// it isn't a plain `name(...)` call to a locally-defined function with a
// concrete parameter list. Split out of return_value_uses_call_argument to
// keep that function's own decision count down.
static nlohmann::json resolve_func_node_with_params(
  const nlohmann::json &call_node,
  const nlohmann::json &ast_body)
{
  if (
    !call_node.is_object() || call_node.value("_type", "") != "Call" ||
    !call_node.contains("func") ||
    call_node["func"].value("_type", "") != "Name")
    return nlohmann::json();

  const std::string func_name = call_node["func"]["id"].get<std::string>();
  const nlohmann::json func_node =
    json_utils::try_find_function(ast_body, func_name);
  if (
    func_node.empty() || !func_node.contains("args") ||
    !func_node["args"].contains("args") ||
    !func_node["args"]["args"].is_array())
    return nlohmann::json();

  return func_node;
}

static bool
is_parameter_name(const nlohmann::json &node, const nlohmann::json &params)
{
  if (node.value("_type", "") != "Name" || !node.contains("id"))
    return false;
  const std::string name = node["id"].get<std::string>();
  for (const auto &param : params)
    if (param.value("arg", "") == name)
      return true;
  return false;
}

// `return a * 2`: element-wise arithmetic over parameters and literals.
static bool is_parameter_arithmetic(
  const nlohmann::json &node,
  const nlohmann::json &params)
{
  if (node.value("_type", "") != "BinOp")
    return false;
  bool reads_param = false;
  for (const char *side : {"left", "right"})
  {
    const nlohmann::json &operand = node[side];
    const bool param = is_parameter_name(operand, params) ||
                       is_parameter_arithmetic(operand, params);
    if (!param && operand.value("_type", "") != "Constant")
      return false;
    reads_param = reads_param || param;
  }
  return reads_param;
}

bool python_converter::call_passes_numpy_array(
  const nlohmann::json &call_node) const
{
  for (const auto &arg : call_node.value("args", nlohmann::json::array()))
    if (
      is_numpy_array_constructor_expr(arg) ||
      (arg.value("_type", "") == "Name" &&
       numpy_array_symbols_.count(
         resolve_name_symbol_id(arg.value("id", ""))) != 0))
      return true;
  return false;
}

bool python_converter::return_value_uses_call_argument(
  const nlohmann::json &return_value,
  const nlohmann::json &call_node) const
{
  const nlohmann::json func_node =
    resolve_func_node_with_params(call_node, (*ast_json)["body"]);
  if (func_node.empty())
    return false;

  const nlohmann::json &params = func_node["args"]["args"];
  auto is_param_name = [&](const nlohmann::json &node) {
    return is_parameter_name(node, params);
  };

  if (
    is_param_name(return_value) ||
    (is_parameter_arithmetic(return_value, params) &&
     call_passes_numpy_array(call_node)))
    return true;

  if (
    return_value.value("_type", "") == "Subscript" &&
    return_value.contains("value") && is_param_name(return_value["value"]))
    return true;

  // return <call>(<param>, ...): e.g. `def transposed(a): return
  // np.transpose(a)`. Split out to keep this function's own decision count
  // down; see that method for why this shape is safe to substitute too.
  if (return_value.value("_type", "") == "Call")
    return return_call_only_references_params_or_modules(
      return_value, func_node["args"]["args"]);

  return false;
}

// True when `alias` is bound by a top-level `import ... as alias` (or a bare
// `import alias`) in the module's own body. imported_modules is a single
// flat, program-wide map -- it also holds aliases bound by an import nested
// inside some OTHER function's body (convert_module_imports hoists those
// into the same map), which are not actually in scope wherever a substituted
// return value ends up spliced into. Restricting to module-level imports
// matches the idiomatic `import numpy as np` at the top of the file, which
// is visible everywhere.
static bool is_module_level_import_alias(
  const nlohmann::json &ast_body,
  const std::string &alias)
{
  for (const auto &stmt : ast_body)
  {
    if (stmt.value("_type", "") != "Import" || !stmt.contains("names"))
      continue;
    for (const auto &name : stmt["names"])
    {
      // A plain `import math` (no `as`) carries "asname": null -- present,
      // not absent -- so name.value("asname", fallback) throws instead of
      // using the fallback (nlohmann::json::value() only substitutes a
      // default for a MISSING key, not a null one). Check is_string()
      // explicitly rather than relying on the default-value overload.
      const bool has_asname =
        name.contains("asname") && name["asname"].is_string();
      const std::string bound_name = has_asname
                                       ? name["asname"].get<std::string>()
                                       : name.value("name", std::string());
      if (bound_name == alias)
        return true;
    }
  }
  return false;
}

bool python_converter::return_call_only_references_params_or_modules(
  const nlohmann::json &return_value,
  const nlohmann::json &params) const
{
  // Safe to substitute under the same reasoning as the bare-param/subscript
  // cases in return_value_uses_call_argument as long as every Name the call
  // expression references is either a parameter (substituted) or an
  // imported module alias (left as-is, and resolved identically in the
  // caller's own scope).
  auto name_is_safe = [&](const std::string &name) {
    if (
      imported_modules.find(name) != imported_modules.end() &&
      is_module_level_import_alias((*ast_json)["body"], name))
      return true;
    for (const auto &param : params)
      if (param.value("arg", "") == name)
        return true;
    return false;
  };
  return expr_only_references_safe_names(return_value, name_is_safe);
}

/// Item assignment on an immutable container is a TypeError. A string that is
/// not intercepted here updates its char array with a whole string value, which
/// trips with2t::assert_consistency and aborts instead of reporting anything.
bool python_converter::reject_immutable_item_assignment(
  const exprt &container,
  codet &target_block)
{
  // A numpy string array parameter is a pointer to its fixed-width elements,
  // which is mutable, unlike the pointer to chars of a str.
  const typet &container_type = container.type();
  if (
    !container_type.is_array() &&
    numpy_param_as_array(container).type().is_array())
    return false;
  const char *kind = tuple_handler_->is_tuple_type(container_type) ? "tuple"
                     : type_utils::is_string_type(container_type)  ? "str"
                                                                   : nullptr;
  if (!kind)
    return false;

  exprt raise = get_exception_handler().gen_exception_raise(
    "TypeError",
    std::string("'") + kind + "' object does not support item assignment");
  codet throw_code("expression");
  throw_code.operands().push_back(raise);
  target_block.copy_to_operands(throw_code);
  return true;
}

void python_converter::reject_unsafe_numpy_view_target(
  const nlohmann::json &target)
{
  if (!target.is_object() || target.value("_type", "") != "Subscript")
    return;

  const std::string root_name = root_name_from_subscript(target);
  if (root_name.empty())
    return;

  const std::string root_id = resolve_name_symbol_id(root_name);
  if (root_id.empty())
    return;

  reject_unsafe_numpy_view_write_to(root_id);
}

// The actual write-safety check, taking an already-resolved root symbol id
// rather than a Subscript-shaped AST node: shared by
// reject_unsafe_numpy_view_target (a[i] = x) and
// try_handle_flat_index_assignment (a.flat[i] = x, whose receiver is
// resolved through a rewritten ravel Call node with no Subscript for
// root_name_from_subscript to walk).
void python_converter::reject_unsafe_numpy_view_write_to(
  const std::string &root_id)
{
  // A read-only pointer-backed view (the main-diagonal view) rejects a
  // direct write through it with NumPy's own diagnostic, independent of
  // the copy-divergence checks below: unlike those, this has nothing to
  // do with whether the view safely aliases its source (it does) -- a
  // source write is still observed by a live diagonal view exactly like a
  // writable one (diagonal_view_source_write_success), only writing
  // *through* the view itself is refused.
  {
    auto it = numpy_pointer_view_info_.find(root_id);
    if (
      numpy_readonly_arrays_.count(root_id) != 0 ||
      (it != numpy_pointer_view_info_.end() && it->second.readonly))
      throw std::runtime_error(
        "ValueError: assignment destination is read-only");
  }

  // A view symbol this PR's 1-D slice aliasing retyped to a pointer (see
  // list_access.cpp's handle_range_slice, which populates
  // numpy_pointer_view_info_ exactly for that case) genuinely aliases
  // its source's storage: writing through it, or through the source while
  // it is live, is sound pointer semantics, not the copy-divergence this
  // guard otherwise exists to reject. Checking membership in that map
  // (rather than just "is this symbol's type a pointer") avoids misreading
  // some other, unrelated pointer-typed symbol as one of these views.
  auto is_pointer_backed = [this](const std::string &id) {
    return numpy_pointer_view_info_.count(id) != 0;
  };

  if (numpy_view_copy_sources_.count(root_id) != 0)
  {
    if (is_pointer_backed(root_id))
      return;
    throw std::runtime_error(
      "TypeError: writing through a copied numpy view is not supported");
  }

  for (const auto &entry : numpy_view_copy_sources_)
    if (entry.second == root_id && !is_pointer_backed(entry.first))
      throw std::runtime_error(
        "TypeError: writing to a numpy array with a live copied view is not "
        "supported");
}

void python_converter::reject_numpy_view_slice_assignment(
  const nlohmann::json &target)
{
  const std::string root_name = root_name_from_subscript(target);
  if (root_name.empty())
    return;

  const std::string root_id = resolve_name_symbol_id(root_name);
  if (root_id.empty())
    return;

  if (
    numpy_pointer_view_info_.count(root_id) != 0 ||
    numpy_view_copy_sources_.count(root_id) != 0)
    throw std::runtime_error(
      "TypeError: slice assignment through a numpy view is not supported");
}

// An element read out of a view parameter, or into the temporary an operand
// is bound to, is a scalar, not a view.
bool python_converter::is_scalar_read_of_numpy_view_param(
  const exprt &lhs,
  const std::string &storage_id) const
{
  const bool operand_temporary =
    lhs.identifier().as_string().find("$numpy_view_tmp$") != std::string::npos;
  return (operand_temporary ||
          numpy_view_param_symbols_.count(storage_id) != 0) &&
         type_utils::is_number_type(scalar_probe_type(lhs.type()));
}

void python_converter::record_numpy_view_copy(
  const exprt &lhs,
  const nlohmann::json &rhs_node)
{
  if (!lhs.is_symbol())
    return;

  nlohmann::json view_node = rhs_node;
  if (!is_numpy_view_copy_expr(view_node))
  {
    if (rhs_node.value("_type", "") == "Call")
    {
      std::optional<nlohmann::json> ret_val =
        select_return_value_for_call(rhs_node);
      if (!ret_val || !return_value_uses_call_argument(*ret_val, rhs_node))
      {
        clear_numpy_view_copy(lhs);
        return;
      }
      view_node = substitute_call_arguments(*ret_val, rhs_node);
    }
  }

  if (!is_numpy_view_copy_expr(view_node))
  {
    clear_numpy_view_copy(lhs);
    return;
  }

  const std::string root_name = root_name_from_numpy_view_copy_expr(view_node);
  if (root_name.empty())
  {
    clear_numpy_view_copy(lhs);
    return;
  }

  const std::string source_id = resolve_name_symbol_id(root_name);
  if (source_id.empty())
  {
    clear_numpy_view_copy(lhs);
    return;
  }

  const std::string storage_id =
    resolve_numpy_array_storage_alias_id(source_id);

  if (
    is_scalar_read_of_numpy_view_param(lhs, storage_id) ||
    (numpy_array_symbols_.count(storage_id) == 0 &&
     numpy_param_shapes_.count(storage_id) == 0))
  {
    clear_numpy_view_copy(lhs);
    return;
  }

  const std::string lhs_id = lhs.identifier().as_string();
  if (
    auto pointer_view = numpy_pointer_view_info_.find(lhs_id);
    pointer_view != numpy_pointer_view_info_.end())
  {
    // The view builders decline a target that is already a view unless the
    // new view has the same layout and storage, so this statement's value is
    // a copy while the entry still describes the old view.
    if (!numpy_result_is_view_)
      reject_numpy_view_rebind();
    // A pointer view aliases its source through the pointer itself, so it is
    // not a copy to mirror writes into; the source is kept to detach it when
    // the source name is rebound.
    pointer_view->second.source_id = numpy_view_source_of(storage_id);
    record_numpy_view_layout(lhs_id, storage_id);
    numpy_view_copy_sources_.erase(lhs_id);
    numpy_array_symbols_.insert(lhs_id);
    return;
  }

  numpy_view_copy_sources_[lhs_id] = storage_id;
  numpy_array_symbols_.insert(lhs_id);
}

// A view of a view is detached together with its parent, so it records the
// storage the parent views.
std::string
python_converter::numpy_view_source_of(const std::string &storage_id) const
{
  const auto parent = numpy_pointer_view_info_.find(storage_id);
  return parent != numpy_pointer_view_info_.end() &&
             !parent->second.source_id.empty()
           ? parent->second.source_id
           : storage_id;
}

symbolt *
python_converter::resolve_numpy_array_storage_alias(symbolt *symbol) const
{
  if (!symbol)
    return symbol;

  symbolt *storage = symbol_table_.find_symbol(
    resolve_numpy_array_storage_alias_id(symbol->id.as_string()));
  return storage ? storage : symbol;
}

std::string python_converter::resolve_numpy_array_storage_alias_id(
  const std::string &symbol_id) const
{
  std::string storage_id = symbol_id;
  std::set<std::string> seen_aliases;
  auto alias_it = numpy_array_storage_aliases_.find(storage_id);
  while (alias_it != numpy_array_storage_aliases_.end() &&
         seen_aliases.insert(alias_it->first).second)
  {
    storage_id = alias_it->second;
    alias_it = numpy_array_storage_aliases_.find(storage_id);
  }
  return storage_id;
}

void python_converter::clear_numpy_view_copy(const exprt &lhs)
{
  if (!lhs.is_symbol())
    return;
  // Every call site here means lhs is being rebound away from view-copy
  // tracking; a stale pointer-backed view entry (ADR-NP-003 etapa 2, set by
  // list_access.cpp's try_build_1d_pointer_view) must not survive that
  // rebind either, or len()/.shape/.ndim/write guards could misread a
  // reused symbol id against the old view's tracked length.
  const std::string lhs_id = lhs.identifier().as_string();
  numpy_view_copy_sources_.erase(lhs_id);
  numpy_pointer_view_info_.erase(lhs_id);
}

std::vector<std::string>
python_converter::numpy_views_of(const std::string &rebound_id) const
{
  std::vector<std::string> view_ids;
  for (const auto &entry : numpy_view_copy_sources_)
    if (entry.second == rebound_id)
      view_ids.push_back(entry.first);
  const std::string rebound_storage_id =
    resolve_numpy_array_storage_alias_id(rebound_id);
  for (const auto &entry : numpy_pointer_view_info_)
  {
    const std::string view_source_id =
      resolve_numpy_array_storage_alias_id(entry.second.source_id);
    const bool other_source = std::any_of(
      entry.second.other_sources.begin(),
      entry.second.other_sources.end(),
      [&](const std::string &other) {
        return same_numpy_storage_id(
          resolve_numpy_array_storage_alias_id(other), rebound_storage_id);
      });
    if (
      (other_source ||
       same_numpy_storage_id(view_source_id, rebound_storage_id)) &&
      !is_local_to_other_function(entry.first, current_func_name_))
      view_ids.push_back(entry.first);
  }
  std::sort(view_ids.begin(), view_ids.end());
  view_ids.erase(std::unique(view_ids.begin(), view_ids.end()), view_ids.end());
  return view_ids;
}

// The names that read `rebound_id`'s storage through `b = a`, in this
// function.
std::vector<std::string>
python_converter::numpy_storage_aliases_of(const std::string &rebound_id) const
{
  std::vector<std::string> aliases;
  for (const auto &[alias, storage] : numpy_array_storage_aliases_)
    if (
      alias != rebound_id &&
      resolve_numpy_array_storage_alias_id(alias) == rebound_id &&
      !is_local_to_other_function(alias, current_func_name_))
      aliases.push_back(alias);
  std::sort(aliases.begin(), aliases.end());
  return aliases;
}

void python_converter::detach_numpy_pointer_view(
  const std::string &view_id,
  const locationt &location,
  codet &target_block)
{
  const auto info_it = numpy_pointer_view_info_.find(view_id);
  symbolt *view_symbol = symbol_table_.find_symbol(view_id);
  if (info_it == numpy_pointer_view_info_.end() || !view_symbol)
    return;

  // The view's own DECL was already emitted with pointer_typet at its
  // creation point; retyping the symbol table entry now would desync it
  // from that DECL. Keep the declared type and just repoint the pointer
  // *value* at a fresh, independent snapshot instead.
  info_it->second.source_id =
    info_it->second.is_symbolic()
      ? snapshot_symbolic_numpy_view(
          symbol_expr(*view_symbol), info_it->second, location, target_block)
      : snapshot_constant_numpy_view(
          *view_symbol, info_it->second, location, target_block);

  // The view no longer aliases the rebound storage; drop the source link so
  // a later write to the (new) rebound array is not held responsible for a
  // view it can no longer affect.
  numpy_view_copy_sources_.erase(view_id);
}

// What a constant-shape view reads, as a shape and per-axis element strides
// over a scalar pointer (a contiguous N-D view points at rows of its source).
static void constant_view_layout(
  const std::vector<std::size_t> &view_shape,
  std::size_t length,
  const std::vector<long long> &view_strides,
  long long stride,
  std::vector<long long> &shape,
  std::vector<long long> &strides)
{
  shape.assign(view_shape.begin(), view_shape.end());
  if (shape.empty())
    shape = {static_cast<long long>(length)};
  strides = view_strides;
  if (!strides.empty())
    return;
  strides.assign(shape.size(), 1);
  if (shape.size() == 1)
    strides[0] = stride;
  else
    for (std::size_t axis = shape.size() - 1; axis-- > 0;)
      strides[axis] = strides[axis + 1] * shape[axis + 1];
}

std::string python_converter::snapshot_constant_numpy_view(
  const symbolt &view_symbol,
  numpy_scalar_pointer_view_infot &info,
  const locationt &location,
  codet &target_block)
{
  const namespacet ns(symbol_table_);
  const exprt old_ptr = symbol_expr(view_symbol);
  const typet elem_type = ns.follow(view_symbol.get_type()).subtype();
  typet scalar_type = elem_type;
  while (scalar_type.is_array())
    scalar_type = ns.follow(to_array_type(scalar_type).subtype());
  std::vector<long long> shape;
  std::vector<long long> strides;
  constant_view_layout(
    info.shape, info.length, info.strides, info.stride, shape, strides);
  std::size_t count = 1;
  for (long long dim : shape)
    count *= static_cast<std::size_t>(dim);
  const exprt scalar_base =
    elem_type.is_array()
      ? python_expr::build_typecast(old_ptr, pointer_typet(scalar_type))
      : old_ptr;

  array_typet snapshot_type(scalar_type, from_integer(count, size_type()));
  symbolt &snapshot =
    create_tmp_symbol(location, "$view_snapshot$", snapshot_type, exprt());
  code_declt snap_decl(symbol_expr(snapshot));
  snap_decl.location() = location;
  target_block.copy_to_operands(snap_decl);

  // Copy what the view currently sees (still the pre-rebind source
  // storage at this point in program order) into a densely packed
  // snapshot. A negative stride's product is unsigned size_type()'s
  // two's-complement bit pattern, which the pointer add treats as a
  // backward offset (view_strided_reverse_rebind_source_edge).
  std::vector<long long> index(shape.size(), 0);
  for (std::size_t i = 0; i < count; ++i)
  {
    long long delta = 0;
    for (std::size_t axis = 0; axis < index.size(); ++axis)
      delta += index[axis] * strides[axis];
    exprt src = python_expr::build_index(
      scalar_base, from_integer(delta, size_type()), scalar_type);
    exprt dst = python_expr::build_index(
      symbol_expr(snapshot), from_integer(i, size_type()), scalar_type);
    code_assignt elem_assign(dst, src);
    elem_assign.location() = location;
    target_block.copy_to_operands(elem_assign);
    for (std::size_t axis = index.size(); axis-- > 0;)
    {
      if (++index[axis] < shape[axis])
        break;
      index[axis] = 0;
    }
  }

  // Address-of the snapshot symbol directly rather than
  // build_index(snapshot, 0, ...): a zero-length view (e.g. a[3:3])
  // makes that index2tc an out-of-bounds subscript on an empty array.
  exprt new_ptr = python_expr::build_typecast(
    python_expr::build_address_of(symbol_expr(snapshot)), old_ptr.type());
  code_assignt repoint(old_ptr, new_ptr);
  repoint.location() = location;
  target_block.copy_to_operands(repoint);

  // The detached view's storage is a fresh, densely-packed snapshot, so it
  // is unit-stride (row-major for an N-D view) from here; length and
  // read-only-ness (a diagonal view) are unchanged by detaching.
  if (!info.strides.empty())
  {
    for (std::size_t axis = shape.size(); axis-- > 0;)
      info.strides[axis] =
        axis + 1 == shape.size() ? 1 : info.strides[axis + 1] * shape[axis + 1];
    info.stride = info.strides.front();
  }
  else
    info.stride = 1;
  return snapshot.id.as_string();
}

void python_converter::emit_strided_copy(
  codet &block,
  const exprt &dst,
  const exprt &src,
  const exprt &offset,
  const std::vector<strided_copy_axis> &axes,
  const locationt &location)
{
  const typet ll_type = signedbv_typet(64);

  std::vector<exprt> index;
  for (std::size_t axis = 0; axis < axes.size(); ++axis)
  {
    symbolt &idx =
      create_tmp_symbol(location, "$strided_copy_i$", ll_type, exprt());
    code_declt idx_decl(symbol_expr(idx));
    idx_decl.location() = location;
    block.copy_to_operands(idx_decl);
    index.push_back(symbol_expr(idx));
  }

  // The pointer add treats the two's-complement bit pattern of a negative
  // product as a backward offset, as in the constant-stride snapshot.
  exprt source_position = python_expr::build_typecast(offset, ll_type);
  for (std::size_t axis = 0; axis < axes.size(); ++axis)
    source_position = python_expr::build_add(
      source_position,
      python_expr::build_mul(index[axis], axes[axis].stride, ll_type),
      ll_type);
  // The destination is one flat array filled in row-major order: nested
  // variable-length arrays are not supported downstream.
  const typet elem_type = to_array_type(ns.follow(dst.type())).subtype();
  exprt target_position = from_integer(0, ll_type);
  for (std::size_t axis = 0; axis < axes.size(); ++axis)
    target_position = python_expr::build_add(
      python_expr::build_mul(target_position, axes[axis].extent, ll_type),
      index[axis],
      ll_type);
  const exprt target = python_expr::build_index(
    dst, python_expr::build_typecast(target_position, size_type()), elem_type);
  code_assignt copy(
    target,
    python_expr::build_index(
      src,
      python_expr::build_typecast(source_position, size_type()),
      elem_type));
  copy.location() = location;

  std::function<codet(std::size_t)> loops = [&](std::size_t axis) -> codet {
    code_blockt scope;
    scope.copy_to_operands(code_assignt(index[axis], from_integer(0, ll_type)));
    code_blockt body;
    if (axis + 1 == axes.size())
      body.copy_to_operands(copy);
    else
      body.copy_to_operands(loops(axis + 1));
    body.copy_to_operands(code_assignt(
      index[axis],
      python_expr::build_add(index[axis], from_integer(1, ll_type), ll_type)));
    codet loop;
    loop.set_statement("while");
    loop.copy_to_operands(
      python_expr::build_less_than(index[axis], axes[axis].extent), body);
    loop.location() = location;
    scope.copy_to_operands(loop);
    return scope;
  };
  block.copy_to_operands(loops(0));
}

std::string python_converter::snapshot_symbolic_numpy_view(
  const exprt &old_ptr,
  numpy_scalar_pointer_view_infot &info,
  const locationt &location,
  codet &target_block)
{
  const typet ll_type = signedbv_typet(64);
  const std::size_t rank = info.shape.empty() ? 1 : info.shape.size();

  std::vector<strided_copy_axis> axes;
  exprt count = from_integer(1, ll_type);
  for (std::size_t axis = 0; axis < rank; ++axis)
  {
    axes.push_back(
      {numpy_view_extent(info, axis), numpy_view_stride(info, axis)});
    count = python_expr::build_mul(count, axes.back().extent, ll_type);
  }
  symbolt &count_temp =
    create_tmp_symbol(location, "$view_snapshot_count$", ll_type, exprt());
  code_declt count_decl(symbol_expr(count_temp));
  count_decl.location() = location;
  target_block.copy_to_operands(count_decl);
  code_assignt count_init(symbol_expr(count_temp), count);
  count_init.location() = location;
  target_block.copy_to_operands(count_init);
  const array_typet snapshot_type(
    old_ptr.type().subtype(),
    python_expr::build_typecast(symbol_expr(count_temp), size_type()));

  symbolt &snapshot =
    create_tmp_symbol(location, "$view_snapshot$", snapshot_type, exprt());
  code_declt snap_decl(symbol_expr(snapshot));
  snap_decl.location() = location;
  target_block.copy_to_operands(snap_decl);
  emit_strided_copy(
    target_block,
    symbol_expr(snapshot),
    old_ptr,
    from_integer(0, size_type()),
    axes,
    location);

  const exprt new_ptr = python_expr::build_typecast(
    python_expr::build_address_of(symbol_expr(snapshot)), old_ptr.type());
  code_assignt repoint(old_ptr, new_ptr);
  repoint.location() = location;
  target_block.copy_to_operands(repoint);

  // The snapshot is densely packed row-major: every stride is the product of
  // the extents after it. Assign the existing stride temporaries in place so
  // reads that already captured them keep reading valid values.
  info.strides.assign(rank, 1);
  info.stride_symbols.assign(rank, std::string());
  exprt running = from_integer(1, ll_type);
  bool running_is_constant = true;
  long long running_constant = 1;
  for (std::size_t axis = rank; axis-- > 0;)
  {
    if (running_is_constant)
    {
      info.strides[axis] = running_constant;
    }
    else
    {
      symbolt &stride_temp =
        create_tmp_symbol(location, "$view_snapshot_stride$", ll_type, exprt());
      code_declt stride_decl(symbol_expr(stride_temp));
      stride_decl.location() = location;
      target_block.copy_to_operands(stride_decl);
      code_assignt stride_init(symbol_expr(stride_temp), running);
      stride_init.location() = location;
      target_block.copy_to_operands(stride_init);
      info.stride_symbols[axis] = stride_temp.id.as_string();
    }
    const exprt extent = numpy_view_extent(info, axis);
    if (axis < info.shape_symbols.size() && !info.shape_symbols[axis].empty())
      running_is_constant = false;
    else
      running_constant *= static_cast<long long>(info.shape[axis]);
    running = python_expr::build_mul(running, extent, ll_type);
  }
  info.stride = info.strides.empty() ? 1 : info.strides.front();
  return snapshot.id.as_string();
}

bool python_converter::preserve_conditional_numpy_alias_shape(
  const std::string &lhs_id,
  const std::string &rhs_id,
  bool unconditional_assignment)
{
  if (unconditional_assignment)
    return false;

  if (
    numpy_ambiguous_shape_symbols_.count(rhs_id) != 0 ||
    numpy_param_shapes_.count(rhs_id) != 0)
    numpy_ambiguous_shape_symbols_.insert(lhs_id);
  else
    numpy_ambiguous_shape_symbols_.erase(lhs_id);
  numpy_param_shapes_.erase(lhs_id);
  return true;
}

void python_converter::copy_numpy_alias_shape_state(
  const std::string &lhs_id,
  const std::string &rhs_id)
{
  if (numpy_ambiguous_shape_symbols_.count(rhs_id) != 0)
    numpy_ambiguous_shape_symbols_.insert(lhs_id);
  else
    numpy_ambiguous_shape_symbols_.erase(lhs_id);

  if (
    auto rhs_shape = numpy_param_shapes_.find(rhs_id);
    rhs_shape != numpy_param_shapes_.end())
    numpy_param_shapes_[lhs_id] = rhs_shape->second;
  else
    numpy_param_shapes_.erase(lhs_id);
}

void python_converter::reject_conditional_numpy_alias_rebind(
  const exprt &lhs,
  const nlohmann::json &ast_node) const
{
  if (
    block_nesting_ == function_body_depth_ + 1 || !lhs.is_symbol() ||
    !ast_node.contains("value") || !ast_node["value"].is_object())
    return;

  const nlohmann::json &rhs_node = ast_node["value"];
  if (rhs_node.value("_type", "") != "Name" || !rhs_node.contains("id"))
    return;

  const std::string rhs_id =
    resolve_name_symbol_id(rhs_node["id"].get<std::string>());
  if (numpy_array_symbols_.count(rhs_id) != 0)
    throw std::runtime_error(
      "TypeError: numpy array shape is ambiguous across control-flow "
      "branches");
}

bool python_converter::update_numpy_array_binding_from_name(
  const exprt &lhs,
  const std::string &lhs_id,
  const nlohmann::json &rhs_node,
  bool unconditional_assignment)
{
  if (rhs_node.value("_type", "") != "Name" || !rhs_node.contains("id"))
    return false;

  const std::string rhs_id =
    resolve_name_symbol_id(rhs_node["id"].get<std::string>());
  if (rhs_id == lhs_id)
    return true;

  if (rhs_node.value("_numpy_copy_method", false))
  {
    clear_numpy_array_storage_aliases_for(lhs_id);
    clear_numpy_view_copy(lhs);
    numpy_array_symbols_.insert(lhs_id);
    if (
      preserve_conditional_numpy_alias_shape(
        lhs_id, rhs_id, unconditional_assignment))
      return true;
    copy_numpy_alias_shape_state(lhs_id, rhs_id);
    return true;
  }

  auto view_it = numpy_view_copy_sources_.find(rhs_id);
  if (view_it != numpy_view_copy_sources_.end())
  {
    clear_numpy_array_storage_aliases_for(lhs_id);
    numpy_param_shapes_.erase(lhs_id);
    if (!unconditional_assignment)
      numpy_ambiguous_shape_symbols_.insert(lhs_id);
    else
      numpy_ambiguous_shape_symbols_.erase(lhs_id);
    numpy_view_copy_sources_[lhs_id] = view_it->second;
    numpy_array_symbols_.insert(lhs_id);
    return true;
  }

  if (bind_numpy_pointer_view_alias(lhs, lhs_id, rhs_id))
    return true;
  if (numpy_array_symbols_.count(rhs_id) == 0)
    return false;

  clear_numpy_view_copy(lhs);
  numpy_array_symbols_.insert(lhs_id);
  bind_numpy_array_storage_alias(lhs_id, rhs_id);
  if (
    preserve_conditional_numpy_alias_shape(
      lhs_id, rhs_id, unconditional_assignment))
    return true;
  copy_numpy_alias_shape_state(lhs_id, rhs_id);
  return true;
}

// True when the RHS registered `lhs_id` as a view of its own; otherwise a
// pointer-view entry left from an earlier binding is dropped.
bool python_converter::keep_numpy_result_view(const std::string &lhs_id)
{
  if (numpy_pointer_view_info_.count(lhs_id) == 0)
    return false;
  numpy_array_symbols_.insert(lhs_id);
  // A numpy call that is not view-shaped (np.copy of a view with run-time
  // extents) registered its own result as a view.
  if (numpy_result_is_view_)
    return true;
  // rhs_node isn't a view-copy expression, so the entry is stale from an
  // earlier statement's binding (its DECL already committed pointer_typet,
  // so the assignment itself still goes through array-to-pointer decay).
  // Drop it so a fresh shape gets registered for the rebound symbol;
  // otherwise len()/shape on it keeps reporting the old view's length.
  numpy_pointer_view_info_.erase(lhs_id);
  numpy_view_copy_sources_.erase(lhs_id);
  return false;
}

// A view of a read-only array is read-only: anything indexed out of a
// broadcast_to() result, or a view of a name already bound to one.
bool python_converter::is_readonly_numpy_view_expr(
  const nlohmann::json &node) const
{
  const nlohmann::json *root = &node;
  while (root->is_object() && root->value("_type", "") == "Subscript" &&
         root->contains("value"))
    root = &(*root)["value"];
  if (
    root->is_object() && root->value("_type", "") == "Call" &&
    (*root)["func"].is_object() &&
    (*root)["func"].value("attr", "") == "broadcast_to")
    return true;

  if (numpy_result_is_fresh_copy_ || !is_numpy_view_copy_expr(node))
    return false;
  const std::string source_id =
    resolve_name_symbol_id(root_name_from_numpy_view_copy_expr(node));
  return numpy_readonly_arrays_.count(source_id) != 0;
}

void python_converter::update_numpy_array_binding(
  const exprt &lhs,
  const nlohmann::json &rhs_node)
{
  if (!lhs.is_symbol())
    return;

  const std::string lhs_id = lhs.identifier().as_string();
  if (is_readonly_numpy_view_expr(rhs_node))
    numpy_readonly_arrays_.insert(lhs_id);
  else
    numpy_readonly_arrays_.erase(lhs_id);
  const bool unconditional_assignment =
    block_nesting_ == function_body_depth_ + 1;
  if (
    update_numpy_array_binding_from_name(
      lhs, lhs_id, rhs_node, unconditional_assignment))
    return;

  clear_numpy_array_storage_aliases_for(lhs_id);
  const auto shape_before = numpy_param_shape(lhs_id);
  numpy_param_shapes_.erase(lhs_id);
  if (unconditional_assignment)
    numpy_ambiguous_shape_symbols_.erase(lhs_id);

  if (record_numpy_view_copy_from_returned_argument(lhs, lhs_id, rhs_node))
    return;

  if (numpy_result_is_fresh_copy_ && is_numpy_view_copy_expr(rhs_node))
  {
    // Lowered to an independent copy (e.g. ravel of a non-contiguous view):
    // nothing aliases it, so writes through it are plain writes.
    clear_numpy_view_copy(lhs);
    numpy_array_symbols_.insert(lhs_id);
    return;
  }

  if (
    numpy_pointer_view_info_.count(lhs_id) == 0 &&
    (is_numpy_transpose_view_call_node(rhs_node) ||
     is_numpy_shape_only_view_call_node(rhs_node)))
    clear_numpy_view_copy(lhs);

  if (is_numpy_view_copy_expr(rhs_node))
  {
    record_numpy_view_copy(lhs, rhs_node);
    return;
  }

  if (keep_numpy_result_view(lhs_id))
    return;

  if (unconditional_assignment || numpy_view_copy_sources_.count(lhs_id) == 0)
    clear_numpy_view_copy(lhs);

  record_numpy_constructor_binding(
    lhs, lhs_id, rhs_node, unconditional_assignment);
  keep_numpy_shape_across_paths(
    lhs_id, rhs_node, unconditional_assignment, shape_before);
}

// A shape the name already has on the other path is not ambiguous.
void python_converter::keep_numpy_shape_across_paths(
  const std::string &lhs_id,
  const nlohmann::json &rhs_node,
  bool unconditional_assignment,
  const std::optional<std::vector<std::size_t>> &shape_before)
{
  if (
    !unconditional_assignment && shape_before &&
    shape_before == get_numpy_constructor_shape(rhs_node))
  {
    numpy_ambiguous_shape_symbols_.erase(lhs_id);
    numpy_param_shapes_[lhs_id] = *shape_before;
  }
}

void python_converter::record_numpy_constructor_binding(
  const exprt &lhs,
  const std::string &lhs_id,
  const nlohmann::json &rhs_node,
  bool unconditional_assignment)
{
  // `y = identity(x)`: a call to a locally-defined function returning a numpy
  // array used to fall through to the erase below -- registering `y`'s type
  // correctly as an array (Commit 4's own array-return fix) but leaving it
  // untracked for method-form dispatch, so `y.tolist()`/`y.sum()` misread as
  // a call to an undefined function named "tolist"/"sum".
  if (
    is_numpy_array_constructor_expr(rhs_node) ||
    is_array_returning_call_expr(rhs_node, lhs) ||
    is_numpy_arithmetic_result(rhs_node, lhs))
  {
    numpy_array_symbols_.insert(lhs_id);
    if (unconditional_assignment)
    {
      if (
        std::optional<std::vector<std::size_t>> shape =
          get_numpy_constructor_shape(rhs_node))
        numpy_param_shapes_[lhs_id] = *shape;
      else
        numpy_param_shapes_.erase(lhs_id);
    }
    else
    {
      if (get_numpy_constructor_shape(rhs_node))
        numpy_ambiguous_shape_symbols_.insert(lhs_id);
      numpy_param_shapes_.erase(lhs_id);
    }
  }
  else
  {
    numpy_array_symbols_.erase(lhs_id);
    numpy_param_shapes_.erase(lhs_id);
  }
}

// `b = a * 2.0`: element-wise arithmetic yields a numeric array, which takes
// the ndarray methods (`b.sum()`) as a constructor's result does.
bool python_converter::is_numpy_arithmetic_result(
  const nlohmann::json &rhs_node,
  const exprt &lhs) const
{
  const typet &lhs_type = ns.follow(lhs.type());
  typet leaf = lhs_type;
  while (leaf.is_array())
    leaf = ns.follow(leaf.subtype());
  const type2tc leaf_kind = scalar_probe_type(leaf);
  return rhs_node.value("_type", "") == "BinOp" && lhs_type.is_array() &&
         !type_handler_.is_string_type(lhs_type) &&
         !type_utils::is_bytes_array(lhs_type) &&
         (is_bv_type(leaf_kind) || is_floatbv_type(leaf_kind));
}

bool python_converter::is_array_returning_call_expr(
  const nlohmann::json &rhs_node,
  const exprt &lhs) const
{
  // A Python str is also represented as a (char) array, so array-ness alone
  // is not numpy-ness: `def greet(): return "hi"` must not register `s` in
  // numpy_array_symbols_, or `s.tolist()` would misdispatch to the ndarray
  // method model instead of failing as the string method it isn't.
  const typet &lhs_type = ns.follow(lhs.type());
  return rhs_node.value("_type", "") == "Call" && lhs_type.is_array() &&
         !type_handler_.is_string_type(lhs_type);
}

bool python_converter::record_numpy_view_copy_from_returned_argument(
  const exprt &lhs,
  const std::string &lhs_id,
  const nlohmann::json &rhs_node)
{
  if (rhs_node.value("_type", "") != "Call")
    return false;

  std::optional<nlohmann::json> ret_val =
    select_return_value_for_call(rhs_node);
  if (!ret_val || !return_value_uses_call_argument(*ret_val, rhs_node))
    return false;

  nlohmann::json substituted = substitute_call_arguments(*ret_val, rhs_node);
  if (!is_numpy_view_copy_expr(substituted))
    return false;

  record_numpy_view_copy(lhs, substituted);
  return numpy_view_copy_sources_.count(lhs_id) != 0;
}

void python_converter::clear_numpy_array_storage_aliases_for(
  const std::string &symbol_id)
{
  numpy_array_storage_aliases_.erase(symbol_id);
  for (auto it = numpy_array_storage_aliases_.begin();
       it != numpy_array_storage_aliases_.end();)
  {
    if (it->second == symbol_id)
      it = numpy_array_storage_aliases_.erase(it);
    else
      ++it;
  }
}

void python_converter::bind_numpy_array_storage_alias(
  const std::string &lhs_id,
  const std::string &rhs_id)
{
  numpy_array_storage_aliases_[lhs_id] =
    resolve_numpy_array_storage_alias_id(rhs_id);
}

static std::optional<std::string>
nested_subscript_root_name(const nlohmann::json &node)
{
  if (
    !node.is_object() || node.value("_type", "") != "Subscript" ||
    !node.contains("value") || !node["value"].is_object())
    return std::nullopt;

  const nlohmann::json &inner = node["value"];
  if (
    inner.value("_type", "") != "Subscript" || !inner.contains("value") ||
    !inner["value"].is_object() || inner["value"].value("_type", "") != "Name")
    return std::nullopt;

  if (
    !is_literal_int_node(inner["slice"]) || !is_literal_int_node(node["slice"]))
    return std::nullopt;
  return inner["value"].value("id", "");
}

static std::size_t fixed_array_depth(const typet &type, const namespacet &ns)
{
  std::size_t depth = 0;
  typet current = ns.follow(type);
  if (current.is_pointer())
    current = ns.follow(current.subtype());
  while (current.is_array())
  {
    ++depth;
    current = ns.follow(to_array_type(current).subtype());
  }
  return depth;
}

bool python_converter::should_rebuild_cached_numpy_row_subscript_rhs(
  const nlohmann::json &rhs_node) const
{
  if (
    !has_cached_any_subscript_rhs_ ||
    rhs_node.value("_type", "") != "Subscript")
    return false;

  if (
    std::optional<std::string> root_name = nested_subscript_root_name(rhs_node))
  {
    const std::string source_id = resolve_name_symbol_id(*root_name);
    const symbolt *source = symbol_table_.find_symbol(source_id);
    return source && numpy_array_symbols_.count(source_id) != 0 &&
           fixed_array_depth(source->get_type(), ns) > 2;
  }

  if (
    !rhs_node.contains("value") ||
    rhs_node["value"].value("_type", "") != "Name" ||
    !rhs_node.contains("slice"))
    return false;

  // Row view: a[i]. Column view: a[:, j]. Both hit
  // resolve_any_subscript_array_type's type-inference probe (current_lhs
  // unset there) before the real assignment ever runs, so the cached probe
  // result -- an array-typed copy, not the pointer view this rebuild
  // forces -- must not be reused for either shape.
  const nlohmann::json &slice = rhs_node["slice"];
  if (!is_literal_int_node(slice) && !is_column_select_slice_node(slice))
    return false;

  const std::string source_id =
    resolve_name_symbol_id(rhs_node["value"]["id"].get<std::string>());
  return is_tracked_2d_numpy_array_symbol(source_id);
}

bool python_converter::is_tracked_2d_numpy_array_symbol(
  const std::string &source_id) const
{
  if (source_id.empty() || numpy_array_symbols_.count(source_id) == 0)
    return false;

  const symbolt *source = symbol_table_.find_symbol(source_id);
  if (!source)
    return false;

  const namespacet ns(symbol_table_);
  typet source_type = ns.follow(source->get_type());
  if (!source_type.is_array())
    return false;
  source_type = ns.follow(to_array_type(source_type).subtype());
  if (!source_type.is_array())
    return false;
  source_type = ns.follow(to_array_type(source_type).subtype());
  return !source_type.is_array();
}

std::string python_converter::infer_type_from_any_annotation(
  const nlohmann::json &ast_node,
  const std::string &lhs_type)
{
  if (ast_node["value"].is_null() || ast_node["value"]["_type"] != "Call")
    return lhs_type;

  const auto &func_node = ast_node["value"]["func"];
  std::string func_name;

  if (func_node["_type"] == "Name")
    func_name = func_node["id"].get<std::string>();
  else if (func_node["_type"] == "Attribute")
    func_name = func_node["attr"].get<std::string>();

  if (func_name.empty())
    return lhs_type;

  symbol_id func_sid(current_python_file, "", func_name);
  symbolt *func_symbol = symbol_table_.find_symbol(func_sid.to_string());

  // For method calls (e.g., b.f()), the method symbol is stored under the
  // class scope (py:file@C@ClassName@F@method), not the top-level scope.
  // Look up the object's class and retry the symbol lookup.
  if (
    !func_symbol && func_node["_type"] == "Attribute" &&
    func_node["value"].contains("id"))
  {
    const std::string obj_name = func_node["value"]["id"].get<std::string>();
    symbol_id obj_sid = create_symbol_id();
    obj_sid.set_object(obj_name);
    const symbolt *obj_sym = symbol_table_.find_symbol(obj_sid.to_string());
    if (obj_sym)
    {
      typet obj_type = ns.follow(obj_sym->get_type());
      const std::string class_name = class_name_of(obj_type);
      if (!class_name.empty())
      {
        symbol_id method_sid(current_python_file, class_name, func_name);
        func_symbol = symbol_table_.find_symbol(method_sid.to_string());
      }
    }
  }

  if (func_symbol && is_code_type(migrate_symbol_type(*func_symbol)))
  {
    const code_typet &func_type = to_code_type(func_symbol->get_type());
    const typet &ret_type = func_type.return_type();

    if (lhs_type == "Any")
    {
      // For Any-annotated variables, always use the function's return type.
      current_element_type = ret_type;
      return ""; // Clear to avoid further "Any" processing
    }

    // If the callee's real return type is tagged, adopt it straight from
    // the symbol table rather than relying on the (skipped, see below)
    // probe build of this same call.
    if (
      ast_node.value("_inferred_annotation", false) &&
      type_handler_.is_tagged_scalar_type(ret_type))
    {
      current_element_type = ret_type;
      return lhs_type;
    }

    // Python type annotations are hints only and do not enforce runtime types.
    // When a function explicitly returns str (char*) but the variable is
    // annotated with a scalar type (e.g. y: int = f() where f() -> str),
    // use the actual return type so comparisons like y == "x" work correctly.
    bool ret_is_charptr =
      ret_type.is_pointer() && type_utils::is_char_storage(ret_type.subtype());
    bool lhs_is_scalar =
      !current_element_type.is_pointer() && !current_element_type.is_array() &&
      !current_element_type.is_struct() && !current_element_type.id().empty();
    if (ret_is_charptr && lhs_is_scalar)
    {
      current_element_type = ret_type;
      return "";
    }
  }

  return lhs_type;
}

bool python_converter::is_numpy_param_slice(
  const nlohmann::json &subscript) const
{
  if (
    !subscript.contains("value") || !subscript["value"].is_object() ||
    subscript["value"].value("_type", "") != "Name" ||
    !subscript.contains("slice") || !subscript["slice"].is_object())
    return false;

  const nlohmann::json &slice = subscript["slice"];
  const bool has_slice_axis =
    slice.value("_type", "") == "Slice" ||
    (slice.value("_type", "") == "Tuple" && slice.contains("elts") &&
     std::any_of(
       slice["elts"].begin(), slice["elts"].end(), [](const auto &axis) {
         return axis.value("_type", "") == "Slice";
       }));
  const std::string id =
    resolve_name_symbol_id(subscript["value"].value("id", ""));
  return has_slice_axis && (numpy_param_shapes_.count(id) != 0 ||
                            numpy_pointer_view_info_.count(id) != 0);
}

typet python_converter::resolve_any_subscript_array_type(
  const nlohmann::json &ast_node,
  const typet &current_type)
{
  if (
    !python_expr::is_void_pointer(current_type) ||
    ast_node["value"].is_null() ||
    ast_node["value"].value("_type", std::string()) != "Subscript")
    return current_type;

  // A slice with run-time bounds, or any slice of a numpy parameter, is
  // lowered to a view of the source by the real conversion; probing it here
  // would emit a copy no one uses.
  if (
    has_runtime_slice_axis(ast_node["value"]) ||
    is_numpy_param_slice(ast_node["value"]))
    return current_type;

  // Evaluate the actual subscript result before deciding anything: a fully
  // scalar access (`a[0, 0, 1]`) or an out-of-range/rank-mismatched index
  // must fall through unchanged (resp. propagate its own real error) rather
  // than be pre-empted by the 3-D source check below, which only applies
  // once we know the result itself is an array.
  // Each probe converts into a block of its own, so a call in the subscript,
  // as in `x.popitem()[0]`, runs once: what the subscript probe emits is kept
  // only when it is reused as the RHS below (#9743).
  code_blockt subscript_block;
  exprt subscript_probe =
    convert_into_block(ast_node["value"], subscript_block);
  if (contains_cpp_throw(subscript_probe))
    return current_type;

  const typet probed_type = ns.follow(subscript_probe.type());
  if (!probed_type.is_array())
    return current_type;

  const nlohmann::json &source_node = ast_node["value"]["value"];
  if (
    std::optional<std::string> root_name =
      nested_subscript_root_name(ast_node["value"]))
  {
    const std::string root_id = resolve_name_symbol_id(*root_name);
    const symbolt *root_symbol = symbol_table_.find_symbol(root_id);
    const auto root_view = numpy_pointer_view_info_.find(root_id);
    // A contiguous N-D view's subscript is itself a view of its storage.
    const bool root_is_nd_view = root_view != numpy_pointer_view_info_.end() &&
                                 root_view->second.shape.size() >= 2;
    if (
      root_symbol && numpy_array_symbols_.count(root_id) != 0 &&
      (fixed_array_depth(root_symbol->get_type(), ns) > 2 || root_is_nd_view))
    {
      any_subscript_array_needs_copy_ = false;
      has_cached_any_subscript_rhs_ = false;
      return pointer_typet(ns.follow(to_array_type(probed_type).subtype()));
    }
  }

  code_blockt source_block;
  exprt source_probe = convert_into_block(source_node, source_block);
  if (!contains_cpp_throw(source_probe))
  {
    typet source_type = ns.follow(source_probe.type());
    if (source_type.is_pointer())
      source_type = ns.follow(source_type.subtype());

    std::size_t source_depth = 0;
    typet depth_type = source_type;
    while (depth_type.is_array())
    {
      ++source_depth;
      depth_type = ns.follow(to_array_type(depth_type).subtype());
    }

    const std::string source_id =
      source_node.value("_type", "") == "Name"
        ? resolve_name_symbol_id(source_node.value("id", ""))
        : std::string();
    const auto source_view = numpy_pointer_view_info_.find(source_id);
    const bool source_is_nd_view =
      source_view != numpy_pointer_view_info_.end() &&
      source_view->second.shape.size() >= 2;
    if (source_depth > 2 || source_is_nd_view)
    {
      any_subscript_array_needs_copy_ = false;
      has_cached_any_subscript_rhs_ = false;
      return pointer_typet(ns.follow(to_array_type(probed_type).subtype()));
    }
  }

  // A materialized helper result (fancy/mask/column selection) is already a
  // plain symbol and copies via a normal whole-array code_assignt; a bare
  // `a[i]` chain is a raw index expression instead, which the final store
  // must copy element by element (see the flag's doc comment).
  any_subscript_array_needs_copy_ = !subscript_probe.is_symbol();

  // Reuse this exact conversion as the RHS later instead of converting the
  // same Subscript node again from scratch.
  add_instructions(subscript_block);
  cached_any_subscript_rhs_ = subscript_probe;
  has_cached_any_subscript_rhs_ = true;

  return probed_type;
}

typet python_converter::resolve_call_argument_array_type(
  const nlohmann::json &ast_node,
  const typet &current_type)
{
  if (
    ast_node["value"].is_null() ||
    ast_node["value"].value("_type", std::string()) != "Call")
    return current_type;

  typet followed_current_type = ns.follow(current_type);
  if (followed_current_type.is_array())
    return current_type;

  const nlohmann::json &call_node = ast_node["value"];
  std::optional<nlohmann::json> ret_val =
    select_return_value_for_call(call_node);
  if (!ret_val || !return_value_uses_call_argument(*ret_val, call_node))
    return current_type;

  nlohmann::json substituted = substitute_call_arguments(*ret_val, call_node);
  exprt call_probe = get_expr(substituted);
  if (contains_cpp_throw(call_probe))
    return current_type;

  typet probed_type = ns.follow(call_probe.type());
  if (probed_type.is_pointer())
    probed_type = ns.follow(probed_type.subtype());

  if (!probed_type.is_array())
    return current_type;

  any_subscript_array_needs_copy_ = !call_probe.is_symbol();
  cached_any_subscript_rhs_ = call_probe;
  has_cached_any_subscript_rhs_ = true;

  return probed_type;
}

const code_typet *python_converter::lambda_call_callee(
  const nlohmann::json &call,
  const symbolt &var)
{
  if (const symbolt *copy = lambda_copy_for_call(call, var))
    return &to_code_type(copy->get_type());

  const std::string name = call["func"]["id"].get<std::string>();
  const nlohmann::json scope = json_utils::find_function_by_path(
    *ast_json, json_utils::split_function_path(current_func_name_));
  if (
    python_annotation_parser::find_lambda_in_body(name, (*ast_json)["body"])
      .empty() &&
    (!scope.contains("body") ||
     python_annotation_parser::find_lambda_in_body(name, scope["body"])
       .empty()))
    return nullptr;
  return &to_code_type(var.get_type().subtype());
}

typet python_converter::resolve_numpy_arithmetic_type(
  const nlohmann::json &ast_node,
  const exprt &rhs,
  const typet &current_type) const
{
  const nlohmann::json &value = ast_node["value"];
  if (!ast_node.value("_inferred_annotation", false) || !value.is_object())
    return current_type;
  if (is_numpy_arithmetic_result(value, rhs))
    return rhs.type();
  // `(a * 2)[1]`: the annotator types an element of it as Any.
  const typet &type = rhs.type();
  const type2tc kind = scalar_probe_type(type);
  const bool numeric = is_bv_type(kind) || is_floatbv_type(kind);
  if (
    python_expr::is_void_pointer(current_type) && numeric &&
    value.value("_type", "") == "Subscript" &&
    value["value"].value("_type", "") == "BinOp")
    return type;
  return current_type;
}

typet python_converter::resolve_lambda_call_result_type(
  const nlohmann::json &ast_node,
  const typet &current_type)
{
  const nlohmann::json &call = ast_node["value"];
  if (
    !ast_node.value("_inferred_annotation", false) || !call.is_object() ||
    call.value("_type", "") != "Call" ||
    call["func"].value("_type", "") != "Name")
    return current_type;

  const std::string name = call["func"]["id"].get<std::string>();
  const symbolt *var = symbol_table_.find_symbol(resolve_name_symbol_id(name));
  if (!var)
    return current_type;
  const type2tc var_type = migrate_symbol_type(*var);
  if (
    !is_pointer_type(var_type) ||
    !is_code_type(to_pointer_type(var_type).subtype))
    return current_type;

  const code_typet *callee = lambda_call_callee(call, *var);
  if (!callee)
    return current_type;

  const typet &ret = callee->return_type();
  const type2tc ret_kind = scalar_probe_type(ret);
  return is_bv_type(ret_kind) || is_bool_type(ret_kind) ? ret : current_type;
}

typet python_converter::resolve_numpy_reducer_call_array_type(
  const nlohmann::json &ast_node,
  const typet &current_type)
{
  if (ast_node["value"].is_null())
    return current_type;

  const nlohmann::json &call_node = ast_node["value"];
  if (
    call_node.value("_type", "") != "Call" ||
    call_node["func"].value("_type", "") != "Attribute" ||
    call_node["func"]["value"].value("_type", "") != "Name")
    return current_type;

  // sum/mean/min/max/argmin/argmax's numpy.py signature necessarily declares
  // -> Any (its real shape is data-dependent: scalar when flattened, array
  // along an axis), so the static annotator's guess for a np.<reducer>(...)
  // call carrying axis= is unreliable -- sometimes Any (void*), sometimes a
  // plain scalar type inferred from the input literal's element type -- and
  // either one boxes/truncates the genuinely concrete array numpy_call_expr's
  // axis-aware fast paths compute. An axis= keyword is only ever legal on
  // these functions and only ever produces (on success) a 1-D array result,
  // so it is safe to always trust a probe of the real call over the guess.
  static const std::set<std::string> axis_aware_reducers = {
    "sum", "prod", "mean", "min", "max", "argmin", "argmax"};
  if (axis_aware_reducers.count(call_node["func"].value("attr", "")) == 0)
    return current_type;

  bool has_axis_keyword = false;
  for (const auto &kw : call_node.value("keywords", nlohmann::json::array()))
    if (kw.value("arg", "") == "axis")
      has_axis_keyword = true;
  if (!has_axis_keyword)
    return current_type;

  // imported_modules maps an alias ("np") to the resolved operational-model
  // file it was imported from, not the bare module name -- mirrors
  // function_call_builder::is_numpy_call's own filename check.
  const std::string module_alias =
    call_node["func"]["value"]["id"].get<std::string>();
  auto module_it = imported_modules.find(module_alias);
  if (
    module_it == imported_modules.end() ||
    !model_path::is_model(module_it->second, "numpy.py"))
    return current_type;

  is_converting_rhs = true;
  in_rhs_type_probe_ = true;
  exprt call_probe = get_expr(call_node);
  in_rhs_type_probe_ = false;
  is_converting_rhs = false;
  if (contains_cpp_throw(call_probe))
    return current_type;

  const typet probed_type = ns.follow(call_probe.type());
  if (probed_type.is_empty() || python_expr::is_void_pointer(probed_type))
    return current_type;

  any_subscript_array_needs_copy_ = !call_probe.is_symbol();
  cached_any_subscript_rhs_ = call_probe;
  has_cached_any_subscript_rhs_ = true;

  return probed_type;
}

// numpy.linalg.eig or numpy.linalg.svd, whose tuple holds arrays.
static bool
is_linalg_tuple_call(const nlohmann::json &value, const nlohmann::json &ast)
{
  if (
    value.value("_type", "") != "Call" ||
    value["func"].value("_type", "") != "Attribute")
    return false;
  const std::string function = value["func"].value("attr", "");
  const nlohmann::json &module = value["func"]["value"];
  return (function == "eig" || function == "svd") &&
         module.value("_type", "") == "Attribute" &&
         module.value("attr", "") == "linalg" &&
         module["value"].value("_type", "") == "Name" &&
         is_imported_numpy_module_alias(
           ast, module["value"]["id"].get<std::string>());
}

// Each name an eig or svd result is unpacked into holds a fresh numpy array
// of its own shape, so its attributes (.shape, .ndim, .size) read its type.
void python_converter::register_unpacked_linalg_results(
  const nlohmann::json &value,
  const nlohmann::json &target)
{
  if (!is_linalg_tuple_call(value, *ast_json))
    return;
  for (const auto &element : target["elts"])
  {
    if (element.value("_type", "") != "Name")
      continue;
    const symbolt *symbol =
      find_symbol(resolve_name_symbol_id(element["id"].get<std::string>()));
    if (!symbol || !is_array_type(migrate_symbol_type(*symbol)))
      continue;
    const std::string id = symbol->id.as_string();
    clear_numpy_array_storage_aliases_for(id);
    clear_numpy_view_copy(symbol_expr(*symbol));
    numpy_param_shapes_.erase(id);
    numpy_array_symbols_.insert(id);
  }
}

bool python_converter::handle_unpacking_assignment(
  const nlohmann::json &ast_node,
  const nlohmann::json &target,
  codet &target_block)
{
  const auto &target_type = target["_type"];

  if (target_type != "Tuple" && target_type != "List")
    return false;

  // Targets that write through an lvalue (a[i], obj.attr) need the normal
  // single-assignment store semantics (e.g. invalidating literal const-folding
  // so later reads see the write). When such a target is present and the RHS
  // is a tuple/list literal of matching arity, desugar into temp-mediated
  // single assignments so the swap a[i], a[j] = a[j], a[i] is sound (#4792).
  {
    const auto &targets = target["elts"];
    const auto &value = ast_node["value"];
    bool has_lvalue_target = false;
    bool only_name_or_lvalue = true;
    for (const auto &t : targets)
    {
      const auto &tt = t["_type"];
      if (tt == "Subscript" || tt == "Attribute")
        has_lvalue_target = true;
      else if (tt != "Name")
        only_name_or_lvalue = false; // Starred etc. — leave to existing paths
    }
    const bool rhs_is_literal_seq =
      value.is_object() && value.contains("_type") &&
      (value["_type"] == "Tuple" || value["_type"] == "List") &&
      value.contains("elts") && value["elts"].is_array();
    if (
      has_lvalue_target && only_name_or_lvalue && rhs_is_literal_seq &&
      value["elts"].size() == targets.size())
    {
      desugar_unpacking_with_lvalue_targets(ast_node, target, target_block);
      return true;
    }
  }

  // Restored on return: converting the RHS may unpack in turn
  struct restore_trust
  {
    bool &flag;
    const bool saved;
    ~restore_trust()
    {
      flag = saved;
    }
  } restore{unpack_record_trusted_, unpack_record_trusted_};
  unpack_record_trusted_ = unpack_record_is_trusted(ast_node["value"]);

  // The literal path evaluates each element once, so the RHS is not built
  if (ast_node["value"]["_type"] == "List")
  {
    handle_list_literal_unpacking(ast_node, target, target_block);
    return true;
  }

  // Get RHS
  is_converting_rhs = true;
  exprt rhs = get_expr(ast_node["value"]);
  is_converting_rhs = false;

  // Prepare RHS if it's a function call
  rhs = tuple_handler_->prepare_rhs_for_unpacking(ast_node, rhs, target_block);
  rhs = optional_tuple_payload(
    rhs, ast_node["value"], "cannot unpack non-iterable NoneType object");

  // Handle different unpacking types
  if (rhs.type().id() == "struct")
  {
    tuple_handler_->handle_tuple_unpacking(ast_node, target, rhs, target_block);
    register_unpacked_linalg_results(ast_node["value"], target);
    return true;
  }
  else if (rhs.type().is_array())
  {
    handle_array_unpacking(ast_node, target, rhs, target_block);
    return true;
  }
  else if (rhs.type().is_pointer())
  {
    typet pointed_type = ns.follow(rhs.type().subtype());
    if (
      pointed_type.id() == "struct" &&
      tuple_handler_->is_tuple_type(pointed_type))
    {
      // V.3: build the deref in IREP2 (resolved tuple-struct pointee).
      exprt tuple_value = python_expr::build_dereference(rhs, pointed_type);
      tuple_value.location() = rhs.location();
      tuple_handler_->handle_tuple_unpacking(
        ast_node, target, tuple_value, target_block);
      return true;
    }

    if (type_handler::is_list_type(rhs.type()))
    {
      python_list list(*this, ast_node["value"]);
      list.handle_list_var_unpacking(ast_node, target, rhs, target_block);
      return true;
    }
  }

  return unpack_unresolved(ast_node, target, rhs, target_block);
}

// A base method whose untyped parameter is unpacked, overridden by a
// subclass: no call types the parameter, so the base body is not run (#10377).
bool python_converter::unpack_unresolved(
  const nlohmann::json &ast_node,
  const nlohmann::json &target,
  const exprt &rhs,
  codet &target_block)
{
  const bool untyped_param =
    rhs.type().is_pointer() && ns.follow(rhs.type().subtype()).id() == "empty";
  if (
    !untyped_param ||
    !overridden_below(current_class_name_, current_func_name_))
  {
    throw std::runtime_error(
      "Cannot unpack " + rhs.type().id_string() +
      " - only tuples and arrays can be unpacked");
  }

  std::function<void(const nlohmann::json &)> declare_target =
    [&](const nlohmann::json &elt) {
      const std::string kind = elt["_type"];
      if (kind == "Starred")
        return declare_target(elt["value"]);
      if (kind == "Tuple" || kind == "List")
      {
        for (const auto &sub : elt["elts"])
          declare_target(sub);
        return;
      }
      if (kind != "Name")
        return;
      symbol_id var_sid = create_symbol_id();
      var_sid.set_object(elt["id"].get<std::string>());
      if (find_symbol(var_sid.to_string()))
        return;
      locationt loc = get_location_from_decl(elt);
      symbolt var = create_symbol(
        loc.get_file().as_string(),
        elt["id"].get<std::string>(),
        var_sid.to_string(),
        loc,
        long_long_int_type());
      var.lvalue = true;
      var.file_local = true;
      var.is_extern = false;
      symbol_table_.move_symbol_to_context(var);
    };
  declare_target(target);

  code_assertt unsupported(migrate_expr_back(gen_false_expr()));
  unsupported.location() = get_location_from_decl(ast_node);
  unsupported.location().comment(
    "Cannot unpack a value of unknown type at line " +
    std::to_string(ast_node["lineno"].get<int>()));
  target_block.copy_to_operands(unsupported);
  return true;
}

namespace
{
// A literal whose every element is a literal or a constant: no list it
// builds can be reached from anywhere else.
bool is_plain_literal(const nlohmann::json &node)
{
  const std::string kind = node.value("_type", "");
  if (kind == "Constant")
    return true;
  if (kind == "UnaryOp")
    return is_plain_literal(node["operand"]);
  if (kind != "List" && kind != "Tuple")
    return false;
  for (const auto &elt : node["elts"])
    if (!is_plain_literal(elt))
      return false;
  return true;
}

// The names @p node reads, other than the callee of a call.
void collect_read_names(
  const nlohmann::json &node,
  std::vector<std::string> &names)
{
  if (node.is_object() && node.value("_type", "") == "Name")
    names.push_back(node.value("id", ""));
  for (const auto &[key, child] : node.items())
    if (child.is_structured() && !(key == "func" && node.is_object()))
      collect_read_names(child, names);
}

bool has_uniform_tuple_bindings(
  const nlohmann::json &module,
  const std::string &name,
  size_t bindings)
{
  std::vector<const nlohmann::json *> values;
  json_utils::collect_plain_assigned_values(
    module, name, values, /*stop_at_nested_scopes=*/false);
  if (values.size() != bindings)
    return false;

  // Every binding must produce tuples with the same runtime representation.
  std::optional<size_t> arity;
  for (const auto *value : values)
  {
    if (value->value("_type", "") != "List" || (*value)["elts"].empty())
      return false;
    for (const auto &tuple : (*value)["elts"])
    {
      if (tuple.value("_type", "") != "Tuple")
        return false;
      const auto &members = tuple["elts"];
      if (!arity)
        arity = members.size();
      if (
        members.size() != *arity ||
        !std::all_of(members.begin(), members.end(), [](const auto &member) {
          return member.value("_type", "") == "Constant" &&
                 member["value"].is_number_integer();
        }))
        return false;
    }
  }
  return true;
}
} // namespace

// The registry records types flow-insensitively, and a store through an alias
// does not update it. Trust it only for lists the right-hand side builds
// itself or reads from a variable named only at its bindings and this use,
// bound either once to a plain literal or only to nonempty lists of same-arity
// integer-constant tuples.
bool python_converter::unpack_record_is_trusted(
  const nlohmann::json &value) const
{
  std::vector<std::string> names;
  collect_read_names(value, names);
  for (const std::string &name : names)
  {
    const nlohmann::json decl =
      json_utils::find_var_decl(name, current_function_name(), ast());
    const size_t bindings = json_utils::count_name_bindings(ast(), name);
    if (json_utils::count_name_nodes(ast(), name) != bindings + 1)
      return false;
    if (
      bindings > 1 && value.value("_type", "") == "Name" &&
      has_uniform_tuple_bindings(ast(), name, bindings))
      continue;
    if (
      bindings != 1 || !decl.contains("value") ||
      !is_plain_literal(decl["value"]))
      return false;
  }
  return true;
}

// The list a tuple variable's member @p value, `t.element_i`, was built from:
// the operand of the literal the tuple was assigned, or nil. The symbol's value
// is that literal; under a trusted record the tuple is bound once and read only
// at @p value, so it is still current.
exprt python_converter::tuple_member_list_source(const exprt &value) const
{
  if (
    value.id() != "member" || !value.op0().is_symbol() ||
    !type_handler::is_list_type(value.type()))
    return nil_exprt();
  const symbolt *tuple = find_symbol(value.op0().identifier().as_string());
  const typet tuple_type = ns.follow(value.op0().type());
  if (
    !tuple || tuple->get_value().id() != "struct" ||
    !tuple_handler_->is_tuple_type(tuple_type))
    return nil_exprt();
  const std::size_t i =
    to_struct_type(tuple_type).component_number(value.get("component_name"));
  const exprt &source = tuple->get_value().operands().at(i);
  if (
    !source.is_symbol() ||
    !element_type_registry_.find(source.identifier().as_string()))
    return nil_exprt();
  return source;
}

// The member types of @p tuple by name. Tuple types built from a literal and
// from a read of one differ in tag but agree here.
static std::string
tuple_shape(const struct_typet &tuple, const type_handler &th)
{
  std::string shape;
  for (const auto &component : tuple.components())
  {
    const std::string name = th.type_to_string(component.type());
    shape += (name.empty() ? component.type().id_string() : name) + ",";
  }
  return shape;
}

// Notes the element type of @p list, built into member @p i of a tuple of type
// @p tuple_type, when the list holds one scalar type.
void python_converter::note_tuple_member_list(
  const struct_typet &tuple_type,
  std::size_t i,
  const exprt &list)
{
  if (
    in_type_probe() || in_scratch_probe_ || !list.is_symbol() ||
    !type_handler::is_list_type(list.type()))
    return;
  const typet elem =
    element_type_registry_.uniform_element_type(list.identifier().as_string());
  const std::string name = type_handler_.type_to_string(elem);
  if (name != "int" && name != "float" && name != "bool")
    return;
  const auto [it, fresh] = tuple_member_list_elems_.emplace(
    std::make_pair(tuple_shape(tuple_type, type_handler_), i), elem);
  if (!fresh && it->second != elem)
    it->second = typet();
}

// The element type noted for the lists a tuple member @p list reads, or nil.
// Only a guess: other lists may reach that member, so a read must check it.
typet python_converter::tuple_member_list_elem_type(const exprt &list) const
{
  if (list.id() != "member" || !type_handler::is_list_type(list.type()))
    return typet();
  const typet &tuple = ns.follow(list.op0().type());
  if (!tuple_handler_->is_tuple_type(tuple))
    return typet();
  const struct_typet &tuple_type = to_struct_type(tuple);
  const auto it = tuple_member_list_elems_.find(
    std::make_pair(
      tuple_shape(tuple_type, type_handler_),
      tuple_type.component_number(list.get("component_name"))));
  return it == tuple_member_list_elems_.end() ? typet() : it->second;
}

// @p value held in a `$unpack_elem$` temporary.
exprt python_converter::hold_unpack_elem(
  const nlohmann::json &ast_node,
  const exprt &value,
  codet &target_block)
{
  symbolt &held =
    create_tmp_symbol(ast_node, "$unpack_elem$", value.type(), exprt());
  code_declt decl(symbol_expr(held));
  decl.copy_to_operands(value);
  target_block.copy_to_operands(decl);
  return symbol_expr(held);
}

static bool nested_subscript_store(const nlohmann::json &node)
{
  if (node.is_object())
  {
    const std::string kind = node.value("_type", "");
    if (kind == "Subscript" && node["ctx"].value("_type", "") == "Store")
      return node["value"].value("_type", "") != "Name";
  }
  if (node.is_structured())
    for (const auto &child : node)
      if (nested_subscript_store(child))
        return true;
  return false;
}

// Whether the program stores through a subscript of anything but a name, as
// `p[0][0] = v`. Such a store can tag the element with the static type of the
// list it reaches rather than its own (github_8368_tuple_var_mutated).
bool python_converter::stores_through_nested_subscript()
{
  if (!nested_subscript_store_)
  {
    nested_subscript_store_ = nested_subscript_store(ast());
    if (extra_asts_)
      for (const nlohmann::json &module : *extra_asts_)
        *nested_subscript_store_ |= nested_subscript_store(module);
  }
  return *nested_subscript_store_;
}

// Where @p elem_type is still unknown, the list tuple member @p value reads,
// held in a temporary that takes the type noted for the member and sets
// @p elem_type; each read checks that type. @p value when nothing is noted, a
// starred target would copy unchecked elements, or a nested store may have
// tagged an element wrongly.
exprt python_converter::hold_noted_tuple_member_list(
  const nlohmann::json &ast_node,
  const nlohmann::json &target,
  const exprt &value,
  typet &elem_type,
  codet &target_block)
{
  const typet noted =
    elem_type == typet() ? tuple_member_list_elem_type(value) : typet();
  const nlohmann::json &elts = target["elts"];
  if (
    noted == typet() ||
    std::any_of(
      elts.begin(),
      elts.end(),
      [](const nlohmann::json &elt) { return elt["_type"] == "Starred"; }) ||
    stores_through_nested_subscript())
    return value;

  const exprt held = hold_unpack_elem(ast_node, value, target_block);
  element_type_registry_.assign(held.identifier().as_string(), noted);
  checked_lists_.insert(held.identifier().as_string());
  elem_type = noted;
  return held;
}

// `p = t[i]` takes the element types of the list the tuple was built with, as
// `r, p = t` does. The registry is flow-insensitive, so only an unconditional
// binding may replace them.
void python_converter::bind_tuple_member_list_types(
  const nlohmann::json &ast_node,
  const exprt &lhs,
  const exprt &rhs)
{
  const exprt source = tuple_member_list_source(rhs);
  if (
    source.is_not_nil() && lhs.is_symbol() &&
    block_nesting_ == function_body_depth_ + 1 &&
    unpack_record_is_trusted(ast_node["value"]))
    element_type_registry_.assign_from(
      source.identifier().as_string(), lhs.identifier().as_string());
}

// A list read from a tuple variable is held in a temporary that takes the
// element types recorded for the list the tuple was assigned.
exprt python_converter::hold_tuple_member_list(
  const nlohmann::json &ast_node,
  const exprt &value,
  codet &target_block)
{
  if (!unpack_record_trusted_)
    return value;
  const exprt source = tuple_member_list_source(value);
  if (source.is_nil())
    return value;

  const exprt held = hold_unpack_elem(ast_node, value, target_block);
  element_type_registry_.assign_from(
    source.identifier().as_string(), held.identifier().as_string());
  return held;
}

void python_converter::unpack_nested_target(
  const nlohmann::json &ast_node,
  const nlohmann::json &target,
  const exprt &value,
  codet &target_block)
{
  const std::string &tgt_type = target["_type"].get<std::string>();
  if (tgt_type != "Tuple" && tgt_type != "List")
    throw std::runtime_error(
      "List unpacking only supports simple names, not " + tgt_type);

  // A call is read once per element unless its result is held
  exprt rhs = value.id() == "sideeffect"
                ? hold_unpack_elem(ast_node, value, target_block)
                : value;
  rhs.type() = ns.follow(value.type());
  if (tuple_handler_->is_tuple_type(rhs.type()))
  {
    tuple_handler_->handle_tuple_unpacking(ast_node, target, rhs, target_block);
    return;
  }

  // Without exactly recorded element types the targets could not be typed
  const exprt list = hold_tuple_member_list(ast_node, value, target_block);
  if (
    unpack_record_trusted_ && list.is_symbol() &&
    type_handler::is_list_type(list.type()) &&
    element_type_registry_.find(list.identifier().as_string()))
  {
    python_list(*this, ast_node["value"])
      .handle_list_var_unpacking(ast_node, target, list, target_block);
    return;
  }

  exprt param_list =
    hold_param_tuple_member_list(ast_node, value, target_block);
  if (param_list.is_nil())
    param_list =
      hold_annotated_tuple_member_list(ast_node, value, target_block);
  if (param_list.is_not_nil())
  {
    python_list(*this, ast_node["value"])
      .handle_list_var_unpacking(ast_node, target, param_list, target_block);
    return;
  }

  typet noted_type;
  const exprt noted = hold_noted_tuple_member_list(
    ast_node, target, value, noted_type, target_block);
  if (noted_type != typet())
  {
    python_list(*this, ast_node["value"])
      .handle_list_var_unpacking(ast_node, target, noted, target_block);
    return;
  }

  throw std::runtime_error(
    "Cannot unpack non-tuple element into nested target");
}

// Records for list @p list the element types of the lists the calls pass at
// member @p i of @p tuple, when that is a parameter.
bool python_converter::record_param_tuple_member(
  const exprt &tuple,
  std::size_t i,
  const exprt &list)
{
  const symbolt *param =
    tuple.is_symbol() ? find_symbol(tuple.identifier().as_string()) : nullptr;
  std::vector<nlohmann::json> displays;
  return param && type_handler::is_list_type(list.type()) &&
         param_tuple_member_displays(param->name.as_string(), i, displays) &&
         record_literal_elements(list.identifier().as_string(), displays, true);
}

// A list read from a tuple parameter, `x.element_i`, held in a temporary that
// takes the element types of the displays the calls pass at that position.
exprt python_converter::hold_param_tuple_member_list(
  const nlohmann::json &ast_node,
  const exprt &value,
  codet &target_block)
{
  if (
    value.id() != "member" || !value.op0().is_symbol() ||
    !type_handler::is_list_type(value.type()))
    return nil_exprt();
  const typet tuple_type = ns.follow(value.op0().type());
  if (!tuple_handler_->is_tuple_type(tuple_type))
    return nil_exprt();
  const std::size_t i =
    to_struct_type(tuple_type).component_number(value.get("component_name"));

  symbolt &held =
    create_tmp_symbol(ast_node, "$unpack_elem$", value.type(), exprt());
  if (!record_param_tuple_member(value.op0(), i, symbol_expr(held)))
    return nil_exprt();
  code_declt decl(symbol_expr(held));
  decl.copy_to_operands(value);
  target_block.copy_to_operands(decl);
  return symbol_expr(held);
}

// The root name of @p value, a name or a chain of subscripts of one; empty
// otherwise.
static std::string subscript_root(const nlohmann::json &value)
{
  const nlohmann::json *node = &value;
  while (node->value("_type", "") == "Subscript")
    node = &(*node)["value"];
  return node->value("_type", "") == "Name" ? node->value("id", "") : "";
}

// Whether every read of @p name under @p node unpacks it, or copies out a
// member its annotation types as a scalar, so nothing can change a list it
// holds after the annotation was written for it.
static bool only_unpacked(
  const nlohmann::json &node,
  const std::string &name,
  python_converter &converter)
{
  if (node.is_object())
  {
    const std::string kind = node.value("_type", "");
    if (
      (kind == "Assign" || kind == "AnnAssign") &&
      subscript_root(node["value"]) == name)
    {
      const nlohmann::json &target =
        kind == "Assign" ? node["targets"][0] : node["target"];
      const std::string target_kind = target.value("_type", "");
      return target_kind == "Tuple" || target_kind == "List" ||
             python_list_detail::value_annotation(node["value"], converter)
                 .value("_type", "") == "Name";
    }
    if (
      kind == "Name" && node.value("id", "") == name &&
      node["ctx"].value("_type", "") == "Load")
      return false;
  }
  if (node.is_structured())
    for (const auto &child : node)
      if (!only_unpacked(child, name, converter))
        return false;
  return true;
}

// T for a list read through tuple members of a variable `t`, as
// `t.element_i`, whose annotation is tuple[..., list[T], ...] at position i;
// nil otherwise (#10234).
typet python_converter::annotated_tuple_member_elem_type(const exprt &value)
{
  if (!type_handler::is_list_type(value.type()))
    return typet();
  std::vector<std::size_t> members;
  const exprt *root = &value;
  for (; root->id() == "member" &&
         tuple_handler_->is_tuple_type(ns.follow(root->op0().type()));
       root = &root->op0())
    members.push_back(to_struct_type(ns.follow(root->op0().type()))
                        .component_number(root->get("component_name")));
  const symbolt *tuple =
    root->is_symbol() ? find_symbol(root->identifier().as_string()) : nullptr;
  if (members.empty() || !tuple)
    return typet();
  const nlohmann::json tuple_decl = json_utils::find_var_decl(
    tuple->name.as_string(), current_function_name(), ast());
  // A temporary holding a call's result has no declaration in the AST.
  if (!tuple_decl.is_object())
    return typet();
  nlohmann::json member;
  member["annotation"] = tuple_decl.value("annotation", nlohmann::json());
  if (!only_unpacked(ast(), tuple->name.as_string(), *this))
    return typet();
  nlohmann::json index;
  index["slice"]["_type"] = "Constant";
  for (auto it = members.rbegin(); it != members.rend(); ++it)
  {
    index["slice"]["value"] = *it;
    member["annotation"] =
      python_list_detail::subscript_annotation(member["annotation"], index);
  }
  const nlohmann::json &list = member["annotation"];
  if (
    !list.is_object() || list.value("_type", "") != "Subscript" ||
    list["value"].value("id", "") != "list")
    return typet();
  return python_list_detail::get_elem_type_from_annotation(
    member, type_handler_);
}

// Records for list @p target the element type annotated_tuple_member_elem_type
// gives @p value, when it gives one.
bool python_converter::record_annotated_tuple_member(
  const exprt &value,
  const exprt &target)
{
  const typet elem_type = annotated_tuple_member_elem_type(value);
  if (elem_type == typet() || !target.is_symbol())
    return false;
  element_type_registry_.assign(target.identifier().as_string(), elem_type);
  return true;
}

// A list read through annotated tuple members, held in a temporary that takes
// the annotated element type.
exprt python_converter::hold_annotated_tuple_member_list(
  const nlohmann::json &ast_node,
  const exprt &value,
  codet &target_block)
{
  if (annotated_tuple_member_elem_type(value) == typet())
    return nil_exprt();
  const exprt held = hold_unpack_elem(ast_node, value, target_block);
  record_annotated_tuple_member(value, held);
  return held;
}

void python_converter::desugar_unpacking_with_lvalue_targets(
  const nlohmann::json &ast_node,
  const nlohmann::json &target,
  codet &target_block)
{
  const auto &targets = target["elts"];
  const auto &values = ast_node["value"]["elts"];
  const size_t n = targets.size();

  // Per-statement-stable temp prefix; reusing the same names across repeated
  // evaluations of the statement (loops, repeated calls) is fine — they are
  // simply reassigned, like other frontend temporaries.
  const std::string prefix =
    "__ESBMC_unpack_" + std::to_string(reinterpret_cast<uintptr_t>(&ast_node)) +
    "_";

  // Build a Name AST node, cloning location fields from a nearby node.
  auto make_name =
    [&](const std::string &id, const nlohmann::json &loc_src, const char *ctx) {
      nlohmann::json node;
      node["_type"] = "Name";
      node["id"] = id;
      node["ctx"] = {{"_type", ctx}};
      copy_location_fields_from_decl(loc_src, node);
      return node;
    };

  // Build an `Assign` AST node for `tgt = val`.
  auto make_assign = [&](const nlohmann::json &tgt, const nlohmann::json &val) {
    nlohmann::json node;
    node["_type"] = "Assign";
    node["targets"] = nlohmann::json::array({tgt});
    node["value"] = val;
    copy_location_fields_from_decl(ast_node, node);
    return node;
  };

  // Phase 1: evaluate every RHS element into its own temporary. Python
  // evaluates the entire RHS before any assignment, so this snapshots the
  // values before the (possibly aliasing) stores below.
  std::vector<nlohmann::json> temps;
  temps.reserve(n);
  for (size_t i = 0; i < n; i++)
  {
    nlohmann::json tmp_tgt =
      make_name(prefix + std::to_string(i), values[i], "Store");
    nlohmann::json assign = make_assign(tmp_tgt, values[i]);
    get_var_assign(assign, target_block);
    temps.push_back(make_name(prefix + std::to_string(i), targets[i], "Load"));
  }

  // Phase 2: store each target from its snapshot temp via the normal
  // single-assignment path.
  for (size_t i = 0; i < n; i++)
  {
    nlohmann::json assign = make_assign(targets[i], temps[i]);
    get_var_assign(assign, target_block);
  }
}

symbolt *python_converter::create_symbol_for_unannotated_assign(
  const nlohmann::json &ast_node,
  const nlohmann::json &target,
  const symbol_id &sid,
  bool is_global)
{
  if (is_global)
    return nullptr;

  if (!ast_node.contains("value") || !ast_node["value"].contains("_type"))
    return nullptr;

  const std::string &value_type = ast_node["value"]["_type"];
  locationt location = get_location_from_decl(target);
  std::string module_name = location.get_file().as_string();
  std::string name;

  if (target["_type"] == "Name")
    name = target["id"].get<std::string>();
  else if (target["_type"] == "Attribute")
    name = target["attr"].get<std::string>();

  typet inferred_type;

  if (value_type == "Lambda")
  {
    inferred_type = any_type();
  }
  else if (
    value_type == "Call" &&
    ast_node["value"]["func"].value("_type", "") == "Attribute" &&
    ast_node["value"]["func"]["value"].value("_type", "") == "Name")
  {
    // For dict method calls that emit instructions via
    // converter_.add_instruction() (pop, get, setdefault), calling get_expr()
    // here for type inference would execute the side effects a second time when
    // the actual assignment is processed.  Pop is especially harmful: the first
    // evaluation removes the key, so the second evaluation can't find it and
    // throws KeyError. Instead, infer the return type directly from the dict's
    // value annotation.
    const std::string &method =
      ast_node["value"]["func"]["attr"].get<std::string>();
    const std::string &obj_name =
      ast_node["value"]["func"]["value"]["id"].get<std::string>();

    // Disambiguate by checking the actual symbol type, not just the annotation,
    // so that unannotated dict variables are also handled correctly.
    symbol_id obj_sid = create_symbol_id();
    obj_sid.set_object(obj_name);
    const symbolt *obj_sym = symbol_table_.find_symbol(obj_sid.to_string());

    // Value-returning dict methods emit IR instructions as a side-effect and
    // must not be called via get_expr() during type inference (double-eval).
    bool is_dict_method =
      python_dict_handler::is_value_returning_method(method) &&
      obj_sym != nullptr &&
      dict_handler_->is_dict_type(ns.follow(obj_sym->get_type()));

    if (is_dict_method)
    {
      // obj_sym != nullptr is guaranteed by the is_dict_method check above
      if (method == "popitem")
      {
        // popitem() returns (key, value) tuple — infer the full tuple type
        inferred_type =
          dict_handler_->get_popitem_tuple_type(symbol_expr(*obj_sym));
      }
      else if (method == "copy")
      {
        // copy() returns a new dict, not a single element value.
        inferred_type = dict_handler_->get_dict_struct_type();
      }
      else
      {
        inferred_type = dict_handler_->resolve_expected_type_for_dict_subscript(
          symbol_expr(*obj_sym));
        if (inferred_type.is_nil() || inferred_type.is_empty())
        {
          // Untyped dict (e.g. `a = {}`): infer the return type from the
          // default arg. Any concrete literal (list, dict, int, float, str,
          // bool, None) is more precise than the `long_int` fallback applied
          // just below.
          const std::string shape =
            python_annotation_utils::infer_type_from_default_arg_shape(
              ast_node["value"]["args"]);
          if (shape == "list")
            inferred_type = type_handler_.get_list_type();
          else if (shape == "dict")
            inferred_type = dict_handler_->get_dict_struct_type();
          else if (
            !shape.empty() && shape != "Any" &&
            type_utils::is_builtin_type(shape))
            inferred_type = type_handler_.get_typet(shape, 0);
          if (inferred_type.is_nil() || inferred_type.is_empty())
            inferred_type = long_int_type();
        }
      }
    }
    else
    {
      is_converting_rhs = true;
      const exprt rhs_expr = probe_rhs_type(
        ast_node["value"], [&] { return get_expr(ast_node["value"]); });
      is_converting_rhs = false;
      inferred_type = rhs_expr.type();
      if (inferred_type.is_empty())
        inferred_type = any_type();
      else if (inferred_type.is_code())
        inferred_type = gen_pointer_type(inferred_type);
    }
  }
  else
  {
    // Evaluate the RHS for any expression type (Call, BoolOp, Attribute,
    // Name, BinOp, Subscript, …) so that its type can be inferred.
    // If the expression is itself invalid — e.g. accessing a non-existent
    // attribute — get_expr will raise the correct, precise error at the
    // point of access rather than the misleading "Type undefined" later.
    // Probed through rewrite_assign_rhs_node the same way the real
    // conversion further down is, so a `.T` on a non-Name base (already
    // rewritten to `np.transpose(...)` there) doesn't fail this probe on
    // the original, unrewritten Attribute node before the real pass ever
    // runs.
    is_converting_rhs = true;
    const exprt rhs_expr = probe_rhs_type(ast_node["value"], [&] {
      return get_expr(rewrite_assign_rhs_node(ast_node)["value"]);
    });
    is_converting_rhs = false;

    inferred_type = rhs_expr.type();
    if (inferred_type.is_empty())
      inferred_type = any_type();
    // Function alias assignment (g = f): store as function pointer,
    // mirroring how lambda assignments are handled.
    else if (inferred_type.is_code())
      inferred_type = gen_pointer_type(inferred_type);
  }

  symbolt symbol =
    create_symbol(module_name, name, sid.to_string(), location, inferred_type);
  symbol.lvalue = true;
  symbol.file_local = true;
  symbol.is_extern = false;
  return symbol_table_.move_symbol_to_context(symbol);
}

/// A function with `function`'s type whose only effect is to raise the
/// TypeError CPython raises on calling a `value`-typed object (#8475).
exprt python_converter::not_callable_function(
  const typet &function,
  const typet &value,
  const locationt &location)
{
  const std::string name =
    "$not_callable$" + std::to_string(++not_callable_count_);
  symbolt symbol = create_symbol(
    current_python_file,
    name,
    "py:" + current_python_file + "@F@" + name,
    location,
    function);
  code_blockt body;
  body.copy_to_operands(code_expressiont(
    get_exception_handler().gen_exception_raise(
      "TypeError",
      "'" +
        (type_utils::is_none_type(value)
           ? "NoneType"
           : type_handler_.type_to_string(value)) +
        "' object is not callable")));
  symbol.set_value(body);
  return symbol_expr(*symbol_table_.move_symbol_to_context(symbol));
}

/// A function returning functions that returns \p value of a type that cannot
/// be called returns a function raising the TypeError of calling it (#9824).
void python_converter::coerce_not_callable_return(
  exprt &value,
  const locationt &location,
  codet &target_block)
{
  const typet &returned = current_func_return_type_;
  if (
    !returned.is_pointer() || !returned.subtype().is_code() ||
    may_be_callable(value.type()) || type_utils::is_none_type(value.type()))
    return;
  if (value.id() == "sideeffect")
    target_block.copy_to_operands(code_expressiont(value));
  value = python_expr::decay_function_to_pointer(
    not_callable_function(returned.subtype(), value.type(), location));
}

/// An arm of `a if c else b` that raises becomes a raise in that arm's side
/// effects, guarded by the condition, with a nondet of the other arm's type
/// for its value.
void python_converter::hoist_raising_arm(
  exprt &then,
  code_blockt &then_side_effects,
  exprt &else_expr,
  code_blockt &else_side_effects)
{
  const bool then_raises = then.statement() == "cpp-throw";
  const bool else_raises = else_expr.statement() == "cpp-throw";
  const typet type = !then_raises   ? then.type()
                     : !else_raises ? else_expr.type()
                                    : long_int_type();
  auto hoist = [&type](exprt &arm, code_blockt &side_effects) {
    code_expressiont raise(arm);
    raise.location() = arm.location();
    side_effects.copy_to_operands(raise);
    const locationt location = arm.location();
    arm = side_effect_expr_nondett(type);
    arm.location() = location;
  };
  if (then_raises)
    hoist(then, then_side_effects);
  if (else_raises)
    hoist(else_expr, else_side_effects);
}

/// The code type of \p arm, a function named by a symbol or a pointer to one:
/// a choice between functions, which decay_function_choice made a pointer, or
/// a call returning a function (#12999); null for any other value.
static const typet *chosen_function_type(const exprt &arm)
{
  if (arm.type().is_code() && arm.is_symbol())
    return &arm.type();
  if (arm.type().is_pointer() && arm.type().subtype().is_code())
    return &arm.type().subtype();
  return nullptr;
}

/// The arm of a function-or-value conditional that cannot be called becomes a
/// function raising TypeError. It is still evaluated, in its own branch, as
/// CPython evaluates it before the call raises.
void python_converter::decay_not_callable_arm(
  exprt &arm,
  code_blockt &side_effects,
  const exprt &function)
{
  // A type probe converts the expression a second time and drops it.
  if (!arm.is_constant() && !arm.is_symbol() && !in_type_probe())
  {
    if (!current_block || !safe_to_emit_side_effecting_statement())
      throw std::runtime_error(
        "a conditional expression choosing between a function and a call "
        "whose value cannot be called is not supported here");
    side_effects.copy_to_operands(code_expressiont(arm));
  }
  arm = not_callable_function(function.type(), arm.type(), arm.location());
}

/// A choice between two functions of one type is a pointer to either. The
/// result of a choice between types would have no single type (#8404). An
/// arm that cannot be called becomes a function that raises when it is,
/// which is exact only when the value of \p ifexp is never read but by a call.
void python_converter::decay_function_choice(
  const nlohmann::json &ifexp,
  exprt &then,
  code_blockt &then_side_effects,
  exprt &else_expr,
  code_blockt &else_side_effects)
{
  const auto not_callable_beside = [this](const exprt &arm, const exprt &fn) {
    return fn.type().is_code() && fn.is_symbol() &&
           !may_be_callable(arm.type());
  };
  const bool else_not_callable = not_callable_beside(else_expr, then);
  const bool then_not_callable =
    !else_not_callable && not_callable_beside(then, else_expr);
  if ((else_not_callable || then_not_callable) && !ifexp_only_called(ifexp))
    throw std::runtime_error(
      "a conditional expression choosing between a function and a value "
      "that cannot be called is supported only when its value is only "
      "called");
  if (else_not_callable)
    decay_not_callable_arm(else_expr, else_side_effects, then);
  else if (then_not_callable)
    decay_not_callable_arm(then, then_side_effects, else_expr);
  // An arm that is itself a choice between functions is already a pointer
  // to one, so `f if c else (g if d else h)` decays like two names.
  const typet *then_code = chosen_function_type(then);
  const typet *else_code = chosen_function_type(else_expr);
  if (!then_code || !else_code || (!then.is_symbol() && !else_expr.is_symbol()))
    return;
  if (!same_signature(to_code_type(*then_code), to_code_type(*else_code)))
    throw std::runtime_error(
      "a conditional expression choosing between functions of different "
      "types is not supported");
  then = python_expr::decay_function_to_pointer(then);
  else_expr = python_expr::decay_function_to_pointer(else_expr);
  // The signature a Callable annotation spells names no parameters, so the
  // arms agree in signature but not in type.
  if (else_expr.type() != then.type())
    else_expr = python_expr::build_typecast(else_expr, then.type());
}

/// The bare name an AST node denotes: `id` for a Name, `attr` for an Attribute
/// -- a qualified `module.Class`, which is what a base inherited from an
/// operational model looks like. \p fallback covers any other shape.
static std::string
ast_node_name(const nlohmann::json &node, const std::string &fallback = "")
{
  if (node.contains("id"))
    return node["id"].get<std::string>();
  return node.value("attr", fallback);
}

/// Replace \p dest's recorded element types with \p src's, but only when every
/// one of src's entries has the same type. sorted()/reversed() permute their
/// argument, so a per-position copy would misattribute the elements of a
/// heterogeneous list; a homogeneous one is permutation-invariant.
static void copy_homogeneous_elem_types(
  element_type_registry &registry,
  const std::string &src,
  const std::string &dest)
{
  if (registry.uniform_element_type(src).is_nil())
    return;

  registry.assign_from(src, dest);
}

/// A float constant, or one negated or made positive.
static bool is_float_literal(const nlohmann::json &node)
{
  if (node.value("_type", "") == "UnaryOp")
  {
    const std::string op =
      node.contains("op") ? node["op"].value("_type", "") : std::string();
    return (op == "USub" || op == "UAdd") && node.contains("operand") &&
           is_float_literal(node["operand"]);
  }
  return node.value("_type", "") == "Constant" && node.contains("value") &&
         node["value"].is_number_float();
}

/// The registry id of the list the lowered \p call receives as its first
/// argument, or empty when that argument is not a list symbol.
static std::string first_list_arg_id(const exprt &call)
{
  if (!call.is_function_call())
    return {};
  const auto &args = to_code_function_call(to_code(call)).arguments();
  if (
    args.empty() || !args[0].is_symbol() ||
    !type_handler::is_list_type(args[0].type()))
    return {};
  return args[0].identifier().as_string();
}

/// A list literal is converted into a temporary list, which the lowered
/// \p call receives as its first argument (#10462).
static void copy_list_literal_elem_types(
  element_type_registry &registry,
  const nlohmann::json &literal,
  const exprt &call,
  const std::string &dest)
{
  const std::string src = first_list_arg_id(call);
  if (src.empty())
    return;
  // The literal's ints are promoted to float when it also holds a float, so a
  // float list is only known to hold floats when every element is one.
  const auto &elts = literal["elts"];
  if (
    is_floatbv_type(scalar_probe_type(registry.uniform_element_type(src))) &&
    !std::all_of(elts.begin(), elts.end(), is_float_literal))
    return;
  copy_homogeneous_elem_types(registry, src, dest);
}

/// Copy the element types of the list named \p name, whose registry id is
/// \p src, to \p dest. A list with nothing recorded, such as one a
/// nondet_list builder returns, still declares its element type in its
/// annotation, which reads of the list itself use. Record that type for
/// \p dest so reads of the result are typed the same way (#10323).
static void copy_named_list_elem_types(
  python_converter &converter,
  element_type_registry &registry,
  const nlohmann::json &name,
  const std::string &src,
  const std::string &dest)
{
  if (registry.size(src) != 0)
  {
    copy_homogeneous_elem_types(registry, src, dest);
    return;
  }
  const typet elem_type = python_list_detail::get_elem_type_from_annotation(
    json_utils::get_var_value(
      name["id"].get<std::string>(),
      converter.current_function_name(),
      converter.ast()),
    converter.get_type_handler());
  if (elem_type != typet())
    registry.record(dest, std::string(), elem_type);
}

/// sorted()/reversed()/list() reorder or copy their argument, they do not
/// retype it, so the result's elements are the argument's. Without this the
/// runtime path leaves the result untyped and a tuple element reads back as an
/// int -- `for u, v in sorted(d, key=d.__getitem__)` then fails to unpack.
/// Only reached when nothing more precise has typed the destination.
const nlohmann::json *
python_converter::reordering_builtin_arg(const nlohmann::json &call)
{
  if (
    !call.is_object() || !call.contains("func") || !call["func"].is_object() ||
    call["func"].value("_type", "") != "Name")
    return nullptr;

  const std::string builtin = call["func"].value("id", "");
  if (builtin != "sorted" && builtin != "reversed" && builtin != "list")
    return nullptr;

  if (!call.contains("args") || call["args"].empty())
    return nullptr;

  return &call["args"][0];
}

void python_converter::copy_elem_types_from_reordering_builtin(
  const nlohmann::json &call_node,
  const exprt &call,
  const std::string &lhs_id)
{
  const nlohmann::json *arg_p = reordering_builtin_arg(call_node);
  if (arg_p == nullptr)
    return;
  const auto &arg = *arg_p;

  if (arg.value("_type", "") == "Name")
  {
    symbol_id arg_sid = create_symbol_id();
    arg_sid.set_object(arg["id"].get<std::string>());
    copy_named_list_elem_types(
      *this, element_type_registry_, arg, arg_sid.to_string(), lhs_id);
    return;
  }

  if (arg.value("_type", "") == "List")
  {
    copy_list_literal_elem_types(element_type_registry_, arg, call, lhs_id);
    return;
  }

  if (arg.value("_type", "") != "Call")
    return;

  // The dict-iterating form: the preprocessor rewrites `sorted(d, ...)` to
  // `sorted(d.keys(), ...)`, so the argument is a call, not a name.
  const std::string component =
    arg.contains("func") && arg["func"].value("_type", "") == "Attribute" &&
        arg["func"]["value"].value("_type", "") == "Name"
      ? arg["func"].value("attr", "")
      : std::string();
  if (component != "keys" && component != "values")
  {
    // Any other call argument reaches the lowered call bound to a temporary,
    // or as the nested call itself.
    std::string src = first_list_arg_id(call);
    if (src.empty() && call.is_function_call())
    {
      const auto &args = to_code_function_call(to_code(call)).arguments();
      if (!args.empty())
        src = returned_list_id(args[0]);
    }
    if (!src.empty())
      copy_homogeneous_elem_types(element_type_registry_, src, lhs_id);
    return;
  }

  symbol_id dict_sid = create_symbol_id();
  dict_sid.set_object(arg["func"]["value"]["id"].get<std::string>());
  // Named local, not a temporary argument: GCC's -Wdangling-reference flags
  // binding a reference to a call whose arguments are temporaries, even though
  // get_internal_list_id returns into a static map.
  const std::string dict_id = dict_sid.to_string();
  const std::string &src =
    python_dict_handler::get_internal_list_id(dict_id, component == "keys");
  copy_homogeneous_elem_types(element_type_registry_, src, lhs_id);
}

// A float returned into an int-typed name widens the name, as a float
// expression assigned to it does in adjust_statement_types. Binding the call's
// result to the int slot would truncate it (#8417).
void python_converter::widen_int_target_for_float_call(
  exprt &lhs,
  const exprt &rhs,
  bool is_ctor_call)
{
  if (
    is_ctor_call || !lhs.is_symbol() ||
    !is_floatbv_type(scalar_probe_type(rhs.type())) ||
    !is_bv_type(scalar_probe_type(lhs.type())))
    return;
  lhs.type() = rhs.type();
  update_symbol(lhs);
}

// A result stored to an Optional of its own type, or a None result (#10075),
// must be wrapped, so the call writes a temporary first (#9055). Another type
// would need a conversion that loses the result's type, so it is refused.
void python_converter::wrap_call_result_in_optional(
  const nlohmann::json &ast_node,
  const exprt &lhs,
  exprt &rhs,
  const locationt &location,
  codet &target_block)
{
  if (!type_utils::is_optional_struct(lhs.type()) || rhs.type() == lhs.type())
    return;
  const typet &value_type =
    to_struct_type(lhs.type()).get_component("value").type();
  if (!type_utils::is_none_type(rhs.type()))
  {
    // A pointer result may encode None as NULL, so it is stored unwrapped.
    if (rhs.type().is_pointer())
      return;
    if (value_type != rhs.type())
      throw std::runtime_error(
        "storing a call result into an Optional of another type is not yet "
        "supported");
  }

  symbolt &result =
    create_tmp_symbol(ast_node, "$call_result$", rhs.type(), exprt());
  code_declt result_decl(symbol_expr(result));
  result_decl.location() = location;
  target_block.copy_to_operands(result_decl);
  rhs.op0() = symbol_expr(result);
  target_block.copy_to_operands(rhs);

  code_assignt store(lhs, wrap_in_optional(symbol_expr(result), lhs.type()));
  store.location() = location;
  rhs = store;
}

/// T of a `list[T]` or `List[T]` annotation whose T is a plain name, else nil.
static typet
list_annotation_elem_type(const nlohmann::json &ann, const type_handler &th)
{
  if (
    !ann.is_object() || ann.value("_type", "") != "Subscript" ||
    !ann["value"].is_object() || !ann["slice"].is_object())
    return typet();
  const std::string container = ann["value"].value("id", "");
  const std::string elem = ann["slice"].value("id", "");
  if ((container != "list" && container != "List") || elem.empty())
    return typet();
  return th.get_typet(elem);
}

/// Records the element type of a list-returning call's target from the
/// callee's `-> list[T]` annotation or, failing that, from the target's own
/// `x: list[T]` annotation. The second covers a callee whose body is not
/// converted yet, such as the nondet list builders, whose results the
/// preprocessor annotates.
void python_converter::record_annotated_list_elem_type(
  const nlohmann::json &ast_node,
  const std::string &lhs_id)
{
  typet elem_type;
  if (
    ast_node.contains("value") && ast_node["value"].contains("func") &&
    ast_node["value"]["func"].is_object())
  {
    const auto &func_ref = ast_node["value"]["func"];
    const std::string func_name =
      func_ref.value("id", func_ref.value("attr", ""));
    const auto &func_def =
      func_name.empty()
        ? nlohmann::json()
        : json_utils::try_find_function((*ast_json)["body"], func_name);
    if (!func_def.empty() && func_def.contains("returns"))
      elem_type = list_annotation_elem_type(func_def["returns"], type_handler_);
  }
  if (elem_type == typet() && ast_node.contains("annotation"))
    elem_type =
      list_annotation_elem_type(ast_node["annotation"], type_handler_);
  if (elem_type != typet())
    element_type_registry_.record(lhs_id, std::string(), elem_type);
}

/// Whether \p call is a `deque()` given no iterable, so its model's `list[int]`
/// annotation describes no element.
static bool is_empty_deque_call(const code_function_callt &call)
{
  const symbol_id callee =
    symbol_id::from_string(call.function().identifier().as_string());
  return callee.get_function() == "deque" &&
         model_path::is_model(callee.get_filename(), "collections.py") &&
         !call.arguments().empty() && call.arguments()[0].is_zero();
}

/// The symbol the textually last `return` of \p code that returns one hands
/// back, at any depth, else nil. A function that returns a list from inside a
/// loop and None after it ends in `return None`.
static exprt last_returned_symbol(const exprt &code)
{
  if (
    code.id() == "code" && to_code(code).get_statement() == "return" &&
    code.operands().size() == 1 && code.op0().is_symbol())
    return code.op0();
  exprt found = nil_exprt();
  for (const exprt &op : code.operands())
    if (exprt ret = last_returned_symbol(op); !ret.is_nil())
      found = ret;
  return found;
}

static exprt last_returned_symbol(const symbolt *function)
{
  return function ? last_returned_symbol(function->get_value()) : nil_exprt();
}

void python_converter::handle_function_call_rhs(
  const nlohmann::json &ast_node,
  symbolt *lhs_symbol,
  exprt &lhs,
  exprt &rhs,
  const locationt &location,
  bool is_ctor_call,
  codet &target_block)
{
  if (is_ctor_call)
  {
    std::string func_name = ast_node_name(ast_node["value"]["func"]);

    if (base_ctor_called.count(func_name))
    {
      auto class_node = json_utils::find_class((*ast_json)["body"], func_name);
      func_name = ast_node_name(class_node["bases"][0], func_name);
    }
    base_ctor_called.clear();

    update_instance_from_self(func_name, func_name, lhs_symbol->id.as_string());
  }
  else
  {
    // The callee may not be in the symbol table yet when the called
    // function is defined later in the module than its call site (a forward
    // reference, e.g. `def f(): w = make()` with `make` defined afterwards).
    // The block below only propagates instance-attribute type hints from the
    // callee's return object to the LHS; it does not affect the GOTO call
    // itself, which is built from the function identifier elsewhere. When the
    // callee symbol is not available yet, skip the best-effort copy instead of
    // aborting.
    symbolt *func_symbol =
      symbol_table_.find_symbol(rhs.op1().identifier().c_str());
    if (
      func_symbol && !static_cast<const code_typet &>(func_symbol->get_type())
                        .return_type()
                        .is_empty())
    {
      if (
        auto ret = get_return_from_func(func_symbol->id.c_str()); !ret.is_nil())
      {
        copy_instance_attributes(
          ret.op0().identifier().as_string(), lhs_symbol->id.as_string());
      }
    }
  }

  // Copy attributes from function arguments
  if (!is_ctor_call)
  {
    const code_function_callt &call =
      static_cast<const code_function_callt &>(rhs);
    for (const auto &arg : call.arguments())
    {
      const exprt *arg_ptr = &arg;
      if (arg.is_address_of())
        arg_ptr = &arg.op0();

      if (arg_ptr->is_symbol())
      {
        copy_instance_attributes(
          arg_ptr->identifier().as_string(), lhs_symbol->id.as_string());
      }
    }
  }

  // Stage 1 object-model migration (#3067): the callee now returns a class
  // *reference* (`Cls*`), but the assignment target may still have been typed
  // as the value struct `Cls` — the annotator infers a value-struct type for an
  // RHS it cannot see through (an imported function, or a subscript dispatching
  // to `__getitem__` that returns `self`). Binding `rhs.op0() = lhs` then
  // stores a pointer into a struct slot, and the later `lhs.field` read trips
  // value-set's make_member assertion (#4513/#4514, transitive-imports). Retype
  // the target to the returned `Cls*` so the reference is bound directly and
  // the field read auto-dereferences, matching the other migrated assignment
  // paths. Restricted to a plain symbol target (`x = ...`): for a
  // subscript/attribute target `lhs_symbol` is the *container/base* symbol
  // while `lhs` is the element/member expression, so retyping `lhs_symbol`
  // would corrupt the whole container — the sibling migrations guard on a Name
  // target for the same reason.
  if (!is_ctor_call)
    bind_class_reference(lhs_symbol, lhs, rhs);

  widen_int_target_for_float_call(lhs, rhs, is_ctor_call);

  // Set return destination
  if (!rhs.type().is_empty() && !is_ctor_call)
  {
    rhs.op0() = lhs;
    wrap_call_result_in_optional(ast_node, lhs, rhs, location, target_block);
  }

  // Special handling for list return type
  if (type_handler::is_list_type(rhs.type()))
  {
    if (
      const exprt ret =
        last_returned_symbol(symbol_table_.find_symbol(rhs.op1().identifier()));
      !ret.is_nil())
    {
      element_type_registry_.assign_from(
        ret.identifier().as_string(), lhs.identifier().as_string());
    }

    // If nothing is recorded for the LHS yet
    // e.g. the list was passed through as a parameter inside the function,
    // fall back to the called function's return-type annotation
    // to determine the element type.
    const std::string &lhs_id = lhs.identifier().as_string();
    copy_elem_types_from_reordering_builtin(ast_node["value"], rhs, lhs_id);
    if (element_type_registry_.size(lhs_id) == 0)
      record_annotated_list_elem_type(ast_node, lhs_id);
    if (is_empty_deque_call(to_code_function_call(to_code(rhs))))
      element_type_registry_.assign_placeholder(
        lhs_id, type_handler_.get_typet(std::string("int")));

    typet l_type = type_handler_.get_list_type();
    symbolt &tmp_var_symbol =
      create_tmp_symbol(ast_node, "tmp_var", l_type, gen_zero(l_type));

    code_declt tmp_var_decl(symbol_expr(tmp_var_symbol));
    tmp_var_decl.location() = get_location_from_decl(ast_node);
    target_block.copy_to_operands(tmp_var_decl);

    rhs.op0() = symbol_expr(tmp_var_symbol);
    target_block.copy_to_operands(rhs);

    code_assignt code_assign(lhs, symbol_expr(tmp_var_symbol));
    code_assign.location() = location;
    rhs = code_assign;
  }

  target_block.copy_to_operands(rhs);
  reject_nonconstant_numpy_view_write(first_assign_target(ast_node));
}

exprt python_converter::handle_string_literal_rhs(
  const nlohmann::json &ast_node,
  const std::string &lhs_type,
  const exprt &rhs)
{
  if (lhs_type != "str" || !is_bv_type(scalar_probe_type(rhs.type())))
    return rhs;

  if (
    ast_node["value"]["_type"] != "Constant" ||
    !ast_node["value"]["value"].is_string())
    return rhs;

  std::string str_value = ast_node["value"]["value"].get<std::string>();

  typet string_type =
    type_handler_.build_array(char_type(), str_value.length() + 1);
  exprt str_array = gen_zero(string_type);

  for (size_t i = 0; i < str_value.length(); ++i)
  {
    BigInt char_val(static_cast<unsigned char>(str_value[i]));
    exprt char_expr = constant_exprt(
      integer2binary(char_val, 8), integer2string(char_val), char_type());
    str_array.operands().at(i) = char_expr;
  }

  return str_array;
}

symbolt python_converter::create_assigned_symbol(
  const std::string &module,
  const std::string &name,
  const symbol_id &sid,
  const locationt &location,
  const typet &type,
  bool is_global) const
{
  // A `global` name whose module binding comes later in the source is still
  // the module's variable (#4669).
  symbolt symbol = create_symbol(
    module,
    name,
    is_global ? sid.global_to_string() : sid.to_string(),
    location,
    type);
  symbol.lvalue = true;
  // Module-level Python globals are not file-local (see
  // preregister_global_variables). Function-local annotated assigns stay
  // file-local.
  symbol.file_local = !current_func_name_.empty() && !is_global;
  symbol.is_extern = false;
  return symbol;
}

bool python_converter::is_global_variable(const symbol_id &sid) const
{
  for (const std::string &s : global_declarations)
  {
    if (s == sid.global_to_string())
      return true;
  }
  return false;
}

static bool any_child(
  const nlohmann::json &node,
  const std::string &name,
  bool (*pred)(const nlohmann::json &, const std::string &))
{
  return node.is_structured() &&
         std::any_of(node.begin(), node.end(), [&](const auto &child) {
           return pred(child, name);
         });
}

/// `name = v`, `name: T = v` or `name op= v`: the forms whose target resolves
/// through redirect_nonlocal.
static bool is_plain_rebind(const nlohmann::json &node, const std::string &name)
{
  const std::string kind = node.value("_type", "");
  if (kind == "Assign")
    return node.value("targets", nlohmann::json()).size() == 1 &&
           is_name(node["targets"][0], name);
  return (kind == "AnnAssign" || kind == "AugAssign") &&
         is_name(node.value("target", nlohmann::json()), name);
}

/// Whether @p node binds @p name through a string field: a def, class, except
/// handler, import alias or match capture.
static bool binds_by_field(const nlohmann::json &node, const std::string &name)
{
  for (const char *key : {"name", "asname"})
    if (node.contains(key) && node[key].is_string() && node[key] == name)
      return true;
  return false;
}

/// Whether @p node binds @p name other than by a plain rebind. Nested defs,
/// classes and lambdas are scopes of their own.
static bool
binds_name_otherwise(const nlohmann::json &node, const std::string &name)
{
  if (node.is_object())
  {
    const std::string kind = node.value("_type", "");
    if (
      kind == "FunctionDef" || kind == "AsyncFunctionDef" || kind == "ClassDef")
      return binds_by_field(node, name);
    if (kind == "Lambda")
      return false;
    if (is_plain_rebind(node, name))
      return binds_name_otherwise(node.value("value", nlohmann::json()), name);
    if (kind == "Name")
      return node.value("id", "") == name &&
             node.value("ctx", nlohmann::json::object()).value("_type", "") !=
               "Load";
    if (binds_by_field(node, name))
      return true;
  }
  return any_child(node, name, binds_name_otherwise);
}

static bool mentions_name(const nlohmann::json &node, const std::string &name)
{
  return is_name(node, name) || any_child(node, name, mentions_name);
}

/// Whether @p node uses @p func other than by calling it, so that it may run
/// after the frame owning its nonlocal names has returned. Another nested
/// scope may itself outlive the frame, so any mention there counts.
static bool used_uncalled(const nlohmann::json &node, const std::string &func)
{
  if (is_name(node, func))
    return true;
  const std::string kind = node.is_object() ? node.value("_type", "") : "";
  if (
    kind == "Lambda" ||
    ((kind == "FunctionDef" || kind == "AsyncFunctionDef") &&
     node.value("name", "") != func))
    return mentions_name(node, func);
  if (kind == "Call" && is_name(node.value("func", nlohmann::json()), func))
    return used_uncalled(node.value("args", nlohmann::json()), func) ||
           used_uncalled(node.value("keywords", nlohmann::json()), func);
  return any_child(node, func, used_uncalled);
}

void python_converter::declare_nonlocal(const nlohmann::json &element)
{
  const std::size_t sep = current_func_name_.rfind("@F@");
  if (
    sep == std::string::npos || !current_class_name_.empty() ||
    enclosing_function_node_ == nullptr)
    throw std::runtime_error(
      "nonlocal statements are only supported in a function nested directly "
      "in another function");

  const std::string outer = current_func_name_.substr(0, sep);
  const std::string inner = current_func_name_.substr(sep + 3);
  const nlohmann::json &inner_node = *enclosing_function_node_;
  const nlohmann::json outer_node = json_utils::find_function_by_path(
    *ast_json, json_utils::split_function_path(outer));
  // The enclosing local lives in the enclosing frame, so a function that can
  // outlive that frame has nothing to write to.
  if (
    !outer_node.is_object() ||
    !inner_node.value("decorator_list", nlohmann::json()).empty() ||
    used_uncalled(outer_node.value("body", nlohmann::json()), inner))
    throw std::runtime_error(
      "nonlocal statements are only supported in a nested function that is "
      "only called, not decorated, stored, passed or returned");

  for (const auto &item : element["names"])
  {
    const std::string name = item.get<std::string>();
    symbol_id local = create_symbol_id();
    local.set_object(name);
    symbol_id target(current_python_file, "", outer);
    target.set_object(name);
    if (!symbol_table_.find_symbol(target.to_string()))
      throw std::runtime_error(
        "nonlocal '" + name +
        "' is only supported for a variable the enclosing function binds "
        "before the nested def");
    if (binds_name_otherwise(inner_node.value("body", nlohmann::json()), name))
      throw std::runtime_error(
        "nonlocal '" + name +
        "' is only supported when the nested function rebinds it by plain "
        "assignment");
    nonlocal_scopes_[local.to_string()] = outer;
    nonlocal_targets_.insert(target.to_string());
  }
}

void python_converter::redirect_nonlocal(symbol_id &sid) const
{
  auto it = nonlocal_scopes_.find(sid.to_string());
  if (it != nonlocal_scopes_.end())
    sid.set_function(it->second);
}

// np.ravel(a): the array is the call's first argument (this is the shape
// the preprocessor's .flat rewrite always produces). a.ravel(): the array
// is the Attribute's own receiver. Empty if unresolvable.
nlohmann::json python_converter::get_ravel_receiver_node(
  const nlohmann::json &ravel_call) const
{
  if (!ravel_call["func"].contains("value"))
    return nlohmann::json();

  const nlohmann::json &func_value = ravel_call["func"]["value"];
  const bool is_module_form =
    func_value.is_object() && func_value.value("_type", "") == "Name" &&
    is_imported_numpy_module_alias(*ast_json, func_value.value("id", ""));

  if (!is_module_form)
    return func_value;

  if (
    ravel_call.contains("args") && ravel_call["args"].is_array() &&
    !ravel_call["args"].empty())
    return ravel_call["args"][0];

  return nlohmann::json();
}

bool python_converter::is_numpy_ravel_receiver(
  const nlohmann::json &ravel_call) const
{
  const nlohmann::json receiver = get_ravel_receiver_node(ravel_call);
  const std::string receiver_name = root_name_from_subscript(receiver);
  if (receiver_name.empty())
    return false;

  const std::string receiver_id = resolve_name_symbol_id(receiver_name);
  return !receiver_id.empty() &&
         (numpy_array_symbols_.count(receiver_id) != 0 ||
          numpy_view_copy_sources_.count(receiver_id) != 0);
}

namespace
{
// True when a ravel Call node carries an order argument (positional or
// keyword), regardless of its literal value. Same scope limit as
// try_build_ravel_pointer_view: order='F' (or anything but the default)
// flattens column-major and is a copy in real NumPy, not the pointer view
// -- a directly-written a.ravel('F')[i] or np.ravel(a, order='F')[i] must
// not match flat_subscript_receiver_node. The `.flat` rewrite that
// function's main target never carries an order argument itself (`.flat`
// always iterates C-order), so this only ever declines a genuine
// explicit-order ravel call.
//
// This checks the raw, unrewritten Call node -- unlike
// numpy_call_expr::handle_ravel_pointer_view_attempt(), which only ever
// sees a call already normalised to module form by
// build_numpy_method_rewrite_node (receiver spliced in as args[0]) --
// so a directly-written method call still has order at args[0], not
// args[1]: is_module_form must be checked before picking the threshold.
bool ravel_call_has_order_arg(
  const nlohmann::json &ast,
  const nlohmann::json &value_node)
{
  const bool is_module_form =
    value_node.contains("func") && value_node["func"].contains("value") &&
    value_node["func"]["value"].is_object() &&
    value_node["func"]["value"].value("_type", "") == "Name" &&
    is_imported_numpy_module_alias(
      ast, value_node["func"]["value"].value("id", ""));
  const std::size_t order_index = is_module_form ? 1 : 0;

  if (
    value_node.contains("args") && value_node["args"].is_array() &&
    value_node["args"].size() > order_index)
    return true;

  return value_node.contains("keywords") && value_node["keywords"].is_array() &&
         std::any_of(
           value_node["keywords"].begin(),
           value_node["keywords"].end(),
           [](const nlohmann::json &kw) {
             return kw.value("_type", "") == "keyword" &&
                    !kw["arg"].is_null() && kw["arg"] == "order";
           });
}
} // namespace

// Detects Subscript(value=Call(ravel(a)), slice=i) -- the shape every
// .flat access (read or assignment target) is rewritten to -- and returns
// a's receiver node, or a null json if the shape doesn't match or a isn't a
// tracked numpy array/view. Shared by try_handle_flat_index_assignment and
// try_build_flat_index_read.
nlohmann::json python_converter::flat_subscript_receiver_node(
  const nlohmann::json &subscript_node) const
{
  if (
    subscript_node.value("_type", "") != "Subscript" ||
    !subscript_node.contains("value") || !subscript_node.contains("slice"))
    return nlohmann::json();

  const nlohmann::json &value_node = subscript_node["value"];
  if (
    value_node.value("_type", "") != "Call" || !value_node.contains("func") ||
    value_node["func"].value("_type", "") != "Attribute" ||
    value_node["func"].value("attr", "") != "ravel" ||
    !is_numpy_ravel_receiver(value_node) ||
    ravel_call_has_order_arg(*ast_json, value_node))
    return nlohmann::json();

  return get_ravel_receiver_node(value_node);
}

// a.flat[i] = x: target here is really Subscript(value=Call(ravel(a)),
// slice=i) -- see extract_target_name's comment for why that shape has no
// symbol id to extract the normal way. Handled as a special case ahead of
// the generic Subscript-target path: builds a's flat pointer view inline
// (try_build_flat_index_assignment_target, same eligibility/math as
// np.ravel(a) itself) and emits the write directly, bypassing the
// symbol-based lhs machinery entirely. Returns false (handles nothing) for
// any shape flat_subscript_receiver_node doesn't recognise (including a
// non-numpy-tracked receiver), leaving those to extract_target_name's
// existing "not supported" diagnostic.
bool python_converter::try_handle_flat_index_assignment(
  const nlohmann::json &ast_node,
  const nlohmann::json &target,
  codet &target_block)
{
  const nlohmann::json receiver = flat_subscript_receiver_node(target);
  if (receiver.is_null())
    return false;

  // a.flat[i] = x has no Subscript target for reject_unsafe_numpy_view_target
  // to walk (the target is a rewritten ravel Call), but the write is exactly
  // as unsafe as a[i] = x would be if some other live view still depends on
  // a's current storage -- apply the same check against the resolved root.
  const std::string root_name = root_name_from_subscript(receiver);
  if (!root_name.empty())
  {
    const std::string root_id = resolve_name_symbol_id(root_name);
    if (!root_id.empty())
    {
      reject_unsafe_numpy_view_write_to(root_id);
    }
  }

  exprt array_expr = get_expr(receiver);
  python_list list(*this, ast_node);
  std::optional<exprt> lhs =
    list.try_build_flat_index_assignment_target(array_expr, target["slice"]);
  if (!lhs)
    throw std::runtime_error(
      "TypeError: mutation through .flat is not supported");

  is_converting_rhs = true;
  exprt rhs = get_expr(ast_node["value"]);
  is_converting_rhs = false;

  code_assignt assign(*lhs, rhs);
  assign.location() = get_location_from_decl(ast_node);
  target_block.copy_to_operands(assign);
  return true;
}

// a.flat[i] (read): the generic Subscript path nulls current_lhs before
// converting the base, which correctly makes np.ravel(a) decline its own
// pointer-view path and fall back to an independent copy for a genuinely
// nested use -- but that copy is reconstructed from a's *literal*
// declaration, stale against any runtime mutation of a since
// (flat_mutation_source_write_success). Reading through the same pointer
// math the assignment-target path uses
// (try_build_flat_index_assignment_target, used here as an rvalue) keeps
// this observing a's live buffer like every other pointer view. Returns
// nullopt for any shape flat_subscript_receiver_node doesn't recognise, and
// the generic Subscript path handles it unchanged.
std::optional<exprt>
python_converter::try_build_flat_index_read(const nlohmann::json &element)
{
  const nlohmann::json receiver = flat_subscript_receiver_node(element);
  if (receiver.is_null())
    return std::nullopt;

  exprt *saved_lhs = current_lhs;
  current_lhs = nullptr;
  exprt array_expr = get_expr(receiver);
  current_lhs = saved_lhs;

  python_list list(*this, element);
  return list.try_build_flat_index_assignment_target(
    array_expr, element["slice"]);
}

std::string
python_converter::extract_target_name(const nlohmann::json &target) const
{
  const auto &target_type = target["_type"];

  if (target_type == "Name")
    return target["id"].get<std::string>();
  else if (target_type == "Attribute")
    return target["attr"].get<std::string>();
  else if (target_type == "Subscript")
    // Recurse through nested Subscripts (e.g. board[0][0] = x) to reach the
    // root container's Name/Attribute, which carries the symbol id.
    //
    // a.flat[i] = x and np.ravel(a)[i] = x hit this recursion too (the
    // preprocessor rewrites every .flat access to np.ravel(a)): the value
    // here is a Call, with no symbol id to extract the normal way. That
    // shape is fully handled earlier, by try_handle_flat_index_assignment
    // (called ahead of extract_target_name in the Assign dispatch), which
    // either builds the write directly or throws its own diagnostic --
    // this recursion is never reached for it.
    return extract_target_name(target["value"]);

  throw std::runtime_error(
    "Unsupported assignment target type: " + target_type.get<std::string>());
}

std::string python_converter::annotated_optional_class(
  const nlohmann::json &annotation) const
{
  const std::string cls = type_utils::optional_inner_name(annotation);
  if (cls.empty() || !json_utils::is_class(cls, *ast_json))
    return "";
  return cls;
}

void python_converter::preregister_global_variables(
  const nlohmann::json &ast_body)
{
  // Pre-register module-level annotated variable symbols so that class methods
  // can reference globals declared later in the source (Python LEGB rule).
  // Only annotated assignments (AnnAssign) carry enough type information for
  // symbol registration; plain Assign without annotation is skipped via the
  // nil-type guard below.
  for (const auto &element : ast_body)
  {
    if (element.value("_type", "") != "AnnAssign")
      continue;

    // Skip implicitly inferred annotations (plain Assign converted by the
    // annotator). Only preregister variables that the user explicitly annotated
    // (e.g., `x: SomeClass = ...`). An inferred global like `l = [1, 2, 3]`
    // is registered only when a read reaches it first (find_global_symbol).
    if (element.value("_inferred_annotation", false))
      continue;

    // Skip union-type forward declarations (e.g., `x: str | datetime`).
    // These are bare declarations with no value and the union type cannot be
    // reliably resolved at this stage. The variable will be registered when
    // the actual assignment is processed (after imports are loaded).
    if (
      element.contains("annotation") && !element["annotation"].is_null() &&
      element["annotation"].value("_type", "") == "BinOp" &&
      element.contains("value") && element["value"].is_null())
      continue;

    if (!element.contains("target"))
      continue;

    const auto &target = element["target"];
    if (!target.contains("id"))
      continue;

    const std::string var_name = target["id"].get<std::string>();

    symbol_id sid(current_python_file, "", "");
    sid.set_object(var_name);

    if (symbol_table_.find_symbol(sid.to_string()))
      continue;

    typet var_type;
    // None/Optional unification (#4653/#4796), step B: a global annotated
    // `Optional[Class]` / `Class | None` is a nullable class reference;
    // register it as `Class*` (a zeroable NULL pointer) so it unifies with the
    // pointer instances assigned to it, instead of the legacy pointer-width
    // None handle. The class struct is completed by the main class-build loop;
    // the global's own value (NULL) needs no complete struct, so no build is
    // required here.
    std::string opt_cls;
    if (element.contains("annotation"))
      opt_cls = annotated_optional_class(element["annotation"]);
    if (!opt_cls.empty())
    {
      typet st = type_handler_.get_typet(opt_cls);
      if (st.id() == "symbol" || st.is_struct())
        var_type = gen_pointer_type(st);
    }
    // A default-constructed typet has an empty id (""), which is neither "nil"
    // nor "empty"; the Optional path above only sets var_type for nullable
    // class annotations. For every other annotated global, resolve its real
    // type with extract_type_info so the symbol is pre-registered correctly:
    // a method that references a module global declared later in the file
    // (Python LEGB) must resolve to this symbol (e.g. `counter: int =
    // nondet_int()` — github_3851_4), and a `str` global must be char[N], not
    // an empty placeholder that later decays to char* and forces a runtime
    // strlen on subscript (github_2885).
    if (var_type.is_nil() || var_type.id().empty())
    {
      try
      {
        var_type = extract_type_info(element).second;
      }
      catch (const std::exception &e)
      {
        // Type not yet resolvable (e.g., from an unprocessed import). Skip for
        // now; the variable will be registered when the assignment is processed
        // after imports are loaded.
        log_warning(
          "preregister_global_variables: skipping '{}' ({})",
          element["target"].value("id", "<unknown>"),
          e.what());
        continue;
      }
    }

    // Object-model migration (#3067/#4773): a plain user-class global
    // (`m: C`, whose value is a constructor/call/alias) is registered as a
    // migrated `C*` reference by get_var_assign, NOT here. Pre-registering a
    // speculative `C*` corrupts that construction — it surfaces as
    // "Unexpected type in int/ptr typecast" at SMT encoding
    // (github_4541/github_2997). Skip user-class structs and let get_var_assign
    // register them. An Optional[C] global took the opt_cls pointer path above
    // and is intentionally kept: it is a pointer, not a struct, so it is not
    // caught here.
    if (is_user_class_struct_type(var_type))
      continue;
    // Skip when no usable type resolved (empty/nil placeholder, e.g. a bare
    // annotation whose type is not yet known); get_var_assign registers it
    // later with the real type.
    if (var_type.is_nil() || var_type.is_empty() || var_type.id().empty())
      continue;

    locationt location = get_location_from_decl(element);
    std::string module_name =
      current_python_file.substr(0, current_python_file.find_last_of("."));

    symbolt symbol =
      create_symbol(module_name, var_name, sid.to_string(), location, var_type);
    symbol.lvalue = true;
    // Module-level Python globals are not file-local: they are visible
    // across the entire program. rw_set.cpp uses (mode == "Python" &&
    // !file_local) to recognise them as race-eligible shared state,
    // since the Python frontend leaves static_lifetime=false to avoid
    // the C-side static-init pass picking up its const-prop snapshot.
    symbol.file_local = false;
    symbol.is_extern = false;

    symbol_table_.move_symbol_to_context(symbol);
  }
}

std::string python_converter::flow_lvalue_path(const nlohmann::json &node) const
{
  if (!node.is_object())
    return "";
  const std::string k = node.value("_type", "");
  if (k == "Name" && node.contains("id") && node["id"].is_string())
    return node["id"].get<std::string>();
  if (
    k == "Attribute" && node.contains("attr") && node["attr"].is_string() &&
    node.contains("value") && node["value"].is_object() &&
    node["value"].value("_type", "") == "Name" &&
    node["value"].contains("id") && node["value"]["id"].is_string())
    return node["value"]["id"].get<std::string>() + "." +
           node["attr"].get<std::string>();
  return "";
}

std::string python_converter::flow_rhs_class(const nlohmann::json &rhs) const
{
  if (!rhs.is_object())
    return "";
  const std::string k = rhs.value("_type", "");
  if (
    k == "Call" && rhs.contains("func") && rhs["func"].is_object() &&
    rhs["func"].value("_type", "") == "Name" && rhs["func"].contains("id") &&
    rhs["func"]["id"].is_string())
  {
    const std::string cls = rhs["func"]["id"].get<std::string>();
    return json_utils::is_class(cls, *ast_json) ? cls : std::string();
  }
  if (k == "Name" && rhs.contains("id") && rhs["id"].is_string())
  {
    auto it = flow_class_map_.find(rhs["id"].get<std::string>());
    if (it != flow_class_map_.end())
      return it->second;
  }
  return "";
}

/// How many nodes under @p node store or delete an attribute named @p attr.
static size_t
attribute_stores(const nlohmann::json &node, const std::string &attr)
{
  size_t stores = node.is_object() && node.value("_type", "") == "Attribute" &&
                  node.value("attr", "") == attr && node.contains("ctx") &&
                  node["ctx"].value("_type", "") != "Load";
  for (const auto &child : node)
    if (child.is_structured())
      stores += attribute_stores(child, attr);
  return stores;
}

/// How many targets of the top-level assignments of the `__init__` of a class
/// in @p body are an attribute named @p attr.
static size_t
init_attribute_stores(const nlohmann::json &body, const std::string &attr)
{
  const auto is_store = [&attr](const nlohmann::json &target) {
    return target.value("_type", "") == "Attribute" &&
           target.value("attr", "") == attr;
  };
  size_t stores = 0;
  for (const auto &cls : body)
  {
    if (cls.value("_type", "") != "ClassDef")
      continue;
    for (const auto &method : cls["body"])
      if (method.value("name", "") == "__init__")
        for (const auto &stmt : method["body"])
        {
          const nlohmann::json targets =
            stmt.value("_type", "") == "AnnAssign"
              ? nlohmann::json::array({stmt["target"]})
              : stmt.value("targets", nlohmann::json::array());
          stores += std::count_if(targets.begin(), targets.end(), is_store);
        }
  }
  return stores;
}

std::string python_converter::held_instance_class(const nlohmann::json &rhs)
{
  const std::string attr = rhs.value("attr", "");
  const size_t init_stores = init_attribute_stores((*ast_json)["body"], attr);
  if (init_stores == 0)
    return "";
  const typet type = probe_expr(rhs).type();
  if (
    !is_user_class_struct_type(type) ||
    attribute_stores(*ast_json, attr) != init_stores)
    return "";
  return class_name_of(type);
}

exprt python_converter::held_instance_reference(
  const nlohmann::json &ast_node,
  const nlohmann::json &target,
  const exprt &rhs)
{
  if (
    target.value("_type", "") != "Name" || !ast_node.contains("value") ||
    ast_node["value"].value("_type", "") != "Attribute" ||
    !is_user_class_struct_type(rhs.type()) ||
    held_instance_class(ast_node["value"]).empty())
    return rhs;
  return gen_address_of(rhs);
}

std::string python_converter::alias_rhs_class(const nlohmann::json &rhs)
{
  const std::string cls = flow_rhs_class(rhs);
  if (cls.empty() && rhs.value("_type", "") == "Attribute")
    return held_instance_class(rhs);
  if (!cls.empty() || rhs.value("_type", "") != "Name")
    return cls;
  symbol_id sid = create_symbol_id();
  sid.set_object(rhs["id"].get<std::string>());
  const symbolt *symbol = find_symbol(sid.to_string());
  return symbol && is_user_class_pointer(symbol->get_type())
           ? class_name_of(symbol->get_type().subtype())
           : "";
}

void python_converter::bind_class_reference(
  symbolt *lhs_symbol,
  exprt &lhs,
  const exprt &rhs)
{
  if (
    lhs_symbol && lhs.is_symbol() && is_user_class_pointer(rhs.type()) &&
    is_user_class_struct_type(lhs.type()))
  {
    lhs.type() = rhs.type();
    lhs_symbol->set_type(migrate_type(rhs.type()));
  }
}

std::string python_converter::call_return_class(const nlohmann::json &rhs) const
{
  if (
    !rhs.is_object() || rhs.value("_type", "") != "Call" ||
    !rhs.contains("func") || !rhs["func"].is_object() ||
    rhs["func"].value("_type", "") != "Name" || !rhs["func"].contains("id") ||
    !rhs["func"]["id"].is_string())
    return "";

  // Constructor calls (`Cls(...)`) are handled by the dedicated path above.
  const std::string fname = rhs["func"]["id"].get<std::string>();
  if (json_utils::is_class(fname, *ast_json))
    return "";

  const auto &fn = json_utils::try_find_function((*ast_json)["body"], fname);
  if (fn.empty() || !fn.contains("returns") || fn["returns"].is_null())
    return "";

  // An @overload stub carries a single-class annotation (`-> Foo`) but the
  // overload set is polymorphic — the real return type is resolved per call
  // site from the argument types. try_find_function returns the first stub, so
  // trusting its annotation would mis-type, e.g., a `Literal["bar"] -> Bar`
  // result as `Foo*` (#3057). Leave such results to the existing call-site
  // overload resolution rather than forcing a single Class* here.
  if (json_utils::has_overload_decorator(fn))
    return "";

  // The return annotation may be a bare Name (`-> Cls`) or a forward-reference
  // string (`-> "Cls"`).
  const auto &ret = fn["returns"];
  std::string cls;
  if (ret.value("_type", "") == "Name" && ret.contains("id"))
    cls = ret["id"].get<std::string>();
  else if (
    ret.value("_type", "") == "Constant" && ret.contains("value") &&
    ret["value"].is_string())
    cls = ret["value"].get<std::string>();

  return json_utils::is_class(cls, *ast_json) ? cls : std::string();
}

// A tuple-struct variable (adopted from an explicit-Any binding) being
// rebound to a non-tuple value needs the same fresh slot: retyping the
// shared symbol would turn earlier member reads into member-of-scalar,
// which trips member2t's source-type assert at GOTO conversion.
// Code-typed and unknown (void*) rhs are excluded exactly as in the
// propagate branch of handle_assignment_type_adjustments: neither
// yields a usable alias slot type.
bool python_converter::needs_fresh_retype_slot(
  const exprt &lhs,
  const exprt &rhs,
  const std::string &lhs_id,
  const symbol_id &sid,
  const nlohmann::json &stmt) const
{
  const bool tuple_to_nontuple_rebind =
    tuple_handler_->is_tuple_type(lhs.type()) && !rhs.type().is_empty() &&
    !tuple_handler_->is_tuple_type(rhs.type()) && !rhs.type().is_code() &&
    !python_expr::is_void_pointer(rhs.type());
  return tuple_to_nontuple_rebind ||
         needs_fresh_numpy_array_slot(lhs, rhs, lhs_id) ||
         is_bytes_retype_rebind(lhs, rhs, lhs_id, sid) ||
         is_local_number_to_list_rebind(lhs, rhs, sid, stmt);
}

bool python_converter::needs_fresh_numpy_array_slot(
  const exprt &lhs,
  const exprt &rhs,
  const std::string &lhs_id) const
{
  return is_numpy_array_to_view_rebind(lhs, rhs, lhs_id) ||
         is_numpy_array_reshape_rebind(lhs, rhs, lhs_id);
}

static bool is_read_in_other_scope(
  const nlohmann::json &node,
  const std::string &name,
  const std::string &current,
  bool nested);

static bool is_read_in_other_scope_of_children(
  const nlohmann::json &node,
  const std::string &name,
  const std::string &current,
  bool nested)
{
  for (const auto &child : node)
    if (
      child.is_structured() &&
      is_read_in_other_scope(child, name, current, nested))
      return true;
  return false;
}

// Whether `name` is read inside a function, lambda or class other than
// `current`: such a body may run after a rebind, through the old symbol.
static bool is_read_in_other_scope(
  const nlohmann::json &node,
  const std::string &name,
  const std::string &current,
  bool nested)
{
  const std::string type = node.is_object() ? node.value("_type", "") : "";
  if (nested && type == "Name" && node.value("id", "") == name)
    return true;
  const bool scope = type == "FunctionDef" || type == "AsyncFunctionDef" ||
                     type == "Lambda" || type == "ClassDef";
  return is_read_in_other_scope_of_children(
    node,
    name,
    current,
    nested || (scope && node.value("name", "") != current));
}

// The block holding \p stmt, reached from \p body through if/else arms and
// the try bodies of \p spine only.
static const nlohmann::json *if_arm_holding(
  const nlohmann::json &body,
  const nlohmann::json &stmt,
  const std::unordered_set<const nlohmann::json *> &spine)
{
  for (const auto &s : body)
  {
    if (&s == &stmt)
      return &body;
    if (s.value("_type", "") == "If")
      for (const char *arm : {"body", "orelse"})
        if (const nlohmann::json *block = if_arm_holding(s[arm], stmt, spine))
          return block;
    if (s.value("_type", "") == "Try" && spine.count(&s["body"]))
      if (const nlohmann::json *block = if_arm_holding(s["body"], stmt, spine))
        return block;
  }
  return nullptr;
}

// A number rebound to a list on the function's spine, or in an if/else arm
// that never reaches its end: retyping its one symbol in place would retype
// the reads before the rebind as the list. An arm's fresh slot ends with the
// arm, so the list must not reach the join. The fresh slot is taken only for a
// name no other scope sees, since a module-level, `global` or `nonlocal` name,
// or one a nested scope reads, would keep being read through the old symbol.
// "@" names no def, so every nested scope counts.
bool python_converter::is_local_number_to_list_rebind(
  const exprt &lhs,
  const exprt &rhs,
  const symbol_id &sid,
  const nlohmann::json &stmt) const
{
  if (
    enclosing_function_node_ == nullptr ||
    sid.get_function() != current_func_name_ || is_global_variable(sid) ||
    !type_handler_.is_numeric_scalar_type(lhs.type()) ||
    !type_handler::is_list_type(rhs.type()))
    return false;
  const nlohmann::json &body = (*enclosing_function_node_)["body"];
  const nlohmann::json *block = if_arm_holding(body, stmt, spine_arms_);
  return block &&
         (block == &body || spine_arms_.count(block) ||
          python_annotation_utils::never_falls_off(*block)) &&
         !is_read_in_other_scope(body, sid.get_object(), "@", false);
}

bool python_converter::always_runs_on_spine(
  const nlohmann::json &if_node,
  const exprt &test)
{
  expr2tc decided;
  migrate_expr(test, decided);
  simplify(decided);
  if (
    if_node.value("_type", "") != "If" || !is_true(decided) ||
    enclosing_function_node_ == nullptr ||
    block_nesting_ != function_body_depth_ + 1)
    return false;
  spine_arms_.insert(&if_node["body"]);
  return true;
}

bool python_converter::try_body_on_spine(const nlohmann::json &try_node)
{
  if (
    enclosing_function_node_ == nullptr ||
    block_nesting_ != function_body_depth_ + 1 ||
    !try_node.value("orelse", nlohmann::json::array()).empty() ||
    !try_node.value("finalbody", nlohmann::json::array()).empty())
    return false;
  const nlohmann::json &body = try_node["body"];
  const bool rebinds =
    std::any_of(body.begin(), body.end(), [&](const nlohmann::json &s) {
      const std::string kind = s.value("_type", "");
      const nlohmann::json *target =
        kind == "AnnAssign"                            ? &s["target"]
        : kind == "Assign" && s["targets"].size() == 1 ? &s["targets"][0]
                                                       : nullptr;
      if (
        !target || target->value("_type", "") != "Name" ||
        s["value"].is_null() || s["value"].value("_type", "") != "List")
        return false;
      symbol_id sid = create_symbol_id();
      sid.set_object((*target)["id"].get<std::string>());
      const symbolt *symbol = symbol_table_.find_symbol(sid.to_string());
      return symbol && symbol->is_parameter &&
             type_handler_.is_numeric_scalar_type(symbol->get_type());
    });
  if (rebinds)
    spine_arms_.insert(&body);
  return rebinds;
}

// A list rebound to a str: retyping its one symbol in place would retype the
// list stores before the rebind as stores to a char array, and len() and the
// other operations chosen by the name's annotation would still read a list
// (#13324).
void python_converter::reject_list_to_str_retype(
  const symbolt &symbol,
  const typet &type) const
{
  if (
    (symbol.is_parameter || symbol.get_value().is_not_nil()) &&
    type_handler::is_list_type(symbol.get_type()) && type.is_array() &&
    type_utils::is_string_type(type))
    throw std::runtime_error(
      "TypeError: rebinding a list to a str is not supported");
}

// A tuple rebound to a tuple of another shape or element type in a branch or
// loop: retyping its one symbol in place makes the paths that skip the rebind
// read the old tuple as the new one.
void python_converter::reject_tuple_retype_off_spine(
  const symbolt &symbol,
  const typet &type) const
{
  if (
    block_nesting_ != function_body_depth_ + 1 &&
    tuple_handler_->is_tuple_type(symbol.get_type()) &&
    tuple_handler_->is_tuple_type(type) &&
    migrate_type(symbol.get_type()) != migrate_type(type))
    throw std::runtime_error(
      "TypeError: rebinding a tuple to a tuple of another shape or element "
      "type inside a branch or loop is not supported");
}

// A NumPy array rebound to another shape or dtype where it cannot get its own
// symbol (in a branch or loop, or read by another function): retyping the
// symbol in place would retype every read of the earlier binding.
void python_converter::reject_numpy_array_retype(
  const symbolt &symbol,
  const typet &type) const
{
  if (
    is_array_type(migrate_symbol_type(symbol)) &&
    numpy_array_symbols_.count(symbol.id.as_string()) != 0 &&
    migrate_type(symbol.get_type()) != migrate_type(type))
    throw std::runtime_error(
      "TypeError: rebinding a numpy array to another shape or dtype inside a "
      "branch or loop, or while a function reads it, is not supported");
}

static bool resizes_bytes(const typet &from, const typet &to)
{
  return type_utils::is_bytes_array(from) && type_utils::is_bytes_array(to) &&
         from != to;
}

// A bytes rebound to a value of another kind, such as an int or a str. An
// unknown type, or an int array or pointer, may still hold a bytes.
static bool leaves_bytes(const typet &from, const typet &to)
{
  return type_utils::is_bytes_array(from) && !to.is_empty() && !to.is_code() &&
         !python_expr::is_void_pointer(to) && !type_utils::is_bytes_value(to) &&
         !(to.is_array() && to.subtype() == from.subtype());
}

// A bytes rebound to another length where it cannot get its own symbol (see
// is_bytes_retype_rebind).
void python_converter::reject_bytes_resize(
  const symbolt &symbol,
  const typet &type) const
{
  if (symbol.get_value().is_not_nil() && resizes_bytes(symbol.get_type(), type))
    throw std::runtime_error(
      "TypeError: rebinding a bytes to another length inside a branch or "
      "loop, or while a function uses it, is not supported");
}

// The same for a bytes rebound to a value of another kind.
void python_converter::reject_bytes_retype(
  const symbolt &symbol,
  const typet &type) const
{
  if (symbol.get_value().is_not_nil() && leaves_bytes(symbol.get_type(), type))
    throw std::runtime_error(
      "TypeError: rebinding a bytes to another type inside a branch or loop, "
      "or while a function uses it, is not supported");
}

// A number parameter, or a local in a branch, rebound to a list where it
// cannot get its own symbol (see is_local_number_to_list_rebind): retyping it
// in place makes every path that skips the rebind read the number as a list.
// A local bound once never held a number: the annotation pass guessed its type.
void python_converter::reject_number_to_list_retype(
  const symbolt &symbol,
  const typet &type) const
{
  if (
    (symbol.is_parameter ||
     (enclosing_function_node_ != nullptr &&
      block_nesting_ > function_body_depth_ + 1 &&
      symbol.location.get_function() == current_func_name_ &&
      dynamic_type_detail::count_bindings(
        *enclosing_function_node_, symbol.name.as_string()) > 1)) &&
    type_handler_.is_numeric_scalar_type(symbol.get_type()) &&
    type_handler::is_list_type(type))
    throw std::runtime_error(
      std::string("TypeError: rebinding a number ") +
      (symbol.is_parameter ? "parameter" : "variable") +
      " to a list inside a branch or loop, or while another scope reads it, "
      "is not supported");
}

// A bool rebound to an arithmetic result in a branch or loop: retyping it in
// place makes str() and isinstance() read an int on the paths that skip it.
void python_converter::reject_bool_to_int_retype(
  const symbolt *symbol,
  const typet &type,
  const nlohmann::json &assignment) const
{
  const nlohmann::json &value = assignment["value"];
  // &, | and ^ on bools give a bool.
  if (
    block_nesting_ != function_body_depth_ + 1 && symbol &&
    is_bool_type(scalar_probe_type(symbol->get_type())) &&
    is_signedbv_type(scalar_probe_type(type)) &&
    value.value("_type", "") == "BinOp" &&
    value["op"]["_type"].get<std::string>().rfind("Bit", 0) != 0)
    throw std::runtime_error(
      "rebinding the bool '" + symbol->name.as_string() +
      "' to an int inside a branch or loop is not supported");
}

// A number rebound to a str in a loop body, where the name gets no fresh
// symbol (see may_have_retype_slot): the store would turn the str into a
// number.
void python_converter::reject_number_to_str_retype_in_loop(
  const symbolt *symbol,
  const exprt &lhs,
  const typet &type) const
{
  if (
    symbol == nullptr || !lhs.is_symbol() || loop_body_depth_ == 0 ||
    !current_class_name_.empty())
    return;
  const auto alias = retype_aliases_.find(symbol->id.as_string());
  const symbolt *live = alias == retype_aliases_.end()
                          ? symbol
                          : symbol_table_.find_symbol(alias->second);
  if (
    live && type_handler_.is_numeric_scalar_type(live->get_type()) &&
    type_handler_.is_string_type(type))
    throw std::runtime_error(
      "TypeError: rebinding the number '" + symbol->name.as_string() +
      "' to a str inside a loop is not supported");
}

// A NumPy array rebound to an array of another shape or dtype: the symbol
// holds one type, so retyping it in place would retype every earlier read.
bool python_converter::is_numpy_array_reshape_rebind(
  const exprt &lhs,
  const exprt &rhs,
  const std::string &lhs_id) const
{
  if (
    block_nesting_ != function_body_depth_ + 1 || !lhs.type().is_array() ||
    !rhs.type().is_array() || lhs.type() == rhs.type() ||
    numpy_array_symbols_.count(lhs_id) == 0)
    return false;
  const symbolt *symbol = symbol_table_.find_symbol(lhs_id);
  return symbol &&
         !is_read_in_other_scope(
           *ast_json, symbol->name.as_string(), current_func_name_, false);
}

// Whether the variable @p lhs may hold its value in a slot of retype_aliases_.
bool python_converter::may_have_retype_slot(const exprt &lhs) const
{
  if (!lhs.is_symbol())
    return false;
  if (type_utils::is_bytes_array(lhs.type()))
    return current_class_name_.empty() || !current_func_name_.empty();
  return current_class_name_.empty() && loop_body_depth_ == 0;
}

static bool is_used_by_nested_scope(
  const nlohmann::json &node,
  const std::string &name,
  bool nested = false);

// A bytes rebound to one of another length, or to a value of another kind: the
// length lives in the array's type, so retyping the symbol in place would
// garble every earlier read.
bool python_converter::is_bytes_retype_rebind(
  const exprt &lhs,
  const exprt &rhs,
  const std::string &lhs_id,
  const symbol_id &sid) const
{
  // A while test counts as a loop: it runs again after a walrus in it.
  return block_nesting_ == function_body_depth_ + 1 && numpy_loop_depth_ == 0 &&
         sid.get_function() == current_func_name_ && !is_global_variable(sid) &&
         (resizes_bytes(lhs.type(), rhs.type()) ||
          leaves_bytes(lhs.type(), rhs.type())) &&
         symbol_table_.find_symbol(lhs_id)->get_value().is_not_nil() &&
         !is_used_by_nested_scope(current_scope_body(), sid.get_object());
}

// A NumPy array rebound to a view of itself, `x = x[1]`: retyping x in
// place would turn the view's own `&x` into the address of a pointer.
bool python_converter::is_numpy_array_to_view_rebind(
  const exprt &lhs,
  const exprt &rhs,
  const std::string &lhs_id) const
{
  return block_nesting_ == function_body_depth_ + 1 && lhs.type().is_array() &&
         rhs.type().is_pointer() && numpy_array_symbols_.count(lhs_id) != 0;
}

// The class of this module @p type points to, or "".
std::string python_converter::pointee_class(const typet &type) const
{
  if (!type.is_pointer() || !type.subtype().is_symbol())
    return "";
  const std::string tag =
    to_symbol_type(type.subtype()).get_identifier().as_string();
  const std::string cls = tag.compare(0, 4, "tag-") == 0 ? tag.substr(4) : "";
  return json_utils::is_class(cls, *ast_json) ? cls : "";
}

// A constructor call allocates its object into current_lhs while the call is
// converted, so the slot it stores to must be settled first: the live slot of
// an instance already rebound to another class, or a fresh one for a rebind
// to another class on the unconditional spine (`a = A(); a = C()`), as the
// name's symbol points to one class.
void python_converter::retype_for_class_rebind(
  const nlohmann::json &target,
  const nlohmann::json &ast_node,
  bool is_ctor_call,
  const symbol_id &sid,
  const locationt &location,
  symbolt *&lhs_symbol,
  exprt &lhs,
  codet &target_block)
{
  if (
    !is_ctor_call || !lhs_symbol || !current_class_name_.empty() ||
    loop_body_depth_ != 0 || !lhs.is_symbol() ||
    target.value("_type", "") != "Name")
    return;
  symbolt *const orig = lhs_symbol;
  symbolt *const live = follow_retype_alias(orig);
  const std::string from = pointee_class(live->get_type());
  if (from.empty())
    return;
  lhs_symbol = live;
  lhs = symbol_expr(*live);
  const std::string cls = ast_node["value"]["func"].value("id", "");
  if (
    block_nesting_ != function_body_depth_ + 1 || cls == from ||
    !json_utils::is_class(cls, *ast_json) ||
    (!current_func_name_.empty() && is_global_variable(sid)) ||
    is_read_in_other_scope(
      *ast_json, orig->name.as_string(), current_func_name_, false))
    return;
  lhs_symbol = mint_retyped_symbol(
    *orig,
    orig->id.as_string(),
    gen_pointer_type(symbol_typet("tag-" + cls)),
    location,
    sid,
    target_block);
  lhs = symbol_expr(*lhs_symbol);
}

bool python_converter::is_attribute_store_of_numpy_view(
  const nlohmann::json &target,
  const nlohmann::json &value)
{
  return target.value("_type", "") == "Attribute" && passes_numpy_view(value);
}

symbolt *python_converter::mint_retyped_symbol(
  const symbolt &orig,
  const std::string &alias_key,
  const typet &new_type,
  const locationt &location,
  const symbol_id &sid,
  codet &target_block)
{
  std::string new_id;
  unsigned gen = 1;
  do
  {
    new_id = alias_key + "$ret" + std::to_string(gen++);
  } while (symbol_table_.find_symbol(new_id) != nullptr);

  symbolt new_symbol = create_symbol(
    location.get_file().as_string(),
    orig.name.as_string(),
    new_id,
    location,
    new_type);
  new_symbol.lvalue = true;
  new_symbol.file_local = orig.file_local;
  new_symbol.is_extern = false;

  symbolt *new_symbol_ptr = symbol_table_.move_symbol_to_context(new_symbol);

  // Locals need a declaration; module globals are not declared.
  if (!current_func_name_.empty() && !is_global_variable(sid))
  {
    code_declt decl(symbol_expr(*new_symbol_ptr));
    decl.location() = location;
    target_block.copy_to_operands(decl);
  }

  if (spine_arm_depth_ > 0)
    spine_slots_.insert(new_id);
  retype_aliases_[alias_key] = new_id;
  return new_symbol_ptr;
}

symbolt *python_converter::follow_retype_alias(symbolt *symbol) const
{
  if (!symbol)
    return nullptr;
  auto alias = retype_aliases_.find(symbol->id.as_string());
  if (alias == retype_aliases_.end())
    return symbol;
  symbolt *retyped = symbol_table_.find_symbol(alias->second);
  return retyped ? retyped : symbol;
}

/// `C.v = ...` at module scope stores into the class attribute, whereas
/// @p lhs_symbol is named after the attribute alone (#8943).
symbolt *python_converter::retype_store_symbol(
  const nlohmann::json &target,
  const exprt &lhs,
  symbolt *lhs_symbol)
{
  if (!current_func_name_.empty() || target.value("_type", "") != "Attribute")
    return lhs_symbol;
  symbolt *stored =
    symbol_table_.find_symbol(to_symbol_expr(lhs).get_identifier());
  return stored ? stored : lhs_symbol;
}

/// The name a single-target Assign/AnnAssign binds, as assigned_name spells
/// it, or "".
static std::string assign_target_name(const nlohmann::json &ast_node)
{
  const std::string stmt_type = ast_node.value("_type", "");
  nlohmann::json target;
  if (
    stmt_type == "Assign" && ast_node.contains("targets") &&
    ast_node["targets"].size() == 1)
    target = ast_node["targets"][0];
  else if (stmt_type == "AnnAssign" && ast_node.contains("target"))
    target = ast_node["target"];

  return target.is_object() ? dynamic_type_detail::assigned_name(target) : "";
}

// A binop between two already-tagged names may produce a result whose
// type isn't known until conversion, so an untagged target may need to
// become tagged too. Checked by name to avoid converting the operands
// twice on the common path where this doesn't apply.
static bool
may_tag_binop(const nlohmann::json &value, const dynamic_type_handler &handler)
{
  auto is_tagged_name = [&](const nlohmann::json &operand) {
    return operand.is_object() && operand.value("_type", "") == "Name" &&
           handler.is_tagged(operand["id"].get<std::string>());
  };
  return value.is_object() && value.value("_type", "") == "BinOp" &&
         value.contains("op") &&
         handler.tagged_binop_result_may_be_tagged(
           value["op"].value("_type", "")) &&
         value.contains("left") && value.contains("right") &&
         is_tagged_name(value["left"]) && is_tagged_name(value["right"]);
}

// On the spine the whole slot is assigned next, so the value `name` held
// before is not copied in. Off it, a path that skips this assignment reads that
// copy, which a tag cannot hold unless it is a scalar or a str (not None).
void python_converter::declare_tag_for_binop_result(
  const std::string &name,
  bool on_spine,
  const nlohmann::json &ast_node)
{
  const symbolt *existing = symbol_table_.find_symbol(
    dynamic_type_handler_.bound_symbol_id(name).to_string());
  if (
    !on_spine && existing &&
    !python_expr::is_void_pointer(migrate_symbol_type(*existing)) &&
    !type_handler_.is_numeric_scalar_type(migrate_symbol_type(*existing)) &&
    !type_handler_.is_string_type(migrate_symbol_type(*existing)))
    throw std::runtime_error(
      "rebinding '" + name +
      "' from a value of another type to a dynamically typed value under a "
      "branch or loop is not yet supported");
  dynamic_type_handler_.declare_dynamic_type_names({name}, ast_node, !on_spine);
}

bool python_converter::try_tagged_var_assign(
  const nlohmann::json &ast_node,
  codet &target_block)
{
  const std::string name = assign_target_name(ast_node);
  if (name.empty())
    return false;

  const bool is_attribute = name.find('.') != std::string::npos;
  symbol_id tag_sid = dynamic_type_handler_.bound_symbol_id(name);
  const std::string tag_key = tag_sid.to_string();
  bool is_tagged_already = dynamic_type_handler_.is_tagged(name);

  const bool value_may_tag =
    !is_tagged_already && !is_attribute && ast_node.contains("value") &&
    may_tag_binop(ast_node["value"], dynamic_type_handler_);

  // A rebind that already retyped the name away from its tagged slot wins: the
  // live value is in the retype target, so this is an ordinary assignment to
  // that symbol (#7075).
  if (retype_aliases_.count(tag_key) || (!is_tagged_already && !value_may_tag))
    return false;

  if (ast_node.contains("value") && !ast_node["value"].is_null())
  {
    const locationt location = get_location_from_decl(ast_node);
    // A call runs first, so the tag holds its result rather than the call.
    exprt rhs = store_call_result(
      get_expr(ast_node["value"]), location, "$tag_call$", &target_block);
    // A value that raises, such as a missing str method, binds nothing.
    if (rhs.statement() == "cpp-throw")
    {
      rhs.location() = location;
      codet raise("expression");
      raise.copy_to_operands(rhs);
      target_block.copy_to_operands(raise);
      return true;
    }
    const bool on_spine = !is_attribute && current_class_name_.empty() &&
                          loop_body_depth_ == 0 &&
                          block_nesting_ == function_body_depth_ + 1;
    if (type_handler_.is_tagged_scalar_type(rhs.type()))
    {
      if (value_may_tag)
        declare_tag_for_binop_result(name, on_spine, ast_node);
      dynamic_type_handler_.assign_tagged_object(
        rhs, location, name, target_block);
      return true;
    }
    assert(
      !value_may_tag && "tagged 'x + y' always converts to a tagged result");
    // A tagged slot compares only against an int, bool or str, so a float
    // rebound on the spine takes its own slot below.
    if (
      (type_handler_.is_numeric_scalar_type(rhs.type()) ||
       type_handler_.is_string_type(rhs.type())) &&
      !(on_spine && is_floatbv_type(scalar_probe_type(rhs.type()))))
    {
      dynamic_type_handler_.assign(
        rhs, location, name, target_block, ast_node["value"]);
      return true;
    }

    // The tagged slot's payload is a fixed-width scalar copy, so it cannot
    // hold a container or an object. Python rebinds the name outright, so give
    // the new value its own slot and redirect later loads to it, exactly as
    // the numeric<->string retype does (#7075). Restricted to the
    // unconditional spine: inside a conditional body retype_aliases_ is
    // reverted at the join, which would leave later reads observing the stale
    // tagged value instead of the container.
    symbolt *tag_symbol =
      symbol_table_.find_symbol(dynamic_type_handler_.tagged_symbol_id(name));
    if (
      tag_symbol && on_spine && !rhs.type().is_empty() && !rhs.type().is_code())
    {
      symbolt *fresh = mint_retyped_symbol(
        *tag_symbol, tag_key, rhs.type(), location, tag_sid, target_block);
      code_assignt assign(symbol_expr(*fresh), rhs);
      assign.location() = location;
      target_block.copy_to_operands(assign);
      return true;
    }
  }

  throw std::runtime_error(
    "assigning a value of this type to a dynamically-typed variable "
    "is not yet supported");
}

nlohmann::json
python_converter::rewrite_assign_rhs_node(const nlohmann::json &ast_node) const
{
  nlohmann::json effective_ast_node = ast_node;
  if (
    ast_node.contains("value") && ast_node["value"].is_object() &&
    ast_node["value"].value("_type", "") == "Attribute" &&
    ast_node["value"].value("attr", "") == "T" &&
    ast_node["value"].contains("value"))
  {
    std::string numpy_alias = "np";
    for (const auto &entry : imported_modules)
    {
      if (entry.second == "numpy")
      {
        numpy_alias = entry.first;
        break;
      }
    }

    nlohmann::json module_name;
    module_name["_type"] = "Name";
    module_name["id"] = numpy_alias;
    module_name["ctx"] = {{"_type", "Load"}};
    copy_location_fields_from_decl(ast_node["value"], module_name);

    nlohmann::json call_node;
    call_node["_type"] = "Call";
    call_node["func"] = {
      {"_type", "Attribute"},
      {"value", module_name},
      {"attr", "transpose"},
      {"ctx", {{"_type", "Load"}}}};
    call_node["args"] = nlohmann::json::array({ast_node["value"]["value"]});
    call_node["keywords"] = nlohmann::json::array();
    copy_location_fields_from_decl(ast_node["value"], call_node);
    copy_location_fields_from_decl(ast_node["value"], call_node["func"]);
    effective_ast_node["value"] = call_node;
  }
  else if (ast_node.contains("value") && ast_node["value"].is_object())
  {
    if (
      std::optional<nlohmann::json> rewritten =
        rewrite_numpy_method_call_node(ast_node["value"]))
      effective_ast_node["value"] = std::move(*rewritten);
  }

  return effective_ast_node;
}

void python_converter::propagate_dict_member_list_type_info(
  const exprt &rhs,
  const std::string &lhs_identifier)
{
  const exprt &dict_sym = rhs.op0();
  // get_component_name() returns an irep_idt by value; bind the string
  // by value so it is copied out before that temporary is destroyed
  // (GCC -Wdangling-reference under -Werror).
  const std::string component =
    to_member_expr(rhs).get_component_name().as_string();
  if (!dict_sym.is_symbol() || (component != "keys" && component != "values"))
    return;

  const std::string &dict_id = dict_sym.identifier().as_string();
  const std::string &src =
    python_dict_handler::get_internal_list_id(dict_id, component == "keys");
  if (src.empty())
    return;

  element_type_registry_.assign_from(src, lhs_identifier);

  // Value types are recorded under the $dict_value_types$ key, not the
  // values-list id (github_3719_4), so the copy above is a no-op for them.
  // Propagate the stored type so the generic list element read resolves it.
  if (component != "values")
    return;

  const typet value_t = dict_handler_->recorded_value_type(dict_sym);
  if (
    !value_t.is_nil() && !value_t.is_empty() &&
    element_type_registry_.size(lhs_identifier) == 0)
    element_type_registry_.record(lhs_identifier, std::string(), value_t);
}

/// "s" or "n" when every recorded element of list @p id is a str or a
/// number, "[" and the same for the inner list when they are lists; empty
/// when nothing or a mix is recorded.
std::string python_converter::element_kind(const std::string &id) const
{
  const element_type_registry::entries *entries =
    element_type_registry_.find(id);
  if (!entries || element_type_registry_.mixes_str_and_number(id))
    return "";
  const typet &first = entries->front().second;
  if (type_handler_.is_string_type(first))
    return "s";
  if (type_handler_.is_numeric_scalar_type(first))
    return "n";
  if (!type_handler::is_list_type(first))
    return "";
  std::string inner;
  for (const auto &[elem_id, type] : *entries)
  {
    const std::string k = elem_id.empty() ? "" : element_kind(elem_id);
    if (k.empty() || (!inner.empty() && k != inner))
      return "";
    inner = k;
  }
  return "[" + inner;
}

/// Whether lists @p a and @p b both have one recorded element kind, and the
/// two differ.
bool python_converter::element_kinds_differ(
  const std::string &a,
  const std::string &b) const
{
  const std::string ka = element_kind(a), kb = element_kind(b);
  return !ka.empty() && !kb.empty() && ka != kb;
}

/// Whether list arms @p a and @p b record the same element types, so either's
/// record types a read of `a if c else b`.
static bool list_arms_record_alike(
  const element_type_registry &registry,
  const exprt &a,
  const exprt &b)
{
  return a.is_symbol() && b.is_symbol() &&
         registry.same_element_types(
           a.identifier().as_string(), b.identifier().as_string());
}

/// Gives @p to the element types of `then if c else else_expr`: those of
/// then when the arms record alike, else a type per index that reads either
/// arm's element. With no such type (a str and a number) it takes both arms'
/// entries, so a read sees the mix and is refused.
static void join_list_arms(
  element_type_registry &registry,
  const exprt &then,
  const exprt &else_expr,
  const std::string &to)
{
  if (list_arms_record_alike(registry, then, else_expr))
    registry.assign_from(then.identifier().as_string(), to);
  else if (
    then.is_symbol() && else_expr.is_symbol() &&
    !registry.assign_join(
      then.identifier().as_string(), else_expr.identifier().as_string(), to))
  {
    const std::string a = then.identifier().as_string();
    const std::string b = else_expr.identifier().as_string();
    std::vector<typet> types;
    for (const std::string &id : {a, b})
      if (const auto *entries = registry.find(id))
        for (const auto &e : *entries)
          types.push_back(e.second);
    if (element_type_registry::mixes_str_and_number(types))
    {
      registry.assign_from(a, to);
      registry.append_from(b, to);
    }
  }
}

/// The list arm of `None if c else xs` (or `xs if c else None`): the None arm
/// holds no elements, so the binding's element types are the list arm's. For
/// `xs if c else ys` it is xs when ys records the same element types.
static const exprt &
list_arm_of_conditional(const exprt &rhs, const element_type_registry &registry)
{
  if (rhs.id() != "if")
    return rhs;
  const if_exprt &ite = to_if_expr(rhs);
  if (ite.true_case().is_zero())
    return ite.false_case();
  if (ite.false_case().is_zero())
    return ite.true_case();
  if (list_arms_record_alike(registry, ite.true_case(), ite.false_case()))
    return ite.true_case();
  return rhs;
}

/// Gives list @p to the element types recorded for list @p from, which it is
/// bound to here.
void python_converter::take_element_types(
  const std::string &from,
  const std::string &to)
{
  if (block_nesting_ == function_body_depth_ + 1)
    element_type_registry_.assign_from(from, to);
  else
    element_type_registry_.assign_on_one_path(from, to);
}

void python_converter::propagate_list_type_info(
  const exprt &lhs,
  const exprt &assigned,
  symbolt *lhs_symbol)
{
  const exprt &rhs = list_arm_of_conditional(assigned, element_type_registry_);
  const std::string &lhs_identifier = lhs.identifier().as_string();
  const std::string &rhs_identifier = rhs.identifier().as_string();
  // The registry keeps one record per name, so a rebinding under a branch or
  // loop would retype every later read, including those on the other path.
  if (
    block_nesting_ != function_body_depth_ + 1 &&
    element_kinds_differ(lhs_identifier, rhs_identifier))
    throw std::runtime_error(
      "rebinding '" + lhs_symbol->name.as_string() +
      "' to a list of other element types on one path is not supported");
  // Every instance-attribute list shares the empty identifier, so its record
  // may be another attribute's; an annotated one gives its element type.
  const python_list py_list(*this, nlohmann::json());
  const nlohmann::json annotation = py_list.attribute_annotation(rhs);
  const typet attr_elem_type = py_list.annotation_elem_type(annotation);
  // A value with no identifier, such as X[0], names no record; nor does an
  // attribute annotated with a nested list, such as list[list[float]].
  const bool names_record =
    !rhs_identifier.empty() ||
    (rhs.id() == exprt::member &&
     !(annotation.is_object() && annotation.value("_type", "") == "Subscript"));
  if (attr_elem_type != typet())
    element_type_registry_.assign(lhs_identifier, attr_elem_type);
  else if (names_record)
    take_element_types(rhs_identifier, lhs_identifier);
  else if (rhs.id() == "if")
    join_list_arms(
      element_type_registry_,
      to_if_expr(rhs).true_case(),
      to_if_expr(rhs).false_case(),
      lhs_identifier);

  // When rhs is dict_sym.keys / dict_sym.values (a member expression
  // rather than a list symbol), rhs_identifier is empty and
  // assign_from above is a no-op.  Look up the dict's internal
  // keys-list or values-list symbol and propagate from there instead.
  if (rhs_identifier.empty() && rhs.id() == exprt::member)
    propagate_dict_member_list_type_info(rhs, lhs_identifier);

  if (lhs_symbol)
  {
    const symbolt *rhs_symbol = nullptr;
    if (rhs.is_symbol())
      rhs_symbol = find_symbol(rhs.identifier().as_string());
    if (rhs_symbol && rhs_symbol->is_set)
      lhs_symbol->is_set = true;
  }
}

/// Whether a module-scope assignment has to probe its RHS type before choosing
/// the target's type.
///
/// The probe runs unconditionally for a symbol id carrying `@F`. At module
/// scope it used to run only when the annotation already resolved to a tagged
/// type, so copying a tagged name there (`y = x`) left the target scalar and
/// the scalar path built a member over the tagged struct, aborting in member2t.
/// The same assignment inside a function already worked. A `for` over a list of
/// tagged scalars hits this too: the preprocessor unrolls it into exactly such
/// a chain of tagged-name copies. An inferred annotation on a dict subscript
/// (`y = d[k]`) needs the same check: it's a guess, and the dict's value may
/// be tagged anyway. Narrowed to dict subscripts specifically, since probing
/// any other inferred-annotation RHS here re-evaluates it outside its normal
/// guarded path (e.g. a list subscript's bounds check).
bool python_converter::module_scope_rhs_needs_type_probe(
  const nlohmann::json &ast_node)
{
  if (!current_func_name_.empty())
    return false;
  if (type_handler_.is_tagged_scalar_type(current_element_type))
    return true;
  const nlohmann::json &value = ast_node["value"];
  if (
    ast_node.value("_inferred_annotation", false) && value.is_object() &&
    value.value("_type", "") == "Subscript" && value.contains("value") &&
    value["value"].value("_type", "") == "Name" &&
    value["value"].contains("id"))
  {
    symbol_id base_sid = create_symbol_id();
    base_sid.set_object(value["value"]["id"].get<std::string>());
    const symbolt *base_sym = symbol_table_.find_symbol(base_sid.to_string());
    if (
      base_sym && dict_handler_->is_dict_type(ns.follow(base_sym->get_type())))
      return true;
  }
  return value.is_object() && value.value("_type", "") == "Name" &&
         value.contains("id") &&
         dynamic_type_handler_.is_tagged(value["id"].get<std::string>());
}

// The class `value` instantiates, or "" if it is not a constructor call.
std::string
python_converter::instantiated_class(const nlohmann::json &value) const
{
  if (
    value.value("_type", "") != "Call" || !value.contains("func") ||
    value["func"].value("_type", "") != "Name")
    return "";
  const std::string name = value["func"].value("id", "");
  return json_utils::is_class(name, *ast_json) ? name : "";
}

static bool ctor_arms_are_spellable(
  const nlohmann::json &ifexp,
  const std::string &then_class,
  const std::string &else_class)
{
  auto is_none = [](const nlohmann::json &v) {
    return v.value("_type", "") == "Constant" && v.contains("value") &&
           v["value"].is_null();
  };
  if (then_class.empty())
    return is_none(ifexp["body"]);
  if (else_class.empty())
    return is_none(ifexp["orelse"]);
  return true;
}

bool python_converter::ternary_needs_if_spelling(
  const nlohmann::json &ifexp) const
{
  const std::string then_class = instantiated_class(ifexp["body"]);
  const std::string else_class = instantiated_class(ifexp["orelse"]);
  if (then_class.empty() && else_class.empty())
  {
    return dynamic_type_detail::ifexp_arms_diverge(ifexp, kind_module_body());
  }
  // Arms constructing different classes are spelled as `if` too, where the
  // preprocessor refuses what would resolve against one class only (#8408).
  if (!ctor_arms_are_spellable(ifexp, then_class, else_class))
    throw std::runtime_error(
      "a conditional expression instantiating a class must pick a class or "
      "None in its other branch");
  return true;
}

static bool is_name_or_attribute(const std::string &kind)
{
  return kind == "Name" || kind == "Attribute";
}

/// An attribute assigned instances of two classes on the arms of a
/// conditional expression is typed Any, and a read through it resolves
/// against one class on both paths (#8408).
void python_converter::reject_divergent_attribute_classes(
  const nlohmann::json &target,
  const nlohmann::json &ifexp) const
{
  if (target.value("_type", "") != "Attribute")
    return;
  const std::string then_class = instantiated_class(ifexp["body"]);
  const std::string else_class = instantiated_class(ifexp["orelse"]);
  if (then_class.empty() || else_class.empty() || then_class == else_class)
    return;
  throw std::runtime_error(
    "unsupported: attribute '" + target.value("attr", std::string()) +
    "' is assigned a '" + then_class + "' or a '" + else_class +
    "' depending on the path; an attribute holding instances of different "
    "classes is not modelled");
}

nlohmann::json python_converter::divergent_boolop_as_conditional(
  const nlohmann::json &boolop) const
{
  if (
    boolop.value("_type", "") != "BoolOp" || !boolop.contains("values") ||
    boolop["values"].size() != 2)
    return nullptr;
  const nlohmann::json &first = boolop["values"][0];
  const nlohmann::json &second = boolop["values"][1];
  if (json_utils::ast_contains_call(first) || contains_named_expr(first))
    return nullptr;
  const nlohmann::json module_body = kind_module_body();
  const std::string first_kind =
    dynamic_type_detail::classify_literal_value_kind(first, module_body);
  const std::string second_kind =
    dynamic_type_detail::classify_literal_value_kind(second, module_body);
  if (
    first_kind.empty() || second_kind.empty() ||
    !dynamic_type_detail::kinds_diverge({first_kind, second_kind}))
    return nullptr;

  const bool is_and = boolop["op"].value("_type", "") == "And";
  nlohmann::json ifexp = boolop;
  ifexp["_type"] = "IfExp";
  ifexp.erase("op");
  ifexp.erase("values");
  ifexp["test"] = first;
  ifexp["body"] = is_and ? second : first;
  ifexp["orelse"] = is_and ? first : second;
  return ifexp;
}

bool python_converter::rewrite_divergent_conditional_assign(
  const nlohmann::json &ast_node,
  codet &target_block)
{
  if (!ast_node.contains("value") || !ast_node["value"].is_object())
    return false;

  if (
    nlohmann::json ifexp = divergent_boolop_as_conditional(ast_node["value"]);
    !ifexp.is_null())
  {
    nlohmann::json spelled = ast_node;
    spelled["value"] = ifexp;
    return rewrite_divergent_conditional_assign(spelled, target_block);
  }

  const nlohmann::json &value = ast_node["value"];
  if (
    value.value("_type", "") != "IfExp" || !value.contains("test") ||
    !value.contains("body") || !value.contains("orelse"))
    return false;

  const nlohmann::json &target =
    ast_node.contains("targets") ? ast_node["targets"][0] : ast_node["target"];
  const std::string target_kind = target.value("_type", "");
  if (!is_name_or_attribute(target_kind))
    return false;

  if (!ternary_needs_if_spelling(value))
    return false;

  reject_divergent_attribute_classes(target, value);

  // Each arm keeps the assignment's own location, so a violation still points
  // at the line the ternary is written on. A constructor arm bound to a name
  // is annotated with its class, which it needs to allocate the instance
  // through a pointer, as the annotation pass does for the `if` spelling.
  auto arm = [&](const nlohmann::json &branch) {
    nlohmann::json assign = ast_node;
    const std::string cls = instantiated_class(branch);
    if (!cls.empty() && target_kind == "Name")
    {
      assign["_type"] = "AnnAssign";
      assign["target"] = target;
      assign.erase("targets");
      assign["annotation"] = {{"_type", "Name"}, {"id", cls}};
      assign["simple"] = 1;
      assign["value"] = branch;
      return nlohmann::json::array({assign});
    }
    assign["_type"] = "Assign";
    assign["targets"] = nlohmann::json::array({target});
    assign.erase("target");
    assign.erase("annotation");
    assign.erase("simple");
    assign["value"] = branch;
    return nlohmann::json::array({assign});
  };

  nlohmann::json if_node = nlohmann::json::object();
  if_node["_type"] = "If";
  if_node["test"] = value["test"];
  if_node["body"] = arm(value["body"]);
  if_node["orelse"] = arm(value["orelse"]);
  copy_location(ast_node, if_node);

  target_block.copy_to_operands(get_conditional_stm(if_node));
  return true;
}

/// `self.a = self.m`, where every store to `a` binds a method of its
/// receiver: store the method itself, and let a call through `a` pass the
/// receiver again.
bool python_converter::try_bound_method_store(
  const nlohmann::json &ast_node,
  codet &block)
{
  const nlohmann::json &target =
    ast_node.contains("targets") ? ast_node["targets"][0] : ast_node["target"];
  const nlohmann::json &value = ast_node.value("value", nlohmann::json());
  if (
    target.value("_type", "") != "Attribute" || !value.is_object() ||
    value.value("_type", "") != "Attribute")
    return false;
  const attribute_functions *held =
    function_attribute(target["attr"].get<std::string>());
  if (!held || !held->bound)
    return false;

  const locationt location = get_location_from_decl(ast_node);
  current_element_type = any_type();
  const exprt lhs = create_lhs_expression(target, nullptr, location);
  if (!python_expr::is_void_pointer(lhs.type()))
    throw std::runtime_error(
      "storing a bound method in typed attribute '" +
      target["attr"].get<std::string>() + "' is not supported");
  const std::string id = bound_method_id(
                           current_class_name_,
                           value["attr"].get<std::string>(),
                           current_function_name())
                           .value();
  const symbolt *method = find_symbol(id);
  const exprt function =
    method ? symbol_expr(*method) : symbol_exprt(id, code_typet());
  code_assignt store(
    lhs, typecast_exprt(address_of_exprt(function), lhs.type()));
  store.location() = location;
  block.copy_to_operands(store);
  return true;
}

/// `l[i] = (n := v)`: the value runs once, ahead of the target's own checks,
/// which may raise or read n (#12909).
bool python_converter::try_walrus_item_store(
  const nlohmann::json &ast_node,
  codet &block)
{
  if (
    !assignment_target_is_subscript(ast_node) ||
    !has_non_null_value(ast_node) || !contains_named_expr(ast_node["value"]))
    return false;
  nlohmann::json store = ast_node;
  store["value"] = bind_to_fresh_name(ast_node["value"], "ESBMC_item_value_");
  get_var_assign(store, block);
  return true;
}

bool python_converter::try_dedicated_assign(
  const nlohmann::json &ast_node,
  codet &block)
{
  return try_numpy_nditer_assign(ast_node) ||
         try_numpy_slice_copy_assign(ast_node) ||
         rewrite_divergent_conditional_assign(ast_node, block) ||
         try_tagged_var_assign(ast_node, block) ||
         try_bound_method_store(ast_node, block) ||
         try_walrus_item_store(ast_node, block);
}

// NumPy truncates a string stored into a fixed-width string array to the
// array's width and pads it with NULs.
static void fit_numpy_string_store(const exprt &lhs, exprt &rhs)
{
  if (
    (lhs.id() != "index" && lhs.id() != "dereference") ||
    !lhs.type().is_array() ||
    !type_utils::is_char_storage(lhs.type().subtype()))
    return;
  if (rhs.type().is_pointer())
    throw std::runtime_error(
      "TypeError: storing a string of unknown width into a numpy string array "
      "is not supported");
  if (!rhs.type().is_array())
    return;
  // Storage holds one byte per character, so a non-ASCII or bytes value would
  // read back with another length.
  const bool storable =
    type_utils::is_char_storage(rhs.type().subtype()) &&
    std::none_of(
      rhs.operands().begin(), rhs.operands().end(), [](const exprt &c) {
        BigInt code;
        return c.is_constant() && !to_integer(c, code) && code < 0;
      });
  if (!storable)
    throw std::runtime_error(
      "TypeError: storing a bytes or non-ASCII value into a numpy string "
      "array is not supported");
  if (lhs.type() == rhs.type())
    return;
  if (!rhs.is_constant())
    throw std::runtime_error(
      "TypeError: storing a non-literal string of another width into a numpy "
      "string array is not supported");
  exprt fitted = gen_zero(lhs.type());
  const std::size_t width = fitted.operands().size() - 1;
  for (std::size_t i = 0; i < width && i < rhs.operands().size(); ++i)
    fitted.operands()[i] = rhs.operands()[i];
  rhs = fitted;
}

// NumPy truncates a float stored into an integer array, raising for NaN and
// infinity as int() does.
static bool is_real_number_type(const type2tc &type)
{
  return is_bv_type(type) || is_floatbv_type(type);
}

static exprt fit_numpy_complex_store(const exprt &rhs, const typet &element)
{
  const exprt complex_rhs = promote_to_complex(rhs);
  return complex_as_element(
    complex_part(complex_rhs, "real"),
    complex_part(complex_rhs, "imag"),
    element);
}

// NEP 50: a Python integer out of the dtype's range raises at the store.
exprt python_converter::raise_if_weak_store_outside(
  const exprt &rhs,
  const typet &element,
  const nlohmann::json &value)
{
  if (
    !is_bv_type(migrate_type(rhs.type())) ||
    !is_weak_numpy_operand(value, rhs.type()))
    return nil_exprt();
  return raise_if_outside_numpy_integer(
    rhs, element, element, get_location_from_decl(value));
}

exprt python_converter::fit_numpy_integer_store(
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &value)
{
  if (lhs.id() != "index" || !lhs.op0().type().is_array())
    return rhs;
  const typet &element = lhs.type();
  if (is_complex_type(element))
    return fit_numpy_complex_store(rhs, element);
  const type2tc element_kind = scalar_probe_type(element);
  const type2tc rhs_kind = scalar_probe_type(rhs.type());
  const bool integer = is_bv_type(element_kind);
  if (integer && is_floatbv_type(rhs_kind))
    return typecast_exprt(guard_nonfinite_float_to_int(rhs, value), element);
  const exprt raised = raise_if_weak_store_outside(rhs, element, value);
  if (!raised.is_nil())
    return raised;
  // A wider result is cast once, at the store, to the array's own width.
  if (
    is_real_number_type(element_kind) && is_real_number_type(rhs_kind) &&
    rhs.type() != element)
    return typecast_exprt(rhs, element);
  return rhs;
}

// `it = np.nditer(...)`, and the names bound to what an iterator yields; a
// name rebound to anything else stops reading through an iterator.
// What `value` copies: the receiver of `x.copy()`, or the argument of
// `np.copy(x)` or `np.array(x)`; null for anything else.
static const nlohmann::json *
copied_node(const nlohmann::json &value, const nlohmann::json &ast)
{
  if (value.value("_type", "") != "Call" || !value["args"].is_array())
    return nullptr;
  const nlohmann::json &func = value["func"];
  const nlohmann::json &args = value["args"];
  const std::string attr = func.value("attr", "");
  if (func.value("_type", "") != "Attribute")
    return nullptr;
  if (attr == "copy" && args.empty())
    return &func["value"];
  const bool numpy_call =
    func["value"].value("_type", "") == "Name" &&
    is_imported_numpy_module_alias(ast, func["value"].value("id", ""));
  if (
    (attr == "copy" || attr == "array") && numpy_call && args.size() == 1 &&
    value.value("keywords", nlohmann::json::array()).empty())
    return &args[0];
  return nullptr;
}

// The slice of a numpy array or view that `value` copies, as in
// `a[1:3].copy()`; null for anything else.
const nlohmann::json *
python_converter::numpy_slice_copy_source(const nlohmann::json &value) const
{
  const nlohmann::json *source = copied_node(value, *ast_json);
  if (
    !source || source->value("_type", "") != "Subscript" ||
    (*source)["value"].value("_type", "") != "Name")
    return nullptr;
  const std::string base = (*source)["value"].value("id", "");
  const bool numpy_base =
    numpy_array_symbols_.count(resolve_name_symbol_id(base)) != 0 ||
    find_numpy_pointer_view_info(base) != nullptr;
  return numpy_base ? source : nullptr;
}

// `c = a[1:3].copy()`: the slice is bound to a view first, which a copy then
// reads, as for a named view.
bool python_converter::try_numpy_slice_copy_assign(
  const nlohmann::json &ast_node)
{
  if (!ast_node.contains("value") || !ast_node["value"].is_object())
    return false;
  const nlohmann::json *source = numpy_slice_copy_source(ast_node["value"]);
  if (!source || !current_block || !safe_to_emit_side_effecting_statement())
    return false;
  const std::string temp =
    "ESBMC_copy_source_" + std::to_string(++nditer_counter_);
  nlohmann::json name = {
    {"_type", "Name"}, {"id", temp}, {"ctx", {{"_type", "Store"}}}};
  copy_location_fields_from_decl(*source, name);
  nlohmann::json bind = {
    {"_type", "Assign"},
    {"targets", nlohmann::json::array({name})},
    {"value", *source}};
  copy_location_fields_from_decl(*source, bind);
  if (!emit_statement_into_current_block(bind))
    return false;
  name["ctx"] = {{"_type", "Load"}};
  nlohmann::json copied = ast_node;
  copied["value"] =
    build_numpy_method_rewrite_node(ast_node["value"], "copy", name);
  copied["value"]["args"] = nlohmann::json::array({name});
  return emit_statement_into_current_block(copied);
}

bool python_converter::try_numpy_nditer_assign(const nlohmann::json &ast_node)
{
  if (!ast_node.contains("value") || !ast_node["value"].is_object())
    return false;
  const nlohmann::json &target =
    ast_node.contains("targets") ? ast_node["targets"][0] : ast_node["target"];
  const nlohmann::json &value = ast_node["value"];
  numpy_nditer nditer(*this);
  if (
    target.value("_type", "") == "Name" &&
    numpy_nditer::is_nditer_call(value, *ast_json))
  {
    nditer.create(target["id"].get<std::string>(), value);
    return true;
  }
  if (nditer.bind(target, value) || nditer.write(target, value))
    return true;
  if (target.value("_type", "") == "Name")
    numpy_nditer_items_.erase(
      numpy_nditer::key(current_func_name_, target["id"].get<std::string>()));
  return false;
}

/// The symbol whose recorded string length @p rhs carries: a nondet_str()
/// value is the address of its buffer's first byte.
static const exprt &string_buffer_of(const exprt &rhs)
{
  if (rhs.id() == "address_of" && rhs.op0().id() == "index")
    return rhs.op0().op0();
  return rhs;
}

/// The Call that is the whole value of an assignment to a name, or null.
static const nlohmann::json *assigned_call(const nlohmann::json &ast_node)
{
  const nlohmann::json &target =
    ast_node.contains("targets") ? ast_node["targets"][0] : ast_node["target"];
  if (
    target.value("_type", "") != "Name" || !ast_node.contains("value") ||
    !ast_node["value"].is_object() ||
    ast_node["value"].value("_type", "") != "Call")
    return nullptr;
  return &ast_node["value"];
}

namespace
{
struct restore_pointer
{
  const nlohmann::json *&slot;
  const nlohmann::json *saved;
  ~restore_pointer()
  {
    slot = saved;
  }
};
} // namespace

/// Converts \p node, whose value is read, so that a call to an in-place list
/// method there is None (#10160).
exprt python_converter::get_value_expr(const nlohmann::json &node)
{
  const restore_pointer restore_assigned_call{
    assigned_call_,
    std::exchange(
      assigned_call_, node.value("_type", "") == "Call" ? &node : nullptr)};
  return get_expr(node);
}

// Object subscript assignment via __setitem__:
//   obj[key] = value  ->  obj.__setitem__(key, value)
bool python_converter::try_dispatch_dunder_setitem(
  const nlohmann::json &target,
  const nlohmann::json &ast_node,
  const exprt &container,
  codet &target_block)
{
  if (
    !target.contains("value") || !target.contains("slice") ||
    !ast_node.contains("value") || ast_node["value"].is_null())
    return false;

  nlohmann::json args = nlohmann::json::array();
  args.push_back(target["slice"]);
  args.push_back(ast_node["value"]);
  std::optional<exprt> setitem_call;
  const std::string class_name = instance_class_name(target["value"]);
  std::optional<nlohmann::json> bounds =
    model_slice_bounds(class_name, "__setitem_slice__", target["slice"]);
  if (bounds)
  {
    bounds->push_back(ast_node["value"]);
    setitem_call = get_function_call(build_dunder_call(
      target["value"], "__setitem_slice__", *bounds, ast_node));
  }
  else if (has_dunder_method(target["value"], "__setitem__"))
    setitem_call = get_function_call(build_dunder_call(
      target["value"],
      keyed_dunder_name(class_name, "__setitem__", target["slice"]),
      args,
      ast_node));
  else
    setitem_call = dispatch_item_dunder_by_type(
      container, target["value"], "__setitem__", args);
  if (!setitem_call)
    return false;
  target_block.copy_to_operands(convert_expression_to_code(*setitem_call));
  return true;
}

// Skipping a str store into a numeric attribute would leave the attribute's
// old value for every later read of it (#10663).
static void refuse_dropped_attribute_store(const exprt &lhs)
{
  if (lhs.is_member())
    throw std::runtime_error(
      "unsupported: attribute '" + lhs.component_name().as_string() +
      "' holds a number and is assigned a str; an attribute whose type "
      "changes is not modelled");
}

// Indexing a str gives a char here, but in Python it is a one-character str.
// A name whose str has a length already takes the char as it is.
static exprt indexed_char_to_string(
  string_handler &strings,
  const std::string &lhs_type,
  const exprt &lhs,
  const exprt &rhs)
{
  if (
    lhs_type != "str" || !strings.is_zero_length_array(lhs) ||
    !type_utils::is_char_storage(rhs.type()))
    return rhs;
  return strings.char_to_string(rhs);
}

void python_converter::get_var_assign(
  const nlohmann::json &ast_node,
  codet &target_block)
{
  const restore_pointer restore_assigned_call{
    assigned_call_, std::exchange(assigned_call_, assigned_call(ast_node))};
  reject_numpy_scalars_in_container(ast_node);

  if (try_dedicated_assign(ast_node, target_block))
    return;

  // Extract type information
  auto [lhs_type, element_type] = extract_type_info(ast_node);

  // Check if the RHS is a dictionary literal - set the element type
  set_dict_literal_element_type(ast_node, *dict_handler_, element_type);

  current_element_type = element_type;
  any_subscript_array_needs_copy_ = false;
  has_cached_any_subscript_rhs_ = false;
  typet annotated_type = element_type;
  std::vector<typet> annotation_types;
  bool can_emit_annotation_check = false;
  locationt annotation_location;
  std::string annotated_name;
  std::vector<typet> annotation_candidates;

  exprt lhs;
  symbolt *lhs_symbol = nullptr;
  locationt location_begin;
  symbol_id sid = create_symbol_id();
  // Set wherever a `code_declt` is already emitted for `lhs_symbol` during
  // symbol creation below, so the any_subscript_array_needs_copy_ copy-loop
  // further down (which needs its own decl when nothing declared the symbol
  // yet, e.g. the plain-Assign path) does not emit a second one for the same
  // symbol.
  bool lhs_already_declared = false;

  const auto &target = (ast_node.contains("targets")) ? ast_node["targets"][0]
                                                      : ast_node["target"];

  if (
    ast_node.contains("value") && ast_node["value"].is_object() &&
    contains_tracked_numpy_view_name(ast_node["value"]))
  {
    // `self.n = len(v)` or `self.x = v[0]` stores a scalar read of it.
    if (is_attribute_store_of_numpy_view(target, ast_node["value"]))
      throw std::runtime_error(
        "TypeError: storing a copied numpy view in an attribute is not "
        "supported");

    if (
      target.value("_type", "") == "Name" && !current_func_name_.empty() &&
      target.contains("id"))
    {
      symbol_id target_sid = create_symbol_id();
      target_sid.set_object(target["id"].get<std::string>());
      if (is_global_variable(target_sid))
        throw std::runtime_error(
          "TypeError: storing a copied numpy view in a global is not "
          "supported");
    }
  }

  if (ast_node.contains("value") && ast_node["value"].is_object())
  {
    reject_numpy_view_identity_query(ast_node["value"]);
    track_numpy_view_call_escape(ast_node["value"]);
  }

  // Stage 1 object-model migration (#3067/#4773): a simple Name target bound to
  // a class instance — either a constructor call `o = ClassName(...)` or an
  // alias `b = a` of an existing instance — becomes a *reference* (pointer) to
  // the object, matching CPython's reference semantics. This makes escaping
  // objects survive their defining function and makes `b = a` a pointer copy
  // (shared object) rather than a struct copy. Type the LHS as pointer-to-class
  // up front, before the declaration is emitted below; function_call_expr then
  // allocates the object and passes the pointer as `self`.
  if (
    ast_node.contains("value") && !ast_node["value"].is_null() &&
    target.contains("_type") && target["_type"] == "Name")
  {
    std::string cls;
    if (
      type_handler_.is_constructor_call(ast_node["value"]) &&
      ast_node["value"]["func"].contains("id"))
      cls = ast_node["value"]["func"]["id"].get<std::string>();
    else
      cls = alias_rhs_class(ast_node["value"]); // aliasing: `b = a`
    // `y = f(...)` where f returns a class: type y as `Cls*` so the returned
    // reference is bound (not value-copied into a struct local).
    if (cls.empty())
      cls = call_return_class(ast_node["value"]);
    // A target *explicitly annotated* as a user class (`v: Cls = obj.method()`)
    // is an instance reference too: bind it as `Cls*` so a migrated class
    // return is not value-copied into a struct slot (which mismatches the
    // pointer the callee now returns and trips value-set's make_member
    // assertion). This is the only path covering an annotated *method*-call
    // return — call_return_class above handles only plain `Name` function
    // calls.
    //
    // Gate on the *resolved* annotation type via is_user_class_struct_type —
    // the same predicate the funcdef return migration uses — not on the
    // annotation *name* through json_utils::is_class: the latter also matches
    // the built-in model classes `Tuple`/`List`/`int`, so `coord: Coordinate`
    // (= `Tuple[int, int]`) would be mistyped as a pointer-to-tuple and fault
    // on read. And require a *user-written* annotation: the annotator injects
    // an inferred `annotation` on plain assignments, naming a class for an RHS
    // that yields no instance — `_ = B() + B()` infers `B` though `__add__`
    // returns an int, `b = create("bar")` infers an overload's `Bar` though the
    // callee returns a value (#3057/#3091/#3286/#3921).
    if (
      cls.empty() && ast_node.contains("annotation") &&
      !ast_node["annotation"].is_null() &&
      !ast_node.value("_inferred_annotation", false) &&
      is_user_class_struct_type(current_element_type))
      cls = lhs_type;
    if (!cls.empty())
    {
      typet st = type_handler_.get_typet(cls);
      if (st.id() == "symbol" || st.is_struct())
      {
        current_element_type = gen_pointer_type(st);
        element_type = current_element_type;
      }
    }
  }

  // None/Optional unification (#4653/#4796), step B: a local target annotated
  // `Optional[Class]` / `Class | None` is a nullable class reference — type it
  // `Class*` (NULL for None) so it unifies with the pointer instances assigned
  // to it. Build the class on demand first (process_forward_reference) so its
  // struct symbol is complete, not a null/incomplete stub. Scoped to nullable
  // annotations of user classes only, so non-Optional class variables and the
  // object-lifetime flip are unaffected.
  if (
    target.contains("_type") && target["_type"] == "Name" &&
    !current_element_type.is_pointer() && ast_node.contains("annotation"))
  {
    const std::string opt_cls =
      annotated_optional_class(ast_node["annotation"]);
    if (!opt_cls.empty())
    {
      nlohmann::json cls_ref;
      cls_ref["_type"] = "Name";
      cls_ref["id"] = opt_cls;
      process_forward_reference(cls_ref, target_block);
      typet st = type_handler_.get_typet(opt_cls);
      if (st.id() == "symbol" || st.is_struct())
      {
        current_element_type = gen_pointer_type(st);
        element_type = current_element_type;
      }
    }
  }

  // Flow-sensitive class tracking (#4771/#4772): at an unconditional top-level
  // (depth-1) assignment, record the class most recently assigned to the target
  // lvalue ("v" or "v.attr"), last-write-wins. Read back in converter_expr to
  // resolve nested attribute access on a field the usage-site scanner left as
  // any_type(). Depth-1 gating + clearing on nested-body entry (get_block) keep
  // it from adopting a class across a control-flow join.
  if (
    block_nesting_ == 1 && ast_node.contains("value") &&
    !ast_node["value"].is_null())
  {
    const std::string path = flow_lvalue_path(target);
    if (!path.empty())
    {
      // Rebinding a bare variable `v` makes its previously-tracked attributes
      // (`v.attr`) refer to the old object; drop them so a later `v.attr` read
      // can't reuse a stale class.
      if (path.find('.') == std::string::npos)
      {
        const std::string prefix = path + ".";
        for (auto it = flow_class_map_.begin(); it != flow_class_map_.end();)
        {
          if (it->first.rfind(prefix, 0) == 0)
            it = flow_class_map_.erase(it);
          else
            ++it;
        }
      }
      std::string cls = flow_rhs_class(ast_node["value"]);
      if (cls.empty())
        cls =
          call_return_class(ast_node["value"]); // `v = f()` returning a class
      if (!cls.empty())
        flow_class_map_[path] = cls;
      else
        flow_class_map_.erase(path);
    }
  }

  // Handle forward references
  if (
    ast_node.contains("value") && !ast_node["value"].is_null() &&
    ast_node["value"]["_type"] == "Call" &&
    type_handler_.is_constructor_call(ast_node["value"]))
  {
    process_forward_reference(ast_node["value"]["func"], target_block);
  }

  // Handle dict subscript assignment: dict[key] = value
  if (
    dict_handler_->handle_subscript_assignment_check(
      *this, ast_node, target, target_block))
    return;

  if (target.contains("_type") && target["_type"] == "Subscript")
  {
    reject_unsafe_numpy_view_target(target);

    exprt container_expr = get_expr(target["value"]);
    typet container_type = container_expr.type();

    if (reject_immutable_item_assignment(container_expr, target_block))
      return;

    if (
      try_dispatch_dunder_setitem(
        target, ast_node, container_expr, target_block))
      return;

    const bool container_is_list =
      type_handler::is_list_type(container_type) ||
      (container_type.is_pointer() &&
       type_handler::is_list_type(container_type.subtype()));

    // List slice assignment (a[i:j:k] = ...) is lowered to the
    // __ESBMC_list_slice_assign model, which mutates the target list in
    // place with CPython semantics. Falling through to the generic store
    // instead would evaluate get_expr(a[i:j]) — a *copy* of the slice — and
    // assign into that temporary, leaving the original list unchanged; a
    // later read then sees stale values, so ESBMC would report a buggy
    // program as SUCCESSFUL (silent unsoundness). Reject non-list containers
    // (e.g. strings) explicitly instead. Object slice __setitem__ is handled
    // above; tuples raise TypeError above; dict subscripts are handled by
    // handle_subscript_assignment_check earlier.
    if (
      target.contains("slice") && target["slice"].is_object() &&
      target["slice"].value("_type", "") == "Slice")
    {
      if (
        container_is_list && ast_node.contains("value") &&
        !ast_node["value"].is_null())
      {
        python_list(*this, target)
          .assign_slice(container_expr, target["slice"], ast_node["value"]);
        return;
      }

      reject_numpy_view_slice_assignment(target);
      throw std::runtime_error(
        "Slice assignment is only supported on list targets");
    }

    if (
      container_is_list && target.contains("slice") &&
      target["slice"].is_object() && ast_node.contains("value") &&
      !ast_node["value"].is_null())
    {
      is_converting_rhs = true;
      exprt rhs = get_expr(ast_node["value"]);
      is_converting_rhs = false;

      if (type_utils::is_none_type(rhs.type()))
      {
        python_list list_handler(*this, target);
        list_handler.handle_subscript_assign_none(
          container_expr, target["slice"], rhs);
        return;
      }
    }
  }

  if (ast_node["_type"] == "AnnAssign")
  {
    // Extract name and set in symbol ID
    std::string name = extract_target_name(target);
    sid.set_object(name);
    redirect_nonlocal(sid);
    annotated_name = name;

    // Check if this is a forward declaration with union type and no value
    // e.g., dt: str | datetime (without assignment)
    // These should be skipped; wait for the actual assignment
    bool is_union_type = false;
    if (
      ast_node.contains("annotation") && !ast_node["annotation"].is_null() &&
      ast_node["annotation"].contains("_type") &&
      ast_node["annotation"]["_type"] == "BinOp")
    {
      is_union_type = true;
    }

    if (is_union_type && ast_node["value"].is_null())
    {
      // Skip this forward declaration; wait for the actual assignment
      // that will give us the type information
      return;
    }

    // Infer type from function return if annotation is "Any"
    lhs_type = infer_type_from_any_annotation(ast_node, lhs_type);

    // Process RHS before LHS if in function scope, or for a global that
    // infer_type_from_any_annotation above already resolved to a tagged
    // return type (needs checking against the actual RHS type).
    exprt rhs;
    if (
      (sid.to_string().find("@F") != std::string::npos &&
       sid.to_string().find("@C") == std::string::npos) ||
      module_scope_rhs_needs_type_probe(ast_node))
    {
      is_right = true;
      if (!ast_node["value"].is_null())
      {
        // This RHS build only exists to probe rhs.type() for the Any/char*
        // string adjustment below; the value is discarded and the real RHS is
        // built again later. Skip it for kinds whose type is statically known
        // and never a char* string, otherwise get_expr emits the whole
        // construction a second time as dead code. Dict literals were already
        // skipped (handled specially later); list literals and comprehensions
        // matter most — eliding their dead duplicate roughly halves
        // list-construction cost on construction-heavy programs (#5121). Calls
        // are skipped too, to avoid re-running their side effects (e.g. a
        // second list.pop()).
        if (!rhs_skips_type_probe(ast_node["value"]))
        {
          if (ast_node["value"].value("_type", std::string()) != "Call")
          {
            // Discarded probe: suppress the ZeroDivisionError guard so a
            // division here is not emitted (and its divisor not evaluated) an
            // extra time; the real RHS build below emits it once.
            rhs = probe_rhs_type(ast_node["value"], [&] {
              return get_rhs_with_dict_resolution(
                ast_node, current_element_type);
            });
          }
        }
      }
      is_right = false;
    }

    // When the annotation resolves to `Any` (void*) but the RHS is a concrete
    // string (char*), adopt the string type for the symbol. Comprehension and
    // `for`-loop targets over an unannotated string parameter are lowered as
    // `char: Any = s[i]`; leaving the target void* makes list.append() miss the
    // string-pointer storage branch in build_list_push_call, so the element
    // pointer is byte-copied and corrupted (esbmc/esbmc#5158). This mirrors the
    // Call-RHS handling in infer_type_from_any_annotation for a non-Call RHS.
    // `rhs` is default-constructed (empty type) outside function scope, where
    // is_pointer() is false, so no extra nil guard is needed.
    if (
      python_expr::is_void_pointer(current_element_type) &&
      rhs.type().is_pointer() &&
      type_utils::is_char_storage(rhs.type().subtype()))
    {
      current_element_type = rhs.type();
    }

    // An inferred annotation is just a guess; adopt the tagged type if the
    // RHS turns out tagged, same as an Any-annotated target below.
    if (
      (python_expr::is_void_pointer(current_element_type) ||
       ast_node.value("_inferred_annotation", false)) &&
      type_handler_.is_tagged_scalar_type(rhs.type()))
    {
      current_element_type = rhs.type();
    }

    current_element_type =
      resolve_any_subscript_array_type(ast_node, current_element_type);
    current_element_type =
      resolve_call_argument_array_type(ast_node, current_element_type);
    current_element_type =
      resolve_numpy_reducer_call_array_type(ast_node, current_element_type);
    current_element_type =
      resolve_lambda_call_result_type(ast_node, current_element_type);
    current_element_type =
      resolve_numpy_arithmetic_type(ast_node, rhs, current_element_type);

    // Location and symbol lookup
    location_begin = get_location_from_decl(target);
    annotation_location = location_begin;
    can_emit_annotation_check = true;
    lhs_symbol = symbol_table_.find_symbol(sid.to_string().c_str());

    bool is_global = is_global_variable(sid);
    if (is_global)
      lhs_symbol = symbol_table_.find_symbol(sid.global_to_string().c_str());

    // Symbol creation
    if (!lhs_symbol || !is_global)
    {
      std::string module_name = location_begin.get_file().as_string();

      symbolt symbol = create_assigned_symbol(
        module_name,
        name,
        sid,
        location_begin,
        current_element_type,
        is_global);

      bool symbol_created = (lhs_symbol == nullptr);
      lhs_symbol = symbol_table_.move_symbol_to_context(symbol);

      if (!symbol_created)
        retype_placeholder_to_class(*lhs_symbol, current_element_type);

      // Add declaration statement ONLY for newly created local variables
      if (symbol_created && !current_func_name_.empty() && !is_global)
      {
        code_declt decl(symbol_expr(*lhs_symbol));
        decl.location() = location_begin;
        target_block.copy_to_operands(decl);
        lhs_already_declared = true;
      }
    }
    else
    {
      // A pre-registered module global reached from a `global` declaration
      // skips the branch above, so it never got the placeholder widening and
      // the constructor overran its scalar storage (#6243).
      retype_placeholder_to_class(*lhs_symbol, current_element_type);
    }

    if (lhs_symbol && ast_node.contains("annotation"))
      get_typechecker().cache_annotation_types(
        *lhs_symbol, ast_node["annotation"]);

    if (
      type_assertions_enabled() && lhs_symbol &&
      ast_node.contains("annotation"))
    {
      auto &tc = get_typechecker();
      annotation_types = tc.get_annotation_types(lhs_symbol->id.as_string());
      if (
        !annotation_types.empty() &&
        !type_utils::should_skip_type_assertion(annotated_type))
      {
        annotated_type = annotation_types.front();
        can_emit_annotation_check = true;
        annotation_location = location_begin;
        annotated_name = name;
        annotation_candidates = annotation_types;
      }
    }

    // Check for uninitialized usage
    if (lhs_symbol)
    {
      for (std::string &s : local_loads)
      {
        if (lhs_symbol->id.as_string() == s)
        {
          throw std::runtime_error(
            "Variable " + sid.get_object() + " in function " +
            current_func_name_ + " is uninitialized.");
        }
      }
    }

    // Create LHS expression
    lhs = create_lhs_expression(target, lhs_symbol, location_begin);

    reject_copied_numpy_view_in_container(ast_node, {"Dict"});

    // Handle dict literal assignment specially - after LHS is created
    if (dict_handler_->handle_literal_assignment_check(*this, ast_node, lhs))
    {
      if (type_assertions_enabled() && can_emit_annotation_check)
        get_typechecker().emit_type_annotation_assertion(
          lhs,
          annotated_type,
          annotation_types,
          annotated_name,
          annotation_location,
          target_block);
      return;
    }
  }
  else if (ast_node["_type"] == "Assign")
  {
    const auto &target = ast_node["targets"][0];
    location_begin = get_location_from_decl(target);

    // Handle tuple/list unpacking
    if (handle_unpacking_assignment(ast_node, target, target_block))
      return;

    // a.flat[i] = x
    if (try_handle_flat_index_assignment(ast_node, target, target_block))
      return;

    // Normal assignment handling
    std::string name = extract_target_name(target);
    sid.set_object(name);
    redirect_nonlocal(sid);
    lhs_symbol = resolve_subscript_base_symbol(
      target, name, symbol_table_.find_symbol(sid.to_string()));

    bool is_global = is_global_variable(sid);

    reject_copied_numpy_view_in_container(ast_node, {"Dict"});

    // Handle unannotated dict literal assignment
    if (
      !lhs_symbol && dict_handler_->handle_unannotated_literal_check(
                       *this, ast_node, target, sid))
      return;

    // Create symbol for unannotated assignments with inferrable types.
    // If the annotator injected an "annotation" field and we already have a
    // valid type in current_element_type, use it directly so that user-defined
    // classes named "List"/"Dict" are not mis-resolved to built-in types.
    if (!lhs_symbol && !is_global)
    {
      if (
        ast_node.contains("annotation") && !ast_node["annotation"].is_null() &&
        !current_element_type.is_empty())
      {
        current_element_type =
          resolve_any_subscript_array_type(ast_node, current_element_type);
        current_element_type =
          resolve_call_argument_array_type(ast_node, current_element_type);

        std::string module_name = location_begin.get_file().as_string();
        symbolt symbol = create_symbol(
          module_name,
          name,
          sid.to_string(),
          location_begin,
          current_element_type);
        symbol.lvalue = true;
        // Inferred-annotation Assign: module-scope symbols are not
        // file-local (so rw_set recognises them); function-locals are.
        symbol.file_local = !current_func_name_.empty();
        symbol.is_extern = false;
        lhs_symbol = symbol_table_.move_symbol_to_context(symbol);
      }
      else
      {
        lhs_symbol = create_symbol_for_unannotated_assign(
          ast_node, target, sid, is_global);
      }
    }

    // The is_global branch above only locates pre-registered module-level
    // symbols; it does not synthesise one. If we still have no symbol here,
    // create_lhs_expression would dereference a null symbolt* in symbol_expr
    // and crash. For a verifier, refusing with a diagnostic is the only safe
    // behaviour — silently fabricating a symbol could change the verdict.
    if (!lhs_symbol)
      throw std::runtime_error("Type undefined for \"" + name + "\"");

    lhs = create_lhs_expression(target, lhs_symbol, location_begin);

    if (ast_node.contains("annotation"))
      get_typechecker().cache_annotation_types(
        *lhs_symbol, ast_node["annotation"]);

    // The annotation of `l` describes `l`, not an element `l[i] = v` stores.
    if (type_assertions_enabled() && target["_type"] != "Subscript")
    {
      auto &tc = get_typechecker();
      annotation_types = tc.get_annotation_types(lhs_symbol->id.as_string());
      if (
        !annotation_types.empty() &&
        !type_utils::should_skip_type_assertion(lhs_symbol->get_type()))
      {
        annotated_type = annotation_types.front();
        can_emit_annotation_check = true;
        annotation_location = location_begin;
        annotated_name = name;
        annotation_candidates = annotation_types;
      }
    }
  }

  if (
    type_assertions_enabled() && can_emit_annotation_check &&
    annotation_candidates.empty() &&
    !type_utils::should_skip_type_assertion(annotated_type))
    annotation_candidates.push_back(annotated_type);

  const bool has_value = has_non_null_value(ast_node);
  bool is_ctor_call =
    has_value && type_handler_.is_constructor_call(ast_node["value"]);
  retype_for_class_rebind(
    target,
    ast_node,
    is_ctor_call,
    sid,
    location_begin,
    lhs_symbol,
    lhs,
    target_block);
  current_lhs = constructor_target(ast_node, lhs, is_ctor_call);
  is_converting_lhs = false;

  // A bare `a = ...` rebind is invisible to reject_unsafe_numpy_view_target
  // (Subscript targets only); detach any live pointer-backed view of the
  // old `a` before its storage is overwritten below, so the view keeps
  // observing what it saw pre-rebind instead of silently switching to
  // whatever `a` is rebound to. Common to both the annotated and
  // unannotated assignment branches above -- the annotator may inject an
  // annotation onto what the user wrote as a plain `a = ...`, routing it
  // through either one.
  if (should_detach_numpy_pointer_views_for_assignment(target, ast_node))
    detach_numpy_pointer_views_of(
      lhs.identifier().as_string(), location_begin, target_block);

  reject_copied_numpy_view_in_container(ast_node, {"List", "Tuple", "Dict"});

  numpy_result_is_fresh_copy_ = false;
  numpy_result_is_view_ = false;
  // Get RHS
  nlohmann::json effective_ast_node = rewrite_assign_rhs_node(ast_node);

  exprt rhs;
  bool converted_value = false;
  if (!effective_ast_node["value"].is_null())
  {
    if (
      has_cached_any_subscript_rhs_ &&
      !should_rebuild_cached_numpy_row_subscript_rhs(
        effective_ast_node["value"]))
    {
      // Already converted once by resolve_any_subscript_array_type's type
      // probe; reuse it rather than converting the same Subscript node (and
      // re-emitting any temporaries it built) a second time.
      rhs = cached_any_subscript_rhs_;
      has_cached_any_subscript_rhs_ = false;
    }
    else
    {
      has_cached_any_subscript_rhs_ = false;
      is_converting_rhs = true;
      const nlohmann::json *saved_assigned_value =
        std::exchange(assigned_value_, &effective_ast_node["value"]);

      if (lhs_symbol)
        rhs = get_rhs_with_dict_resolution(
          effective_ast_node, lhs_symbol->get_type());
      else
        rhs = get_expr(effective_ast_node["value"]);

      assigned_value_ = saved_assigned_value;
      is_converting_rhs = false;
    }

    converted_value = true;

    reject_unsafe_numpy_string_binding(effective_ast_node["value"], lhs);

    // Handle string literal conversion
    rhs = handle_string_literal_rhs(effective_ast_node, lhs_type, rhs);
    rhs = indexed_char_to_string(string_handler_, lhs_type, lhs, rhs);
    fit_numpy_string_store(lhs, rhs);
    reject_numpy_scalar_in_attribute(lhs, rhs);
    rhs = fit_numpy_integer_store(lhs, rhs, effective_ast_node["value"]);
    bind_numpy_scalar_name(target, lhs_symbol, lhs, rhs);
  }

  if (converted_value && rhs != exprt("_init_undefined"))
  {
    const typet lhs_runtime_type =
      lhs_symbol ? lhs_symbol->get_type() : lhs.type();
    const symbolt *rhs_symbol =
      rhs.is_symbol() ? symbol_table_.find_symbol(rhs.identifier()) : nullptr;
    if (
      dict_handler_->is_dict_type(lhs_runtime_type) &&
      type_handler::is_list_model(
        rhs_symbol ? rhs_symbol->get_type() : rhs.type()))
    {
      throw std::runtime_error(
        "Unsupported reassignment from dict to list for variable '" +
        sid.get_object() + "'");
    }

    // Handle throw expression
    if (rhs.statement() == "cpp-throw")
    {
      rhs.location() = location_begin;
      codet code_expr("expression");
      code_expr.operands().push_back(rhs);
      code_declt decl(symbol_expr(*lhs_symbol));
      decl.location() = location_begin;

      target_block.copy_to_operands(code_expr);
      target_block.copy_to_operands(decl);
      current_lhs = nullptr;
      return;
    }

    // Dynamic retyping (#4770, #4774). A variable whose current static type is
    // a numeric scalar is being reassigned a string value (or vice versa). The
    // GOTO IR binds one type per symbol, so the new value cannot be stored in
    // the old slot. We model the rebinding by minting a fresh symbol of the new
    // type, declaring it, and redirecting later loads of the name to it via
    // retype_aliases_ (keyed by the function-qualified symbol id, so aliases
    // never leak between functions). We then fall through to the normal
    // assignment path with the new, correctly typed symbol.
    //
    // On the unconditional spine (block_nesting_ == function_body_depth_ + 1)
    // the alias persists for the rest of the body — there is no control-flow
    // join that could leave the runtime type ambiguous. Inside an if/else/try
    // body the same rebinding is applied for in-body reads, but get_block
    // snapshots retype_aliases_ on body entry and restores it on exit, so the
    // retype does not leak across the join (the post-join view keeps the
    // pre-conditional type — see retype_str_cond_gated).
    //
    // Refused inside a while/for body (loop_body_depth_ > 0): a loop target
    // variable leaks past the loop in Python, so the retyped value must remain
    // visible after the body rather than be reverted at the join. A number
    // rebound to a str there is refused (reject_number_to_str_retype_in_loop);
    // other rebindings keep the existing fallback. Class bodies are excluded
    // via current_class_name_: their attribute symbols are managed separately
    // by python_class_builder. A bytes is let through in both: a store in a
    // loop must reach the slot an earlier rebinding took (#13014).
    if (lhs_symbol && may_have_retype_slot(lhs))
    {
      // The LHS lookup above returns the ORIGINAL symbol. If this variable was
      // already retyped, its live value lives in the alias target; resolve to
      // it so a further retype is detected against the current type and a
      // same-type write lands in the live slot (mirrors the load redirect in
      // converter_expr). The alias is always keyed by the original id, which is
      // what loads resolve before redirecting.
      lhs_symbol = retype_store_symbol(target, lhs, lhs_symbol);
      const std::string orig_id = lhs_symbol->id.as_string();
      auto existing = retype_aliases_.find(orig_id);
      if (existing != retype_aliases_.end())
      {
        if (symbolt *live = symbol_table_.find_symbol(existing->second))
        {
          lhs_symbol = live;
          lhs = symbol_expr(*live);
          current_lhs = &lhs;
        }
      }

      if (
        is_scalar_retype(
          type_handler_,
          lhs.type(),
          rhs.type(),
          block_nesting_ == function_body_depth_ + 1) ||
        needs_fresh_retype_slot(lhs, rhs, orig_id, sid, ast_node))
      {
        symbolt *new_symbol_ptr = mint_retyped_symbol(
          *lhs_symbol, orig_id, rhs.type(), location_begin, sid, target_block);

        lhs_symbol = new_symbol_ptr;
        lhs = symbol_expr(*new_symbol_ptr);
        current_lhs = &lhs;
        // Fall through: the normal assignment handling below now stores rhs
        // into the new, type-matched symbol.
      }
      else
        reject_bytes_retype(*lhs_symbol, rhs.type());
    }

    reject_bool_to_int_retype(lhs_symbol, rhs.type(), ast_node);
    reject_number_to_str_retype_in_loop(lhs_symbol, lhs, rhs.type());

    // Python dynamic typing: if a variable already has a numeric type (e.g.
    // double from float()) and is being reassigned to a pointer/string type
    // (e.g. char* from chr()), the GOTO IR cannot represent this type change
    // safely — the old SSA constant and the new pointer type mismatch in both
    // the symex renamer and the SMT encoder. Skip the assignment so the prior
    // type and value are preserved. This is sound for verification as long as
    // the new value is not used in a subsequent assertion.
    if (
      lhs_symbol && !lhs.type().is_pointer() && rhs.type().is_pointer() &&
      // only skip string (char*) reassignment, not None (void*/bool*)
      type_utils::is_char_integer(rhs.type().subtype()) &&
      type_utils::is_number_type(scalar_probe_type(lhs.type())))
    {
      refuse_dropped_attribute_store(lhs);
      // Still emit the RHS as a void call so exceptions/side-effects are
      // preserved (e.g. chr() out-of-range ValueError, or a method that mutates
      // `self` while returning a string that does not fit the annotated scalar
      // slot, as in `n: int = obj.method_returning_str()`). The call reaches
      // here either as a side_effect_function_call expression or as an
      // already-lowered code_function_call statement (nil result); handle both,
      // otherwise the call — and its side effects — would be dropped entirely.
      if (
        rhs.id() == "sideeffect" &&
        rhs.statement() == irep_idt("function_call"))
      {
        const side_effect_expr_function_callt &se =
          to_side_effect_expr_function_call(rhs);
        code_function_callt void_call;
        void_call.function() = se.function();
        void_call.arguments() = se.arguments();
        void_call.location() = rhs.location();
        add_instruction(void_call);
      }
      else if (rhs.is_code() && rhs.statement() == irep_idt("function_call"))
      {
        const code_function_callt &cc = to_code_function_call(to_code(rhs));
        code_function_callt void_call;
        void_call.function() = cc.function();
        void_call.arguments() = cc.arguments();
        void_call.location() = rhs.location();
        add_instruction(void_call);
      }
      current_lhs = nullptr;
      return;
    }

    reject_one_sided_tagged_store(lhs, rhs);
    adopt_tagged_element(lhs_symbol, lhs, rhs);

    rhs = coerce_to_optional_payload(
      *tuple_handler_,
      rhs,
      lhs.type(),
      get_location_from_decl(ast_node),
      target_block);

    rhs = outliving_bytes_store(lhs, rhs, ast_node, target_block);
    // Handle type adjustments
    handle_assignment_type_adjustments(
      lhs_symbol, lhs, rhs, lhs_type, ast_node, is_ctor_call);
    rhs = tuple_handler_->coerce_to_tuple_type(
      rhs, lhs.type(), get_location_from_decl(ast_node), target_block);
    set_none_flag(lhs, ast_node, target_block);
    set_presence_flag(lhs, ast_node, target_block);

    // Propagate $input_str$ → $input_len$ companion mapping so that len()
    // on any alias of an input() string can use the symbolic length directly.
    // Must run before type-branching which may take early returns.
    if (lhs.is_symbol())
    {
      const exprt &named = string_buffer_of(rhs);
      if (named.is_symbol())
      {
        const std::string rhs_id = named.identifier().as_string();
        auto it = input_str_to_len_sym_.find(rhs_id);
        if (it != input_str_to_len_sym_.end())
          input_str_to_len_sym_[lhs.identifier().as_string()] = it->second;
        else
          input_str_to_len_sym_.erase(lhs.identifier().as_string());
      }
      else
      {
        // RHS is not a symbol with a mapped input length: clear any stale
        // mapping
        input_str_to_len_sym_.erase(lhs.identifier().as_string());
      }
    }

    // Function call handling
    if (rhs.is_function_call())
    {
      // Static constructor compatibility check for annotated variables:
      // if var is annotated with a class type (e.g., Animal) and the RHS
      // constructor is a different, non-derived class (e.g., Car), inject
      // an assertion failure.
      if (
        type_assertions_enabled() && can_emit_annotation_check &&
        is_ctor_call && ast_node.contains("annotation") &&
        ast_node["annotation"].contains("id"))
      {
        std::string expected_base =
          ast_node["annotation"]["id"].get<std::string>();
        std::string ctor_name =
          get_typechecker().get_constructor_name(ast_node["value"]["func"]);

        if (
          !expected_base.empty() && !ctor_name.empty() &&
          !get_typechecker().class_derives_from(ctor_name, expected_base))
        {
          // V.3: build the always-fail assert condition in IREP2.
          code_assertt ctor_assert(migrate_expr_back(gen_false_expr()));
          ctor_assert.location() = location_begin;
          ctor_assert.location().comment(
            "Constructor '" + ctor_name +
            "' is incompatible with annotated type '" + expected_base + "'");
          target_block.copy_to_operands(ctor_assert);
        }
      }

      handle_function_call_rhs(
        effective_ast_node,
        lhs_symbol,
        lhs,
        rhs,
        location_begin,
        is_ctor_call,
        target_block);
      if (type_assertions_enabled() && can_emit_annotation_check)
        get_typechecker().emit_type_annotation_assertion(
          lhs,
          annotated_type,
          annotation_types,
          annotated_name,
          annotation_location,
          target_block);
      if (
        effective_ast_node.contains("value") &&
        effective_ast_node["value"].is_object())
      {
        update_numpy_random_generator_binding(lhs, effective_ast_node["value"]);
        update_numpy_array_binding(lhs, effective_ast_node["value"]);
      }
      else
        clear_numpy_view_copy(lhs);
      current_lhs = nullptr;
      return;
    }

    // Type-incompatible reassignment: scalar variable assigned a
    // string/array value. Must check BEFORE adjust_statement_types
    // which would coerce rhs type to match lhs, hiding the mismatch.
    // Only enforce when type assertions are enabled (--is-instance-check).
    if (
      type_assertions_enabled() && is_array_into_scalar(lhs.type(), rhs.type()))
    {
      // V.3: build the always-fail assert condition in IREP2.
      code_assertt type_assert(migrate_expr_back(gen_false_expr()));
      type_assert.location() = location_begin;
      type_assert.location().comment(
        "Type violation: incompatible types in assignment");
      target_block.copy_to_operands(type_assert);
      if (type_assertions_enabled() && can_emit_annotation_check)
        get_typechecker().emit_type_annotation_assertion(
          lhs,
          annotated_type,
          annotation_types,
          annotated_name,
          annotation_location,
          target_block);
      current_lhs = nullptr;
      return;
    }

    reject_conditional_numpy_alias_rebind(lhs, effective_ast_node);

    if (emit_list_element_replacement(*this, ast_node, lhs, rhs, target_block))
    {
      current_lhs = nullptr;
      return;
    }

    // `r = p.q` binds the instance the attribute holds (#13416).
    rhs = held_instance_reference(ast_node, target, rhs);
    // A tuple member read (`b = t[1]`) yields the stored `Cls*`.
    bind_class_reference(lhs_symbol, lhs, rhs);
    adjust_statement_types(lhs, rhs);

    // Handle list type info propagation. A subscript store rebinds an element,
    // not the container, and its lhs is an unnamed dereference -- propagating
    // would write the element's entries into the empty-key bucket that
    // attribute-rooted lists (self.xs) use as their map key (#7360).
    if (
      lhs.type() == rhs.type() && type_handler::is_list_type(lhs.type()) &&
      !assignment_target_is_subscript(ast_node))
    {
      propagate_list_type_info(lhs, rhs, lhs_symbol);
      bind_tuple_member_list_types(ast_node, lhs, rhs);
    }
    else if (
      rhs.type() != lhs.type() && lhs.type().is_array() &&
      !rhs.type().is_code())
    {
      // Note: lhs.type() may be a fixed-size array (e.g. a string literal's
      // char array) whose size is a constant, so no nil-size invariant holds
      // here. The previous debug assert only passed because binding
      // `const array_typet& = lhs.type()` constructed a throwaway array (with
      // a nil size) rather than reinterpreting the real type; it asserted
      // nothing meaningful and is removed.
      python_expr::set_symbol_type_if_carried(*lhs_symbol, rhs.type());

      // Stored, not given as the declaration's value: a class attribute has
      // static lifetime, so that value would be its static initializer, read
      // before the class body runs.
      code_declt decl(symbol_expr(*lhs_symbol));
      decl.location() = location_begin;
      target_block.copy_to_operands(decl);
      code_assignt store(symbol_expr(*lhs_symbol), rhs);
      store.location() = location_begin;
      target_block.copy_to_operands(store);
      if (type_assertions_enabled() && can_emit_annotation_check)
        get_typechecker().emit_type_annotation_assertion(
          lhs,
          annotated_type,
          annotation_types,
          annotated_name,
          annotation_location,
          target_block);
      current_lhs = nullptr;
      return;
    }

    if (any_subscript_array_needs_copy_ && lhs.type().is_array())
    {
      any_subscript_array_needs_copy_ = false;

      const array_typet &dst_type = to_array_type(lhs.type());
      if (!dst_type.size().is_constant())
        throw std::runtime_error(
          "TypeError: assigning a symbolic-shape array-typed subscript "
          "result to a variable is not supported");

      if (!lhs_already_declared)
      {
        code_declt decl(symbol_expr(*lhs_symbol));
        decl.location() = location_begin;
        target_block.copy_to_operands(decl);
      }

      const typet elem_type = ns.follow(dst_type.subtype());
      const BigInt len = binary2integer(dst_type.size().value().c_str(), false);
      for (BigInt i = 0; i < len; ++i)
      {
        exprt idx = from_integer(i, size_type());
        exprt src_elem = python_expr::build_index(rhs, idx, elem_type);
        exprt dst_elem = python_expr::build_index(lhs, idx, elem_type);
        code_assignt elem_assign(dst_elem, src_elem);
        elem_assign.location() = location_begin;
        target_block.copy_to_operands(elem_assign);
      }

      if (type_assertions_enabled() && can_emit_annotation_check)
        get_typechecker().emit_type_annotation_assertion(
          lhs,
          annotated_type,
          annotation_types,
          annotated_name,
          annotation_location,
          target_block);
      update_numpy_array_binding(lhs, effective_ast_node["value"]);
      current_lhs = nullptr;
      return;
    }

    python_list(*this, target).retype_element_store(lhs, rhs);

    // Box a plain value into a dynamically-typed attribute's fields.
    if (
      type_handler_.is_tagged_scalar_type(lhs.type()) &&
      !type_handler_.is_tagged_scalar_type(rhs.type()))
    {
      box_into_tagged_slot(rhs, location_begin, lhs, target_block);
      current_lhs = nullptr;
      return;
    }

    python_list(*this, target).record_item_type(lhs, rhs, target_block);
    code_assignt code_assign(lhs, rhs);
    code_assign.location() = location_begin;
    target_block.copy_to_operands(code_assign);
    reject_nonconstant_numpy_view_write(target);
    if (
      effective_ast_node.contains("value") &&
      effective_ast_node["value"].is_object())
    {
      update_numpy_random_generator_binding(lhs, effective_ast_node["value"]);
      update_numpy_array_binding(lhs, effective_ast_node["value"]);
    }
    else
      clear_numpy_view_copy(lhs);
    if (type_assertions_enabled() && can_emit_annotation_check)
      get_typechecker().emit_type_annotation_assertion(
        lhs,
        annotated_type,
        annotation_types,
        annotated_name,
        annotation_location,
        target_block);
  }
  else
  {
    // No Python reader wants #zero_initializer; only Solidity's converter
    // reads it, on its own values.
    lhs_symbol->set_value(migrate_expr(gen_zero(current_element_type, true)));

    code_declt decl(symbol_expr(*lhs_symbol));
    decl.location() = location_begin;
    target_block.copy_to_operands(decl);
  }

  current_lhs = nullptr;
}

typet python_converter::resolve_variable_type(
  const std::string &var_name,
  const locationt &loc)
{
  std::string function = loc.get_function().as_string();
  nlohmann::json decl_node = find_var_decl(var_name, function, *ast_json);

  if (!decl_node.empty())
  {
    if (decl_node.contains("annotation") && !decl_node["annotation"].is_null())
    {
      const auto &annotation = decl_node["annotation"];

      try
      {
        // Handle rich annotations such as Union, Optional, module attributes,
        // etc. via the unified helper.
        return get_type_from_annotation(annotation, decl_node);
      }
      catch (const std::exception &e)
      {
        log_warning(
          "Failed to resolve complex annotation for '{}': {}. Falling back to "
          "simple identifier lookup.",
          var_name,
          e.what());
      }

      if (annotation.contains("id"))
      {
        std::string type_annotation = annotation["id"].get<std::string>();
        return type_handler_.get_typet(type_annotation);
      }
    }
  }

  std::string filename = loc.get_file().as_string();
  std::string symbol_id = "py:" + filename + "@F@" + function + "@" + var_name;

  const symbolt *sym = symbol_table_.find_symbol(symbol_id);
  if (sym != nullptr)
    return sym->get_type();
  else
  {
    log_error(
      "Variable '{}' not found in symbol table; cannot determine type.",
      symbol_id);
    abort();
  }
}

// `xs += [...]` rebinds the list without growing its element records, so the
// declaring literal no longer describes it and its recorded length is stale.
void python_converter::mark_augassign_list_escaped(
  const exprt &lhs,
  const exprt &rhs)
{
  if (
    lhs.is_symbol() && rhs.type() == lhs.type() &&
    type_handler::is_list_type(lhs.type()))
    mark_list_call_escaped(lhs.identifier().as_string());
}

// `c[0] = v` mutates c, it does not bind it, so a nested function's subscript
// target resolves against the enclosing scope. Minting a local here typed it
// from the RHS and refused the base as not subscriptable.
symbolt *python_converter::resolve_subscript_base_symbol(
  const nlohmann::json &target,
  const std::string &name,
  symbolt *found)
{
  if (found || target.value("_type", "") != "Subscript")
    return found;
  symbol_id global = create_symbol_id();
  global.set_object(name);
  // A `global` name skips the enclosing functions' locals (#13739).
  if (!is_global_variable(global))
    if (symbolt *enclosing = find_symbol_in_enclosing_scopes(name))
      return enclosing;
  // Storing into an element never binds the name, so it reads the global.
  global.set_function("");
  return symbol_table_.find_symbol(global.to_string());
}

symbolt *
python_converter::find_symbol_in_enclosing_scopes(const std::string &name)
{
  std::string scope = current_func_name_;
  for (size_t sep = scope.rfind("@F@"); sep != std::string::npos;
       sep = scope.rfind("@F@"))
  {
    scope.erase(sep);
    symbol_id sid = create_symbol_id();
    sid.set_function(scope);
    sid.set_object(name);
    if (symbolt *found = symbol_table_.find_symbol(sid.to_string()))
      return found;
  }
  return nullptr;
}

void python_converter::get_compound_assign(
  const nlohmann::json &ast_node,
  codet &target_block)
{
  locationt loc = get_location_from_decl(ast_node);

  // Set flags for LHS processing
  is_converting_lhs = true;
  const nlohmann::json *saved_store_target = lhs_store_target_;
  lhs_store_target_ = &ast_node["target"];

  // Get the target expression first
  exprt lhs = get_expr(ast_node["target"]);

  // Reset LHS flag and set RHS flag
  lhs_store_target_ = saved_store_target;
  is_converting_lhs = false;
  is_converting_rhs = true;

  std::string var_name;

  // Extract variable name based on target type
  if (ast_node["target"].contains("id"))
  {
    // Simple variable assignment: x += 1
    var_name = ast_node["target"]["id"].get<std::string>();
  }
  else if (ast_node["target"]["_type"] == "Attribute")
  {
    // Don't extract just the attribute name for type resolution
    // The type should come from the LHS expression we just created
    if (ast_node["target"].contains("attr"))
      var_name = ast_node["target"]["attr"].get<std::string>();
  }
  else if (ast_node["target"]["_type"] == "Subscript")
  {
    // Subscript assignment: arr[i] += 1
    throw std::runtime_error(
      "Subscript assignment not supported in compound assignment");
  }
  else
  {
    throw std::runtime_error(
      "Unsupported target type in compound assignment: " +
      ast_node["target"]["_type"].get<std::string>());
  }

  // Desugar `x op= v` into `x = x op v`, reusing get_var_assign's tagged
  // dispatch, or its slot for a bytes of another length, instead of
  // duplicating it here.
  const bool is_tagged = type_handler_.is_tagged_scalar_type(lhs.type());
  if (is_tagged || type_utils::is_bytes_array(lhs.type()))
  {
    static const std::set<std::string> tagged_ops = {"Add", "Sub", "Div"};
    std::string op_type = ast_node["op"]["_type"].get<std::string>();
    if (is_tagged && !tagged_ops.count(op_type))
      throw std::runtime_error(
        "operator '" + op_type +
        "' on a dynamically-typed variable is not yet supported");

    nlohmann::json binop;
    binop["_type"] = "BinOp";
    binop["left"] = ast_node["target"];
    binop["op"] = ast_node["op"];
    binop["right"] = ast_node["value"];
    copy_location_fields_from_decl(ast_node, binop);

    nlohmann::json synthetic;
    synthetic["_type"] = "Assign";
    synthetic["targets"] = nlohmann::json::array({ast_node["target"]});
    synthetic["value"] = binop;
    copy_location_fields_from_decl(ast_node, synthetic);

    is_converting_lhs = false;
    is_converting_rhs = false;
    get_var_assign(synthetic, target_block);
    return;
  }

  // For attribute assignments, use the type from the LHS expression
  // For other assignments, resolve the variable type
  if (!lhs.type().is_nil() && !lhs.type().id().empty())
    current_element_type = lhs.type();
  else
  {
    // Fallback to resolving the variable type from AST or symbol table
    current_element_type = resolve_variable_type(var_name, loc);
  }

  std::string op = ast_node["op"]["_type"].get<std::string>();

  // Check if this is a string concatenation based on variable annotation
  bool is_string_concat = false;
  if (op == "Add")
  {
    // Array- or pointer-based string concatenation
    if (
      type_handler_.is_string_type(lhs.type()) ||
      type_handler_.is_string_type(current_element_type))
    {
      is_string_concat = true;
    }
    // Check if variable is annotated as str but implemented as single char
    else if (
      is_bv_type(scalar_probe_type(lhs.type())) &&
      is_bv_type(scalar_probe_type(current_element_type)))
    {
      // Check if the variable was declared with str annotation
      nlohmann::json decl_node = get_var_node(var_name, *ast_json);
      if (
        !decl_node.empty() && decl_node.contains("annotation") &&
        decl_node["annotation"].contains("id") &&
        decl_node["annotation"]["id"] == "str")
      {
        is_string_concat = true;
      }
    }
  }

  if (is_string_concat)
  {
    exprt rhs_expr = get_expr(ast_node["value"]);
    nlohmann::json left = ast_node["target"];
    nlohmann::json right = ast_node["value"];
    exprt concatenated =
      string_handler_.handle_string_concatenation(lhs, rhs_expr, left, right);

    // Update the variable's type to match the concatenated result
    // Handle both array and pointer results
    if (
      !var_name.empty() &&
      (concatenated.type().is_array() ||
       (concatenated.type().is_pointer() &&
        type_utils::is_char_storage(concatenated.type().subtype()))))
    {
      symbol_id sid = create_symbol_id();
      sid.set_object(var_name);
      symbolt *symbol = symbol_table_.find_symbol(sid.to_string());
      if (symbol)
      {
        retype_resized_str(*symbol, lhs, concatenated);
        // Update the symbol's type to pointer if concatenated returns pointer
        symbol->set_type(migrate_type(concatenated.type()));

        // Update LHS to be a symbol with the new type
        lhs = symbol_exprt(symbol->id, symbol->get_type());

        // For pointer results, don't update the value
        // (it will be assigned via the assignment statement)
        if (concatenated.type().is_array())
          set_assigned_value(*symbol, concatenated);
      }
    }

    code_assignt code_assign(lhs, concatenated);
    code_assign.location() = loc;
    target_block.copy_to_operands(code_assign);

    // Reset RHS flag
    is_converting_rhs = false;
    return;
  }

  exprt rhs = get_binary_operator_expr(ast_node);

  // Reset RHS flag
  is_converting_rhs = false;

  record_augassign_kind(ast_node, rhs);
  store_compound_result(ast_node["target"], lhs, rhs, loc, target_block);
}

void python_converter::record_augassign_kind(
  const nlohmann::json &statement,
  const exprt &stored)
{
  const type2tc type = scalar_probe_type(stored.type());
  if (type_utils::is_number_type(type))
    augassign_kinds_[source_position(statement)] =
      is_floatbv_type(type) ? "float" : "int";
}

static bool contains_scope_or_declaration(const nlohmann::json &node)
{
  static const std::set<std::string> kinds = {
    "FunctionDef",
    "AsyncFunctionDef",
    "ClassDef",
    "Lambda",
    "Global",
    "Nonlocal"};
  return (node.is_object() && kinds.count(node.value("_type", "")) != 0) ||
         std::any_of(node.begin(), node.end(), [](const auto &child) {
           return child.is_structured() && contains_scope_or_declaration(child);
         });
}

// Whether `name` is surely a local of `def`. A nested scope or a `global` in
// the body leaves that open.
static bool binds_locally(const nlohmann::json &def, const std::string &name)
{
  return !contains_scope_or_declaration(def["body"]) &&
         (json_utils::count_name_bindings(def["args"], name) > 0 ||
          json_utils::count_name_bindings(def["body"], name) > 0);
}

// Whether a function, lambda or class nested in `node` uses the `name` of the
// scope that `node` belongs to.
static bool is_used_by_nested_scope(
  const nlohmann::json &node,
  const std::string &name,
  bool nested)
{
  const std::string type = node.is_object() ? node.value("_type", "") : "";
  const bool function =
    type == "FunctionDef" || type == "AsyncFunctionDef" || type == "Lambda";
  if (nested && type == "Name" && node.value("id", "") == name)
    return true;
  if (function && binds_locally(node, name))
    return false;
  nested |= function || type == "ClassDef";
  return std::any_of(node.begin(), node.end(), [&](const auto &child) {
    return child.is_structured() &&
           is_used_by_nested_scope(child, name, nested);
  });
}

// `x /= 2` on an int binds the name to a float, as `x = x / 2` does. On the
// spine the float takes a fresh slot, so earlier reads keep the int. Elsewhere
// the one symbol becomes a float, which is refused unless every int it holds
// and every read already converted survives that.
void python_converter::rebind_compound_target_to_float(
  const nlohmann::json &target,
  exprt &stored,
  exprt &rhs,
  const locationt &loc,
  codet &target_block)
{
  reject_attribute_scalar_change(stored, rhs);

  const std::string name = target.value("id", "");
  symbol_id sid = create_symbol_id();
  sid.set_object(name);
  const symbolt *local =
    follow_retype_alias(symbol_table_.find_symbol(sid.to_string()));
  const bool class_body =
    !current_class_name_.empty() && current_func_name_.empty();
  const bool own_name = local && !class_body && stored.is_symbol() &&
                        stored.identifier() == local->id &&
                        !is_used_by_nested_scope(current_scope_body(), name);
  if (
    own_name && loop_body_depth_ == 0 &&
    block_nesting_ == function_body_depth_ + 1)
  {
    stored = symbol_expr(*mint_retyped_symbol(
      *local, sid.to_string(), rhs.type(), loc, sid, target_block));
    return;
  }
  if (
    !own_name || local->is_parameter || int_reads_[local->id.as_string()] ||
    !has_only_exact_int_bindings(name))
    throw std::runtime_error(
      "unsupported: an augmented assignment rebinds '" +
      target.value("id", target.value("attr", "")) +
      "' from an int to a float, which not every use of it can follow");
  adjust_statement_types(stored, rhs);
}

void python_converter::store_compound_result(
  const nlohmann::json &target,
  const exprt &lhs,
  exprt rhs,
  const locationt &loc,
  codet &target_block)
{
  // An operator CPython rejects lowers to a raise; the target keeps its value.
  if (const exprt *raise = python_frontend::raised_condition(rhs))
  {
    target_block.copy_to_operands(raise_statement(*raise, loc));
    return;
  }

  if (store_through_numpy_view(target, lhs, rhs, loc, target_block))
    return;

  // P27: Promote real RHS to complex when LHS is complex (AugAssign path).
  // adjust_statement_types() is NOT called on this path, so without this
  // check, `z += 1.0` / `z *= 2` produce a struct/scalar type mismatch in IR.
  if (
    is_complex_type(lhs.type()) && !is_complex_type(rhs.type()) &&
    type_utils::is_number_type(scalar_probe_type(rhs.type())))
  {
    rhs = promote_to_complex(rhs);
  }

  // A tuple has no in-place +=: the name is bound to the longer tuple and
  // takes its type, as in `t = t + u`.
  exprt stored = lhs;
  if (
    lhs.is_symbol() && tuple_handler_->is_tuple_type(lhs.type()) &&
    tuple_handler_->is_tuple_type(rhs.type()) && lhs.type() != rhs.type())
  {
    symbol_table_.find_symbol(lhs.identifier())
      ->set_type(migrate_type(rhs.type()));
    stored.type() = rhs.type();
  }

  if (
    is_floatbv_type(scalar_probe_type(rhs.type())) &&
    !is_floatbv_type(scalar_probe_type(lhs.type())) &&
    type_utils::is_number_type(lhs.type()))
    rebind_compound_target_to_float(target, stored, rhs, loc, target_block);

  mark_augassign_list_escaped(lhs, rhs);
  set_presence_flag(lhs, target, target_block);
  target_block.copy_to_operands(get_compound_store(stored, rhs, loc));
}

// NumPy's in-place ufuncs cast with the same_kind rule: a float result does
// not fit an integer array (UFuncTypeError, a TypeError).
codet python_converter::get_compound_store(
  const exprt &lhs,
  const exprt &rhs,
  const locationt &location)
{
  codet store = code_assignt(lhs, rhs);
  if (
    lhs.type().is_array() && rhs.type().is_array() &&
    is_bv_type(scalar_probe_type(lhs.type().subtype())) &&
    is_floatbv_type(scalar_probe_type(rhs.type().subtype())))
    store = code_expressiont(
      get_exception_handler().gen_exception_raise(
        "TypeError",
        "Cannot cast ufunc output from dtype('float64') to dtype('int64') "
        "with casting rule 'same_kind'"));
  store.location() = location;
  return store;
}

// The length lives in an array's type, so branches of different lengths have
// no common type to select between; truncating one proved #8239 wrongly.
static const typet &common_array_type(const typet &a, const typet &b)
{
  BigInt a_size, b_size;
  if (
    a.subtype() != b.subtype() || to_integer(to_array_type(a).size(), a_size) ||
    to_integer(to_array_type(b).size(), b_size) || a_size != b_size)
    throw std::runtime_error(
      "unsupported: conditional expression over arrays of different lengths");
  return a;
}

typet resolve_ternary_type(
  const typet &then_type,
  const typet &else_type,
  const typet &default_type)
{
  if (then_type == else_type)
    return then_type;

  const type2tc then_kind = scalar_probe_type(then_type);
  const type2tc else_kind = scalar_probe_type(else_type);

  // Enhanced numeric promotion: int < float
  if (is_bv_type(then_kind) && is_floatbv_type(else_kind))
    return else_type;
  if (is_bv_type(else_kind) && is_floatbv_type(then_kind))
    return then_type;

  // String handling: use pointer type for consistency
  // Handles: array+array, array+pointer, pointer+array
  bool then_is_string = (then_type.is_array() &&
                         type_utils::is_char_storage(then_type.subtype())) ||
                        (then_type.is_pointer() &&
                         type_utils::is_char_storage(then_type.subtype()));
  bool else_is_string = (else_type.is_array() &&
                         type_utils::is_char_storage(else_type.subtype())) ||
                        (else_type.is_pointer() &&
                         type_utils::is_char_storage(else_type.subtype()));

  if (then_is_string && else_is_string)
    return gen_pointer_type(char_type());

  if (then_type.is_array() && else_type.is_array())
    return common_array_type(then_type, else_type);

  // Mixed signed/unsigned integers - prefer signed for safety
  if (is_signedbv_type(then_kind) && is_unsignedbv_type(else_kind))
    return then_type;
  if (is_unsignedbv_type(then_kind) && is_signedbv_type(else_kind))
    return else_type;

  // Incompatible types
  log_debug(
    "python-frontend",
    "[resolve_ternary_type] Ternary branches have incompatible types: {} vs "
    "{}, using default {}",
    then_type.id_string(),
    else_type.id_string(),
    default_type.id_string());

  return default_type;
}

bool python_converter::contains_named_expr(const nlohmann::json &node)
{
  if (node.is_object())
  {
    if (node.value("_type", "") == "NamedExpr")
      return true;
    for (auto it = node.begin(); it != node.end(); ++it)
      if (contains_named_expr(it.value()))
        return true;
  }
  else if (node.is_array())
  {
    for (const auto &e : node)
      if (contains_named_expr(e))
        return true;
  }
  return false;
}

bool python_converter::contains_nested_scope_named_expr(
  const nlohmann::json &node)
{
  static const std::set<std::string> scopes = {
    "Lambda", "ListComp", "SetComp", "DictComp", "GeneratorExp"};
  if (node.is_object() && scopes.count(node.value("_type", "")))
    return contains_named_expr(node);
  if (node.is_object() || node.is_array())
    for (const auto &child : node)
      if (contains_nested_scope_named_expr(child))
        return true;
  return false;
}

// A variable, or an attribute read through variables, which can be read twice.
static bool is_plain_read(const expr2tc &e)
{
  if (is_member2t(e))
    return is_plain_read(to_member2t(e).source_value);
  if (is_dereference2t(e))
    return is_plain_read(to_dereference2t(e).value);
  if (is_typecast2t(e))
    return is_plain_read(to_typecast2t(e).from);
  return is_symbol2t(e);
}

// Whether a str array constant is empty, reading it as strlen does; nullopt for
// any other value. Symex never ends strlen's loop over the address of an array
// constant (#8713), so a literal's truth value is folded instead.
static std::optional<bool> constant_string_is_empty(const exprt &str)
{
  if (!str.is_constant() || !str.type().is_array() || str.operands().empty())
    return std::nullopt;
  const exprt &first = str.operands().front();
  if (!first.is_constant())
    return std::nullopt;
  return first.is_zero();
}

/// The value of an and/or over a str and a bool is an `if` whose branches keep
/// their own types (#10130); its truth is the chosen branch's. Nil when no
/// branch's truth is a str's or a branch's truth is not a condition.
exprt python_converter::chosen_branch_truthiness(
  const exprt &value,
  const locationt &location)
{
  if (value.id() != "if" || has_bool_type(value))
    return nil_exprt();
  // An Optional branch is read before the Any cast, which takes its address.
  const auto branch_truth = [&](const exprt &branch) {
    const exprt bool_call = instance_bool_call(branch, location);
    if (bool_call.is_not_nil())
      return bool_call;
    return type_utils::is_optional_struct(branch.type())
             ? apply_bool_dunder(branch, location)
             : apply_string_truthiness(branch, location);
  };
  const exprt then_cond = branch_truth(value.op1());
  const exprt else_cond = branch_truth(value.op2());
  if (
    !has_bool_type(then_cond) || !has_bool_type(else_cond) ||
    (then_cond == value.op1() && else_cond == value.op2()))
    return nil_exprt();
  exprt cond = if_exprt(value.op0(), then_cond, else_cond);
  cond.location() = location;
  return cond;
}

/// A statement expression is as true as its value, read after its statements
/// run once. Unchanged when its value's truth is not a str's.
exprt python_converter::bound_value_truthiness(
  const exprt &bound,
  const locationt &location)
{
  const exprt::operandst &statements = bound.op0().operands();
  if (statements.empty() || statements.back().statement() != "expression")
    return bound;
  const exprt &value = statements.back().op0();
  const exprt cond = apply_string_truthiness(value, location);
  if (has_bool_type(value) || !has_bool_type(cond))
    return bound;
  exprt truth = bound;
  truth.type() = bool_type();
  truth.op0().operands().back().op0() = cond;
  return truth;
}

// A bool-typed conditional expression takes a str branch's truth; cast to
// bool, its address would make "" true.
void python_converter::take_str_branch_truth(
  const typet &result_type,
  exprt &then,
  exprt &else_expr,
  const locationt &location)
{
  if (!is_bool_type(scalar_probe_type(result_type)))
    return;
  then = apply_string_truthiness(then, location);
  else_expr = apply_string_truthiness(else_expr, location);
}

exprt python_converter::tagged_truthiness(
  exprt value,
  const nlohmann::json &node)
{
  if (!type_handler_.is_tagged_scalar_type(value.type()))
    return value;
  if (current_block)
    value =
      tuple_handler_->prepare_rhs_for_unpacking(node, value, *current_block);
  exprt cond = dynamic_type_handler_.build_truthiness(value);
  cond.location() = get_location_from_decl(node);
  return cond;
}

exprt python_converter::apply_string_truthiness(
  const exprt &str,
  const locationt &location)
{
  if (str.id() == "sideeffect" && str.statement() == "statement_expression")
    return bound_value_truthiness(str, location);

  if (str.id() == "if" && !has_bool_type(str))
  {
    exprt cond = chosen_branch_truthiness(str, location);
    if (cond.is_not_nil())
      return cond;
  }

  if (!type_utils::is_string_type(str.type()))
    return str;

  if (const auto empty = constant_string_is_empty(str))
  {
    exprt cond = *empty ? exprt(false_exprt()) : exprt(true_exprt());
    cond.location() = location;
    return cond;
  }

  const symbolt *strlen_sym = symbol_table_.find_symbol("c:@F@strlen");
  if (!strlen_sym)
    throw std::runtime_error("strlen not found for string truthiness check");

  // V.3: build `strlen(s) != 0` in IREP2, back-migrating once. The call is
  // built directly in IREP2; it carries no IREP2 location, so the location is
  // re-attached to the back-migrated operand below.
  expr2tc strlen_arg2;
  migrate_expr(string_handler_.get_array_base_address(str), strlen_arg2);
  expr2tc strlen_call2 = side_effect_function_call2tc(
    size_type2(), symbol_expr2tc(*strlen_sym), {strlen_arg2});
  exprt cond =
    migrate_expr_back(notequal2tc(strlen_call2, gen_zero(size_type2())));
  cond.location() = location;
  cond.op0().location() = location;
  // An Optional[str] holding None is a null pointer, which strlen must not
  // read. Only a plain read is guarded: copying a call would evaluate it twice.
  if (is_pointer_type(strlen_arg2) && is_plain_read(strlen_arg2))
  {
    cond = if_exprt(
      migrate_expr_back(notequal2tc(strlen_arg2, gen_zero(strlen_arg2->type))),
      cond,
      false_exprt());
    cond.location() = location;
  }
  return cond;
}

/// Truth-testing an object calls its __bool__ when the class defines one. The
/// caller has already resolved @p value_type to the struct behind @p cond
/// (following a pointer if need be); a non-struct or a class without the dunder
/// comes back unchanged.
/// `not obj` is a truth test, so it dispatches __bool__ exactly as `if obj:`
/// does. Kept as its own entry point so the unary-operator conversion stays a
/// single statement.
exprt python_converter::apply_bool_dunder_for_not(
  const std::string &op,
  exprt operand,
  const locationt &location)
{
  return op == "Not" ? apply_bool_dunder(operand, location) : operand;
}

bool python_converter::is_always_true_instance(const exprt &value)
{
  if (has_side_effect(value) || !is_user_class_struct_type(value.type()))
    return false;
  const std::string cls = class_name_of(value.type());
  return !find_dunder_method(cls, "__bool__") &&
         !find_dunder_method(cls, "__len__");
}

exprt python_converter::optional_or_instance_truth(
  const exprt &value,
  const locationt &location)
{
  if (
    type_utils::is_optional_struct(value.type()) ||
    is_always_true_instance(value))
    return apply_bool_dunder(value, location);
  const exprt bool_call = instance_bool_call(value, location);
  return bool_call.is_nil() ? value : bool_call;
}

bool python_converter::instance_may_be_false(const exprt &e)
{
  const typet &t = e.type().is_pointer() ? e.type().subtype() : e.type();
  if (!is_user_class_struct_type(t))
    return false;
  return truth_dunder(class_name_of(t)) != nullptr;
}

exprt python_converter::instance_bool_call(
  const exprt &value,
  const locationt &location)
{
  const bool by_reference = is_user_class_pointer(value.type());
  const bool named_value =
    value.is_symbol() && is_user_class_struct_type(value.type());
  if ((!by_reference && !named_value) || has_side_effect(value))
    return nil_exprt();
  const typet &cls = by_reference ? value.type().subtype() : value.type();
  symbolt *method = truth_dunder(class_name_of(cls));
  if (!method)
    return nil_exprt();

  side_effect_expr_function_callt call;
  call.function() = symbol_expr(*method);
  call.type() = to_code_type(method->get_type()).return_type();
  call.location() = location;
  call.arguments().push_back(by_reference ? value : gen_address_of(value));
  // A __len__ result is cast to bool: true when it is not 0.
  const exprt truth = has_bool_type(call)
                        ? exprt(call)
                        : exprt(typecast_exprt(call, bool_type()));
  if (!by_reference)
    return truth;
  // A reference may hold None, which is false.
  return and_exprt(
    not_exprt(equality_exprt(value, gen_zero(value.type()))), truth);
}

exprt python_converter::apply_bool_dunder(exprt cond, const locationt &location)
{
  if (is_untyped_nondet(cond))
  {
    cond.type() = bool_type();
    return cond;
  }

  // A mixed-type and/or value is an Any; its truth is read per operand.
  if (cond.id() == "if" && !has_bool_type(cond))
  {
    const exprt truth = chosen_branch_truthiness(cond, location);
    if (truth.is_not_nil())
      return truth;
  }

  // An optional is truthy when it holds a truthy value (#8016).
  if (type_utils::is_optional_struct(cond.type()))
  {
    const exprt base = materialize_optional(cond, nlohmann::json());
    const exprt value = unwrap_optional_if_needed(base);
    return and_exprt(
      not_exprt(member_exprt(base, "is_none", bool_type())),
      is_always_true_instance(value)
        ? exprt(true_exprt())
        : exprt(typecast_exprt(value, bool_type())));
  }

  if (is_always_true_instance(cond))
    return true_exprt();

  typet value_type = ns.follow(cond.type());
  if (value_type.is_pointer())
    value_type = ns.follow(value_type.subtype());
  if (!value_type.is_struct())
    return cond;

  const std::string class_name = class_name_of(value_type);
  if (class_name.empty())
    return cond;

  symbolt *bool_method = truth_dunder(class_name);
  if (!bool_method)
    return cond;

  // __bool__ expects self by reference. A migrated instance is already a
  // `Class*` pointer (pass it through); a by-value struct must be a named
  // object whose address we take.
  const bool object_is_ptr = cond.type().is_pointer();
  if (!object_is_ptr && !cond.is_symbol())
    cond = store_call_result(cond, location, "cond_obj");

  side_effect_expr_function_callt bool_call;
  bool_call.function() = symbol_expr(*bool_method);
  bool_call.type() = to_code_type(bool_method->get_type()).return_type();
  bool_call.location() = location;
  bool_call.arguments().push_back(object_is_ptr ? cond : gen_address_of(cond));

  exprt result = store_call_result(bool_call, location, "cond_bool");
  result.location() = location;
  return dunder_result_truth(result, location);
}

/// Type the arms of `T if c else None` (or the mirror) in place and return the
/// ternary's type. A target over a reference T holds T*, NULL for None;
/// otherwise the result is the Optional[T] struct.
typet python_converter::optional_ternary_type(
  exprt &then,
  exprt &else_expr,
  bool then_is_none)
{
  const typet &value_type = then_is_none ? else_expr.type() : then.type();
  const bool reference_value = value_type.is_array() || value_type.is_pointer();
  typet target = current_lhs ? current_lhs->type() : ternary_return_target_;
  // With no type to fit, a list is held as a nullable list pointer, as an
  // unannotated function returning a list or None is.
  const bool untyped_target = target.id().empty() || target.is_empty();
  if (untyped_target && type_handler::is_list_type(value_type))
    target = value_type;
  if (!reference_value || !target.is_pointer())
  {
    typet result_type = type_handler_.build_optional_type(value_type);
    then = wrap_in_optional(then, result_type);
    else_expr = wrap_in_optional(else_expr, result_type);
    return result_type;
  }

  const typet result_type = target;
  exprt &value = then_is_none ? else_expr : then;
  if (value.type().is_array())
    value = string_handler_.get_array_base_address(value);
  if (value.type() != result_type)
    value = typecast_exprt(value, result_type);
  (then_is_none ? then : else_expr) = gen_zero(result_type);
  return result_type;
}

namespace
{
// Statements the condition conversion emitted (an index normalisation, an
// IndexError check) must run before every evaluation of the condition, so
// the loop becomes `while True: prelude; if not cond: orelse; break; body`.
codet lower_while_with_condition_prelude(
  const code_blockt &prelude,
  const exprt &cond,
  const exprt &body,
  const exprt &orelse,
  const locationt &location)
{
  expr2tc cond2;
  migrate_expr(cond, cond2);

  code_blockt exit_block;
  if (!orelse.id_string().empty())
    exit_block.copy_to_operands(orelse);
  code_breakt break_stmt;
  break_stmt.location() = location;
  exit_block.copy_to_operands(break_stmt);

  code_ifthenelset exit_if;
  exit_if.cond() = migrate_expr_back(not2tc(cond2));
  exit_if.then_case() = exit_block;
  exit_if.location() = location;

  code_blockt loop_body = prelude;
  loop_body.copy_to_operands(exit_if, body);

  codet while_code;
  while_code.set_statement("while");
  while_code.location() = location;
  while_code.copy_to_operands(migrate_expr_back(gen_true_expr()), loop_body);
  return while_code;
}

// The `ifthenelse` or `while` statement for a converted condition and body.
codet build_conditional_code(
  const std::string &kind,
  const code_blockt &cond_prelude,
  const exprt &cond,
  const exprt &then,
  const exprt &else_expr,
  const locationt &location)
{
  // A test that raises leaves neither branch nor loop to run (#9092).
  if (const exprt *raise = python_frontend::raised_condition(cond))
  {
    code_blockt raised = cond_prelude;
    raised.copy_to_operands(raise_statement(*raise, location));
    return raised;
  }

  if (!cond_prelude.operands().empty())
    return lower_while_with_condition_prelude(
      cond_prelude, cond, then, else_expr, location);

  codet code;
  if (kind == "If")
    code.set_statement("ifthenelse");
  else if (kind == "While")
    code.set_statement("while");
  code.location() = location;
  code.copy_to_operands(cond, then);
  if (!else_expr.id_string().empty())
    code.copy_to_operands(else_expr);
  return code;
}

// A while test with a prelude re-runs that prelude on every iteration, so only
// one without a prelude is evaluated lazily.
bool is_lazy_while_test(const std::string &kind, bool has_prelude)
{
  return kind == "While" && !has_prelude;
}
} // namespace

// The block that receives the statements a loop condition emits: a `while`
// test collects them so they can be re-run on every iteration.
code_blockt *python_converter::while_condition_block(
  const nlohmann::json &ast_node,
  code_blockt &cond_prelude)
{
  return ast_node.value("_type", "") == "While" && current_block
           ? &cond_prelude
           : current_block;
}

exprt python_converter::get_flat_boolop_test(
  const nlohmann::json &test_node,
  const std::function<exprt(const exprt &, const nlohmann::json &)> &to_bool)
{
  exprt boolop_expr(
    python_frontend::map_operator(test_node["op"]["_type"], bool_type()),
    bool_type());
  std::vector<code_blockt> effects;
  for (const auto &operand : test_node["values"])
    boolop_expr.copy_to_operands(
      to_bool(get_boolop_operand(operand, effects), operand));

  const auto planted = [](const code_blockt &b) {
    return !b.operands().empty();
  };
  if (std::none_of(effects.begin(), effects.end(), planted))
    return boolop_expr;
  return emit_guarded_boolop(
    boolop_expr,
    effects,
    [](const exprt &e) { return e; },
    get_location_from_decl(test_node));
}

namespace
{
struct loop_depth_guard
{
  unsigned &depth;
  const bool active;
  loop_depth_guard(unsigned &d, bool a) : depth(d), active(a)
  {
    depth += active;
  }
  ~loop_depth_guard()
  {
    depth -= active;
  }
};
} // namespace

// A str array branch assigned to a `char *` or Any result decays to its base
// address; a cast would reach the SMT layer as an array-to-pointer typecast,
// or make Any hold the str's first char as a pointer.
static exprt coerce_ternary_branch(
  const exprt &branch,
  const typet &result_type,
  string_handler &strings)
{
  if (branch.type() == result_type)
    return branch;
  if (
    branch.type().is_array() && result_type.is_pointer() &&
    (result_type.subtype() == branch.type().subtype() ||
     python_expr::is_void_pointer(result_type)))
  {
    const exprt address = strings.get_array_base_address(branch);
    if (address.type() == result_type)
      return address;
    return typecast_exprt(address, result_type);
  }
  return typecast_exprt(branch, result_type);
}

/// A result temp for `None if c else xs` takes the element types of xs, and
/// one for `xs if c else ys` those join_list_arms gives.
static void copy_list_arm_types(
  element_type_registry &registry,
  const exprt &then,
  const exprt &else_expr,
  bool then_is_none,
  bool else_is_none,
  const std::string &result_id)
{
  const exprt &value_arm = then_is_none ? else_expr : then;
  if (then_is_none != else_is_none && value_arm.is_symbol())
    registry.assign_from(value_arm.identifier().as_string(), result_id);
  else
    join_list_arms(registry, then, else_expr, result_id);
}

exprt python_converter::get_conditional_stm(const nlohmann::json &ast_node)
{
  // A walrus in a `while` test binds into the condition prelude, which runs
  // before every evaluation of the test. One inside a lambda or comprehension
  // there is deferred or hoisted out of the loop, so it is refused with a
  // clean diagnostic rather than given an unsound verdict. (Ternary-branch and
  // nested short-circuit-operand walrus are refused at their own lowering
  // sites: get_expr and get_logical_operator_expr.)
  if (
    ast_node.value("_type", "") == "While" && ast_node.contains("test") &&
    contains_nested_scope_named_expr(ast_node["test"]))
    throw std::runtime_error(
      "Walrus operator ':=' in a while-loop condition is not supported");

  // A while test re-evaluates after the body, so no pre-loop literal holds.
  const bool is_while = ast_node.value("_type", "") == "While";
  const loop_depth_guard loop_guard(numpy_loop_depth_, is_while);
  str_value_scope_guard test_guard(
    symbol_table_, str_valued_symbols_, is_while, is_while);

  // Copy current type
  typet t = current_element_type;
  // Change to boolean before extracting condition
  current_element_type = bool_type();

  // Check if we need to materialize function calls in the condition
  // This handles cases like: if not math.isnan(x): or if isinstance(x, type):
  auto test_type = ast_node["test"]["_type"].get<std::string>();

  bool has_nested_call = false;
  nlohmann::json call_node;
  bool is_wrapped_in_unary = false;

  // Check for function call wrapped in `not` (e.g., "not func()"). Only `not`
  // is re-applied below; -, ~ and + over a call take the general expression
  // path, which dropped here used to leave the condition as the bare call.
  if (
    test_type == "UnaryOp" && ast_node["test"].contains("operand") &&
    ast_node["test"]["op"]["_type"] == "Not")
  {
    auto operand_type = ast_node["test"]["operand"]["_type"].get<std::string>();
    if (operand_type == "Call")
    {
      has_nested_call = true;
      is_wrapped_in_unary = true;
      call_node = ast_node["test"]["operand"];
    }
  }
  // Check for direct function call
  else if (test_type == "Call")
  {
    has_nested_call = true;
    call_node = ast_node["test"];
  }

  auto type = ast_node["_type"];
  if (type == "While" && has_nested_call)
  {
    locationt location = get_location_from_decl(ast_node);
    locationt call_location = get_location_from_decl(call_node);

    code_blockt transformed;

    // Reuse a single condition temporary to avoid redeclaring symbols
    // at each iteration of the lowered loop.
    symbolt cond_symbol =
      create_return_temp_variable(bool_type(), call_location, "while_cond");
    // k-induction havocs no '$'-named Python symbol with the loop
    // (check_var_name), and the inductive step needs the condition havocked.
    std::string cond_id = id2string(cond_symbol.id);
    std::replace(
      cond_id.begin() + cond_id.rfind('@') + 1, cond_id.end(), '$', '_');
    cond_symbol.id = cond_symbol.name = cond_id;
    symbol_table_.add(cond_symbol);
    exprt cond_tmp = symbol_expr(cond_symbol);

    code_declt cond_decl(cond_tmp);
    cond_decl.location() = call_location;
    transformed.copy_to_operands(cond_decl);

    code_blockt call_stmts;

    code_blockt *saved_block = current_block;
    current_block = &call_stmts;
    exprt *saved_lhs = current_lhs;
    current_lhs = nullptr;
    exprt func_call = get_expr(call_node);
    current_lhs = saved_lhs;
    current_block = saved_block;

    if (func_call.is_function_call())
    {
      if (!func_call.type().is_empty())
        func_call.op0() = cond_tmp;
      call_stmts.copy_to_operands(func_call);
    }
    else
      call_stmts.copy_to_operands(
        assign_or_raise(cond_tmp, func_call, call_location));

    exprt overall_cond = cond_tmp;
    if (is_wrapped_in_unary)
    {
      // V.3: build the unary-not condition in IREP2.
      expr2tc ct2;
      migrate_expr(cond_tmp, ct2);
      overall_cond = migrate_expr_back(not2tc(ct2));
    }

    exprt body_expr;
    if (ast_node["body"].is_array())
      body_expr = get_block(
        ast_node["body"],
        /*is_function_body=*/false,
        /*is_loop_body=*/true);
    else
      body_expr = get_expr(ast_node["body"]);
    body_expr.location() = location;

    // `for (call; cond; call) body`, which `continue` reaches through the
    // step. The inductive step proves this loop, but not `while True` with the
    // call and a break at the top of its body (#11852).
    code_fort for_code;
    for_code.init() = call_stmts;
    for_code.cond() = overall_cond;
    for_code.iter() = call_stmts;
    for_code.body() = to_code(body_expr);
    for_code.location() = location;
    transformed.copy_to_operands(for_code);
    current_element_type = t;
    return transformed;
  }

  // Extract condition from AST
  exprt cond;

  code_blockt cond_prelude;
  code_blockt *const enclosing_block = current_block;
  current_block = while_condition_block(ast_node, cond_prelude);

  // Keep `and` and `or` in conditions short-circuited.
  const bool coverage_mode = is_coverage_mode();
  const bool pytest_generation_mode = is_pytest_generation_mode();
  const bool model_mode = is_model_file(ast_node["test"]);
  // `__ESBMC_list_size(xs) != 0` for a list or a dict (sized by its keys),
  // else \p value unchanged. The size query stays inside the condition so
  // `while heap:` re-evaluates it every iteration.
  auto size_truthiness = [&](const exprt &value, const locationt &location) {
    if (is_list_value(value.type()))
      return list_truthiness(value, location);
    if (tuple_handler_->is_tuple_type(value.type()))
      return exprt(not_exprt(build_emptiness_check(value, ast_node["test"])));
    if (!dict_handler_->is_dict_type(value.type()))
      return value;

    const symbolt *size_func =
      symbol_table_.find_symbol("c:@F@__ESBMC_list_size");
    if (!size_func)
      throw std::runtime_error(
        "__ESBMC_list_size not found for list condition check");

    // The call is built directly in IREP2; it carries no IREP2 location, so
    // the location is re-attached to the back-migrated operand below.
    expr2tc dict2;
    migrate_expr(value, dict2);
    const expr2tc size_arg2 =
      member2tc(type_handler_.get_list_type2(), dict2, "keys");
    expr2tc size_call2 = side_effect_function_call2tc(
      size_type2(), symbol_expr2tc(*size_func), {size_arg2});
    exprt cond =
      migrate_expr_back(notequal2tc(size_call2, gen_zero(size_type2())));
    cond.location() = location;
    cond.op0().location() = location;
    return cond;
  };

  auto to_bool_condition =
    [&](const exprt &value_expr_in, const nlohmann::json &value_node) -> exprt {
    exprt value_expr = value_expr_in;

    // A non-folded call (e.g. to a multi-return function) arrives here as a
    // code_function_callt — a *statement*, not a value. Used directly as a
    // boolean-operator operand it is wrapped in an assignment / condition and
    // survives into the SSA as a code_function_call2t whose operands the SMT
    // encoder then dereferences, segfaulting on a null operand (GitHub #4998).
    // Normalise it to a value-producing side-effect call, which goto-conversion
    // correctly hoists into a function-call instruction.
    if (value_expr.is_function_call())
    {
      const code_function_callt &code =
        to_code_function_call(to_code(value_expr));
      typet return_type = code.type();
      // A void/None-returning call has an empty type; fall back to int so the
      // downstream bool typecast is well-defined (mirrors
      // get_logical_operator_expr).
      if (return_type.is_empty() || return_type.id() == typet::t_empty)
        return_type = type_handler_.get_typet("int", 0);
      side_effect_expr_function_callt side_effect;
      side_effect.function() = code.function();
      side_effect.arguments() = code.arguments();
      side_effect.type() = return_type;
      side_effect.location() = code.location();
      value_expr = side_effect;
    }

    const locationt value_location = get_location_from_decl(value_node);
    value_expr = size_truthiness(
      apply_string_truthiness(value_expr, value_location), value_location);
    if (has_bool_type(value_expr))
      return value_expr;

    if (type_handler_.is_tagged_scalar_type(value_expr.type()))
      return tagged_truthiness(value_expr, value_node);

    exprt bool_expr = typecast_exprt(
      optional_or_instance_truth(
        value_expr, get_location_from_decl(value_node)),
      bool_type());
    bool_expr.location() = get_location_from_decl(value_node);
    return bool_expr;
  };

  const bool old_in_lazy_operand = in_lazy_operand_;
  in_lazy_operand_ |= is_lazy_while_test(type, current_block == &cond_prelude);
  const bool short_circuit_boolop = test_type == "BoolOp" && current_block &&
                                    !coverage_mode && !pytest_generation_mode &&
                                    !model_mode;
  if (short_circuit_boolop)
  {
    const auto &test_node = ast_node["test"];
    const auto &operands = test_node["values"];
    if (!operands.empty())
    {
      exprt *saved_lhs = current_lhs;
      current_lhs = nullptr;
      // Start from the leftmost operand and carry the running result forward.
      cond =
        condition_or_raise(get_value_expr(operands[0]), [&](const exprt &e) {
          return to_bool_condition(e, operands[0]);
        });
      current_lhs = saved_lhs;

      symbolt result_symbol = create_return_temp_variable(
        bool_type(), get_location_from_decl(test_node), "boolop_cond");
      symbol_table_.add(result_symbol);
      exprt result_expr = symbol_expr(result_symbol);

      code_declt result_decl(result_expr);
      result_decl.location() = get_location_from_decl(test_node);
      current_block->copy_to_operands(result_decl);

      current_block->copy_to_operands(
        assign_or_raise(result_expr, cond, get_location_from_decl(test_node)));

      const bool is_and = test_node["op"]["_type"] == "And";
      for (size_t i = 1; i < operands.size(); ++i)
      {
        code_blockt next_operand_block;
        // A walrus in an operand that may be skipped binds conditionally.
        block_nesting_guard nesting_guard(block_nesting_, nullptr, nullptr);
        code_blockt *saved_block = current_block;
        current_block = &next_operand_block;
        saved_lhs = current_lhs;
        current_lhs = nullptr;
        // Build the next operand only in the branch where it is still needed.
        const exprt next_operand =
          condition_or_raise(get_value_expr(operands[i]), [&](const exprt &e) {
            return to_bool_condition(e, operands[i]);
          });
        current_lhs = saved_lhs;
        current_block = saved_block;

        next_operand_block.copy_to_operands(assign_or_raise(
          result_expr, next_operand, get_location_from_decl(operands[i])));

        code_ifthenelset short_circuit_if;
        short_circuit_if.location() = get_location_from_decl(operands[i]);
        short_circuit_if.location().property("skipped");
        // `and` keeps going while the running result is true; `or` keeps
        // going while it is false.
        if (is_and)
          short_circuit_if.cond() = result_expr;
        else
        {
          // V.1k keystone: `not result` over the bool short-circuit accumulator
          // (a symbol) built in IREP2 (exact not2tc round-trip, matching the
          // not2tc uses above).
          expr2tc result2;
          migrate_expr(result_expr, result2);
          short_circuit_if.cond() = migrate_expr_back(not2tc(result2));
        }
        short_circuit_if.then_case() = next_operand_block;
        current_block->copy_to_operands(short_circuit_if);
      }

      cond = result_expr;
    }
  }
  else if (test_type == "BoolOp" && !model_mode)
    cond = get_flat_boolop_test(ast_node["test"], to_bool_condition);
  else if (has_nested_call)
  {
    locationt location = get_location_from_decl(call_node);

    auto apply_wrapped_unary = [&](const exprt &base_expr) -> exprt {
      if (!is_wrapped_in_unary)
        return base_expr;

      exprt unary_expr("not", bool_type());
      unary_expr.copy_to_operands(
        optional_or_instance_truth(base_expr, location));
      return unary_expr;
    };

    // Get the function call expression with special handling
    // Temporarily disable the conditional processing to avoid recursion
    exprt *saved_lhs = current_lhs;
    current_lhs = nullptr;
    exprt func_call = get_expr(call_node);
    current_lhs = saved_lhs;

    if (func_call.is_function_call())
    {
      // Create temporary variable for function call result
      symbolt temp_symbol =
        create_return_temp_variable(func_call.type(), location, "cond");
      symbol_table_.add(temp_symbol);
      exprt temp_var_expr = symbol_expr(temp_symbol);

      // Create declaration for temporary
      code_declt temp_decl(temp_var_expr);
      temp_decl.location() = location;

      // Set the LHS of the function call
      if (!func_call.type().is_empty())
        func_call.op0() = temp_var_expr;

      // Add both declaration and function call to current_block
      if (current_block)
      {
        current_block->copy_to_operands(temp_decl);
        current_block->copy_to_operands(func_call);
      }

      cond = apply_wrapped_unary(temp_var_expr);
    }
    else
    {
      cond = apply_wrapped_unary(func_call);
    }
  }
  else
  {
    // Normal path: no function call to materialize
    cond = get_expr(ast_node["test"]);
  }
  in_lazy_operand_ = old_in_lazy_operand;

  if (!short_circuit_boolop)
  {
    cond.location() = get_location_from_decl(ast_node["test"]);

    if (!has_bool_type(cond))
    {
      const locationt location = get_location_from_decl(ast_node["test"]);

      cond = tagged_truthiness(cond, ast_node["test"]);

      typet value_type = ns.follow(cond.type());
      if (value_type.is_pointer())
        value_type = ns.follow(value_type.subtype());

      // Objects in conditions are converted with __bool__() when available.
      cond = apply_bool_dunder(cond, location);

      // Python treats lists and dicts in conditions by their size, for
      // example: `1 if xs else 0`.
      if (current_block)
        cond = size_truthiness(cond, location);

      // Python treats strings in conditions by their length: "" is falsy.
      cond = apply_string_truthiness(cond, location);
    }
  }

  // P12: Python truthiness for complex in conditional contexts:
  // bool(z) == (z.real != 0.0 or z.imag != 0.0).
  // Delegates to the single canonical implementation in type_handler.h.
  if (is_complex_type(cond.type()))
  {
    locationt loc = get_location_from_decl(ast_node["test"]);
    cond = complex_to_bool_expr(cond);
    cond.location() = loc;
  }

  // Recover type
  current_element_type = t;
  current_block = enclosing_block;

  // Declares the flagged variable's tagged-object symbol before either
  // branch converts, so goto-symex's struct-merge resolves the join for
  // free; get_var_assign fills in the fields per branch.
  std::unordered_set<std::string> dynamic_type_names;
  if (type == "If")
    dynamic_type_names =
      dynamic_type_handler_.detect_dynamic_type_names(ast_node);

  dynamic_type_handler_.declare_dynamic_type_names(
    dynamic_type_names, ast_node);
  dynamic_type_handler::scope_guard tag_scope_guard(
    dynamic_type_handler_, dynamic_type_names);

  // Extract 'then' block from AST
  exprt then;

  // A Python conditional expression `body if test else orelse` short-circuits:
  // only the selected branch is evaluated. When a ternary branch emits
  // side-effecting instructions (notably a subscript's IndexError raise), they
  // must run only when that branch is taken. Capture each branch's side effects
  // into its own block so they can be guarded by the condition below, instead
  // of leaking unconditionally into the enclosing block.
  code_blockt then_side_effects, else_side_effects;

  // Skip the 'then' block when the condition evaluates to false.
  if (cond.is_constant() && cond.value() == "false" && type != "IfExp")
  {
    then = code_blockt();
  }
  else
  {
    // A body that always runs is on the spine, so a rebind in it is seen
    // after the if as one on the function's own body is.
    const bool always = always_runs_on_spine(ast_node, cond);
    const restore_on_exit<unsigned> spine_depth(
      spine_arm_depth_, spine_arm_depth_ + always);
    if (ast_node["body"].is_array())
      then = get_block(
        ast_node["body"],
        /*is_function_body=*/always,
        /*is_loop_body=*/type == "While");
    else if (type == "IfExp")
      then = get_ifexp_arm(ast_node, "body", then_side_effects);
    else
      then = get_expr(ast_node["body"]);
  }

  locationt location = get_location_from_decl(ast_node);
  then.location() = location;

  // Extract 'else' block from AST
  exprt else_expr;
  if (ast_node.contains("orelse") && !ast_node["orelse"].empty())
  {
    // Append 'else' block to the statement
    if (ast_node["orelse"].is_array())
      else_expr = get_block(ast_node["orelse"]);
    else if (type == "IfExp")
      else_expr = get_ifexp_arm(ast_node, "orelse", else_side_effects);
    else
      else_expr = get_expr(ast_node["orelse"]);
  }

  // ternary operator
  if (type == "IfExp")
  {
    // A condition that raised while being evaluated (e.g. ord() of a bad
    // argument) arrives as a cpp-throw side effect, not a boolean value.
    // Propagate the exception instead of building an if2t with a non-boolean
    // condition, which migrates to a null cond and crashes goto_check. Mirrors
    // the cpp-throw guards in get_binary_operator_expr.
    if (cond.statement() == "cpp-throw")
      return cond;

    // Normalize branches: code_function_callt must become side_effect_expr so
    // that migration to irep2 preserves the correct return type in if2t.
    then = to_value_expr(then, ns);
    else_expr = to_value_expr(else_expr, ns);
    hoist_raising_arm(then, then_side_effects, else_expr, else_side_effects);
    decay_function_choice(
      ast_node, then, then_side_effects, else_expr, else_side_effects);
    widen_char_ifexp_arm(then, else_expr, then_side_effects);
    widen_char_ifexp_arm(else_expr, then, else_side_effects);

    bool then_is_none = type_utils::is_none_type(then.type());
    bool else_is_none = type_utils::is_none_type(else_expr.type());

    typet result_type;
    if (then_is_none != else_is_none)
      result_type = optional_ternary_type(then, else_expr, then_is_none);
    else
    {
      // Resolve result type based on branch types
      result_type = resolve_ternary_type(
        then.type(), else_expr.type(), current_element_type);

      // Handle array-to-pointer conversion for ternary expressions
      // When assigning to a pointer (e.g., str field), convert array branches
      // to pointers
      if (
        then.type().is_array() && else_expr.type().is_array() && current_lhs &&
        current_lhs->type().is_pointer())
      {
        then = string_handler_.get_array_base_address(then);
        else_expr = string_handler_.get_array_base_address(else_expr);
        result_type = then.type(); // Use pointer type as result
      }
    }

    refuse_int_ifexp_arm(
      ast_node, then, result_type, then_side_effects, location);
    refuse_int_ifexp_arm(
      ast_node, else_expr, result_type, else_side_effects, location);

    take_str_branch_truth(result_type, then, else_expr, location);

    // When a branch emits side-effecting instructions (notably a subscript's
    // IndexError raise, or a materialised nested access whose value expression
    // references temps the branch declared), lower the ternary as a
    // short-circuiting if/else into a result temp: each branch runs its own
    // side effects and assigns its value to the temp, so ONLY the selected
    // branch is evaluated — matching Python's short-circuit semantics. Emitting
    // the value assignment inside the guarded branch keeps the branch's temps
    // in scope (a flat value-select would reference them from outside their
    // guard). Keep the pure value-select `if_expr` when neither branch has side
    // effects (the common case), avoiding churn. A pure-expression context has
    // no current_block to emit into, and there its branches carry no side
    // effects.
    if (
      current_block && (!then_side_effects.operands().empty() ||
                        !else_side_effects.operands().empty()))
    {
      symbolt result_symbol =
        create_return_temp_variable(result_type, location, "ternary_result");
      symbol_table_.add(result_symbol);
      exprt result_expr = symbol_expr(result_symbol);
      copy_list_arm_types(
        element_type_registry_,
        then,
        else_expr,
        then_is_none,
        else_is_none,
        result_symbol.id.as_string());

      code_declt result_decl(result_expr);
      result_decl.location() = location;
      current_block->copy_to_operands(result_decl);

      code_assignt then_assign(
        result_expr, coerce_ternary_branch(then, result_type, string_handler_));
      then_assign.location() = location;
      then_side_effects.copy_to_operands(then_assign);

      code_assignt else_assign(
        result_expr,
        coerce_ternary_branch(else_expr, result_type, string_handler_));
      else_assign.location() = location;
      else_side_effects.copy_to_operands(else_assign);

      code_ifthenelset guard;
      guard.location() = location;
      guard.cond() = cond;
      guard.then_case() = then_side_effects;
      guard.else_case() = else_side_effects;
      current_block->copy_to_operands(guard);

      return result_expr;
    }

    // Create fully symbolic if expression (pure branches, no side effects)
    exprt if_expr("if", result_type);
    if_expr.copy_to_operands(cond, then, else_expr);
    return if_expr;
  }

  return build_conditional_code(
    ast_node.value("_type", ""),
    cond_prelude,
    cond,
    then,
    else_expr,
    get_location_from_decl(ast_node));
}
exprt python_converter::get_ifexp_arm(
  const nlohmann::json &ifexp,
  const char *arm,
  code_blockt &effects)
{
  // Only an arm runs on one path; the test always runs, so a read in it may
  // be taken out before a later call (#13153).
  const loop_depth_guard conditional_guard(conditional_expr_depth_, true);
  code_blockt *saved_block = current_block;
  const nlohmann::json *saved_result = lambda_result_;
  current_block = &effects;
  if (is_lambda_result(ifexp))
    lambda_result_ = &ifexp[arm];
  exprt value = get_expr(ifexp[arm]);
  current_block = saved_block;
  lambda_result_ = saved_result;
  return value;
}

// A str's element is a char, a str of one character. Beside a str arm it is
// made one, or the arms had no common type and the result lost the text.
void python_converter::widen_char_ifexp_arm(
  exprt &arm,
  const exprt &other,
  code_blockt &effects)
{
  if (
    !current_block || !type_utils::is_char_integer(arm.type()) ||
    !type_utils::is_string_type(other.type()))
    return;
  code_blockt *saved_block = current_block;
  current_block = &effects;
  arm = string_handler_.convert_to_string(arm);
  current_block = saved_block;
}

void python_converter::refuse_int_ifexp_arm(
  const nlohmann::json &ifexp,
  const exprt &value,
  const typet &result_type,
  code_blockt &effects,
  const locationt &location) const
{
  const type2tc kind = scalar_probe_type(value.type());
  if (
    current_block && is_lambda_result(ifexp) &&
    is_floatbv_type(scalar_probe_type(result_type)) &&
    (is_bv_type(kind) || is_bool_type(kind)))
    refuse_int_lambda_result(false_exprt(), effects, location);
}

exprt python_converter::box_value_on_heap(
  const exprt &value,
  const locationt &location,
  codet &target_block)
{
  return box_value_on_heap(
    value, location, target_block, current_func_return_type_);
}

exprt python_converter::box_value_on_heap(
  const exprt &value,
  const locationt &location,
  codet &target_block,
  const typet &ptr_type)
{
  const symbolt *new_obj_sym =
    symbol_table_.find_symbol("c:@F@__ESBMC_new_object");
  assert(new_obj_sym && "__ESBMC_new_object model required");

  symbolt heap_symbol =
    create_return_temp_variable(ptr_type, location, "ctor_box");
  symbol_table_.add(heap_symbol);
  exprt heap_ptr = symbol_expr(heap_symbol);

  code_declt heap_decl(heap_ptr);
  heap_decl.location() = location;
  target_block.copy_to_operands(heap_decl);

  code_function_callt alloc_call;
  alloc_call.lhs() = heap_ptr;
  alloc_call.function() = symbol_expr(*new_obj_sym);
  alloc_call.location() = location;
  target_block.copy_to_operands(alloc_call);

  exprt deref("dereference", ptr_type.subtype());
  deref.copy_to_operands(heap_ptr);

  // Whole-array assignment through a dereference is rejected by the
  // dereference layer ("Can't construct rvalue reference to array type"),
  // so a boxed array of statically-known size is stored element-wise.
  if (ptr_type.subtype().is_array())
  {
    const array_typet &arr_t = to_array_type(ptr_type.subtype());
    assert(arr_t.size().is_constant());
    const size_t n =
      binary2integer(to_constant_expr(arr_t.size()).value().c_str(), false)
        .to_uint64();
    for (size_t i = 0; i < n; i++)
    {
      exprt idx = from_integer(i, index_type());
      code_assignt store(
        python_expr::build_index(deref, idx, arr_t.subtype()),
        python_expr::build_index(value, idx, arr_t.subtype()));
      store.location() = location;
      target_block.copy_to_operands(store);
    }
    return heap_ptr;
  }

  code_assignt store(deref, value);
  store.location() = location;
  target_block.copy_to_operands(store);

  return heap_ptr;
}

/// A returned `T if c else None` takes the declared return type as its
/// target, as an assigned one takes the variable's.
exprt python_converter::get_return_value(const nlohmann::json &value)
{
  if (value.value("_type", "") == "Dict")
  {
    // A returned dict literal stores its values as the annotated dict does.
    typet &value_hint = dict_handler_->literal_value_type_hint;
    value_hint = current_func_dict_value_type_;
    exprt result = get_expr(value);
    value_hint = typet();
    return result;
  }
  if (value.value("_type", "") != "IfExp")
  {
    exprt result = get_expr(value);
    // A class with no __init__ converts to a sentinel that only an assignment
    // lowers; a return needs the instance itself.
    if (result == exprt("_init_undefined"))
    {
      const typet type =
        type_handler_.get_typet(value["func"]["id"].get<std::string>());
      result = gen_zero(ns.follow(type));
      result.type() = type;
    }
    return result;
  }
  ternary_return_target_ = current_func_return_type_;
  exprt result = get_expr(value);
  ternary_return_target_ = typet();
  return result;
}

// The AST node of the user function being converted, or an empty node when
// the current scope is the module, a model, or not part of the program.
nlohmann::json python_converter::current_user_function_node() const
{
  if (
    current_func_name_.empty() || current_func_name_ == "python_user_main" ||
    !ast_json || !ast_json->contains("filename") ||
    !is_program_file((*ast_json)["filename"].get<std::string>()))
    return nlohmann::json();
  const nlohmann::json func_node = json_utils::find_function_by_path(
    *ast_json, json_utils::split_function_path(current_func_name_));
  return func_node.empty() || is_model_file(func_node) ? nlohmann::json()
                                                       : func_node;
}

// Whether `root_name` names a parameter of the function being converted, in a
// module that imports numpy.
bool python_converter::is_numpy_module_param(const std::string &root_name) const
{
  if (root_name.empty() || !ast_imports_numpy_module(*ast_json))
    return false;
  const nlohmann::json root_decl =
    json_utils::find_var_decl(root_name, current_func_name_, *ast_json);
  return root_decl.is_object() && root_decl.value("_type", "") == "arg";
}

// Whether the local `name` was bound to a copied view of a numpy array or of
// an array parameter. A subscript of a pointer-backed view parameter is an
// element, not a view.
bool python_converter::is_copied_numpy_view_local(const std::string &name) const
{
  const nlohmann::json decl =
    json_utils::find_var_decl(name, current_func_name_, *ast_json);
  if (
    !decl.is_object() || decl.value("_type", "") == "arg" ||
    !decl.contains("value") || !is_numpy_view_copy_expr(decl["value"]))
    return false;
  const std::string root_name =
    root_name_from_numpy_view_copy_expr(decl["value"]);
  const std::string root_id =
    root_name.empty() ? std::string() : resolve_name_symbol_id(root_name);
  if (!root_id.empty() && numpy_pointer_view_info_.count(root_id) != 0)
    return false;
  const bool root_is_tracked_numpy =
    !root_id.empty() && (numpy_array_symbols_.count(root_id) != 0 ||
                         numpy_view_copy_sources_.count(root_id) != 0);
  return root_is_tracked_numpy || is_numpy_module_param(root_name);
}

// Rejects or defers a `return name` that would hand a numpy view out of a
// user function; true when the return statement was consumed here.
bool python_converter::reject_or_defer_numpy_view_name_return(
  const nlohmann::json &ast_node,
  codet &target_block)
{
  const nlohmann::json &value = ast_node["value"];
  const nlohmann::json func_node = current_user_function_node();
  if (
    func_node.empty() || value.value("_type", "") != "Name" ||
    !value.contains("id"))
    return false;

  // Callers bind the result to their own argument, so the view never leaves.
  if (
    json_utils::split_function_path(current_func_name_).size() == 1 &&
    returns_bound_numpy_view_param(func_node))
    return false;

  const bool in_program_file =
    is_program_file(get_location_from_decl(ast_node).get_file().as_string());
  if (
    !contains_tracked_numpy_view_name(value) &&
    !(in_program_file &&
      is_copied_numpy_view_local(value["id"].get<std::string>())))
    return false;

  reject_or_defer_numpy_view_return(ast_node, target_block);
  return true;
}

// Python does not enforce `-> int`, and an unannotated function's return type
// may follow an earlier int binding: the caller sees the float itself, which
// the int return slot holds only when it is finite and integral (#1966).
exprt python_converter::check_float_fits_int_return(
  const nlohmann::json &ast_node,
  const exprt &value,
  codet &target_block)
{
  if (
    !(current_func_annotated_int_ ||
      is_bv_type(scalar_probe_type(current_func_return_type_))) ||
    !is_floatbv_type(scalar_probe_type(value.type())))
    return value;

  const locationt location = get_location_from_decl(ast_node);
  symbolt &tmp =
    create_tmp_symbol(ast_node, "$int_return$", value.type(), exprt());
  const exprt result = symbol_expr(tmp);
  code_declt decl(result);
  decl.location() = location;
  target_block.copy_to_operands(decl);
  code_assignt assign(result, value);
  assign.location() = location;
  target_block.copy_to_operands(assign);

  const exprt round_trip = typecast_exprt(
    typecast_exprt(result, current_func_return_type_), value.type());
  code_assertt check(equality_exprt(round_trip, result));
  check.location() = location;
  check.location().user_provided(true);
  check.location().comment(
    current_func_annotated_int_
      ? "a function annotated to return int returns a float that int cannot "
        "hold; not modelled"
      : "a function inferred to return int returns a float that int cannot "
        "hold; not modelled");
  target_block.copy_to_operands(check);
  return result;
}

void python_converter::get_return_with_conditional_spelling(
  const nlohmann::json &ast_node,
  codet &target_block)
{
  const nlohmann::json &value = ast_node["value"];
  if (
    !value.is_null() && value.value("_type", "") == "IfExp" &&
    type_handler_.is_tagged_scalar_type(current_func_return_type_))
  {
    // One return slot cannot yield two kinds, so spell it as an `if`.
    nlohmann::json if_node = ast_node;
    if_node["_type"] = "If";
    if_node["test"] = value["test"];
    if_node.erase("value");
    for (const char *arm : {"body", "orelse"})
    {
      nlohmann::json ret = ast_node;
      ret["value"] = value[arm];
      if_node[arm] = nlohmann::json::array({ret});
    }
    target_block.copy_to_operands(get_conditional_stm(if_node));
    return;
  }
  get_return_statements(ast_node, target_block);
}

// A tagged value's fields cannot be returned through a plain scalar slot
// (#8974).
static void reject_tagged_scalar_return(
  const type_handler &types,
  const typet &value_type,
  const typet &return_type)
{
  if (
    types.is_tagged_scalar_type(value_type) &&
    (types.is_numeric_scalar_type(return_type) ||
     types.is_string_type(return_type)))
    throw std::runtime_error(
      "returning a dynamically-typed value from a function whose return type "
      "is not dynamic is not yet supported");
}

// A local retyped across str and number (#4770) lives in a fresh slot of the
// new type, while a type read off its first binding, such as the function's
// return type or a callee's parameter type, may follow the old kind.
// Converting the slot would read the bytes of one kind as the other (#10700).
// The kind @p value holds, "str" or "number", when it is such a slot and
// @p target is of the other kind; else nullptr.
static const char *retyped_kind_mismatch(
  const type_handler &types,
  const std::unordered_map<std::string, std::string> &retype_aliases,
  const exprt &value,
  const typet &target)
{
  if (!value.is_symbol())
    return nullptr;
  const bool value_is_str = types.is_string_type(value.type());
  if (
    !(value_is_str && types.is_numeric_scalar_type(target)) &&
    !(types.is_numeric_scalar_type(value.type()) &&
      types.is_string_type(target)))
    return nullptr;
  const std::string id = value.identifier().as_string();
  for (const auto &alias : retype_aliases)
    if (alias.second == id)
      return value_is_str ? "str" : "number";
  return nullptr;
}

// A str returned from a function typed to return a number, or the reverse,
// has no conversion matching Python: it would read the bytes of one kind as the
// other. Gives "<value kind> from a function typed to return a <return kind>".
static std::optional<std::string> str_number_return_mismatch(
  const type_handler &types,
  const typet &value_type,
  const typet &return_type)
{
  if (
    types.is_string_type(value_type) &&
    types.is_numeric_scalar_type(return_type))
    return "str from a function typed to return a number";
  if (
    types.is_numeric_scalar_type(value_type) &&
    types.is_string_type(return_type))
    return "number from a function typed to return a str";
  return std::nullopt;
}

void python_converter::guard_str_number_return(
  const nlohmann::json &value_node,
  exprt &value,
  const locationt &location)
{
  const auto mismatch = str_number_return_mismatch(
    type_handler_, value.type(), current_func_return_type_);
  if (!mismatch)
    return;
  // A local retyped across str and number (#4770) lives in a fresh slot of the
  // new type, while the function's return type may follow the first binding
  // (#10700).
  if (value.is_symbol())
  {
    if (
      retyped_kind_mismatch(
        type_handler_, retype_aliases_, value, current_func_return_type_))
      throw std::runtime_error(
        "unsupported: returning a variable rebound to a " + *mismatch);
    return;
  }
  // A container element keeps the kind it was stored with, such as that slot
  // put in a list (#10736). Other values are left alone: a char * also stands
  // for some unions, e.g. int | list[int] | None.
  if (value_node["_type"] != "Subscript")
    return;
  // Refused where it is returned, so a sibling return that is never reached
  // still verifies. The value is evaluated first: an exception it raises is
  // what Python reports.
  const std::string message = "Unsupported: returning a " + *mismatch;
  if (!can_emit_runtime_guard())
    throw std::runtime_error(message);
  symbolt &tmp =
    create_tmp_symbol(location, "$returned$", value.type(), exprt());
  code_declt decl(symbol_expr(tmp));
  decl.copy_to_operands(value);
  decl.location() = location;
  add_instruction(decl);
  value = symbol_expr(tmp);
  end_path_as_unsupported(message, location);
}

void python_converter::reject_retyped_argument(
  const exprt &argument,
  const typet &param_type) const
{
  const char *kind =
    retyped_kind_mismatch(type_handler_, retype_aliases_, argument, param_type);
  if (kind)
    throw std::runtime_error(
      "unsupported: passing a variable rebound to a " + std::string(kind) +
      " to a parameter typed as a " +
      (std::string(kind) == "str" ? "number" : "str"));
}

void python_converter::get_return_statements(
  const nlohmann::json &ast_node,
  codet &target_block)
{
  reject_numpy_scalar_return(ast_node["value"]);
  if (ast_node["value"].is_null())
  {
    // Handle bare return statement (return with no value)
    locationt location = get_location_from_decl(ast_node);
    code_returnt return_code;
    return_code.location() = location;

    if (type_handler_.is_tagged_scalar_type(current_func_return_type_))
      throw std::runtime_error(
        "returning a value of this type from a dynamically-typed function "
        "is not yet supported");

    // If the function returns Optional, wrap None in Optional struct
    if (type_utils::is_optional_struct(current_func_return_type_))
    {
      constant_exprt none_expr(none_type());
      return_code.return_value() =
        wrap_in_optional(none_expr, current_func_return_type_);
    }
    // A bare `return` yields None. When the function returns None — either
    // already typed none_type(), or still an empty placeholder that the funcdef
    // will promote to none_type() (issue #5914) — give the RETURN an explicit
    // None value so it matches the declared none_type() slot at the call site.
    else if (
      type_utils::is_none_type(current_func_return_type_) ||
      current_func_return_type_.is_empty())
      return_code.return_value() = gen_zero(none_type());

    target_block.copy_to_operands(return_code);
    return;
  }

  // Same check Assign already applies to its RHS: a numpy view (copied,
  // transpose, or reshape) stashed inside a list/tuple/dict escapes into a
  // container get_expr cannot build a valid GOTO reference for, crashing
  // deep in irep migration instead of raising a clean diagnostic. `return
  // [a[0]]` is exactly Assign's own `y = [a[0]]` case, just via a Return
  // instead of an Assign target.
  reject_copied_numpy_view_in_container(ast_node, {"List", "Tuple", "Dict"});

  if (reject_or_defer_numpy_view_name_return(ast_node, target_block))
    return;

  const nlohmann::json *saved_returned_value =
    std::exchange(returned_value_, &ast_node["value"]);
  exprt return_value =
    python_expr::decay_function_to_pointer(get_return_value(ast_node["value"]));
  returned_value_ = saved_returned_value;
  locationt location = get_location_from_decl(ast_node);

  // Coerces `val` to a tagged-object value when the function's return type
  // is tagged. No-op when `val` is already tagged; refuses a tagged `val`
  // returned through a str or number slot.
  auto coerce_to_tagged_return = [&](exprt &val) {
    reject_tagged_scalar_return(
      type_handler_, val.type(), current_func_return_type_);
    if (
      !type_handler_.is_tagged_scalar_type(current_func_return_type_) ||
      type_handler_.is_tagged_scalar_type(val.type()))
      return;
    if (
      type_handler_.is_numeric_scalar_type(val.type()) ||
      type_handler_.is_string_type(val.type()))
      val =
        dynamic_type_handler_.build_tagged_value(val, location, target_block);
    else
      throw std::runtime_error(
        "returning a value of this type from a dynamically-typed function "
        "is not yet supported");
  };

  // Check if return value is a function call
  // get_function_call() returns code_function_callt (code statement), not
  // side_effect_expr_function_callt
  bool is_func_call =
    return_value.is_code() && return_value.get("statement") == "function_call";

  if (is_func_call)
  {
    // Extract function name for temporary variable naming.
    // get_expr() also returns a function-call expression when a Subscript
    // dispatches to a user-defined __getitem__ (see GitHub #4541); in that
    // case the AST node type is "Subscript" rather than "Call", but the
    // returned code is still a function_call that needs the same temp-LHS
    // materialisation, otherwise the call expression ends up embedded
    // directly in the GOTO RETURN and trips value-set's make_member
    // assertion at value_set.cpp:1543.
    const std::string ast_type = ast_node["value"]["_type"].get<std::string>();
    std::string func_name = "func";
    if (ast_type == "Call")
    {
      if (ast_node["value"]["func"]["_type"] == "Name")
        func_name = ast_node["value"]["func"]["id"].get<std::string>();
      else if (ast_node["value"]["func"]["_type"] == "Attribute")
        func_name = ast_node["value"]["func"]["attr"].get<std::string>();
    }
    else if (ast_type == "Subscript")
      func_name = "__getitem__";

    // Determine return type: check if it's empty (forward reference)
    typet return_type = return_value.type();

    if (return_type.is_empty() || return_type.id() == typet::t_empty)
    {
      // Forward reference: function not yet processed
      // Look up return type from AST
      const auto &func_node =
        json_utils::try_find_function((*ast_json)["body"], func_name);

      if (
        !func_node.empty() && func_node.contains("returns") &&
        !func_node["returns"].is_null())
        return_type = get_type_from_annotation(func_node["returns"], func_node);
      else
      {
        // Default to void* if we can't determine the type
        return_type = any_type();
      }
    }

    // Create temporary variable to store function call result
    symbolt temp_symbol =
      create_return_temp_variable(return_type, location, func_name);
    symbol_table_.add(temp_symbol);
    exprt temp_var_expr = symbol_expr(temp_symbol);

    // Create declaration for temporary variable
    code_declt temp_decl(temp_var_expr);
    temp_decl.location() = location;
    target_block.copy_to_operands(temp_decl);

    // If a constructor is being invoked, the temporary variable is passed as
    // 'self'. For constructors, we don't set LHS because they modify the object
    // through the first parameter (self), not through LHS.
    bool is_constructor = type_handler_.is_constructor_call(ast_node["value"]);

    // Set the LHS of the function call to our temporary variable (only for
    // non-constructors)
    if (!return_type.is_empty() && !is_constructor)
      return_value.op0() = temp_var_expr;

    if (is_constructor)
    {
      code_function_callt &call =
        static_cast<code_function_callt &>(return_value);

      // Strip any temporary $ctor_self$ parameters and add correct self
      exprt::operandst filtered_args =
        function_call_expr::strip_ctor_self_parameters(call.arguments());
      exprt::operandst new_args;
      new_args.push_back(gen_address_of(temp_var_expr));
      for (const auto &arg : filtered_args)
        new_args.push_back(arg);
      call.arguments() = new_args;
      update_instance_from_self(
        func_name, func_name, temp_var_expr.identifier().as_string());
    }

    // Add the function call statement to the block
    target_block.copy_to_operands(return_value);

    exprt ret_expr = temp_var_expr;
    // `return ClassName(...)` constructs into the stack-local value temp above;
    // when the function returns a migrated class reference (Cls*, #3067), box
    // that value onto a non-expiring heap object and return the pointer so the
    // instance survives the frame (returning &temp would dangle). Mirrors the
    // member/parameter return path's boxing in the else branch below.
    if (
      is_constructor && is_user_class_pointer(current_func_return_type_) &&
      is_user_class_struct_type(temp_var_expr.type()))
      ret_expr = box_value_on_heap(temp_var_expr, location, target_block);
    // Wrap in Optional if the function returns Optional
    else
      ret_expr = wrap_if_optional(ret_expr, current_func_return_type_);

    coerce_not_callable_return(ret_expr, location, target_block);
    coerce_to_tagged_return(ret_expr);
    ret_expr = check_float_fits_int_return(ast_node, ret_expr, target_block);

    // Return the temporary variable
    code_returnt return_code;
    return_code.return_value() = ret_expr;
    return_code.location() = location;
    target_block.copy_to_operands(return_code);
  }
  else
  {
    // If we're returning an array but the function expects a pointer,
    // convert the array to a pointer (for string literals).
    const typet &expected_return_type = current_func_return_type_;

    if (expected_return_type.is_pointer() && return_value.type().is_array())
    {
      // For constant array literals (string literals), convert to
      // string_constantt
      if (return_value.is_constant())
        return_value = string_literal_address(return_value);
      else if (to_array_type(return_value.type()).size().is_constant())
      {
        // For non-constant arrays (variables), convert to pointer. The
        // array is function-local (e.g. a string copied out of a tuple,
        // #5571), so its storage expires with this frame: box the bytes
        // onto a fresh non-expiring heap object first — the same model as
        // returning a constructed class value (#3067) — and hand back a
        // pointer into that.
        exprt boxed = box_value_on_heap(
          return_value,
          location,
          target_block,
          gen_pointer_type(return_value.type()));
        exprt deref("dereference", return_value.type());
        deref.copy_to_operands(boxed);
        return_value = string_handler_.get_array_base_address(deref);
      }
      else
      {
        // Symbolic-size array: element-wise boxing needs a static count, so
        // keep the plain decay (the pre-#5571 behaviour for this rare case).
        return_value = string_handler_.get_array_base_address(return_value);
      }
    }

    // `return ClassName(...)` lowers to a stack-local `$ctor_self$` *value*
    // struct (function_call_expr's no-LHS constructor path), but the function
    // now returns a class *reference* (Cls*). Box the constructed value onto a
    // fresh non-expiring heap object and return the pointer, so the result
    // survives the callee frame with reference identity (#3067) — the same
    // model as `o = ClassName(...)`. Returning `&$ctor_self$` would instead
    // hand back a dangling stack address.
    if (
      is_user_class_pointer(current_func_return_type_) &&
      is_user_class_struct_type(return_value.type()))
      return_value = box_value_on_heap(return_value, location, target_block);

    coerce_not_callable_return(return_value, location, target_block);
    return_value = tuple_handler_->coerce_to_tuple_type(
      return_value, current_func_return_type_, location, target_block);
    return_value = coerce_optional_return(return_value, location, target_block);

    guard_str_number_return(ast_node["value"], return_value, location);
    coerce_to_tagged_return(return_value);
    return_value =
      check_float_fits_int_return(ast_node, return_value, target_block);

    code_returnt return_code;
    return_code.return_value() = return_value;
    return_code.location() = location;
    target_block.copy_to_operands(return_code);
  }
}

exprt python_converter::string_literal_address(const exprt &array)
{
  // Extract the string content from the constant array
  std::string str_content;
  for (const auto &operand : array.operands())
  {
    if (operand.is_constant())
    {
      BigInt char_val = python_expr::constant_int_value(operand);
      if (char_val == 0)
        break; // Stop at null terminator
      str_content += static_cast<char>(char_val.to_int64());
    }
  }

  // V.3: build the address-of in IREP2 (operand is a string constant).
  return python_expr::build_address_of(
    string_constantt(str_content, array.type(), string_constantt::k_default));
}

/// \p value as the current function returns it (#8016): wrapped when the
/// function returns Optional; when it cannot hold None, an optional's value,
/// with None reported rather than read as zero. The only return of a function
/// whose return type is not inferred yet keeps the optional, which then types
/// the function (#9074).
exprt python_converter::coerce_optional_return(
  const exprt &value,
  const locationt &location,
  codet &target_block)
{
  if (type_utils::is_optional_struct(current_func_return_type_))
    return wrap_in_optional(value, current_func_return_type_);
  if (
    !type_utils::is_optional_struct(value.type()) ||
    (current_func_return_type_.is_empty() && current_func_single_return_))
    return value;
  return narrow_optional_return(value, location, target_block);
}

exprt python_converter::narrow_optional_return(
  const exprt &value,
  const locationt &location,
  codet &target_block)
{
  const exprt base = materialize_optional(value, nlohmann::json());
  code_assertt not_none(not_exprt(member_exprt(base, "is_none", bool_type())));
  not_none.location() = location;
  not_none.location().comment(
    "None returned from a function whose return type cannot hold None");
  target_block.copy_to_operands(not_none);
  return unwrap_optional_if_needed(base);
}

static std::string unsupported_statement_message(const nlohmann::json &element)
{
  // The preprocessor lowers a match whose patterns are all literals, values,
  // captures, wildcards or alternatives of these.
  if (element["_type"] == "Match")
    return "match statements with sequence, mapping or class patterns, or "
           "with a guard that has a nested scope, are not supported";
  return element["_type"].get<std::string>() + " statements are not supported";
}

void python_converter::end_block_scope(const code_blockt &block)
{
  // The module body's locals live until the program ends.
  if (block_nesting_ <= 1)
    return;
  for (const exprt &op : block.operands())
    if (op.is_code() && to_code(op).get_statement() == "decl")
      out_of_scope_locals_.insert(op.op0().identifier().as_string());
}

void python_converter::outlive_scope(const std::string &id)
{
  if (out_of_scope_locals_.erase(id) == 0)
    return;
  // goto_convert emits neither DECL nor DEAD for a static lifetime symbol.
  symbolt *symbol = symbol_table_.find_symbol(id);
  assert(symbol);
  symbol->static_lifetime = true;
  symbol->set_value(gen_zero(symbol->get_type()));
}

// A `def` statement of `block`: the function's definition and the binding of
// its name, unless it is a model function the program cannot reach.
void python_converter::convert_function_statement(
  const nlohmann::json &element,
  code_blockt &block)
{
  if (skips_unreachable_model_function(element))
    return;
  // A nested def is converted in the middle of its enclosing function, so
  // save and restore rather than clear: the inner body's own `global`
  // declarations must not outlive it, and the enclosing scope's must
  // survive it. Clearing dropped the enclosing `global x`, after which
  // every later `x = ...` in the outer body bound a fresh local and the
  // module global kept its initial value (#6669). At module scope the
  // saved state is empty, so this matches the previous behaviour.
  std::vector<std::string> saved_globals = global_declarations;
  std::vector<std::string> saved_loads = local_loads;
  get_unfolded_function_definition(element);
  global_declarations = std::move(saved_globals);
  local_loads = std::move(saved_loads);
  mark_global_bound(element, block);

  // Bind the closure's capture cells where the `def` executes (#6256).
  exprt::operandst &bindings = pending_captures_.operands();
  block.operands().insert(
    block.operands().end(), bindings.begin(), bindings.end());
  bindings.clear();
}

exprt python_converter::get_block(
  const nlohmann::json &ast_block,
  bool is_function_body,
  bool is_loop_body)
{
  // Track block nesting (and the function-body / loop-body depths) so dynamic
  // retyping (#4770/#4774) fires on the unconditional spine (the module body
  // plus enclosing function bodies, block_nesting_ == function_body_depth_ + 1)
  // and inside if/else/try bodies, but not inside a while/for body, where a
  // retyped loop variable must keep leaking past the join (see get_var_assign).
  block_nesting_guard nesting_guard(
    block_nesting_,
    is_function_body ? &function_body_depth_ : nullptr,
    is_loop_body ? &loop_body_depth_ : nullptr);

  // A conditional body is any block off the unconditional spine (the module
  // body plus enclosing function bodies, block_nesting_ == function_body_depth_
  // + 1). Inside an if/else/try body, dynamic retyping is applied locally for
  // in-body reads but reverted on exit so it does not leak across the join. A
  // loop body retypes nothing (refused in get_var_assign via loop_body_depth_),
  // so the snapshot/restore is a no-op there and merely preserves any alias
  // established before the loop.
  const bool is_conditional_body = (block_nesting_ != function_body_depth_ + 1);
  retype_alias_scope_guard retype_guard(retype_aliases_, is_conditional_body);
  str_value_scope_guard str_guard(
    symbol_table_, str_valued_symbols_, is_conditional_body, is_loop_body);

  // Entering any nested/conditional body (function, if/while/for, try/except):
  // straight-line flow-sensitive class tracking is no longer valid here, so
  // drop the map rather than risk adopting a class across a control-flow join.
  if (block_nesting_ >= 2)
    flow_class_map_.clear();

  code_blockt block, *old_block = current_block;
  current_block = &block;

  // Iterate over block statements
  for (auto &raw_element : ast_block)
  {
    nlohmann::json rewritten_element, adapted_element, hoisted_element;
    const nlohmann::json &element = adapt_numpy_view_builtin_calls(
      hoist_unnamed_numpy_view_arguments(
        resolve_numpy_view_containers(raw_element, rewritten_element),
        hoisted_element,
        block),
      adapted_element);
    check_numpy_view_statement(element);
    bind_runtime_numpy_view_arguments(element, block);
    StatementType type = python_frontend::get_statement_type(element);

    switch (type)
    {
    case StatementType::VARIABLE_ASSIGN:
    {
      // Add an assignment to the block
      get_folded_var_assign(element, block);
      mark_global_bound(element, block);
      break;
    }
    case StatementType::IF_STATEMENT:
    case StatementType::WHILE_STATEMENT:
    {
      exprt cond = get_conditional_stm(element);
      block.copy_to_operands(cond);
      break;
    }
    case StatementType::FOR_STATEMENT:
    {
      // For loops are transformed to while loops by the preprocessor
      // This case should not be reached in normal operation
      throw std::runtime_error(
        "For loops should be preprocessed before reaching converter");
    }
    case StatementType::COMPOUND_ASSIGN:
    {
      get_compound_assign(element, block);
      break;
    }
    case StatementType::FUNC_DEFINITION:
    {
      convert_function_statement(element, block);
      break;
    }
    case StatementType::RETURN:
    {
      get_return_with_conditional_spelling(element, block);
      break;
    }
    case StatementType::ASSERT:
    {
      // Fold whole-assertion tests that provably evaluate to True at
      // conversion time (e.g. `f(GLOBAL) == [literal]` for a pure f). This
      // bypasses operational-model loops (strlen/str-slice) whose unwinding
      // would otherwise scale with the data size. Gated on the test containing
      // a function call so plain symbolic asserts stay on the solver path;
      // only a constant True short-circuits — False/unknown fall through so
      // the solver still detects genuine violations.
      if (
        !is_assert_fold_disabled() && element.contains("test") &&
        ast_contains_call(element["test"]))
      {
        python_consteval evaluator(*ast_json);
        auto folded = evaluator.try_eval_global_expr(element["test"]);
        if (folded && folded->kind == PyConstValue::BOOL && folded->bool_val)
        {
          code_assertt proven;
          proven.assertion() = gen_boolean(true);
          proven.location() = get_location_from_decl(element);
          proven.location().comment("assertion proven by constant evaluation");
          block.move_to_operands(proven);
          break;
        }
      }

      current_element_type = bool_type();
      asserted_test_ = &element["test"];
      exprt test = get_expr(element["test"]);
      asserted_test_ = nullptr;
      // An object asserted directly is truth-tested like any condition, so a
      // class with __bool__ decides the answer. Without this `assert obj` cast
      // the object to bool and passed whatever the dunder said.
      test = apply_bool_dunder(test, get_location_from_decl(element));
      test = tagged_truthiness(test, element["test"]);
      if (test.statement() == "cpp-throw")
      {
        test.location() = get_location_from_decl(element);
        codet code_expr("expression");
        code_expr.operands().push_back(test);
        block.move_to_operands(code_expr);
        break;
      }

      // Convert dictionary to boolean (truthiness check)
      if (dict_handler_->is_dict_type(test.type()))
      {
        locationt location = get_location_from_decl(element);

        // Get dict.keys member. V.3: IREP2 member access (exact round-trip of
        // member_exprt); `test` is dict-typed (is_dict_type ⇒ struct), so the
        // member2t source precondition holds.
        expr2tc dict2;
        migrate_expr(test, dict2);
        exprt keys_member = migrate_expr_back(
          member2tc(type_handler_.get_list_type2(), dict2, "keys"));

        // Find __ESBMC_list_size function
        const symbolt *size_func =
          symbol_table_.find_symbol("c:@F@__ESBMC_list_size");
        if (!size_func)
          throw std::runtime_error(
            "__ESBMC_list_size not found for dict truthiness check");

        // Create temporary variable to store the size result
        symbolt &size_result = create_tmp_symbol(
          element, "$dict_size$", size_type(), gen_zero(size_type()));
        code_declt size_decl(symbol_expr(size_result));
        size_decl.location() = location;
        block.copy_to_operands(size_decl);

        // Call __ESBMC_list_size(dict.keys)
        code_function_callt size_call;
        size_call.function() = symbol_expr(*size_func);
        size_call.lhs() = symbol_expr(size_result);
        size_call.arguments().push_back(keys_member);
        size_call.type() = size_type();
        size_call.location() = location;
        block.copy_to_operands(size_call);

        // Replace test with: size != 0 (non-empty dict is truthy)
        // V.3: build `$dict_size$ != 0` in IREP2, back-migrating once
        // (mirrors the list/string truthiness paths above).
        exprt is_not_empty = migrate_expr_back(
          notequal2tc(symbol_expr2tc(size_result), gen_zero(size_type2())));
        is_not_empty.location() = location;
        test = is_not_empty;
      }

      // Attach assertion message if present
      auto attach_assert_message = [this, &element](code_assertt &assert_code) {
        // A failing assert raises AssertionError, which ends the program, so
        // nothing after it runs on that path.
        assert_code.location().set("ends_path", true);
        if (element.contains("msg") && !element["msg"].is_null())
        {
          std::string msg;
          if (
            element["msg"]["_type"] == "Constant" &&
            element["msg"]["value"].is_string())
          {
            msg = element["msg"]["value"].get<std::string>();
          }
          else if (element["msg"]["_type"] == "JoinedStr")
          {
            // For f-strings, this is just a placeholder
            // TODO: Full f-string evaluation would require more complex
            // handling
            msg = "<formatted string message>";
          }

          if (!msg.empty())
            assert_code.location().comment(
              "assertion " + c_expr2string(assert_code.assertion(), ns) + ": " +
              msg);
        }
      };

      // Handle list assertions
      if (
        type_handler::is_list_type(test.type()) ||
        (test.type().is_pointer() &&
         type_handler::is_list_type(test.type().subtype())))
      {
        exception_handler_->handle_list_assertion(
          element, test, block, attach_assert_message);
        break;
      }

      // Check for function call assertions
      const exprt *func_call_expr = nullptr;
      bool is_negated = false;

      // Case 1: Direct function call - assert func()
      if (test.id() == "code" && test.get("statement") == "function_call")
      {
        func_call_expr = &test;
        is_negated = false;
      }
      // Case 2: Negated function call - assert not func()
      else if (
        test.id() == "not" && test.operands().size() == 1 &&
        test.operands()[0].id() == "code" &&
        test.operands()[0].get("statement") == "function_call")
      {
        func_call_expr = &test.operands()[0];
        is_negated = true;
      }

      if (func_call_expr != nullptr)
      {
        exception_handler_->handle_function_call_assertion(
          element, *func_call_expr, is_negated, block, attach_assert_message);
      }
      else
      {
        // Direct assertion
        if (!has_bool_type(test))
          test.make_typecast(current_element_type);

        code_assertt assert_code;
        assert_code.assertion() = test;
        assert_code.location() = get_location_from_decl(element);
        attach_assert_message(assert_code);
        block.move_to_operands(assert_code);
      }
      break;
    }
    case StatementType::EXPR:
    {
      // Skip yield expressions: the preprocessor inlines them into assignments.
      // Reject yield from: the preprocessor does not expand it, so reaching
      // here means the generator was not fully lowered and verification would
      // silently produce wrong results.
      if (element.contains("value") && element["value"].contains("_type"))
      {
        const auto &inner_type = element["value"]["_type"];
        if (inner_type == "Yield")
          break;
        if (inner_type == "YieldFrom")
          throw std::runtime_error(
            "'yield from' is not supported in ESBMC's Python frontend");
      }

      // Function calls are handled here
      reject_numpy_view_identity_query(element["value"]);
      reject_numpy_view_mutating_method_call(element["value"]);
      numpy_discarded_call_ = &element["value"];
      track_numpy_view_call_escape(element["value"]);

      exprt empty;
      exprt expr = get_expr(element["value"]);
      numpy_discarded_call_ = nullptr;
      if (expr != empty)
      {
        codet code_stmt = convert_expression_to_code(expr);
        // Every sibling statement handler stamps this; EXPR did not, so a bare
        // expression statement -- most commonly a docstring, which lowers to a
        // decayed string literal -- reached goto-convert unlocated. The native
        // body dispatcher declines an unlocated expression statement, and that
        // was ~87 % of the Python corpus's genuine declines
        // (docs/roadmap/frontends-to-irep2.md §13).
        //
        // Fill in only when the statement has no usable location of its own.
        // Assigning unconditionally clobbers one that is already set, and a
        // locationt carries more than a position: __ESBMC_assert's message
        // rides in its comment field, so overwriting it turns a modelled
        // rejection ("Counter.most_common is not modelled") into a bare
        // "assertion 0".
        const locationt &here = code_stmt.location();
        if (here.is_nil() || here.get_file().empty())
          code_stmt.location() = get_location_from_decl(element);
        block.move_to_operands(code_stmt);
      }

      break;
    }
    case StatementType::CLASS_DEFINITION:
    {
      get_class_definition(element, block);
      break;
    }
    case StatementType::BREAK:
    {
      code_breakt break_expr;
      block.move_to_operands(break_expr);
      break;
    }
    case StatementType::CONTINUE:
    {
      code_continuet continue_expr;
      block.move_to_operands(continue_expr);
      break;
    }
    case StatementType::GLOBAL:
    {
      symbol_id sid = create_symbol_id();
      for (const auto &item : element["names"])
      {
        sid.set_object(item);
        global_declarations.push_back(sid.global_to_string());
      }
      break;
    }
    case StatementType::NONLOCAL:
    {
      declare_nonlocal(element);
      break;
    }
    case StatementType::TRY:
    {
      exception_handler_->get_try_statement(element, block);
      break;
    }
    case StatementType::EXCEPTHANDLER:
    {
      exception_handler_->get_except_handler_statement(element, block);
      break;
    }
    case StatementType::RAISE:
    {
      exception_handler_->get_raise_statement(element, block);
      break;
    }
    case StatementType::DELETE_STATEMENT:
    {
      get_delete_statement(element, block);
      break;
    }
    /* "https://docs.python.org/3/tutorial/controlflow.html:
     * "The pass statement does nothing. It can be used when a statement
     *  is required syntactically but the program requires no action." */
    case StatementType::PASS:
    // Imports are handled by parser.py so we can just ignore here.
    case StatementType::IMPORT:
      // PASS and IMPORT need no action here; break to avoid the default throw.
      break;
    case StatementType::UNKNOWN:
    default:
      throw std::runtime_error(unsupported_statement_message(element));
    }
  }

  current_block = old_block;
  end_block_scope(block);

  return block;
}

// The shape of the literal @p arr with @p element at its leaves.
static typet numpy_typed_shape(
  const type_handler &types,
  const nlohmann::json &arr,
  const typet &element)
{
  const auto &elts = arr["elts"];
  const bool nested =
    !elts.empty() && elts[0].value("_type", std::string()) == "List";
  return types.build_array(
    nested ? numpy_typed_shape(types, elts[0], element) : element, elts.size());
}

// @p value stored as an element of type @p element: a cast for a number, and
// NUL padding to the array's fixed width for a string.
static exprt as_numpy_element(const exprt &value, const typet &element)
{
  if (is_complex_type(element) && !element.is_array())
  {
    const exprt promoted = promote_to_complex(value);
    return complex_as_element(
      complex_part(promoted, "real"), complex_part(promoted, "imag"), element);
  }
  if (value.type() == element || !element.is_array())
    return value.type() == element ? value : typecast_exprt(value, element);
  exprt padded = gen_zero(element);
  if (value.type().is_array() && !value.is_constant())
    throw std::runtime_error(
      "TypeError: a numpy string element must be a literal");
  if (!value.type().is_array())
  {
    padded.operands().at(0) = typecast_exprt(value, element.subtype());
    return padded;
  }
  const std::size_t width = padded.operands().size() - 1;
  for (std::size_t i = 0; i < value.operands().size() && i < width; ++i)
    padded.operands().at(i) = value.operands()[i];
  return padded;
}

exprt python_converter::get_static_array(
  const nlohmann::json &arr,
  const typet &literal_shape)
{
  const bool typed = !numpy_element_type.id().empty();
  const typet shape =
    typed ? numpy_typed_shape(type_handler_, arr, numpy_element_type)
          : literal_shape;
  exprt list = gen_zero(shape);

  unsigned int i = 0;
  for (auto &e : arr["elts"])
  {
    exprt element_expr = get_expr(e);
    if (typed && e.value("_type", "") != "List")
      element_expr = as_numpy_element(element_expr, shape.subtype());
    list.operands().at(i++) = element_expr;
  }

  symbolt &cl = create_tmp_symbol(arr, "$compound-literal$", shape, list);

  exprt expr = symbol_expr(cl);
  code_declt decl(expr);
  decl.operands().push_back(list);
  assert(current_block);
  current_block->copy_to_operands(decl);

  return expr;
}
void python_converter::get_delete_statement(
  const nlohmann::json &ast_node,
  codet &target_block)
{
  if (!ast_node.contains("targets") || !ast_node["targets"].is_array())
  {
    throw std::runtime_error("Delete statement missing targets");
  }

  for (const auto &target : ast_node["targets"])
  {
    if (target["_type"] == "Subscript")
    {
      exprt dict_expr = get_expr(target["value"]);
      const nlohmann::json &slice = target["slice"];

      typet dict_type = dict_expr.type();
      if (dict_expr.is_symbol())
      {
        const symbolt *sym = symbol_table_.find_symbol(dict_expr.identifier());
        if (sym)
          dict_type = sym->get_type();
      }

      if (dict_type.id() == "symbol")
        dict_type = ns.follow(dict_type);

      // del a[i] on a list removes (and shifts out) the element at index i.
      // This is exactly list.pop(i) with the result discarded, and pop is
      // already modelled (bounds-checked, shifting), so desugar to it instead
      // of requiring a dict.
      if (type_handler::is_list_type(dict_type))
      {
        // del a[lower:upper] removes the slice — equivalent to a[lower:upper]
        // = []. Desugaring to pop() (below) would pass the Slice node as a pop
        // index, which is invalid; route slice deletes through the existing
        // slice-assignment lowering with an empty replacement instead.
        if (slice.contains("_type") && slice["_type"] == "Slice")
        {
          // Only a contiguous (absent / step-1) slice maps to a[i:j] = []. An
          // extended-step delete is always legal in CPython, but `a[::k] = []`
          // is not (the slice-assign model asserts a size match), so reject the
          // strided form with a clean diagnostic rather than a misleading
          // assignment-flavoured ValueError.
          const nlohmann::json &step =
            slice.contains("step") ? slice["step"] : nlohmann::json();
          bool contiguous = step.is_null();
          if (
            !contiguous && step.is_object() &&
            step.value("_type", "") == "Constant" && step.contains("value") &&
            step["value"].is_number_integer() &&
            step["value"].get<long long>() == 1)
            contiguous = true;
          if (!contiguous)
            throw std::runtime_error(
              "del on a strided list slice (step != 1) is not supported");

          nlohmann::json empty_list;
          empty_list["_type"] = "List";
          empty_list["elts"] = nlohmann::json::array();
          copy_location_fields_from_decl(ast_node, empty_list);
          python_list list_handler(*this, target);
          list_handler.handle_slice_assignment(dict_expr, slice, empty_list);
          continue;
        }

        // del a[i] on a list removes (and shifts out) the element at index i.
        // This is exactly list.pop(i) with the result discarded.
        nlohmann::json pop_call;
        pop_call["_type"] = "Call";
        pop_call["func"] = {
          {"_type", "Attribute"}, {"value", target["value"]}, {"attr", "pop"}};
        pop_call["args"] = nlohmann::json::array({slice});
        pop_call["keywords"] = nlohmann::json::array();
        copy_location_fields_from_decl(ast_node, pop_call);
        exprt pop_expr = get_function_call(pop_call);
        target_block.copy_to_operands(convert_expression_to_code(pop_expr));
        continue;
      }

      if (!dict_type.is_struct())
      {
        throw std::runtime_error(
          "del on subscript requires a dictionary (struct) type");
      }

      // Delegate to dict_handler which handles both constant and variable keys
      dict_handler_->handle_dict_delete(dict_expr, slice, target_block);
    }
    else if (target["_type"] == "Attribute")
    {
      // del obj.attr — Python semantics: remove the instance attribute so that
      // subsequent reads fall back to the class-level attribute.
      // We model this by resetting the struct member to the class default and
      // removing the instance-attribute registration.
      if (target["value"]["_type"] != "Name")
      {
        throw std::runtime_error(
          "del on nested attribute chains is not supported");
      }

      const std::string var_name = target["value"]["id"].get<std::string>();
      const std::string attr_name = target["attr"].get<std::string>();

      // Find the instance symbol (with fallback to global scope).
      symbol_id inst_sid = create_symbol_id();
      inst_sid.set_object(var_name);
      symbolt *inst_sym = find_symbol(inst_sid.to_string());
      if (!inst_sym)
      {
        inst_sid.set_function("");
        inst_sym = find_symbol(inst_sid.to_string());
      }
      if (!inst_sym)
      {
        throw std::runtime_error(
          "del attribute: instance variable '" + var_name + "' not found");
      }

      // Determine the class struct type from the instance symbol type.
      const typet &sym_type = is_pointer_type(migrate_symbol_type(*inst_sym))
                                ? inst_sym->get_type().subtype()
                                : inst_sym->get_type();
      typet resolved = sym_type;
      if (resolved.id() == "symbol")
        resolved = ns.follow(resolved);
      if (resolved.id() != "struct")
      {
        throw std::runtime_error(
          "del attribute: '" + var_name + "' is not a struct instance");
      }

      const struct_typet &struct_type = to_struct_type(resolved);
      const std::string class_tag = struct_name_of(resolved).as_string();
      const std::string class_name = class_name_of(resolved);

      // Look up the authoritative class-type symbol so we see any dynamically
      // added components (e.g. added during a.x = 2 processing).
      const std::string class_tag_id = "tag-" + class_tag;
      const symbolt *class_type_sym = symbol_table_.find_symbol(class_tag_id);
      const struct_typet &class_struct =
        class_type_sym ? to_struct_type(class_type_sym->get_type())
                       : struct_type;

      // Find the class-level attribute symbol (the default value to restore).
      symbol_id class_sid = create_symbol_id();
      class_sid.set_function("");
      class_sid.set_class(class_name);
      class_sid.set_object(attr_name);
      symbolt *class_attr_sym =
        symbol_table_.find_symbol(class_sid.to_string());
      if (!class_attr_sym)
      {
        throw std::runtime_error(
          "del attribute: class '" + class_name +
          "' has no class-level attribute '" + attr_name + "'");
      }

      // Emit: obj.attr = ClassName::attr  (restore class default)
      if (class_struct.has_component(attr_name))
      {
        const typet &attr_type = class_struct.get_component(attr_name).type();
        exprt lhs = create_member_expression(*inst_sym, attr_name, attr_type);
        exprt rhs = symbol_expr(*class_attr_sym);
        if (rhs.type() != lhs.type())
          rhs = typecast_exprt(rhs, lhs.type());
        code_assignt assign(lhs, rhs);
        target_block.copy_to_operands(assign);
      }

      // Unregister the instance attribute so future reads fall back to the
      // class-level symbol instead of the (now-reset) struct member.
      auto map_it = instance_attr_map.find(inst_sym->id.as_string());
      if (map_it != instance_attr_map.end())
        map_it->second.erase(attr_name);
    }
    else if (target["_type"] == "Name")
    {
      log_warning("del on simple variables is not fully supported");
    }
    else
    {
      throw std::runtime_error(
        "Delete statement target type not supported: " +
        target["_type"].get<std::string>());
    }
  }
}
