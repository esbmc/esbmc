#include <python-frontend/exception/python_exception_handler.h>
#include <python-frontend/exception/exception_utils.h>
#include <goto-programs/exception_globals.h>
#include <python-frontend/json_utils.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/python-list/python_list.h>
#include <python-frontend/string/string_builder.h>
#include <python-frontend/symbol_id.h>
#include <python-frontend/type/type_handler.h>
#include <python-frontend/type/type_utils.h>
#include <algorithm>
#include <set>
#include <utility>
#include <util/arith/arith_tools.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <util/message/message.h>
#include <util/lang/python_types.h>
#include <util/irep/std_code.h>
#include <util/expr/string_constant.h>
#include <python-frontend/python_expr_builder.h>

using namespace python_expr;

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

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------

python_exception_handler::python_exception_handler(
  python_converter &converter,
  type_handler &type_handler)
  : converter_(converter), type_handler_(type_handler)
{
}

// ---------------------------------------------------------------------------
// Statement converters
// ---------------------------------------------------------------------------

void python_exception_handler::get_try_statement(
  const nlohmann::json &element,
  codet &block)
{
  // Check if this try block wraps a failed import (module_not_found = true)
  // and has an ImportError handler.  If so, statically take the except branch.
  bool has_missing_import = false;
  for (const auto &stmt : element["body"])
  {
    if (
      (stmt["_type"] == "Import" || stmt["_type"] == "ImportFrom") &&
      stmt.value("module_not_found", false))
    {
      has_missing_import = true;
      break;
    }
  }

  if (has_missing_import)
  {
    for (const auto &handler : element["handlers"])
    {
      if (
        !handler["type"].is_null() &&
        handler["type"].value("id", "") == "ImportError")
      {
        // Directly emit only the except-handler body
        exprt except_body = converter_.get_block(handler["body"]);
        for (const auto &op : except_body.operands())
          block.copy_to_operands(op);
        break;
      }
    }
    return;
  }

  const bool has_finally =
    element.contains("finalbody") && !element["finalbody"].empty();

  // Python's `finally` runs on every exit path: normal completion, a caught
  // exception, an *uncaught* exception (run finally, then re-raise), and a
  // return/break/continue that leaves the try. The first three are modelled by
  // duplicating the finally body on the normal path (after the try/catch) and
  // inside a catch-all handler that re-raises; the fourth by copying it in
  // front of each escaping statement (#7076).
  nlohmann::json try_body = element["body"];
  nlohmann::json else_body =
    element.contains("orelse") ? element["orelse"] : nlohmann::json::array();
  nlohmann::json handlers = element["handlers"];

  if (has_finally)
  {
    // A finally that itself returns overrides an in-flight return or a
    // propagating exception, and a break/continue there swallows one; neither
    // is modelled, so those shapes are still refused. So is an escape nested
    // under a try or with, whose own cleanup would have to run first.
    if (
      body_has_escaping_control_flow(element["finalbody"], false) ||
      escape_in_nested_cleanup_scope(try_body, false) ||
      escape_in_nested_cleanup_scope(else_body, false) ||
      escape_in_nested_cleanup_scope(handlers, false))
      throw std::runtime_error(
        "try/finally with return/break/continue in the try, except, else, or "
        "finally body is not supported");

    const nlohmann::json &finalbody = element["finalbody"];
    try_body = inject_finally_before_escapes(try_body, finalbody, false);
    else_body = inject_finally_before_escapes(else_body, finalbody, false);
    for (auto &h : handlers)
      if (h.is_object() && h.contains("body"))
        h["body"] = inject_finally_before_escapes(h["body"], finalbody, false);
  }

  // A number rebound to a list here keeps its list past the try, as on the
  // spine; a handler that runs may still see the number, so it is refused.
  const bool spine_body = !has_finally && else_body.empty() &&
                          converter_.rebinds_number_to_list(element["body"]);
  if (spine_body)
    converter_.spine_arms_.insert(&element["body"]);
  const restore_on_exit<unsigned> spine_depth(
    converter_.spine_arm_depth_, converter_.spine_arm_depth_ + spine_body);
  ++converter_.try_body_depth_;
  exprt try_block = converter_.get_block(
    spine_body ? element["body"] : try_body, /*is_function_body=*/spine_body);
  --converter_.try_body_depth_;

  // The `else` clause runs only when the try body completes without an
  // exception, and outside this try's handlers: an exception it raises
  // propagates (after the finally). A flag set at the end of the try body
  // guards it after the cpp-catch.
  const locationt location = converter_.get_location_from_decl(element);
  exprt else_block;
  exprt no_raise;
  if (!else_body.empty())
  {
    else_block = converter_.get_block(else_body);
    no_raise = symbol_expr(converter_.create_tmp_symbol(
      element, "$try_no_raise$", bool_type(), false_exprt()));
    code_declt decl(no_raise);
    decl.location() = location;
    block.move_to_operands(decl);
    code_assignt init(no_raise, false_exprt());
    init.location() = location;
    block.move_to_operands(init);
    code_assignt set(no_raise, true_exprt());
    set.location() = location;
    try_block.move_to_operands(set);
  }

  const restore_on_exit<bool> refusing(refuse_handlers_, spine_body);
  exprt handler = converter_.get_block(handlers);

  exprt new_expr = codet("cpp-catch");
  new_expr.move_to_operands(try_block);
  for (const auto &op : handler.operands())
    new_expr.copy_to_operands(op);

  // A catch-all handler `{ finally; re-raise; }` runs the finally on the
  // exception-propagation path. It goes in an enclosing cpp-catch around the
  // try and its handlers, so it also fires for an exception that one of the
  // handlers raises (#13715), and does not collide with a bare `except:`
  // (both lower to the "ellipsis" exception id). A valid Python `try` has at
  // least one handler or a finally, so the cpp-catch gets the >= 2 operands
  // it needs (the try block plus at least one handler).
  if (has_finally)
  {
    exprt rethrow = make_finally_rethrow_handler(element);
    if (handler.operands().empty())
      new_expr.move_to_operands(rethrow);
    else
    {
      code_blockt guarded;
      guarded.move_to_operands(new_expr);
      new_expr = codet("cpp-catch");
      new_expr.move_to_operands(guarded, rethrow);
    }
  }
  block.move_to_operands(new_expr);

  if (!else_body.empty())
    emit_else_clause(element, else_block, no_raise, block);

  // finally on the normal-completion path (and after a caught exception).
  if (has_finally)
  {
    exprt final_block = converter_.get_block(element["finalbody"]);
    for (const auto &op : final_block.operands())
      block.copy_to_operands(op);
  }
}

/// A catch-all handler `{ finally; re-raise; }` for @p element's finally.
exprt python_exception_handler::make_finally_rethrow_handler(
  const nlohmann::json &element)
{
  // A `raise` in this copy, and the re-raise at its end, re-raise the
  // exception propagating through the finally, not one an enclosing handler
  // saved. It is saved on entry: an exception raised and caught inside the
  // finally overwrites the in-flight state.
  const locationt location = converter_.get_location_from_decl(element);
  handled_exceptiont propagating;
  propagating.function = converter_.current_function_name();
  const code_blockt saves = save_exception_state(location, propagating);
  const restore_on_exit<decltype(handled_)> scope(
    handled_, {std::move(propagating)});
  exprt finally_handler = converter_.get_block(element["finalbody"]);
  codet::operandst &ops = finally_handler.operands();
  ops.insert(ops.begin(), saves.operands().begin(), saves.operands().end());
  restore_handled_exception(
    nlohmann::json(), location, to_code(finally_handler));
  finally_handler.type().set("ellipsis", true); // catch-all
  // Same flip-blocker-2 pre-set as emit_catch_block: this handler is built
  // outside that path, and migration reads the attribute per handler — an
  // unset id migrates empty and fails remove_exceptions' handler-shape
  // check once the legacy adjust_catch (which would derive "ellipsis" from
  // the type above) no longer runs.
  finally_handler.set("exception_id", "ellipsis");
  side_effect_exprt rethrow("cpp-throw", empty_typet());
  rethrow.location() = location;
  codet rethrow_code("expression");
  rethrow_code.operands().push_back(rethrow);
  finally_handler.copy_to_operands(rethrow_code);
  return finally_handler;
}

/// Run a try's else clause after its cpp-catch, only when @p no_raise was set
/// by the try body; with a finally, an exception it raises still runs the
/// finally before propagating.
void python_exception_handler::emit_else_clause(
  const nlohmann::json &element,
  exprt else_block,
  const exprt &no_raise,
  codet &block)
{
  if (element.contains("finalbody") && !element["finalbody"].empty())
  {
    codet else_catch("cpp-catch");
    else_catch.move_to_operands(else_block);
    else_catch.copy_to_operands(make_finally_rethrow_handler(element));
    else_block = else_catch;
  }
  code_ifthenelset run_else;
  run_else.cond() = no_raise;
  run_else.then_case() = to_code(else_block);
  run_else.location() = converter_.get_location_from_decl(element);
  block.move_to_operands(run_else);
}

namespace
{
bool is_function_scope(const std::string &t)
{
  return t == "FunctionDef" || t == "AsyncFunctionDef" || t == "Lambda";
}

bool is_loop_scope(const std::string &t)
{
  return t == "For" || t == "AsyncFor" || t == "While";
}

/// A construct that runs cleanup of its own on an escaping exit edge.
bool is_cleanup_scope(const std::string &t)
{
  return t == "Try" || t == "TryStar" || t == "With" || t == "AsyncWith";
}

/// A return/break/continue that leaves the enclosing try. break/continue are
/// captured by a nested loop, so they escape only outside one.
bool is_escaping_stmt(const std::string &t, bool in_loop)
{
  if (t == "Return")
    return true;
  return (t == "Break" || t == "Continue") && !in_loop;
}

nlohmann::json make_name_node(
  const std::string &id,
  const nlohmann::json &loc,
  const char *ctx)
{
  nlohmann::json name;
  name["_type"] = "Name";
  name["id"] = id;
  name["ctx"] = {{"_type", ctx}};
  json_utils::copy_location(loc, name);
  return name;
}
} // namespace

void python_exception_handler::emit_finally_then_escape(
  const nlohmann::json &stmt,
  const nlohmann::json &finalbody,
  nlohmann::json &out)
{
  // CPython evaluates the returned expression before running the finally, so
  // spill it to a temporary rather than re-ordering the two.
  std::string spill_name;
  if (
    stmt.value("_type", "") == "Return" && stmt.contains("value") &&
    !stmt["value"].is_null())
  {
    spill_name = "_esbmc_finally_ret_" + std::to_string(++finally_spill_count_);
    nlohmann::json spill;
    spill["_type"] = "Assign";
    spill["targets"] =
      nlohmann::json::array({make_name_node(spill_name, stmt, "Store")});
    spill["value"] = stmt["value"];
    json_utils::copy_location(stmt, spill);
    out.push_back(spill);
  }

  for (const auto &f : finalbody)
    out.push_back(f);

  nlohmann::json exit_stmt = stmt;
  if (!spill_name.empty())
    exit_stmt["value"] = make_name_node(spill_name, stmt, "Load");
  out.push_back(exit_stmt);
}

nlohmann::json python_exception_handler::inject_finally_before_escapes(
  const nlohmann::json &body,
  const nlohmann::json &finalbody,
  bool in_loop)
{
  if (!body.is_array())
    return body;

  nlohmann::json out = nlohmann::json::array();
  for (const auto &stmt : body)
  {
    const std::string t = stmt.is_object() ? stmt.value("_type", "") : "";

    if (is_escaping_stmt(t, in_loop))
    {
      emit_finally_then_escape(stmt, finalbody, out);
      continue;
    }

    // A nested function or lambda captures its own return/break/continue.
    if (t.empty() || is_function_scope(t))
    {
      out.push_back(stmt);
      continue;
    }

    const bool child_in_loop = in_loop || is_loop_scope(t);
    nlohmann::json rewritten = stmt;
    for (const char *key : {"body", "orelse", "finalbody"})
      if (stmt.contains(key) && stmt[key].is_array())
        rewritten[key] =
          inject_finally_before_escapes(stmt[key], finalbody, child_in_loop);
    out.push_back(rewritten);
  }
  return out;
}

bool python_exception_handler::escape_in_nested_cleanup_children(
  const nlohmann::json &node,
  bool in_loop)
{
  for (const char *key : {"body", "orelse", "finalbody"})
    if (
      node.contains(key) && escape_in_nested_cleanup_scope(node[key], in_loop))
      return true;

  if (!node.contains("handlers") || !node["handlers"].is_array())
    return false;
  for (const auto &h : node["handlers"])
    if (
      h.is_object() && h.contains("body") &&
      escape_in_nested_cleanup_scope(h["body"], in_loop))
      return true;
  return false;
}

bool python_exception_handler::escape_in_nested_cleanup_scope(
  const nlohmann::json &node,
  bool in_loop)
{
  if (node.is_array())
  {
    for (const auto &stmt : node)
      if (escape_in_nested_cleanup_scope(stmt, in_loop))
        return true;
    return false;
  }
  if (!node.is_object())
    return false;

  const std::string t = node.value("_type", "");
  if (is_function_scope(t))
    return false;

  // A nested try or with runs cleanup of its own on the same exit edge; the
  // two would have to be ordered innermost-first, which this rewrite does not
  // model.
  if (is_cleanup_scope(t))
    return body_has_escaping_control_flow(node, in_loop);

  return escape_in_nested_cleanup_children(node, in_loop || is_loop_scope(t));
}

// True if `node` contains a return/break/continue that transfers control out of
// the enclosing try. `return` always escapes (we never descend into a nested
// function/lambda, which would capture it); `break`/`continue` escape only when
// not inside a nested loop (`in_loop`). Used to refuse try/finally shapes whose
// appended finally this lowering would skip.
bool python_exception_handler::body_has_escaping_control_flow(
  const nlohmann::json &node,
  bool in_loop)
{
  if (node.is_array())
  {
    for (const auto &stmt : node)
      if (body_has_escaping_control_flow(stmt, in_loop))
        return true;
    return false;
  }
  if (!node.is_object())
    return false;

  const std::string t = node.value("_type", "");
  if (is_escaping_stmt(t, in_loop))
    return true;
  // Nested functions/lambdas capture every return/break/continue within them.
  if (is_function_scope(t) || t == "Break" || t == "Continue")
    return false;

  // A loop captures break/continue in its own body/orelse.
  const bool child_in_loop = in_loop || is_loop_scope(t);

  for (const char *key : {"body", "orelse", "finalbody"})
    if (
      node.contains(key) &&
      body_has_escaping_control_flow(node[key], child_in_loop))
      return true;
  if (node.contains("handlers") && node["handlers"].is_array())
    for (const auto &h : node["handlers"])
      if (
        h.is_object() && h.contains("body") &&
        body_has_escaping_control_flow(h["body"], child_in_loop))
        return true;
  // NOTE: `match` arms (cases[*].body) are not traversed because `match` is not
  // yet supported by the frontend (a try containing one already errors during
  // conversion). When match support lands, this predicate must recurse into the
  // case bodies, or a return inside a match arm under a try/finally would
  // silently escape the appended finally.
  return false;
}

namespace
{
// Records the module that import statement \p node of type \p type binds to
// \p name in \p modules, or sets \p other when it binds it another way
// (`from m import name`, or an import that did not resolve).
void record_import_binding(
  const nlohmann::json &node,
  const std::string &type,
  const std::string &name,
  std::set<std::string> &modules,
  bool &other)
{
  const bool resolved = type == "Import" &&
                        !node.value("module_not_found", false) &&
                        !node.value("module_unmodelled", false);
  for (const auto &alias : node["names"])
  {
    const std::string full = alias.value("name", "");
    const bool has_as = alias.contains("asname") && alias["asname"].is_string();
    const std::string bound = has_as ? alias["asname"].get<std::string>()
                                     : full.substr(0, full.find('.'));
    if (bound != name)
      continue;
    if (resolved)
      modules.insert(has_as ? full : bound);
    else
      other = true;
  }
}

// Collects into \p modules the module each `import` anywhere under \p node
// binds to \p name, and sets \p other when anything else binds it by import.
void collect_import_bindings(
  const nlohmann::json &node,
  const std::string &name,
  std::set<std::string> &modules,
  bool &other)
{
  if (node.is_array())
  {
    for (const auto &child : node)
      collect_import_bindings(child, name, modules, other);
    return;
  }
  if (!node.is_object())
    return;
  const std::string type = node.value("_type", "");
  if ((type == "Import" || type == "ImportFrom") && node.contains("names"))
    record_import_binding(node, type, name, modules, other);
  else
    for (const auto &item : node.items())
      collect_import_bindings(item.value(), name, modules, other);
}

// The module that \p name names at \p use: every binding of it is a plain
// `import` of that one module, and one of them is at the top of \p ast before
// \p use. Empty otherwise.
std::string imported_module_of(
  const nlohmann::json &ast,
  const std::string &name,
  const nlohmann::json &use)
{
  std::set<std::string> modules;
  bool other = false;
  collect_import_bindings(ast["body"], name, modules, other);
  if (other || modules.size() != 1)
    return "";

  const int use_line = use.value("lineno", 0);
  for (const auto &stmt : ast["body"])
  {
    if (
      stmt.value("_type", "") == "Import" &&
      stmt.value("lineno", use_line) < use_line)
    {
      std::set<std::string> here;
      collect_import_bindings(stmt, name, here, other);
      if (!here.empty())
        return *modules.begin();
    }
  }
  return "";
}

// str(e) of a builtin exception raised with constant `args`, as a str
// constant: the repr of the argument tuple when there are several, else
// the str of a lone int, bool or None. Null when the arguments are not all
// such constants, or are one str, which is its own message (#12711).
nlohmann::json constant_exception_message(const nlohmann::json &args)
{
  std::string text;
  for (const auto &arg : args)
  {
    const std::string repr = arg.contains("encoded_bytes")
                               ? std::string()
                               : string_handler::fstring_repr_of_constant(arg);
    if (repr.empty())
      return nullptr;
    text += (text.empty() ? "" : ", ") + repr;
  }
  if (args.size() == 1 && args[0]["value"].is_string())
    return nullptr;

  nlohmann::json message = {{"_type", "Constant"}};
  message["value"] = args.size() == 1 ? text : "(" + text + ")";
  for (const char *key :
       {"lineno", "col_offset", "end_lineno", "end_col_offset"})
    if (args[0].contains(key))
      message[key] = args[0][key];
  return message;
}
} // namespace

std::string python_exception_handler::module_class_name(
  const nlohmann::json &node,
  const nlohmann::json &use) const
{
  if (
    node.value("_type", "") != "Attribute" ||
    node["value"].value("_type", "") != "Name")
    return "";
  const std::string receiver = node["value"]["id"].get<std::string>();
  if (!converter_.is_module_receiver(receiver, node["value"], use))
    return "";
  const std::string module =
    imported_module_of(converter_.ast(), receiver, use);
  const std::string name = node["attr"].get<std::string>();
  if (module.empty() || type_utils::is_python_exceptions(name))
    return "";

  // Class symbols are keyed by name alone, so any other binding of this name
  // in the program could make `module.name` another class at run time.
  const symbolt *cls = converter_.find_symbol("tag-" + name);
  if (
    !cls || cls->module != converter_.module_file(module) ||
    !converter_.is_sole_class_binding(name))
    return "";
  return name;
}

bool python_exception_handler::raises_instance_variable(
  const nlohmann::json &exc,
  const std::string &exc_name) const
{
  return exc.value("_type", "") == "Name" &&
         !type_utils::is_python_exceptions(exc_name) &&
         !json_utils::is_class(exc_name, converter_.ast()) &&
         converter_.find_symbol("tag-" + exc_name) == nullptr;
}

nlohmann::json
python_exception_handler::message_argument(const nlohmann::json &args) const
{
  const nlohmann::json folded = constant_exception_message(args);
  if (!folded.is_null() || args.size() == 1)
    return folded.is_null() ? args[0] : folded;

  // Each argument is read once, left to right, as the tuple would be.
  auto text = [&](const std::string &s) {
    nlohmann::json c = {{"_type", "Constant"}, {"value", s}};
    converter_.copy_location_fields_from_decl(args[0], c);
    return c;
  };
  auto concat = [&](const nlohmann::json &l, const nlohmann::json &r) {
    nlohmann::json add = {
      {"_type", "BinOp"},
      {"left", l},
      {"op", {{"_type", "Add"}}},
      {"right", r}};
    converter_.copy_location_fields_from_decl(args[0], add);
    return add;
  };
  nlohmann::json message = text("(");
  for (size_t i = 0; i < args.size(); ++i)
  {
    nlohmann::json repr = {
      {"_type", "Call"},
      {"func",
       {{"_type", "Name"}, {"id", "repr"}, {"ctx", {{"_type", "Load"}}}}},
      {"args", nlohmann::json::array({args[i]})},
      {"keywords", nlohmann::json::array()}};
    converter_.copy_location_fields_from_decl(args[i], repr);
    converter_.copy_location_fields_from_decl(args[i], repr["func"]);
    if (i > 0)
      message = concat(message, text(", "));
    message = concat(message, repr);
  }
  return concat(message, text(")"));
}

exprt python_exception_handler::build_builtin_exception(
  const nlohmann::json &exc,
  const typet &type) const
{
  // Construct a constant struct to throw: raise { .message=&"Error message" }
  exprt arg;
  if (exc.contains("args") && !exc["args"].empty() && !exc["args"][0].is_null())
  {
    const nlohmann::json json_arg = message_argument(exc["args"]);
    exprt tmp = converter_.get_expr(json_arg);
    const bool built_repr =
      exc["args"].size() > 1 && json_arg.value("_type", "") == "BinOp";
    if (tmp.type().is_array() && built_repr)
      // The repr of several arguments, built at run time.
      arg = converter_.get_string_handler().get_array_base_address(tmp);
    else if (tmp.type().is_array())
      arg = build_address_of(string_constantt(
        converter_.get_string_handler().process_format_spec(json_arg),
        tmp.type(),
        string_constantt::k_default));
    else if (tmp.type().is_pointer())
      // tmp is already the char* built for a message we can't know up
      // front (e.g. an f-string with a variable in it). string_constantt
      // needs a fixed-size array type, so just reuse tmp instead of
      // rebuilding one with the wrong type.
      arg = tmp;
    else
    {
      // A scalar argument's message is its str() (#12711).
      string_handler &strings = converter_.get_string_handler();
      arg = strings.get_array_base_address(strings.convert_to_string(tmp));
    }
  }
  else
  {
    // No arguments: create default empty message
    arg = build_address_of(string_constantt(
      "",
      type_handler_.build_array(char_type(), 1),
      string_constantt::k_default));
  }

  exprt raise("struct", type);
  raise.copy_to_operands(arg);
  return raise;
}

/// Whether `node` is the call `name(...)`.
static bool calls_name(const nlohmann::json &node, const char *name)
{
  return node.is_object() && node.value("_type", "") == "Call" &&
         node.contains("func") && node["func"].is_object() &&
         node["func"].value("id", "") == name;
}

/// Marks each str(type(x)) in a raised expression: its text is only a message.
static void mark_type_messages(nlohmann::json &node)
{
  if (!node.is_structured())
    return;
  if (
    calls_name(node, "str") && node.contains("args") &&
    node["args"].size() == 1 && calls_name(node["args"][0], "type"))
    node["esbmc_raise_message"] = true;
  for (auto &child : node)
    mark_type_messages(child);
}

// Whether @p exc, a Raise's exception, is a bare `raise` or, with @p var not
// empty, the name @p var.
static bool raises_var(const nlohmann::json &exc, const std::string &var)
{
  return exc.is_null() ||
         (!var.empty() && exc.is_object() && exc.value("_type", "") == "Name" &&
          exc.value("id", "") == var);
}

// A bare `raise`, or a `raise var` when @p var is not empty, in @p node run by
// the same frame (a nested function is not searched).
static bool reraises(const nlohmann::json &node, const std::string &var = "")
{
  if (node.is_array())
    return std::any_of(node.begin(), node.end(), [&](const auto &item) {
      return reraises(item, var);
    });
  if (!node.is_object())
    return false;
  const std::string type = node.value("_type", "");
  if (type == "FunctionDef" || type == "AsyncFunctionDef" || type == "Lambda")
    return false;
  if (type == "Raise" && node.contains("exc") && raises_var(node["exc"], var))
    return true;
  for (const auto &item : node.items())
    if (reraises(item.value(), var))
      return true;
  return false;
}

/// Whether @p node rebinds @p name: stores to it, deletes it, or binds it in
/// an `except ... as`.
static bool rebinds(const nlohmann::json &node, const std::string &name)
{
  if (
    node.is_object() &&
    ((node.value("_type", "") == "Name" && node.value("id", "") == name &&
      node.contains("ctx") && node["ctx"].value("_type", "") != "Load") ||
     (node.value("_type", "") == "ExceptHandler" && node.contains("name") &&
      node["name"].is_string() && node["name"] == name)))
    return true;
  if (node.is_structured())
    for (const auto &child : node)
      if (rebinds(child, name))
        return true;
  return false;
}

/// The variable a handler binds the caught exception to, when its body never
/// rebinds it, so a `raise` of it re-raises what the handler is handling
/// (#10242); "" otherwise.
static std::string reraisable_var(const nlohmann::json &handler)
{
  if (!handler.contains("name") || !handler["name"].is_string())
    return "";
  const std::string name = handler["name"];
  return rebinds(handler["body"], name) ? "" : name;
}

/// Whether @p node reads the class of @p name: `type(name)` or
/// `name.__class__`.
static bool reads_class_of(const nlohmann::json &node, const std::string &name)
{
  if (!node.is_structured())
    return false;
  const auto is_name = [&](const nlohmann::json &n) {
    return n.is_object() && n.value("_type", "") == "Name" &&
           n.value("id", "") == name;
  };
  if (
    (calls_name(node, "type") && node["args"].size() == 1 &&
     is_name(node["args"][0])) ||
    (node.is_object() && node.value("_type", "") == "Attribute" &&
     node.value("attr", "") == "__class__" && is_name(node["value"])))
    return true;
  return std::any_of(node.begin(), node.end(), [&](const auto &child) {
    return reads_class_of(child, name);
  });
}

static std::string class_of_tag(const irep_idt &id)
{
  const std::string &tag = id.as_string();
  return tag.starts_with("tag-") ? tag.substr(4) : tag;
}

/// The length of the longest chain of bases from class @p cls up to class
/// @p base, or -1 when @p cls does not derive from @p base. A class that
/// shadows its base's name lists itself as a base, so the walk is bounded.
static int derivation_depth(
  const contextt &context,
  const std::string &cls,
  const std::string &base,
  int bound = 64)
{
  if (cls == base)
    return 0;
  const symbolt *symbol = context.find_symbol("tag-" + cls);
  if (!symbol || bound == 0)
    return -1;
  int depth = -1;
  for (const irept &b : symbol->get_type().find("bases").get_sub())
  {
    const int above =
      derivation_depth(context, class_of_tag(b.id()), base, bound - 1);
    if (above >= 0)
      depth = std::max(depth, above + 1);
  }
  return depth;
}

code_blockt python_exception_handler::save_handled_exception(
  const nlohmann::json &element,
  std::vector<handled_exceptiont> &handled_stack)
{
  const std::string var = reraisable_var(element);
  if (!reraises(element["body"], var))
    return code_blockt();
  handled_exceptiont handled;
  handled.function = converter_.current_function_name();
  handled.var = var;
  const code_blockt saves =
    save_exception_state(converter_.get_location_from_decl(element), handled);
  handled_stack.push_back(std::move(handled));
  return saves;
}

code_blockt python_exception_handler::save_exception_state(
  const locationt &location,
  handled_exceptiont &handled)
{
  contextt &context = converter_.symbol_table();
  create_exception_state_symbols(context);
  code_blockt saves;
  for (const char *id :
       {exception_globals::typeid_id,
        exception_globals::value_id,
        exception_globals::site_id})
  {
    const symbolt &global = *context.find_symbol(id);
    symbolt saved = converter_.create_return_temp_variable(
      global.get_type(), location, "handled_exception");
    const symbolt *added = context.move_symbol_to_context(saved);
    exprt copy = build_symbol(*added);
    code_declt decl(copy);
    decl.location() = location;
    saves.copy_to_operands(converter_.convert_expression_to_code(decl));
    code_assignt assign(copy, build_symbol(global));
    assign.location() = location;
    saves.copy_to_operands(assign);
    handled.saved.push_back(copy);
  }
  return saves;
}

code_blockt python_exception_handler::save_caught_exception(
  const nlohmann::json &element,
  const symbolt *var,
  const std::string &cls,
  std::vector<caught_exceptiont> &caught_stack)
{
  const std::string name = reraisable_var(element);
  if (!var || name.empty() || !reads_class_of(element["body"], name))
    return code_blockt();
  caught_exceptiont caught{
    converter_.current_function_name(),
    var->id,
    cls,
    derived_classes(cls),
    nil_exprt()};
  if (caught.derived.empty())
    return code_blockt();

  // The class value id of the first class, the deepest tested first, that
  // the exception in flight is an instance of.
  contextt &context = converter_.symbol_table();
  create_exception_state_symbols(context);
  expr2tc thrown;
  migrate_expr(
    build_symbol(*context.find_symbol(exception_globals::value_id)), thrown);
  exprt class_id = converter_.class_value(cls).op0();
  for (const std::string &derived : caught.derived)
  {
    expr2tc type;
    migrate_expr(build_symbol(*context.find_symbol("tag-" + derived)), type);
    class_id = if_exprt(
      migrate_expr_back(isinstance2tc(thrown, type)),
      converter_.class_value(derived).op0(),
      class_id);
  }

  const locationt location = converter_.get_location_from_decl(element);
  symbolt saved = converter_.create_return_temp_variable(
    class_id.type(), location, "caught_class");
  caught.class_id = build_symbol(*context.move_symbol_to_context(saved));
  code_blockt saves;
  code_declt decl(caught.class_id);
  decl.location() = location;
  saves.copy_to_operands(converter_.convert_expression_to_code(decl));
  code_assignt assign(caught.class_id, class_id);
  assign.location() = location;
  saves.copy_to_operands(assign);
  caught_stack.push_back(std::move(caught));
  return saves;
}

const python_exception_handler::caught_exceptiont *
python_exception_handler::caught_by(const exprt &operand) const
{
  if (!operand.is_symbol())
    return nullptr;
  for (auto it = caught_.rbegin(); it != caught_.rend(); ++it)
    if (
      it->var == operand.identifier() &&
      it->function == converter_.current_function_name())
      return &*it;
  return nullptr;
}

std::vector<std::string>
python_exception_handler::derived_classes(const std::string &cls) const
{
  const contextt &context = converter_.symbol_table();
  std::vector<std::pair<int, std::string>> derived;
  context.foreach_operand_in_order([&](const symbolt &symbol) {
    if (
      !symbol.is_type || !symbol.get_type().is_struct() ||
      !symbol.id.as_string().starts_with("tag-"))
      return;
    const std::string name = class_of_tag(symbol.id);
    const int depth = derivation_depth(context, name, cls);
    if (depth > 0)
      derived.emplace_back(depth, name);
  });
  std::stable_sort(
    derived.begin(), derived.end(), [](const auto &a, const auto &b) {
      return a.first < b.first;
    });
  std::vector<std::string> names;
  for (const auto &[depth, name] : derived)
    names.push_back(name);
  return names;
}

exprt python_exception_handler::caught_class(const exprt &operand) const
{
  const caught_exceptiont *caught = caught_by(operand);
  if (!caught)
    return nil_exprt();
  exprt value("struct", type_handler::class_value_type());
  value.copy_to_operands(caught->class_id);
  return value;
}

bool python_exception_handler::is_caught_class(const exprt &value) const
{
  return type_handler::is_class_value_type(value.type()) &&
         value.operands().size() == 1 &&
         std::any_of(caught_.begin(), caught_.end(), [&](const auto &caught) {
           return caught.class_id == value.op0();
         });
}

exprt python_exception_handler::caught_class_text(
  const exprt &operand,
  const std::function<std::string(const std::string &)> &text) const
{
  const caught_exceptiont *caught = caught_by(operand);
  if (!caught)
    return nil_exprt();
  const auto leaf = [&](const std::string &cls) {
    return converter_.get_string_handler().get_array_base_address(
      converter_.get_string_builder().build_string_literal(text(cls)));
  };
  exprt chosen = leaf(caught->cls);
  for (const std::string &derived : caught->derived)
    chosen = if_exprt(
      equality_exprt(caught->class_id, converter_.class_value(derived).op0()),
      leaf(derived),
      chosen);
  return chosen;
}

const python_exception_handler::handled_exceptiont *
python_exception_handler::handled_by(const nlohmann::json &exc) const
{
  if (exc.is_null())
    return handled_.empty() ? nullptr : &handled_.back();
  for (auto it = handled_.rbegin(); it != handled_.rend(); ++it)
    if (!it->var.empty() && raises_var(exc, it->var))
      return &*it;
  return nullptr;
}

bool python_exception_handler::reraises_handled(const nlohmann::json &exc) const
{
  const handled_exceptiont *handled = handled_by(exc);
  return exc.is_null() ||
         (handled && handled->function == converter_.current_function_name());
}

void python_exception_handler::restore_handled_exception(
  const nlohmann::json &exc,
  const locationt &location,
  codet &block) const
{
  const handled_exceptiont *handled = handled_by(exc);
  if (!handled || handled->function != converter_.current_function_name())
    return;
  const char *globals[] = {
    exception_globals::typeid_id,
    exception_globals::value_id,
    exception_globals::site_id};
  for (std::size_t i = 0; i < handled->saved.size(); ++i)
  {
    code_assignt restore(
      build_symbol(*converter_.symbol_table().find_symbol(globals[i])),
      handled->saved[i]);
    restore.location() = location;
    block.copy_to_operands(restore);
  }
}

void python_exception_handler::get_raise_statement(
  const nlohmann::json &element,
  codet &block)
{
  locationt location = converter_.get_location_from_decl(element);

  // Bare 'raise' (Raise.exc is null) re-raises the active exception, and so
  // does `raise e` of a handler's variable e (#10242): e holds a copy cast to
  // the handler's type, which would lose the caught type. Lower it to a
  // cpp-throw with no operand and an empty exception_list; remove_exceptions
  // re-raises from the global exception state (#5075), which is first
  // restored to what the handler is handling.
  if (reraises_handled(element["exc"]))
  {
    restore_handled_exception(element["exc"], location, block);

    side_effect_exprt side("cpp-throw", empty_typet());
    side.location() = location;

    codet code_expr("expression");
    code_expr.operands().push_back(side);
    block.move_to_operands(code_expr);
    return;
  }

  const std::string exc_name = raised_class_name(element["exc"], element);
  nlohmann::json exc = element["exc"];
  mark_type_messages(exc);

  typet type;
  exprt raise;
  if (raises_instance_variable(element["exc"], exc_name))
  {
    raise = converter_.get_expr(exc);
    // A class instance is held by pointer; except clauses match the class.
    if (raise.type().is_pointer())
      raise = build_dereference(raise, raise.type().subtype());
    type = raise.type();
  }
  else if (type_utils::is_python_exceptions(exc_name))
  {
    type = type_handler_.get_typet(exc_name);
    raise = build_builtin_exception(exc, type);
  }
  else
  {
    type = type_handler_.get_typet(exc_name);
    // For custom exceptions:
    // DECL MyException return_value;
    // FUNCTION_CALL:  MyException(&return_value, &"message");
    // Throw MyException return_value;
    raise = converter_.get_expr(exc);

    // get_function_call() returns the `_init_undefined` sentinel when the
    // raised class (and its bases) define no __init__. Constructors emit
    // this so var-assign can lower `x = MyClass()` to a bare declaration;
    // the raise path has no such shortcut, so synthesize a zero-initialised
    // instance of the class instead. Without this, the sentinel propagates
    // into the cpp-throw operand and migrate aborts with "_init_undefined
    // ... migrate expr failed". Covers user exception hierarchies whose
    // subclasses inherit __init__ from `Exception`.
    if (raise.id() == "_init_undefined")
    {
      if (type.is_empty())
        type = any_type();
      // type_handler_.get_typet returns a symbol_typet referring to the
      // class's tag; gen_zero has no symbol-id branch and would yield a nil
      // expression, which propagates into the cpp-throw operand and makes
      // symex treat the throw as a bare re-throw. Resolve the symbol to the
      // underlying struct before zero-initialising.
      typet resolved = type;
      if (resolved.id() == "symbol")
        resolved = converter_.name_space().follow(type);
      raise = gen_zero(resolved);
      raise.type() = type;
    }
    else if (raise.is_code() && raise.get("statement") == "function_call")
    {
      code_function_callt call =
        to_code_function_call(converter_.convert_expression_to_code(raise));
      // V.3: build the expression-context call in IREP2, back-migrating once.
      expr2tc fn2;
      migrate_expr(call.function(), fn2);
      std::vector<expr2tc> args2;
      args2.reserve(call.arguments().size());
      for (const exprt &a : call.arguments())
      {
        expr2tc a2;
        migrate_expr(a, a2);
        args2.push_back(std::move(a2));
      }
      exprt tmp = migrate_expr_back(
        side_effect_function_call2tc(migrate_type(type), fn2, args2));
      tmp.location() = location;
      raise = tmp;
    }
    else if (
      raise.id() == "sideeffect" && raise.get("statement") == "cpp-throw")
    {
      // A no-argument exception constructor whose class inherits __init__
      // (e.g. `raise E()` where `class E(Exception): pass`) lowers to a bare
      // cpp-throw side-effect rather than a constructed instance. Wrapping it
      // in the cpp-throw built below would nest two throws and hand value_set
      // a non-struct operand, aborting in make_member. Synthesize a
      // zero-initialised instance instead, as the _init_undefined path does
      // for classes with no __init__ at all. (A constructor with arguments or
      // a custom __init__ yields a proper instance and keeps the paths above.)
      if (type.is_empty())
        type = any_type();
      typet resolved = type;
      if (resolved.id() == "symbol")
        resolved = converter_.name_space().follow(type);
      raise = gen_zero(resolved);
      raise.type() = type;
    }
    else
    {
      if (type.is_empty())
        type = any_type();
      if (raise.type() != type)
        raise = build_typecast(raise, type);
    }
  }

  side_effect_exprt side("cpp-throw", type);
  side.location() = location;
  side.move_to_operands(raise);

  codet code_expr("expression");
  code_expr.operands().push_back(side);
  block.move_to_operands(code_expr);
}

std::string python_exception_handler::raised_class_name(
  const nlohmann::json &exc,
  const nlohmann::json &use) const
{
  const nlohmann::json &target = exc.contains("func") ? exc["func"] : exc;
  if (target.contains("id"))
    return target["id"].get<std::string>();
  if (target.is_string())
    return target.get<std::string>();
  return module_class_name(target, use);
}

// A name bound to another type, say by an earlier handler for another class,
// or already redirected by a retype, gets a fresh symbol of this handler's
// type, which the name reads until the handler ends (#12703).
symbolt *python_exception_handler::bind_handler_target(
  const nlohmann::json &element,
  const typet &exception_type)
{
  std::string name;
  symbol_id sid = converter_.create_symbol_id();
  locationt location = converter_.get_location_from_decl(element);
  std::string module_name = location.get_file().as_string();

  // Check if the exception handler binds the exception to a variable
  if (!element["name"].is_null())
    name = element["name"].get<std::string>();
  else
    name = "__anon_exc_var_" + location.get_line().as_string();

  sid.set_object(name);

  const symbolt *bound = converter_.symbol_table().find_symbol(sid.to_string());
  if (
    bound &&
    (bound->get_type() != exception_type || converter_.is_retyped(bound->id)))
  {
    // The handler declares the symbol itself.
    code_blockt unused;
    return converter_.mint_retyped_symbol(
      *bound, sid.to_string(), exception_type, location, sid, unused);
  }

  symbolt symbol = converter_.create_symbol(
    module_name,
    converter_.current_function_name(),
    sid.to_string(),
    location,
    exception_type);
  symbol.name = name;
  symbol.lvalue = true;
  symbol.is_extern = false;
  // Exception-bind variables (`except E as v:`) are function-local in
  // Python semantics; keeping file_local=true matches the convention
  // used by other Python frontend temp symbols and prevents rw_set's
  // race-eligible-Python-symbol filter from picking them up.
  symbol.file_local = true;
  return converter_.symbol_table().move_symbol_to_context(symbol);
}

// Emit a single catch block for `type_node` (an exception-type Name node, or
// null for a bare `except:`), running the handler body. Appends it to `block`.
void python_exception_handler::emit_catch_block(
  const nlohmann::json &element,
  const nlohmann::json &type_node,
  codet &block)
{
  symbolt *exception_symbol = nullptr;
  typet exception_type;
  std::string class_name;
  const restore_on_exit<decltype(converter_.retype_aliases_)> alias_scope(
    converter_.retype_aliases_, converter_.retype_aliases_);

  // Create exception variable symbol before processing body
  if (!type_node.is_null())
  {
    // numpy.linalg.LinAlgError is two attributes deep, past what
    // module_class_name reads.
    const bool linalg_error = type_node.value("attr", "") == "LinAlgError" &&
                              type_node["value"].value("attr", "") == "linalg";
    class_name = type_node.contains("id") ? type_node["id"].get<std::string>()
                 : linalg_error ? "LinAlgError"
                                : module_class_name(type_node, element);
    if (class_name.empty())
      throw std::runtime_error(
        "except with a dotted/attribute exception type is not supported");

    exception_type = type_handler_.get_typet(class_name);
    exception_symbol = bind_handler_target(element, exception_type);
  }

  decltype(handled_) inner = handled_;
  const code_blockt saves = save_handled_exception(element, inner);
  decltype(caught_) caught = caught_;
  const code_blockt caught_saves =
    save_caught_exception(element, exception_symbol, class_name, caught);

  // Process exception handler body (symbol now exists)
  exprt catch_block;
  {
    const restore_on_exit<decltype(handled_)> scope(handled_, std::move(inner));
    const restore_on_exit<decltype(caught_)> caught_scope(
      caught_, std::move(caught));
    catch_block = converter_.get_block(element["body"]);
  }
  codet::operandst &ops = catch_block.operands();
  ops.insert(ops.begin(), saves.operands().begin(), saves.operands().end());
  ops.insert(
    ops.begin(),
    caught_saves.operands().begin(),
    caught_saves.operands().end());
  if (refuse_handlers_)
  {
    code_blockt refusal;
    code_blockt *const saved = converter_.current_block;
    converter_.current_block = &refusal;
    converter_.end_path_as_unsupported(
      "an except handler of a try that rebinds a number to a list is not "
      "supported",
      converter_.get_location_from_decl(element));
    converter_.current_block = saved;
    ops.insert(
      ops.begin(), refusal.operands().begin(), refusal.operands().end());
  }

  // Add type and declaration if exception variable was created
  if (exception_symbol != nullptr)
  {
    catch_block.type() = exception_type;
    exprt sym = build_symbol(*exception_symbol);
    code_declt decl(sym);
    exprt decl_code = converter_.convert_expression_to_code(decl);
    decl_code.location() = exception_symbol->location;

    codet::operandst &ops = catch_block.operands();
    ops.insert(ops.begin(), decl_code);
  }
  else
  {
    // Bare 'except:' (no exception type) catches everything.
    // Mark the catch block type as ellipsis so that adjust_catch
    // produces the "ellipsis" exception_id, which remove_exceptions lowers
    // as a catch-all handler.
    catch_block.type().set("ellipsis", true);
  }

  // Flip blocker #2 (docs/roadmap/irep2-migration.md, "Flip-probe census"):
  // derive the per-handler exception id at construction, exactly as
  // clang_cpp_adjust::adjust_catch does from this same block type. That pass
  // still runs today and overwrites the attribute with the identical value (its
  // convert_exception_id front() is the bare class name for a class tag,
  // "ellipsis" for the catch-all, and the type id for the degenerate
  // non-throwable shapes — modulo legacy's `_ptr` recursion on array/pointer
  // catch types, whose synthetic ids never name a throwable Python class either
  // way), so the pipeline stays byte-identical — but migration reads this
  // attribute (migrate.cpp, source-form cpp-catch), and once the flip removes
  // the legacy hop, an unset attribute migrates as an empty id that matches no
  // throw.
  {
    const typet &ct = catch_block.type();
    std::string exc_id;
    if (ct.id() == "symbol")
    {
      const std::string tid = ct.identifier().as_string();
      exc_id = tid.rfind("tag-", 0) == 0 ? tid.substr(4) : tid;
    }
    else if (ct.ellipsis())
      exc_id = "ellipsis";
    else if (ct.id() == "struct")
    {
      // A resolved class type, as `except KeyboardInterrupt:` produces once
      // the builtin exception tag is completed. Recover the class name from
      // the tag: the `ct.id()` fallback below yields the literal "struct",
      // which matches no throw id.
      const std::string name = ct.get("name").as_string();
      exc_id = !name.empty()
                 ? (name.rfind("tag-", 0) == 0 ? name.substr(4) : name)
                 : ct.get("tag").as_string();
      if (exc_id.empty())
        exc_id = ct.id().as_string();
    }
    else
      exc_id = ct.id().as_string();
    catch_block.set("exception_id", exc_id);
  }

  block.move_to_operands(catch_block);
}

void python_exception_handler::get_except_handler_statement(
  const nlohmann::json &element,
  codet &block)
{
  const nlohmann::json &type_node = element["type"];

  // `except (A, B, ...):` lists several exception types as a tuple and catches
  // any of them. Model it as one catch block per type, each running the same
  // body (mirroring `except A: <body>` followed by `except B: <body>`).
  if (
    !type_node.is_null() && type_node.contains("_type") &&
    type_node["_type"] == "Tuple")
  {
    for (const auto &elt : type_node["elts"])
      emit_catch_block(element, elt, block);
    return;
  }

  emit_catch_block(element, type_node, block);
}

// ---------------------------------------------------------------------------
// Assertion helpers
// ---------------------------------------------------------------------------

void python_exception_handler::handle_list_assertion(
  const nlohmann::json &element,
  const exprt &test,
  code_blockt &block,
  const std::function<void(code_assertt &)> &attach_assert_message)
{
  locationt location = converter_.get_location_from_decl(element);

  // Materialise function call if needed
  exprt list_expr = test;
  if (test.is_function_call())
  {
    symbolt &list_temp = converter_.create_tmp_symbol(
      element, "$list_assert_temp$", test.type(), exprt());
    code_declt list_decl(build_symbol(list_temp));
    list_decl.location() = location;
    block.move_to_operands(list_decl);

    code_function_callt &func_call =
      static_cast<code_function_callt &>(const_cast<exprt &>(test));
    func_call.lhs() = build_symbol(list_temp);
    block.move_to_operands(func_call);

    list_expr = build_symbol(list_temp);
  }

  // Get list size via __ESBMC_list_size
  const symbolt *size_sym =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_size");
  if (!size_sym)
    throw std::runtime_error("__ESBMC_list_size function not found");

  symbolt &size_result = converter_.create_tmp_symbol(
    element, "$list_size_result$", size_type(), gen_zero(size_type()));
  code_declt size_decl(build_symbol(size_result));
  size_decl.location() = location;
  block.move_to_operands(size_decl);

  code_function_callt size_func_call;
  size_func_call.function() = build_symbol(*size_sym);
  if (list_expr.type().is_pointer())
    size_func_call.arguments().push_back(list_expr);
  else
    size_func_call.arguments().push_back(build_address_of(list_expr));
  size_func_call.lhs() = build_symbol(size_result);
  size_func_call.type() = size_type();
  size_func_call.location() = location;
  block.move_to_operands(size_func_call);

  // Assert size > 0 (size_result and the 0 literal are both size_type).
  exprt assertion =
    build_greater_than(build_symbol(size_result), gen_zero(size_type()));

  code_assertt assert_code;
  assert_code.assertion() = assertion;
  assert_code.location() = location;
  attach_assert_message(assert_code);
  block.move_to_operands(assert_code);
}

void python_exception_handler::handle_function_call_assertion(
  const nlohmann::json &element,
  const exprt &func_call_expr,
  bool is_negated,
  code_blockt &block,
  const std::function<void(code_assertt &)> &attach_assert_message)
{
  locationt location = converter_.get_location_from_decl(element);
  const typet &return_type = func_call_expr.type();

  if (type_utils::is_none_type(return_type) || return_type.id() == "empty")
  {
    // Function returns None: execute call and assert False
    exprt func_call_copy = func_call_expr;
    codet code_stmt = converter_.convert_expression_to_code(func_call_copy);
    block.move_to_operands(code_stmt);

    code_assertt assert_code;
    // V.3: build the always-fail assert condition in IREP2.
    assert_code.assertion() = migrate_expr_back(gen_false_expr());
    assert_code.location() = location;
    assert_code.location().comment("Assertion on None-returning function");
    attach_assert_message(assert_code);
    block.move_to_operands(assert_code);
    return;
  }

  symbolt temp_symbol = create_assert_temp_variable(location);
  converter_.symbol_table().add(temp_symbol);
  exprt temp_var_expr = build_symbol(temp_symbol);

  code_function_callt function_call =
    create_function_call_statement(func_call_expr, temp_var_expr, location);
  block.move_to_operands(function_call);

  exprt assertion_expr;
  if (is_negated)
  {
    // V.3: build `not <result>` in IREP2 (the temp is bool-typed).
    expr2tc tv2;
    migrate_expr(temp_var_expr, tv2);
    assertion_expr = migrate_expr_back(not2tc(tv2));
  }
  else
  {
    // V.3: build `(int)<temp> == 1` in IREP2 via the build_equal helper (the
    // temp is a synthetic bool; both operands are signedbv 32), mirroring the
    // is_negated `not` branch above.
    exprt cast_expr = build_typecast(temp_var_expr, signedbv_typet(32));
    exprt one_expr = constant_exprt("1", signedbv_typet(32));
    assertion_expr = build_equal(cast_expr, one_expr);
  }

  code_assertt assert_code;
  assert_code.assertion() = assertion_expr;
  assert_code.location() = location;
  attach_assert_message(assert_code);
  block.move_to_operands(assert_code);
}

// ---------------------------------------------------------------------------
// Expression helper
// ---------------------------------------------------------------------------

exprt python_exception_handler::gen_exception_raise(
  const std::string &exc,
  const std::string &message) const
{
  return python_exception_utils::make_exception_raise(
    type_handler_, exc, message, nullptr);
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

symbolt python_exception_handler::create_assert_temp_variable(
  const locationt &location) const
{
  symbol_id temp_sid = converter_.create_symbol_id();
  temp_sid.set_object("__assert_temp");
  const std::string temp_sid_str = temp_sid.to_string();

  symbolt temp_symbol;
  temp_symbol.id = temp_sid_str;
  temp_symbol.name = temp_sid_str;
  temp_symbol.set_type(get_bool_type());
  temp_symbol.lvalue = true;
  temp_symbol.static_lifetime = false;
  temp_symbol.location = location;
  return temp_symbol;
}

code_function_callt python_exception_handler::create_function_call_statement(
  const exprt &func_call_expr,
  const exprt &lhs_var,
  const locationt &location)
{
  code_function_callt function_call;
  function_call.lhs() = lhs_var;
  function_call.function() = func_call_expr.operands()[1];

  const exprt &args_operand = func_call_expr.operands()[2];
  code_function_callt::argumentst arguments;
  for (const auto &arg : args_operand.operands())
    arguments.push_back(arg);

  function_call.arguments() = arguments;
  function_call.location() = location;
  return function_call;
}
