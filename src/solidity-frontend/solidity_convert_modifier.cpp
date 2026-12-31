/// \file solidity_convert_modifier.cpp
/// \brief Function and modifier definition conversion for the Solidity
/// frontend.
///
/// Converts Solidity function definitions, modifier definitions, and fallback/
/// receive functions from the solc JSON AST into ESBMC's symbol table and code
/// representation. Handles parameter lists, return parameters, visibility,
/// mutability, this-pointer injection, and modifier invocation inlining.

#include <solidity-frontend/solidity_convert.h>
#include <util/lang/c_typecast.h>
#include <util/arith/arith_tools.h>
#include <util/arith/bitvector.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <util/base/i2string.h>
#include <util/arith/mp_arith.h>
#include <util/irep/std_expr.h>
#include <util/message/message.h>
#include <fstream>

bool solidity_convertert::get_function_definition(
  const nlohmann::json &ast_node)
{
  // For Solidity rule function-definition:
  // Order matters! do not change!
  // 1. Check fd.isImplicit() --- skipped since it's not applicable to Solidity
  // 2. Check fd.isDefined() and fd.isThisDeclarationADefinition()

  // Check intrinsic functions
  if (check_intrinsic_function(ast_node))
    return false;

  const nlohmann::json *old_functionDecl = current_functionDecl;
  const std::string old_functionName = current_functionName;

  current_functionDecl = &ast_node;

  bool is_ctor = (*current_functionDecl)["name"].get<std::string>() == "" &&
                 (*current_functionDecl).contains("kind") &&
                 (*current_functionDecl)["kind"] == "constructor";

  bool is_receive_fallback =
    (*current_functionDecl)["name"].get<std::string>() == "" &&
    (*current_functionDecl).contains("kind") &&
    ((*current_functionDecl)["kind"] == "receive" ||
     (*current_functionDecl)["kind"] == "fallback");

  std::string c_name;
  get_current_contract_name(ast_node, c_name);

  if (is_ctor)
    // for construcotr
    current_functionName = c_name;
  else if (is_receive_fallback)
    current_functionName = (*current_functionDecl)["kind"].get<std::string>();
  else
    current_functionName = (*current_functionDecl)["name"].get<std::string>();
  assert(!current_functionName.empty());

  // 4. Return type
  code_typet type;
  if (is_ctor)
  {
    typet tmp_rtn_type("constructor");
    type.return_type() = tmp_rtn_type;
    type.member_name(prefix + c_name);
    type.set("#inlined", true);
  }
  else if (ast_node.contains("returnParameters"))
  {
    if (get_type_description(ast_node["returnParameters"], type.return_type()))
      return true;
    //? set member name?
  }
  else
  {
    type.return_type() = empty_typet();
    type.return_type().set("cpp_type", "void");
    type.member_name(prefix + c_name);
  }

  // special handling for tuple:
  // construct a tuple type and a tuple instance
  if (
    get_sol_type(type.return_type()) == SolidityGrammar::SolType::TUPLE_RETURNS)
  {
    exprt dump;
    if (get_tuple_definition(*current_functionDecl))
      return true;
    if (get_tuple_instance(*current_functionDecl, dump))
      return true;
    type.return_type().set("#sol_tuple_id", dump.identifier().as_string());
  }

  // 5. Check fd.isVariadic(), fd.isInlined()
  //  Skipped since Solidity does not support variadic (optional args) or inline
  //  function. Actually "inline" doesn not make sense in Solidity

  // 6. Populate "locationt location_begin"
  locationt location_begin;
  get_location_from_node(ast_node, location_begin);

  // 7. Populate "std::string id, name"
  std::string name;
  std::string id;
  get_function_definition_name(ast_node, name, id);
  assert(!name.empty());
  log_debug(
    "solidity",
    "@@@ Parsing function {} in contract {}",
    id.c_str(),
    current_baseContractName);

  if (context.find_symbol(id) != nullptr)
  {
    current_functionDecl = old_functionDecl;
    current_functionName = old_functionName;
    log_debug(
      "solidity",
      "@@@ Already parsed function {} in contract {}",
      id.c_str(),
      current_baseContractName);
    return false;
  }

  // 8. populate "std::string debug_modulename"
  std::string debug_modulename =
    get_modulename_from_path(location_begin.file().as_string());

  // 9. Populate "symbol.static_lifetime", "symbol.is_extern" and
  // "symbol.file_local"
  symbolt symbol;
  get_default_symbol(symbol, debug_modulename, type, name, id, location_begin);

  symbol.lvalue = true;
  symbol.is_extern =
    false; // TODO: hard coded for now, may need to change later
  symbol.file_local = true;

  // 10. Add symbol into the context
  symbolt &added_symbol = *move_symbol_to_context(symbol);
  // 11. Convert parameters, if no parameter, assume ellipis
  //  - Convert params before body as they may get referred by the statement in
  //  the body

  // 11.1 add this pointer as the first param
  bool is_event_err_lib =
    ast_node.contains("nodeType") &&
    (ast_node["nodeType"] == "EventDefinition" ||
     ast_node["nodeType"] == "ErrorDefinition" ||
     SolidityGrammar::is_sol_library_function(ast_node["id"].get<int>()));
  bool is_free_function = ast_node.contains("kind") &&
                          ast_node["kind"].get<std::string>() == "freeFunction";
  if (!is_event_err_lib && !is_free_function)
    get_function_this_pointer_param(
      c_name, id, debug_modulename, location_begin, type);

  // 11.2 parse other params
  SolidityGrammar::ParameterListT params =
    SolidityGrammar::get_parameter_list_t(ast_node["parameters"]);
  if (params != SolidityGrammar::ParameterListT::EMPTY)
  {
    // convert parameters if the function has them
    // update the typet, since typet contains parameter annotations
    for (const auto &decl : ast_node["parameters"]["parameters"].items())
    {
      log_debug(
        "solidity",
        "  @@@ parsing function {}'s parameters",
        current_functionName);
      const nlohmann::json &func_param_decl = decl.value();

      code_typet::argumentt param;
      if (get_function_params(func_param_decl, c_name, param))
        return true;

      type.arguments().push_back(param);
    }
  }

  added_symbol.set_type(migrate_type(type));

  // 12. Convert body and embed the body into the same symbol
  // skip for 'unimplemented' functions which has no body,
  // e.g. asbstract/interface, the symbol value would be left as unset

  exprt body_exprt = code_blockt();
  if (
    ast_node.contains("body") ||
    (ast_node.contains("implemented") && ast_node["implemented"] == true))
  {
    log_debug(
      "solidity", "\t parsing function {}'s body", current_functionName);
    bool add_reentry = is_reentry_check && !is_event_err_lib && !is_ctor;

    code_blockt copy_out;
    code_blockt copy_in;
    if (
      (is_event_err_lib || is_free_function) &&
      get_storage_param_copies(ast_node, c_name, name, copy_out, copy_in))
      return true;

    if (has_modifier_invocation(ast_node))
    {
      if (
        get_func_modifier(
          ast_node,
          c_name,
          name,
          type,
          add_reentry,
          copy_out,
          copy_in,
          body_exprt))
        return true;
    }
    else
    {
      if (get_function_body(ast_node, type, add_reentry, body_exprt))
        return true;
      add_exit_code(body_exprt, copy_out);
    }
  }

  added_symbol.set_value(body_exprt);

  // 13. Restore current_functionDecl
  log_debug("solidity", "@@@ Finish parsing function {}", current_functionName);
  current_functionDecl =
    old_functionDecl; // for __ESBMC_assume, old_functionDecl == null
  current_functionName = old_functionName;
  return false;
}

// A library function gets a copy of each storage parameter. copy_out stores the
// copies in global $out bridges, from which the call site updates the caller's
// state variable (solidity_convert_expr.cpp); copy_in reads the bridges back.
bool solidity_convertert::get_storage_param_copies(
  const nlohmann::json &ast_node,
  const std::string &c_name,
  const std::string &f_name,
  code_blockt &copy_out,
  code_blockt &copy_in)
{
  if (
    !ast_node.contains("parameters") ||
    !ast_node["parameters"].contains("parameters"))
    return false;

  for (const auto &p : ast_node["parameters"]["parameters"])
  {
    if (p.value("storageLocation", "") != "storage")
      continue;

    const std::string p_name = p["name"].get<std::string>();
    const std::string p_sym_id =
      get_library_param_id(c_name, f_name, p_name, p["id"].get<int>());
    const symbolt *param_sym = context.find_symbol(p_sym_id);
    if (!param_sym)
    {
      log_error("storage-ref bridge: param symbol {} not found", p_sym_id);
      return true;
    }

    const std::string out_id = p_sym_id + "$out";
    if (context.find_symbol(out_id) == nullptr)
    {
      symbolt out_sym;
      get_default_symbol(
        out_sym,
        get_modulename_from_path(absolute_path),
        param_sym->get_type(),
        p_name + "$out",
        out_id,
        param_sym->location);
      out_sym.static_lifetime = true;
      out_sym.lvalue = true;
      out_sym.set_value(
        gen_zero(get_complete_type(param_sym->get_type(), ns), true));
      move_symbol_to_context(out_sym);
    }

    const exprt param = symbol_expr(*param_sym);
    const exprt out = symbol_expr(*context.find_symbol(out_id));
    copy_out.copy_to_operands(code_assignt(out, param));
    copy_in.copy_to_operands(code_assignt(param, out));
  }
  return false;
}

// Run exit_code before each return, once its value is known
void solidity_convertert::add_code_before_returns(
  exprt &code,
  const code_blockt &exit_code)
{
  if (!code.is_code())
    return;
  if (code.statement() != "return")
  {
    for (exprt &op : code.operands())
      add_code_before_returns(op, exit_code);
    return;
  }

  code_blockt block;
  code_returnt &ret = to_code_return(to_code(code));
  if (ret.has_return_value() && has_side_effect(ret.return_value()))
  {
    ret.return_value() = make_aux_var(ret.return_value(), ret.location());
    flush_expr_blocks(block);
  }
  block.copy_to_operands(exit_code, ret);
  code = std::move(block);
}

// Run exit_code whenever a function with this body is left
void solidity_convertert::add_exit_code(
  exprt &body,
  const code_blockt &exit_code)
{
  if (exit_code.operands().empty())
    return;
  add_code_before_returns(body, exit_code);
  body.copy_to_operands(exit_code);
}

// Append the statements queued by the expressions converted so far
void solidity_convertert::flush_expr_blocks(code_blockt &block)
{
  for (code_blockt *queued : {&expr_frontBlockDecl, &expr_backBlockDecl})
  {
    for (exprt &op : queued->operands())
    {
      convert_expression_to_code(op);
      block.copy_to_operands(op);
    }
    queued->clear();
  }
}

// Convert the body of a function. A return parameter is a local variable that
// starts at its default value and is returned when the end is reached.
bool solidity_convertert::get_function_body(
  const nlohmann::json &ast_node,
  const code_typet &type,
  bool add_reentry,
  exprt &body_exprt)
{
  nlohmann::json ret_params = nlohmann::json::array();
  // a function without an implementation returns an arbitrary value
  if (
    ast_node.contains("returnParameters") &&
    ast_node.value("implemented", true))
    ret_params = ast_node["returnParameters"]["parameters"];

  code_blockt body;
  std::vector<exprt> values;
  const auto declare = [&](const nlohmann::json &param, exprt &value) {
    exprt decl;
    if (get_var_decl(param, decl))
      return true;
    flush_expr_blocks(body);
    body.copy_to_operands(decl);
    value = decl.op0();
    return false;
  };
  for (const auto &param : ret_params)
  {
    values.push_back(nil_exprt());
    if (
      !param["name"].get<std::string>().empty() &&
      declare(param, values.back()))
      return true;
  }

  exprt block;
  function_bodyt function_body{&ast_node, code_blockt()};
  {
    ScopeGuard<function_bodyt *> guard(current_function_body, &function_body);
    if (get_block(ast_node["body"], block))
      return true;
  }
  const auto &decls = function_body.property_decls.operands();
  block.operands().insert(block.operands().begin(), decls.begin(), decls.end());
  if (add_reentry)
  {
    std::string c_name;
    get_current_contract_name(ast_node, c_name);
    locationt loc;
    get_location_from_node(ast_node, loc);
    if (add_reentry_check(c_name, loc, block))
      return true;
  }

  const auto &stmts = block.operands();
  const bool ends_with_return = !stmts.empty() && stmts.back().is_code() &&
                                stmts.back().statement() == "return";
  if (ret_params.empty() || (ends_with_return && body.operands().empty()))
  {
    body_exprt = std::move(block);
    return false;
  }
  for (const exprt &op : stmts)
    body.copy_to_operands(op);

  if (!ends_with_return)
  {
    for (size_t i = 0; i < values.size(); i++)
      if (values[i].is_nil() && declare(ret_params[i], values[i]))
        return true;

    code_returnt ret;
    get_location_from_node(ast_node, ret.location());
    if (
      get_sol_type(type.return_type()) ==
      SolidityGrammar::SolType::TUPLE_RETURNS)
    {
      const symbolt *instance =
        context.find_symbol(type.return_type().get("#sol_tuple_id"));
      assert(instance);
      const auto &members = to_struct_type(instance->get_type()).components();
      assert(members.size() == values.size());
      for (size_t i = 0; i < values.size(); i++)
      {
        exprt member;
        if (get_tuple_member_call(instance->id, members[i], member))
          return true;
        get_tuple_assignment(ast_node, member, values[i]);
      }
      flush_expr_blocks(body);
    }
    else
      ret.return_value() = values[0];
    body.copy_to_operands(ret);
  }
  body.end_location(to_code_block(to_code(block)).end_location());
  body_exprt = std::move(body);
  return false;
}

bool solidity_convertert::has_modifier_invocation(
  const nlohmann::json &ast_node)
{
  // check if there is any modifier invocation (not constructor calls)
  if (!ast_node.contains("modifiers") || ast_node["modifiers"].empty())
  {
    return false;
  }

  nlohmann::json modifiers = nlohmann::json::array();
  for (const auto &m : ast_node["modifiers"])
  {
    assert(m.contains("kind"));
    if (m.contains("kind") && m["kind"] == "modifierInvocation")
    {
      modifiers.push_back(m);
    }
  }
  // if there is no modifier invocation, return
  if (modifiers.size() == 0)
    return false;

  return true;
}

bool solidity_convertert::add_reentry_check(
  const std::string &c_name,
  const locationt &loc,
  exprt &body_exprt)
{
  // we should only add this to the contract's functions
  // rather than interface and library's functions,
  // or contract's errors, events and ctor
  // TODO: detect is_library_function

  // add a global mutex checker _ESBMC_check_reentrancy() in the front
  side_effect_expr_function_callt call;
  get_library_function_call_no_args(
    "_ESBMC_check_reentrancy",
    "c:@F@_ESBMC_check_reentrancy",
    empty_typet(),
    loc,
    call);

  exprt this_expr;
  if (get_func_decl_this_ref(*current_functionDecl, this_expr))
    return true;

  exprt arg;
  get_contract_mutex_expr(c_name, this_expr, arg);
  call.arguments().push_back(arg);

  convert_expression_to_code(call);
  // Insert after the last front requirement (__ESBMC_assume) statement,
  // as the function may only be re-entered once the requirements are fulfilled.
  auto &ops = body_exprt.operands();
  for (auto it = ops.begin(); it != ops.end(); ++it)
  {
    if (
      it->op0().id() == "sideeffect" &&
      it->op0().op0().name() == "__ESBMC_assume")
      continue;

    ops.insert(it, call);
    break;
  }
  return false;
}

// The most derived definition of a modifier. `Base.mod` names one exactly.
const nlohmann::json &solidity_convertert::find_modifier_definition(
  const nlohmann::json &invocation,
  const std::string &c_name)
{
  const std::string name = invocation["modifierName"]["name"];
  if (name.find('.') == std::string::npos)
    for (const auto &node : src_ast_json["nodes"])
      if (
        node["nodeType"] == "ContractDefinition" &&
        node.value("name", "") == c_name)
        // bases are merged in linearization order, after c_name's own nodes
        for (const auto &member : node["nodes"])
          if (
            member["nodeType"] == "ModifierDefinition" &&
            member.value("name", "") == name)
            return member;
  return find_decl_ref(
    invocation["modifierName"]["referencedDeclaration"].get<int>());
}

static void replace_placeholder(exprt &code, const exprt &replacement)
{
  if (code.get_bool("#is_modifier_placeholder"))
    code = replacement;
  else
    Forall_operands (it, code)
      replace_placeholder(*it, replacement);
}

// Lower `f(args) m1(x) m2(y) { body }` to
//   f(args)               { return f_m1(args, x); }
//   f_m1(args, m1 params) { m1's body, with _ as ret = f_m2(args, y) }
//   f_m2(args, m2 params) { m2's body, with _ as ret = f_body(args) }
//   f_body(args)          { body }
// so that a return only leaves the body or modifier it is written in. All of
// these functions declare f's own parameter symbols, `this` included: each call
// hands their current values to the next frame. A storage parameter that the
// next frame changed is read back with copy_in after the call.
bool solidity_convertert::get_func_modifier(
  const nlohmann::json &ast_node,
  const std::string &c_name,
  const std::string &f_name,
  const code_typet &f_type,
  bool add_reentry,
  const code_blockt &copy_out,
  const code_blockt &copy_in,
  exprt &body_exprt)
{
  log_debug("solidity", "parsing function modifiers");
  locationt loc;
  get_location_from_node(ast_node, loc);
  const std::string id_suffix = "#" + std::to_string(ast_node["id"].get<int>());

  code_typet aux_type;
  aux_type.arguments() = f_type.arguments();
  aux_type.return_type() = f_type.return_type();
  const bool is_ctor = f_type.return_type().id() == "constructor";
  if (is_ctor)
    aux_type.return_type() = empty_typet();
  const bool has_return = !aux_type.return_type().is_empty();

  const auto add_function = [&](
                              const std::string &name,
                              const code_typet &type,
                              const exprt &body) -> exprt {
    symbolt sym;
    get_default_symbol(
      sym,
      get_modulename_from_path(absolute_path),
      type,
      name,
      "sol:@C@" + c_name + "@F@" + name + id_suffix,
      loc);
    sym.lvalue = true;
    sym.file_local = true;
    symbolt &added = *move_symbol_to_context(sym);
    added.set_type(migrate_type(type));
    added.set_value(body);
    const exprt func = symbol_expr(added);
    move_builtin_to_contract(c_name, func, "internal", true);
    return func;
  };

  const auto make_call = [&](const exprt &func) {
    side_effect_expr_function_callt call;
    call.function() = func;
    call.type() = aux_type.return_type();
    call.location() = loc;
    for (const auto &arg : f_type.arguments())
      call.arguments().push_back(
        symbol_expr(*context.find_symbol(arg.cmt_identifier())));
    return call;
  };

  exprt body;
  if (get_function_body(ast_node, f_type, add_reentry, body))
    return true;
  add_exit_code(body, copy_out);
  // the arguments of an invocation, then the call that uses them
  code_blockt arguments;
  side_effect_expr_function_callt call =
    make_call(add_function(f_name + "_body", aux_type, body));

  const auto &modifiers = ast_node["modifiers"];
  for (auto it = modifiers.rbegin(); it != modifiers.rend(); ++it)
  {
    if (it->value("kind", "") != "modifierInvocation")
      continue; // base constructor

    const nlohmann::json &mod_def = find_modifier_definition(*it, c_name);
    if (mod_def.empty())
    {
      log_error("cannot find the definition of a modifier of {}", f_name);
      return true;
    }

    const std::string base_name =
      f_name + "_" + mod_def["name"].get<std::string>();
    std::string aux_name = base_name;
    for (unsigned n = 2;
         context.find_symbol("sol:@C@" + c_name + "@F@" + aux_name + id_suffix);
         n++)
      aux_name = base_name + "$" + std::to_string(n);

    code_typet mod_type = aux_type;
    code_blockt mod_body;
    {
      // names the modifier's parameters and local variables
      ScopeGuard<std::string> name_guard(current_functionName, aux_name);
      for (const auto &param : mod_def["parameters"]["parameters"])
      {
        code_typet::argumentt arg;
        if (get_function_params(param, c_name, arg))
          return true;
        mod_type.arguments().push_back(arg);
      }

      exprt ret_value = nil_exprt();
      if (has_return)
      {
        exprt decl;
        if (get_var_decl(ast_node["returnParameters"]["parameters"][0], decl))
          return true;
        flush_expr_blocks(mod_body);
        mod_body.copy_to_operands(decl);
        ret_value = decl.op0();
      }

      exprt next;
      if (has_return)
        next = code_assignt(ret_value, call);
      else
      {
        next = call;
        convert_expression_to_code(next);
      }
      next.location() = loc;
      arguments.copy_to_operands(next);
      arguments.copy_to_operands(copy_in);

      // only a virtual modifier of an abstract contract has no body
      exprt block = arguments;
      if (mod_def.contains("body") && !mod_def["body"].is_null())
      {
        ScopeGuard<const exprt *> return_guard(
          current_modifier_return, &ret_value);
        if (get_block(mod_def["body"], block))
          return true;
        replace_placeholder(block, arguments);
      }
      for (const exprt &op : block.operands())
        mod_body.copy_to_operands(op);

      if (has_return)
      {
        code_returnt ret;
        ret.return_value() = ret_value;
        ret.location() = loc;
        mod_body.copy_to_operands(ret);
      }
      add_exit_code(mod_body, copy_out);
    }

    call = make_call(add_function(aux_name, mod_type, mod_body));
    arguments = code_blockt();
    if (it->contains("arguments") && (*it)["arguments"].is_array())
    {
      const auto &params = mod_def["parameters"]["parameters"];
      for (size_t i = 0; i < (*it)["arguments"].size(); i++)
      {
        exprt arg;
        if (get_expr((*it)["arguments"][i], params[i]["typeDescriptions"], arg))
          return true;
        call.arguments().push_back(arg);
      }
      flush_expr_blocks(arguments);
    }
  }

  code_blockt wrapper = arguments;
  if (
    get_sol_type(f_type.return_type()) ==
    SolidityGrammar::SolType::TUPLE_RETURNS)
  {
    // a modifier that never reaches _ returns the default values
    const symbolt *instance =
      context.find_symbol(f_type.return_type().get("#sol_tuple_id"));
    assert(instance);
    wrapper.copy_to_operands(code_assignt(
      symbol_expr(*instance),
      gen_zero(get_complete_type(instance->get_type(), ns), true)));
  }
  if (has_return)
  {
    code_returnt ret;
    ret.return_value() = std::move(call);
    ret.location() = std::move(loc);
    wrapper.copy_to_operands(ret);
  }
  else
  {
    exprt code = call;
    convert_expression_to_code(code);
    wrapper.copy_to_operands(code);
  }
  body_exprt = std::move(wrapper);
  return false;
}
