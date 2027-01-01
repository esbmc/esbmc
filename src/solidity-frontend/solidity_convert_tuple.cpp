/// \file solidity_convert_tuple.cpp
/// \brief Tuple expression conversion for the Solidity frontend.
///
/// Converts Solidity tuple expressions and multi-return-value function calls
/// from the solc JSON AST. Handles tuple declarations, tuple assignments
/// (destructuring), and the creation of temporary variables for multi-valued
/// returns.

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

bool solidity_convertert::get_tuple_definition(const nlohmann::json &ast_node)
{
  log_debug("solidity", "\t@@@ Parsing tuple...");

  std::string current_contractName;
  get_current_contract_name(ast_node, current_contractName);
  if (current_contractName.empty())
  {
    log_error(
      "Cannot get the contract name. Tuple should always within a contract.");
    return true;
  }

  struct_typet t = struct_typet();

  // get name/id:
  std::string name;
  std::string id;
  get_tuple_name(ast_node, name, id);

  // get type:
  t.tag("struct " + name);

  // get location
  locationt location_begin;
  get_location_from_node(ast_node, location_begin);

  // get debug module name
  std::string debug_modulename =
    get_modulename_from_path(location_begin.file().as_string());

  // populate struct type symbol
  symbolt symbol;
  get_default_symbol(symbol, debug_modulename, t, name, id, location_begin);
  symbol.static_lifetime = true;
  symbol.file_local = true;
  symbolt &added_symbol = *move_symbol_to_context(symbol);

  const auto &args = ast_node.contains("components")
                       ? ast_node["components"]
                       : ast_node["returnParameters"]["parameters"];

  // populate params
  // TODO: flatten the nested tuple (e.g. ((x,y),z) = (func(),1); )
  size_t counter = 0;
  for (const auto &arg : args.items())
  {
    if (arg.value().is_null())
    {
      ++counter;
      continue;
    }

    struct_typet::componentt comp;

    // manually create a member_name
    // follow the naming rule defined in get_local_var_decl_name
    assert(!current_contractName.empty());
    const std::string mem_name = "mem" + std::to_string(counter);
    const std::string mem_id = "sol:@C@" + current_contractName + "@" + name +
                               "@" + mem_name + "#" +
                               i2string(ast_node["id"].get<std::int16_t>());

    // get type
    typet mem_type;
    if (get_type_description(arg.value()["typeDescriptions"], mem_type))
      return true;

    // construct comp
    comp.type() = mem_type;
    comp.type().member_name(t.tag());
    comp.identifier(mem_id);
    comp.name(mem_name);
    comp.pretty_name(mem_name);
    comp.set_access("internal");

    // update struct type component
    t.components().push_back(comp);

    // update cnt
    ++counter;
  }

  t.location() = std::move(location_begin);
  added_symbol.set_type(t);

  return false;
}

bool solidity_convertert::get_tuple_instance(
  const nlohmann::json &ast_node,
  exprt &new_expr)
{
  std::string name;
  std::string id;
  get_tuple_name(ast_node, name, id);

  if (context.find_symbol(id) == nullptr)
    return true;

  // get type
  typet t = context.find_symbol(id)->get_type();
  set_sol_type(t, SolidityGrammar::SolType::TUPLE_INSTANCE);
  assert(t.id() == typet::id_struct);

  // get instance name,id
  if (get_tuple_instance_name(ast_node, name, id))
    return true;

  // get location
  locationt location_begin;
  get_location_from_node(ast_node, location_begin);

  // get debug module name
  std::string debug_modulename =
    get_modulename_from_path(location_begin.file().as_string());

  // populate struct type symbol
  symbolt symbol;
  get_default_symbol(symbol, debug_modulename, t, name, id, location_begin);
  symbol.static_lifetime = true;
  symbol.file_local = true;

  {
    exprt _v = gen_zero(get_complete_type(t, ns), true);
    _v.zero_initializer(true);
    symbol.set_value(std::move(_v));
  }
  symbolt &added_symbol = *move_symbol_to_context(symbol);
  new_expr = symbol_expr(added_symbol);
  new_expr.identifier(id);

  if (!ast_node.contains("components"))
  {
    // assume it's function return parameter list
    // therefore no initial value
    return false;
  }

  // do assignment
  const auto &args = ast_node["components"];

  size_t i = 0;
  size_t j = 0;
  unsigned is = to_struct_type(t).components().size();
  unsigned as = args.size();
  assert(is <= as);

  exprt comp;
  exprt member_access;
  while (i < is && j < as)
  {
    if (args.at(j).is_null())
    {
      ++j;
      continue;
    }

    comp = to_struct_type(t).components().at(i);
    if (get_tuple_member_call(id, comp, member_access))
      return true;

    exprt init;
    const nlohmann::json &litera_type = args.at(j)["typeDescriptions"];

    if (get_expr(args.at(j), litera_type, init))
      return true;

    get_tuple_assignment(ast_node, member_access, init);

    // update
    ++i;
    ++j;
  }

  return false;
}

void solidity_convertert::get_tuple_name(
  const nlohmann::json &ast_node,
  std::string &name,
  std::string &id)
{
  name = "tuple" + std::to_string(ast_node["id"].get<int>());
  id = prefix + "struct " + name;
}

bool solidity_convertert::get_tuple_instance_name(
  const nlohmann::json &ast_node,
  std::string &name,
  std::string &id)
{
  std::string c_name;
  get_current_contract_name(ast_node, c_name);
  if (c_name.empty())
    return true;

  name = "tuple_instance$" + std::to_string(ast_node["id"].get<int>());
  id = "sol:@C@" + c_name + "@" + name;
  return false;
}

/*
  obtain the corresponding tuple struct instance from the symbol table
  based on the function definition json
*/
bool solidity_convertert::get_tuple_function_ref(
  const nlohmann::json &ast_node,
  exprt &new_expr)
{
  assert(ast_node.contains("nodeType"));

  // Resolve the function declaration ID depending on the node type:
  // - Identifier: direct function reference (e.g., func())
  // - MemberAccess: cross-contract call (e.g., p.getPair())
  int ref_decl_id;
  if (ast_node["nodeType"] == "Identifier")
  {
    ref_decl_id = ast_node["referencedDeclaration"].get<int>();
  }
  else if (ast_node["nodeType"] == "MemberAccess")
  {
    if (
      ast_node.contains("expression") &&
      ast_node["expression"].value("name", "") == "super")
    {
      const nlohmann::json &func = find_super_function(ast_node);
      if (func.empty())
        return true;
      // The function may not have been converted yet.
      return get_tuple_definition(func) || get_tuple_instance(func, new_expr);
    }
    ref_decl_id = ast_node["referencedDeclaration"].get<int>();
  }
  else
  {
    log_error(
      "get_tuple_function_ref: unexpected nodeType '{}'",
      ast_node["nodeType"].get<std::string>());
    return true;
  }

  // The tuple instance was created when the callee function was processed.
  // Look it up using the callee's contract name as scope.
  // First try the current contract, then search all contracts.
  std::string c_name;
  get_current_contract_name(ast_node, c_name);

  std::string name = "tuple_instance$" + std::to_string(ref_decl_id);
  std::string id = "sol:@C@" + c_name + "@" + name;

  if (context.find_symbol(id) != nullptr)
  {
    new_expr = symbol_expr(*context.find_symbol(id));
    return false;
  }

  // For cross-contract calls, the tuple instance is in the callee's contract
  // scope. Search all contracts for the tuple instance.
  for (const auto &contract_name : contractNamesList)
  {
    std::string alt_id = "sol:@C@" + contract_name + "@" + name;
    if (context.find_symbol(alt_id) != nullptr)
    {
      new_expr = symbol_expr(*context.find_symbol(alt_id));
      return false;
    }
  }

  log_error("cannot find tuple instance for declaration id {}", ref_decl_id);
  return true;
}

// Knowing that there is a component x in the struct_tuple_instance A, we
// construct A.x
bool solidity_convertert::get_tuple_member_call(
  const irep_idt instance_id,
  const exprt &comp,
  exprt &new_expr)
{
  // tuple_instance
  assert(!instance_id.empty());
  exprt base;
  if (context.find_symbol(instance_id) == nullptr)
    return true;

  base = symbol_expr(*context.find_symbol(instance_id));
  new_expr = member_exprt(base, comp.name(), comp.type());
  return false;
}

void solidity_convertert::get_tuple_function_call(const exprt &op)
{
  assert(op.id() == "sideeffect");
  exprt func_call = op;
  convert_expression_to_code(func_call);
  if (current_functionDecl)
    move_to_back_block(func_call);
  else
    move_to_initializer(func_call);
}

void solidity_convertert::get_llc_ret_tuple(symbolt &s)
{
  log_debug("solidity", "\tconvert return value to tuple");
  std::string _id = lib_prefix + "sol_llc_ret";
  if (context.find_symbol(_id) == nullptr)
  {
    log_error("cannot find library symbol {}", _id);
    abort();
  }
  const symbolt &struct_sym = *context.find_symbol(_id);

  typet sym_t = struct_sym.get_type();
  set_sol_type(sym_t, SolidityGrammar::SolType::TUPLE_INSTANCE);

  std::string name;
  std::string id;
  name = "tuple_instance$" + std::to_string(aux_counter);
  id = "sol:@" + name;
  locationt l;
  symbolt symbol;
  get_default_symbol(
    symbol, get_modulename_from_path(absolute_path), sym_t, name, id, l);
  symbol.static_lifetime = true;
  symbol.file_local = true;
  auto &added_sym = *move_symbol_to_context(symbol);

  // value
  typet t = struct_sym.get_type();
  exprt inits = gen_zero(t);
  // Cast nondet_bool to match the struct field type (C frontend compiles
  // _Bool/bool as unsigned int in struct layout due to padding)
  exprt bool_val = nondet_bool_expr;
  if (inits.op0().type() != nondet_bool_expr.type())
  {
    typecast_exprt cast(nondet_bool_expr, inits.op0().type());
    bool_val = std::move(cast);
  }
  inits.op0() = std::move(bool_val);
  inits.op1() = nondet_uint_expr;
  added_sym.set_value(inits);
  s = added_sym;
}

void solidity_convertert::get_string_assignment(
  const exprt &lhs,
  const exprt &rhs,
  exprt &new_expr)
{
  if (
    rhs.id() == "string-constant" ||
    (lhs.id() == "member" && lhs.component_name() == "_ESBMC_bind_cname"))
  {
    // todo: for immutable var, we can just use assign
    // char * this->bind_name = (const char *)_ESBMC_get_nondet_cont_name"
    // since we do not change the value of bind_name so we should be fine
    side_effect_exprt _assign("assign", lhs.type());
    exprt new_rhs = rhs;
    // pass a dump json as we will not reach bytes part anyway
    convert_type_expr(ns, new_rhs, lhs, empty_json);
    _assign.copy_to_operands(lhs, new_rhs);
    new_expr = std::move(_assign);
  }
  else
  {
    //? always assign it to null first?
    exprt null_str = gen_zero(pointer_typet(signed_char_type()));
    side_effect_exprt _assign("assign", lhs.type());
    _assign.location() = lhs.location();
    _assign.copy_to_operands(lhs, null_str);
    move_to_front_block(_assign);

    side_effect_expr_function_callt call;
    get_str_assign_function_call(lhs.location(), call);
    call.arguments().push_back(address_of_exprt(lhs));
    call.arguments().push_back(rhs);
    new_expr = std::move(call);
  }
}

/*
  lhs: code_blockt — each operand is a target expr or nil (omitted slot)
  rhs: tuple_return / tuple_instance — a struct symbol with mem0, mem1, ...
  components

  Uses explicit position-based matching: LHS position i maps to RHS component
  "mem{i}". This is robust regardless of which positions are omitted on either
  side.
*/
bool solidity_convertert::construct_tuple_assigments(
  const nlohmann::json &expr,
  const exprt &lhs,
  const exprt &rhs)
{
  log_debug("solidity", "Handling tuple assignment.");

  typet rt = rhs.type();
  SolidityGrammar::SolType rt_sol = get_sol_type(rt);

  assert(lhs.type().is_code() && to_code(lhs).statement() == "block");
  exprt new_rhs = rhs;
  if (rt_sol == SolidityGrammar::SolType::TUPLE_RETURNS)
  {
    // (x,y) = func();
    // => func() populates tuple instance; then extract members
    // The function call JSON is in "rightHandSide" (Assignment) or
    // "initialValue" (VarDeclStmt)
    const nlohmann::json *rhs_call_json = nullptr;
    if (expr.contains("rightHandSide"))
      rhs_call_json = &strip_parentheses(expr["rightHandSide"]);
    else if (expr.contains("initialValue"))
      rhs_call_json = &strip_parentheses(expr["initialValue"]);
    else if (expr.contains("expression")) // return func();
      rhs_call_json = &strip_parentheses(expr["expression"]);

    if (rhs_call_json && rhs_call_json->contains("expression"))
    {
      if (get_tuple_function_ref((*rhs_call_json)["expression"], new_rhs))
        return true;
    }
    else
    {
      log_error("tuple assignment: cannot locate function call in RHS");
      return true;
    }

    get_tuple_function_call(rhs);
  }

  if (!new_rhs.type().is_struct())
  {
    log_error("expecting struct type for tuple RHS, got {}", new_rhs);
    return true;
  }

  // Build component lookup for the RHS struct.
  // For generated tuple structs, components are named "mem0", "mem1", etc.
  // For library structs (sol_llc_ret), components have their own names (x, y,
  // ...). We build both a name map and a positional list of non-padding
  // components.
  const struct_typet &rhs_struct = to_struct_type(new_rhs.type());
  std::map<std::string, exprt> rhs_by_name;
  std::vector<exprt> rhs_by_pos; // non-padding components in order
  for (const auto &comp : rhs_struct.components())
  {
    std::string cname = comp.get_name().as_string();
    rhs_by_name[cname] = comp;
    // Skip padding components (anon_pad#N)
    if (cname.find("anon_pad") == std::string::npos)
      rhs_by_pos.push_back(comp);
  }

  // A call has no components to tell which of its values are in storage
  const nlohmann::json targets =
    expr.contains("leftHandSide")
      ? strip_parentheses(expr["leftHandSide"]).value("components", empty_json)
      : expr.value("declarations", empty_json);
  const char *value_key =
    expr.contains("rightHandSide") ? "rightHandSide" : "initialValue";
  const nlohmann::json sources =
    expr.contains(value_key)
      ? strip_parentheses(expr[value_key]).value("components", empty_json)
      : empty_json;
  const auto get_type = [](const nlohmann::json &list, size_t i) {
    return i < list.size() && !list[i].is_null()
             ? list[i].value("typeDescriptions", empty_json)
             : empty_json;
  };

  // Match LHS targets to RHS components by position
  std::set<exprt> assigned_symbol;
  for (size_t i = 0; i < lhs.operands().size(); i++)
  {
    exprt lop = lhs.operands().at(i);
    if (lop.is_nil() || assigned_symbol.contains(lop))
      continue;

    // Try positional name "mem{i}" first (generated tuple structs),
    // then fall back to positional index (library structs like sol_llc_ret).
    std::string mem_name = "mem" + std::to_string(i);
    exprt comp;
    auto it = rhs_by_name.find(mem_name);
    if (it != rhs_by_name.end())
      comp = it->second;
    else if (i < rhs_by_pos.size())
      comp = rhs_by_pos[i];
    else
    {
      log_error(
        "tuple assignment: cannot find RHS component for position {}", i);
      return true;
    }

    exprt rop;
    if (get_tuple_member_call(new_rhs.identifier(), comp, rop))
      return true;

    // Nested tuple: LHS operand is a code_blockt (inner tuple),
    // RHS component is a tuple struct — recursively unpack.
    if (
      lop.type().is_code() && lop.is_code() &&
      to_code(lop).statement() == "block" &&
      get_sol_type(rop.type()) == SolidityGrammar::SolType::TUPLE_INSTANCE)
    {
      // rop is a tuple instance symbol — recursively assign inner members
      if (construct_tuple_assigments(expr, lop, rop))
        return true;
      continue;
    }

    copy_struct_across_storage(
      get_type(targets, i), get_type(sources, i), lop.location(), rop, &lop);
    assigned_symbol.insert(lop);
    get_tuple_assignment(expr, lop, rop);
  }
  return false;
}

// (x) is a one-component TupleExpression, as is ((x, y))
const nlohmann::json &
solidity_convertert::strip_parentheses(const nlohmann::json &expr)
{
  const nlohmann::json *node = &expr;
  while (node->value("nodeType", "") == "TupleExpression" &&
         !node->value("isInlineArray", false) &&
         (*node)["components"].size() == 1)
    node = &(*node)["components"][0];
  return *node;
}

bool solidity_convertert::is_tuple_literal(const nlohmann::json &expr)
{
  return expr.value("nodeType", "") == "TupleExpression" &&
         !expr.value("isInlineArray", false);
}

// Copy a tuple component once the statements emitted so far have run
exprt solidity_convertert::snapshot_tuple_component(
  const exprt &value,
  const locationt &location)
{
  const exprt copy = new_aux_symbol(value.type(), location);
  code_declt decl(copy);
  decl.copy_to_operands(value);
  decl.location() = location;
  if (current_functionDecl)
    move_to_back_block(decl);
  else
    move_to_initializer(decl);
  return copy;
}

// The target of ((i, a[i]), c) = ... is fixed before i is assigned
void solidity_convertert::freeze_indices(
  exprt &target,
  const locationt &location)
{
  if (!target.is_index() && !target.is_member() && !target.is_typecast())
    return;
  freeze_indices(target.op0(), location);
  if (target.is_index() && !target.op1().is_constant())
    target.op1() = snapshot_tuple_component(target.op1(), location);
}

bool solidity_convertert::flatten_nested_tuple_assignment(
  const nlohmann::json &expr,
  const nlohmann::json &lhs_json,
  const nlohmann::json &rhs_json)
{
  // e.g. ((a, b), c) = (getPair(), 30)
  // The right-hand side is evaluated in full before the first assignment, so
  // that ((a, b), c) = ((b, a), 30) swaps.
  std::vector<std::pair<exprt, exprt>> assignments;
  if (collect_tuple_assignments(expr, lhs_json, rhs_json, assignments))
    return true;
  for (const auto &[target, value] : assignments)
    get_tuple_assignment(expr, target, value);
  return false;
}

bool solidity_convertert::collect_tuple_assignments(
  const nlohmann::json &expr,
  const nlohmann::json &lhs_json,
  const nlohmann::json &rhs_json,
  std::vector<std::pair<exprt, exprt>> &assignments)
{
  locationt location;
  get_location_from_node(expr, location);

  const auto get_target = [&](const nlohmann::json &node, exprt &target) {
    if (get_expr(node, node["typeDescriptions"], target))
      return true;
    freeze_indices(target, location);
    return false;
  };

  if (!is_tuple_literal(lhs_json))
  {
    exprt target;
    exprt value;
    if (
      get_target(lhs_json, target) ||
      get_expr(rhs_json, rhs_json["typeDescriptions"], value))
      return true;
    // array literals are only copied by the assignment itself
    if (
      !value.is_constant() && value.id() != "string-constant" &&
      get_sol_type(value.type()) != SolidityGrammar::SolType::ARRAY_LITERAL)
      value = snapshot_tuple_component(value, location);
    assignments.emplace_back(target, value);
    return false;
  }

  const auto &lhs_comps = lhs_json["components"];
  if (is_tuple_literal(rhs_json))
  {
    const auto &rhs_comps = rhs_json["components"];
    if (lhs_comps.size() > rhs_comps.size())
    {
      log_error("nested tuple: LHS has more components than RHS");
      return true;
    }
    for (size_t i = 0; i < lhs_comps.size(); i++)
      if (
        !lhs_comps[i].is_null() && collect_tuple_assignments(
                                     expr,
                                     strip_parentheses(lhs_comps[i]),
                                     strip_parentheses(rhs_comps[i]),
                                     assignments))
        return true;
    return false;
  }

  // The call fills the tuple instance of the callee, which the next call to
  // the same function overwrites.
  exprt func_call;
  exprt instance;
  if (
    !rhs_json.contains("expression") ||
    get_expr(rhs_json, rhs_json["typeDescriptions"], func_call) ||
    get_tuple_function_ref(rhs_json["expression"], instance))
    return true;
  get_tuple_function_call(func_call);

  const auto &members = to_struct_type(instance.type()).components();
  for (size_t i = 0; i < lhs_comps.size(); i++)
  {
    if (lhs_comps[i].is_null())
      continue;

    const std::string name = "mem" + std::to_string(i);
    const auto comp = std::find_if(
      members.begin(), members.end(), [&name](const exprt &member) {
        return member.name() == name;
      });
    exprt target;
    exprt member;
    if (
      comp == members.end() || get_target(lhs_comps[i], target) ||
      get_tuple_member_call(instance.identifier(), *comp, member))
    {
      log_error("nested tuple: cannot assign component '{}'", name);
      return true;
    }
    assignments.emplace_back(
      target, snapshot_tuple_component(member, location));
  }
  return false;
}

void solidity_convertert::get_tuple_assignment(
  const nlohmann::json &expr,
  const exprt &lop,
  exprt rop)
{
  // When the LHS is `bytes memory` but the RHS is not bytes (e.g. the `y`
  // component of sol_llc_ret, which is a plain uint placeholder), substitute a
  // fresh nondet BytesDynamic so that `data.length` has the correct type and a
  // fully unconstrained symbolic length value.
  // We use get_nondet_expr with lop.type() to avoid any sort mismatch that
  // would arise from casting the uint placeholder to BytesDynamic.
  if (is_bytes_type(lop.type()) && !is_bytes_type(rop.type()))
  {
    get_nondet_expr(lop.type(), rop);
  }

  exprt assign_expr;
  if (get_sol_type(lop.type()) == SolidityGrammar::SolType::STRING)
    get_string_assignment(lop, rop, assign_expr);
  else
  {
    assign_expr = side_effect_exprt("assign", lop.type());
    convert_type_expr(ns, rop, lop, expr);
    assign_expr.copy_to_operands(lop, rop);
  }
  convert_expression_to_code(assign_expr);
  if (current_functionDecl)
    move_to_back_block(assign_expr);
  else
    move_to_initializer(assign_expr);
}
