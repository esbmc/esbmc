/// \file solidity_convert_builtin.cpp
/// \brief Built-in function and low-level call handling for the Solidity
/// frontend.
///
/// Implements recognition and conversion of Solidity built-in operations:
/// low-level calls (call, delegatecall, staticcall, transfer, send),
/// built-in properties (msg.sender, msg.value, block.number, address.balance),
/// type conversion functions, abi.encode/decode, keccak256/sha256, and the
/// move_builtin_to_contract() helper for contract-scoped symbol registration.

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

bool solidity_convertert::is_low_level_call(const std::string &name)
{
  std::set<std::string> llc_set = {
    "call", "delegatecall", "staticcall", "callcode", "transfer", "send"};
  if (llc_set.contains(name))
    return true;

  return false;
}

bool solidity_convertert::is_low_level_property(const std::string &name)
{
  std::set<std::string> llc_set = {"code", "codehash", "balance"};
  if (llc_set.contains(name))
    return true;

  return false;
}

// e.g. address(x).balance => x->balance
// address(x).transfer() => x->transfer();

// everytime we call a ctor, we will assign an unique random address
// constructor(address _addr)
// {
//    A x = A(_addr);
// }
// =>
//  A tmp = new A();
//  if(_ESBMC_get_addr_array_idx(_addr) == -1)
//     tmp = &(struct A*)get_address_object_ptr(_addr);
// A& x = tmp;

bool solidity_convertert::add_auxiliary_members(
  const nlohmann::json &json,
  const std::string contract_name)
{
  log_debug("solidity", "@@@ adding esbmc auxiliary members");

  // name prefix:
  std::string sol_prefix = "sol:@C@" + contract_name + "@";

  // value
  side_effect_expr_function_callt _ndt_uint = nondet_uint_expr;

  // _ESBMC_get_unique_address(this, cname)
  side_effect_expr_function_callt _addr;
  locationt l;
  l.function(contract_name);

  typet t = addr_t;

  get_library_function_call_no_args(
    "_ESBMC_get_unique_address", "c:@F@_ESBMC_get_unique_address", t, l, _addr);

  exprt this_ptr;
  std::string ctor_id;
  get_ctor_call_id(contract_name, ctor_id);

  if (get_func_decl_this_ref(contract_name, ctor_id, this_ptr))
    return true;
  _addr.arguments().push_back(this_ptr);
  exprt cname_str;
  get_cname_expr(contract_name, cname_str);
  _addr.arguments().push_back(cname_str);

  // address
  get_builtin_symbol(
    "$address", sol_prefix + "$address", t, l, _addr, contract_name);

  // codehash
  get_builtin_symbol(
    "$codehash",
    sol_prefix + "$codehash",
    unsignedbv_typet(256),
    l,
    _ndt_uint,
    contract_name);
  // balance
  // For payable constructors, initialize $balance to msg.value so that
  // ether sent via new D{value: amount}() is available during the constructor.
  // For non-payable constructors, use nondet_uint as before.
  {
    exprt balance_init = _ndt_uint;
    if (json.contains("nodes"))
    {
      for (const auto &node : json["nodes"])
      {
        if (
          node["nodeType"] == "FunctionDefinition" && node.contains("kind") &&
          node["kind"] == "constructor" && node.contains("stateMutability") &&
          node["stateMutability"] == "payable")
        {
          balance_init = symbol_expr(*context.find_symbol("c:@msg_value"));
          break;
        }
      }
    }
    get_builtin_symbol(
      "$balance",
      sol_prefix + "$balance",
      unsignedbv_typet(256),
      l,
      balance_init,
      contract_name);
  }
  // code
  get_builtin_symbol(
    "$code",
    sol_prefix + "$code",
    unsignedbv_typet(256),
    l,
    _ndt_uint,
    contract_name);

  if (is_reentry_check)
  {
    // populate reentry mutex flag
    std::string tx_name;
    std::string tx_id;
    get_contract_mutex_name(contract_name, tx_name, tx_id);
    typet _t = bool_t;

    get_builtin_symbol(tx_name, tx_id, _t, l, gen_zero(_t), contract_name);
  }

  // binding
  exprt bind_expr;
  if (!is_bound)
    get_cname_expr(contract_name, bind_expr);
  else
  {
    exprt call;
    if (assign_nondet_contract_name(contract_name, call))
      return true;
    bind_expr = std::move(call);
  }

  t = string_t;
  get_builtin_symbol(
    "_ESBMC_bind_cname",
    sol_prefix + "_ESBMC_bind_cname",
    t,
    l,
    bind_expr,
    contract_name);

  get_builtin_symbol(
    "_ESBMC_bind_cname",
    sol_prefix + "_ESBMC_bind_cname",
    t,
    l,
    bind_expr,
    contract_name);

  if (populate_low_level_functions(contract_name))
    return true;

  return false;
}

void solidity_convertert::move_builtin_to_contract(
  const std::string cname,
  const exprt &sym,
  bool is_method)
{
  move_builtin_to_contract(cname, sym, "private", is_method);
}

void solidity_convertert::move_builtin_to_contract(
  const std::string cname,
  const exprt &sym,
  const std::string &access,
  bool is_method)
{
  std::string c_id = prefix + cname;
  if (context.find_symbol(c_id) == nullptr)
  {
    log_error("parsing order error for struct {}", c_id);
    abort();
  }
  symbolt &c_sym = *context.find_symbol(c_id);
  assert(c_sym.get_type().is_struct());

  if (!is_method)
  {
    // check if it's already inserted
    for (const auto &i : to_struct_type(c_sym.get_type()).components())
    {
      if (i.identifier() == sym.identifier())
        return;
    }

    struct_typet::componentt comp(sym.name(), sym.name(), sym.type());
    comp.set_access(access);
    comp.type().member_name(c_sym.get_type().tag());
    {
      typet t = c_sym.get_type();
      to_struct_type(t).components().push_back(comp);
      c_sym.set_type(std::move(t));
    }
  }
  else
  {
    // check if it's already inserted
    for (const auto &i : to_struct_type(c_sym.get_type()).methods())
    {
      if (i.identifier() == sym.identifier())
        return;
    }

    struct_typet::componentt comp;
    // construct comp
    comp.type() = sym.type();
    comp.identifier(sym.identifier());
    comp.name(sym.name());
    comp.pretty_name(sym.name());
    comp.set_access(access);
    comp.id("symbol");
    {
      typet t = c_sym.get_type();
      to_struct_type(t).methods().push_back(comp);
      c_sym.set_type(std::move(t));
    }
  }
}

// this function:
// - move the created auxiliary variables to the constructor
// - append the symbol as the component to the struct class
void solidity_convertert::get_builtin_symbol(
  const std::string name,
  const std::string id,
  const typet t,
  const locationt &l,
  const exprt &val,
  const std::string c_name)
{
  // skip if it's already in the symbol table
  if (context.find_symbol(id) != nullptr)
    return;

  symbolt sym;
  get_default_symbol(sym, "C++", t, name, id, l);
  set_sol_state_var(id, true);
  sym.file_local = true;
  sym.lvalue = true;
  auto &added_sym = *move_symbol_to_context(sym);
  code_declt decl(symbol_expr(added_sym));
  added_sym.set_value(migrate_expr(val));
  decl.operands().push_back(val);
  move_to_initializer(decl);

  if (!c_name.empty())
    // we need to update the fields of the contract struct symbol
    move_builtin_to_contract(c_name, symbol_expr(added_sym), false);
}

// The value of a property of an address that no known contract has. A view
// function runs under STATICCALL, so nothing changes the property while it
// runs: one call reads one arbitrary value through one address expression.
exprt solidity_convertert::get_unknown_property_expr(
  const std::string &name,
  const exprt &addr,
  const locationt &loc)
{
  if (
    !current_function_body ||
    current_function_body->function != current_functionDecl ||
    current_functionDecl->value("stateMutability", "") != "view")
    return nondet_uint_expr;

  std::string key;
  if (addr.is_symbol())
    key = addr.identifier().as_string();
  else if (addr.is_constant())
    key = addr.value().as_string();
  else if (addr.is_member() && addr.op0().name() == "this")
    key = "this." + addr.component_name().as_string();
  else
    return nondet_uint_expr;

  std::string fname;
  std::string fid;
  get_function_definition_name(*current_functionDecl, fname, fid);
  const auto get_local = [&](const std::string &suffix, const typet &t) {
    const std::string id = fid + "@$" + name + suffix + "@" + key;
    if (const symbolt *known = context.find_symbol(id))
      return symbol_expr(*known);

    symbolt sym;
    get_default_symbol(
      sym,
      get_modulename_from_path(absolute_path),
      t,
      "$" + name + suffix,
      id,
      loc);
    sym.lvalue = true;
    sym.file_local = true;
    const exprt local = symbol_expr(*move_symbol_to_context(sym));
    code_declt decl(local);
    decl.location() = loc;
    current_function_body->property_decls.copy_to_operands(decl);
    return local;
  };

  const exprt value = get_local("", nondet_uint_expr.type());
  // A view function cannot assign a state variable, but it can assign a local.
  if (!addr.is_symbol())
    return value;

  side_effect_expr_function_callt read;
  get_library_function_call_no_args(
    "_ESBMC_read_property",
    "c:@F@_ESBMC_read_property",
    nondet_uint_expr.type(),
    loc,
    read);
  read.arguments() = {
    address_of_exprt(value),
    address_of_exprt(get_local("_addr", unsignedbv_typet(160))),
    addr};
  return read;
}

// create a function: get_{property_name}(addr, value of an unknown address)
// this function is universal for every contract
void solidity_convertert::get_aux_property_function(
  const std::string &cname,
  const exprt &base,
  const typet &return_t,
  const locationt &loc,
  const std::string &property_name,
  exprt &new_expr)
{
  std::string fname = "get_" + property_name;
  std::string fid = "sol:@C@" + cname + "@F@" + fname + "#";

  exprt cur_this_expr;
  if (current_functionDecl)
  {
    if (get_func_decl_this_ref(*current_functionDecl, cur_this_expr))
      abort();
  }
  else
  {
    if (get_ctor_decl_this_ref(cname, cur_this_expr))
      abort();
  }

  assert(base.is_constant() || base.is_member() || base.is_symbol());
  const exprt unknown = get_unknown_property_expr(property_name, base, loc);

  if (context.find_symbol(fid) != nullptr)
  {
    side_effect_expr_function_callt _call;
    get_library_function_call_no_args(fname, fid, return_t, loc, _call);
    _call.arguments().push_back(cur_this_expr);
    _call.arguments().push_back(base);
    _call.arguments().push_back(unknown);
    new_expr = std::move(_call);
    return;
  }

  // poplate function definition
  // e.g. get_balance(this, this->addr);
  symbolt sym;
  code_typet type;
  type.return_type() = return_t;
  std::string debug_modulename = get_modulename_from_path(absolute_path);
  get_default_symbol(sym, debug_modulename, type, fname, fid, loc);
  auto &added_symbol = *move_symbol_to_context(sym);

  get_function_this_pointer_param(cname, fid, debug_modulename, loc, type);

  const auto add_param = [&](const std::string &aname, const typet &t) {
    const std::string aid = "sol:@F@" + fname + "@" + aname + "#";
    symbolt param_s;
    get_default_symbol(param_s, debug_modulename, t, aname, aid, loc);
    move_symbol_to_context(param_s);

    code_typet::argumentt param;
    param.type() = t;
    param.cmt_base_name(aname);
    param.cmt_identifier(aid);
    param.location() = loc;
    type.arguments().push_back(param);
    return symbol_expr(*context.find_symbol(aid));
  };
  addr_t.cmt_constant(true);
  const exprt addr_expr = add_param("_addr", addr_t);
  const exprt unknown_expr = add_param("_unknown", return_t);

  // populate param
  added_symbol.set_type(type);
  // move to struct symbol
  move_builtin_to_contract(cname, symbol_expr(added_symbol), true);

  /* body:
      address(_addr).code
    =>
      if(get_object(_addr, "A") != NULL)
        return  (A *)get_object(_addr, "A")->code;
      if(get_object(_addr, "B") != NULL)
        return  (B *)get_object(_addr, "B")->code;
      return _unknown;
  */

  code_blockt _block;

  // hide it
  code_labelt label;
  label.set_label("__ESBMC_HIDE");
  label.code() = code_skipt();
  _block.move_to_operands(label);

  for (const auto &str : contractNamesList)
  {
    if (context.find_symbol("c:@F@_ESBMC_get_obj") == nullptr)
    {
      log_error("cannot find builtin library");
      abort();
    }
    // skip interface/abstract contract/library
    if (nonContractNamesList.contains(str) && str != cname)
      continue;

    // param
    exprt _cname;
    get_cname_expr(str, _cname);

    // get_object(_addr, A)
    side_effect_expr_function_callt get_obj;
    get_library_function_call_no_args(
      "_ESBMC_get_obj",
      "c:@F@_ESBMC_get_obj",
      pointer_typet(empty_typet()),
      loc,
      get_obj);

    get_obj.arguments().push_back(addr_expr);
    get_obj.arguments().push_back(_cname);

    // typecast
    typet _struct = symbol_typet(prefix + str);
    exprt tc = typecast_exprt(get_obj, pointer_typet(_struct));

    // member access
    std::string comp_name = "$" + property_name;
    exprt mem = member_exprt(tc, comp_name, return_t);

    // return
    code_returnt ret_call;
    ret_call.return_value() = mem;

    // if(get_object(_addr, "A") != NULL)
    exprt _null = gen_zero(pointer_typet(empty_typet()));
    exprt _equal = exprt("notequal", bool_t);
    _equal.operands().push_back(get_obj);
    _equal.operands().push_back(_null);
    _equal.location() = loc;

    codet if_expr("ifthenelse");
    if_expr.copy_to_operands(_equal, ret_call);
    if_expr.location() = loc;
    _block.move_to_operands(if_expr);
  }

  code_returnt ret_unknown;
  ret_unknown.return_value() = unknown_expr;
  _block.move_to_operands(ret_unknown);

  // populate body
  added_symbol.set_value(_block);

  // do function call
  side_effect_expr_function_callt _call;
  _call.function() = symbol_expr(added_symbol);
  _call.location() = loc;
  _call.arguments().push_back(cur_this_expr);
  _call.arguments().push_back(base);
  _call.arguments().push_back(unknown);
  new_expr = std::move(_call);
}

// get member access of built-in property.
// e.g. x.$balance, x.$code ...
void solidity_convertert::get_builtin_property_expr(
  const std::string &cname,
  const std::string &name,
  const exprt &base,
  const locationt &loc,
  exprt &new_expr)
{
  log_debug("solidity", "Getting built-in property");

  typet t;
  std::string comp_name = "$" + name;

  if (name == "address")
    t = addr_t;
  else if (name == "code" || name == "codehash" || name == "balance")
  {
    t = unsignedbv_typet(256);
    set_sol_type(t, SolidityGrammar::SolType::UINT256);
  }
  else
  {
    log_error("got unexpected builtin property {}", name);
    abort();
  }

  exprt mem;
  if (
    base.is_member() &&
    (base.op0().name() == "this" ||
     get_sol_type(base.op0().type()) == SolidityGrammar::SolType::CONTRACT))
    // e.g. address(_ins_).balance => _ins_.balance
    //      address(this) => this->address
    // TODO: fixme! this pattern match is weak
    mem = member_exprt(base.op0(), comp_name, t);
  else
  {
    // e.g. address(msg.sender).balance
    // we do not know what instance is msg.sender pointed to, so
    // over-approximate
    get_aux_property_function(cname, base, t, loc, name, mem);
  }

  mem.location() = loc;
  new_expr = std::move(mem);
}
