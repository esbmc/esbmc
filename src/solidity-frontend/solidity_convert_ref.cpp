/// \file solidity_convert_ref.cpp
/// \brief Reference and symbol resolution for the Solidity frontend.
///
/// Handles resolution of symbol references, declaration references, and
/// function declaration references in the solc JSON AST. Looks up symbols
/// in ESBMC's context (symbol table), resolves cross-contract references
/// via the AST's referencedDeclaration IDs, and creates the corresponding
/// irep2 symbol expressions.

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
#include <regex>

void solidity_convertert::get_symbol_decl_ref(
  const std::string &sym_name,
  const std::string &sym_id,
  const typet &t,
  exprt &new_expr)
{
  if (context.find_symbol(sym_id) != nullptr)
    new_expr = symbol_expr(*context.find_symbol(sym_id));
  else
  {
    new_expr = exprt("symbol", t);
    new_expr.identifier(sym_id);
    new_expr.name(sym_name);
    new_expr.pretty_name(sym_name);
  }
}

/**
  This function can return expr with either id::symbol or id::member
  id::memebr can only be the case where this.xx
  @decl: declaration json node
  @is_this_ptr: whether we need to convert x => this.x
  @cname: based contract name
*/
bool solidity_convertert::get_var_decl_ref(
  const nlohmann::json &decl,
  const bool is_this_ptr,
  exprt &new_expr)
{
  // Function to configure new_expr that has a +ve referenced id, referring to a
  // variable declaration
  assert(decl["nodeType"] == "VariableDeclaration");
  if (is_unsupported_variable(decl))
    return true;
  std::string name;
  std::string id;
  if (get_var_decl_name(decl, name, id))
    return true;

  typet type;
  if (get_type_description(decl, decl["typeName"]["typeDescriptions"], type))
    return true;

  bool is_dynarray_state_var =
    get_sol_type(type) == SolidityGrammar::SolType::DYNARRAY &&
    decl.contains("stateVariable") && decl["stateVariable"].get<bool>();
  bool is_global_static_mapping =
    (get_sol_type(type) == SolidityGrammar::SolType::MAPPING &&
     type.is_array()) ||
    get_sol_mapping_array(type) || is_dynarray_state_var;

  if (context.find_symbol(id) != nullptr)
    new_expr = symbol_expr(*context.find_symbol(id));
  else
  {
    // solidity allows something like:
    // uint8[2] y = x;
    // uint8[2] x = [1, 2];
    // in state variable level
    bool is_state_var = decl["stateVariable"].get<bool>();
    if (is_state_var && is_this_ptr)
    {
      exprt decls;
      if (get_var_decl(decl, decls))
        return true;
      new_expr = symbol_expr(*context.find_symbol(id));
    }
    else
    {
      // variable with no value
      new_expr = exprt("symbol", type);
      new_expr.identifier(id);
      new_expr.name(name);
      new_expr.pretty_name(name);
    }
  }

  if (is_this_ptr && !is_global_static_mapping)
  {
    if (decl["stateVariable"])
    {
      // check if it's a constant in the library,
      // if so, no need to add the this pointer
      std::string c_name;
      get_current_contract_name(decl, c_name);
      if (
        !c_name.empty() &&
        std::find(contractNamesList.begin(), contractNamesList.end(), c_name) ==
          contractNamesList.end())
      {
        assert(decl["mutability"] == "constant");
        return false;
      }

      // this means we are parsing function body
      // and the variable is a state var
      // data = _data ==> this->data = _data;

      // get function this pointer
      exprt this_ptr;
      if (current_functionDecl)
      {
        if (get_func_decl_this_ref(*current_functionDecl, this_ptr))
          return true;
      }
      else
      {
        if (get_ctor_decl_this_ref(c_name, this_ptr))
          return true;
      }

      // construct member access this->data
      assert(!new_expr.name().empty());
      new_expr = member_exprt(this_ptr, new_expr.name(), new_expr.type());
    }
  }
  return false;
}

/*
  we got two get_func_decl_ref_type,
  this one is to get the expr
*/
bool solidity_convertert::get_func_decl_ref(
  const nlohmann::json &decl,
  exprt &new_expr)
{
  // Function to configure new_expr that has a +ve referenced id, referring to a
  // function declaration This allow to get func symbol before we add it to the
  // symbol table
  assert(
    decl["nodeType"] == "FunctionDefinition" ||
    decl["nodeType"] == "EventDefinition" ||
    decl["nodeType"] == "ErrorDefinition");

  std::string name;
  std::string id;
  get_function_definition_name(decl, name, id);

  if (context.find_symbol(id) != nullptr)
  {
    new_expr = symbol_expr(*context.find_symbol(id));
    return false;
  }

  typet type;
  if (get_func_decl_ref_type(decl, type)) // "type-name" as in
                                          // state-variable-declaration
    return true;

  //! function with no value i.e function body
  new_expr = exprt("symbol", type);
  new_expr.identifier(id);
  new_expr.name(name);
  return false;
}

/*
  we got two get_func_decl_ref_type,
  this one is to get the json
  return empty_json if it's not found
*/
const nlohmann::json &solidity_convertert::get_func_decl_ref(
  const std::string &c_name,
  const std::string &f_name)
{
  nlohmann::json &nodes = src_ast_json["nodes"];
  for (nlohmann::json::iterator itr = nodes.begin(); itr != nodes.end(); ++itr)
  {
    if ((*itr)["nodeType"] == "ContractDefinition" && (*itr)["name"] == c_name)
    {
      nlohmann::json &ast_nodes = (*itr)["nodes"];
      for (nlohmann::json::iterator itrr = ast_nodes.begin();
           itrr != ast_nodes.end();
           ++itrr)
      {
        if ((*itrr)["nodeType"] == "FunctionDefinition")
        {
          if ((*itrr).contains("name") && (*itrr)["name"] == f_name)
            return (*itrr);
          if ((*itrr).contains("kind") && (*itrr)["kind"] == f_name)
            return (*itrr);
        }
      }
    }
  }

  return empty_json;
}

// wrapper
bool solidity_convertert::get_func_decl_this_ref(
  const nlohmann::json &decl,
  exprt &new_expr)
{
  assert(
    !decl.empty() &&
    !decl.is_null()); // yet we cannot detect if it's a Dangling
  std::string func_name;
  std::string func_id;
  get_function_definition_name(decl, func_name, func_id);
  std::string current_contractName;
  get_current_contract_name(decl, current_contractName);
  if (current_contractName.empty())
  {
    log_error("failed to obtain current contract name");
    return true;
  }

  return get_func_decl_this_ref(current_contractName, func_id, new_expr);
}

// get the this pointer symbol
bool solidity_convertert::get_func_decl_this_ref(
  const std::string contract_name,
  const std::string &func_id,
  exprt &new_expr)
{
  log_debug(
    "solidity",
    "\t@@@ get this reference of func {} in contract {}",
    func_id,
    contract_name);
  std::string this_id = func_id + "#this";
  locationt l;
  code_typet type;
  type.return_type() = empty_typet();
  type.return_type().set("cpp_type", "void");

  if (context.find_symbol(this_id) == nullptr)
  {
    std::string debug_modulename = get_modulename_from_path(absolute_path);
    get_function_this_pointer_param(
      contract_name, func_id, debug_modulename, l, type);
  }

  assert(context.find_symbol(this_id) != nullptr);
  new_expr = symbol_expr(*context.find_symbol(this_id));
  return false;
}

bool solidity_convertert::get_enum_member_ref(
  const nlohmann::json &decl,
  exprt &new_expr)
{
  assert(decl["nodeType"] == "EnumValue");
  assert(decl.contains("Value"));

  const std::string rhs = decl["Value"].get<std::string>();

  new_expr = constant_exprt(
    integer2binary(string2integer(rhs), bv_width(int_type())), rhs, int_type());

  return false;
}

// type_descrpt: "t_enum$_E_$6", or "t_magic_meta_type_t_enum$_E_$6" for type(E)
bool solidity_convertert::get_enum_member_count(
  const nlohmann::json &type_descrpt,
  size_t &count)
{
  const std::string id = type_descrpt["typeIdentifier"].get<std::string>();
  std::smatch match;
  if (!std::regex_search(id, match, std::regex(R"(t_enum\$_.*_\$(\d+))")))
  {
    log_error("cannot find the enum declared by {}", id);
    return true;
  }
  const nlohmann::json &decl =
    find_node_by_id(src_ast_json, std::stoi(match[1].str()));
  if (decl.empty() || !decl.contains("members"))
  {
    log_error("cannot find enum definition {}", match[1].str());
    return true;
  }
  count = decl["members"].size();
  return false;
}

// get the esbmc built-in methods
bool solidity_convertert::get_esbmc_builtin_ref(
  const nlohmann::json &decl,
  exprt &new_expr)
{
  log_debug("solidity", "\t@@@ get_esbmc_builtin_ref");
  // Function to configure new_expr that has a -ve referenced id
  // -ve ref id means built-in functions or variables.
  // Add more special function names here
  if (
    decl.contains("referencedDeclaration") &&
    !decl["referencedDeclaration"].is_null() &&
    decl["referencedDeclaration"].get<int>() >= 0)
    return true;

  if (!decl.contains("name"))
    return get_sol_builtin_ref(decl, new_expr);

  const std::string blt_name = decl["name"].get<std::string>();
  std::string name;
  std::string id;

  // "require" keyword is virtually identical to "assume"
  if (
    blt_name == "require" || blt_name == "revert" ||
    blt_name == "__ESBMC_assume" || blt_name == "__VERIFIER_assume")
    name = "__ESBMC_assume";
  else if (
    blt_name == "assert" || blt_name == "__ESBMC_assert" ||
    blt_name == "__VERIFIER_assert")
    name = "assert";
  else
    //! assume it's a solidity built-in func
    return get_sol_builtin_ref(decl, new_expr);
  id = "c:@F@" + name;

  if (name == "__ESBMC_assume")
  {
    assert(context.find_symbol(id) != nullptr);
    new_expr = symbol_expr(*context.find_symbol(id));
  }
  else
  {
    // assert
    typet type;
    code_typet convert_type;
    typet return_type;
    return_type = bool_t;
    convert_type.return_type() = std::move(return_type);
    type = std::move(convert_type);

    new_expr = exprt("symbol", type);
    new_expr.identifier(id);
    new_expr.name(name);

    locationt loc;
    get_location_from_node(decl, loc);
    new_expr.location() = std::move(loc);
    if (current_functionDecl)
      new_expr.location().function(current_functionName);
  }

  return false;
}

/*
  check if it's a solidity built-in function
  - if so, get the function definition reference, assign to new_expr and return
  false
  - if not, return true
*/
bool solidity_convertert::get_sol_builtin_ref(
  const nlohmann::json expr,
  exprt &new_expr)
{
  log_debug(
    "solidity",
    "\t@@@ expecting solidity builtin ref, got nodeType={}",
    expr["nodeType"].get<std::string>());
  // get the reference from the pre-populated symbol table
  // note that this could be either vars or funcs.
  assert(expr.contains("nodeType"));
  locationt l;
  get_location_from_node(expr, l);

  if (expr["nodeType"].get<std::string>() == "FunctionCall")
  {
    //  e.g. gasleft() <=> c:@F@gasleft
    if (expr["expression"]["nodeType"].get<std::string>() != "Identifier")
      // this means it's not a builtin function
      return true;

    // a declaration in the source shadows the builtin of the same name
    const nlohmann::json &callee = expr["expression"];
    if (
      !check_intrinsic_function(callee) &&
      callee.contains("referencedDeclaration") &&
      callee["referencedDeclaration"].is_number_integer() &&
      callee["referencedDeclaration"].get<int>() >= 0)
      return true;

    std::string name = expr["expression"]["name"].get<std::string>();
    std::string id = "c:@F@" + name;
    if (context.find_symbol(id) == nullptr)
      return true;
    const symbolt &sym = *context.find_symbol(id);
    new_expr = symbol_expr(sym);
  }
  else if (expr["nodeType"].get<std::string>() == "MemberAccess")
  {
    // e.g. string.concat() <=> c:@string_concat
    std::string bs;
    if (expr.contains("memberName"))
    {
      // assume it's the no-basename type
      // e.g. address(this).balance, type(uint256).max
      std::string name = expr["memberName"];
      if (name == "max" || name == "min")
      {
        exprt dump;
        if (get_expr(expr["expression"], dump))
          return true;
        SolidityGrammar::SolType sol_st = get_sol_type(dump.type());
        if (sol_st == SolidityGrammar::SolType::ENUM)
        {
          size_t count;
          if (
            get_enum_member_count(
              expr["expression"]["typeDescriptions"], count))
            return true;
          new_expr = from_integer(name == "max" ? count - 1 : 0, dump.type());
          new_expr.location() = std::move(l);
          return false;
        }
        // extract integer width: e.g. UINT8 => "UINT" + "8"
        std::string sol_str = SolidityGrammar::sol_type_to_str(sol_st);
        std::string type = (sol_str[0] == 'U') ? "UINT" : "INT";
        std::string width = sol_str.substr(type.size());
        exprt is_signed =
          type == "INT" ? exprt(true_exprt()) : exprt(false_exprt());

        side_effect_expr_function_callt call;
        if (name == "max")
          get_library_function_call_no_args(
            "_max", "c:@F@_max", unsignedbv_typet(256), l, call);
        else
          get_library_function_call_no_args(
            "_min", "c:@F@_min", unsignedbv_typet(256), l, call);
        call.arguments().push_back(constant_exprt(
          integer2binary(string2integer(width), bv_width(uint_type())),
          width,
          uint_type()));
        call.arguments().push_back(is_signed);

        new_expr = std::move(call);
        new_expr.location() = std::move(l);
        return false;
      }
      else if (name == "creationCode" || name == "runtimeCode")
      {
        // nondet Bytes
        get_library_function_call_no_args(
          "_" + name, "c:@F@_" + name, uint_type(), l, new_expr);
        new_expr.location() = std::move(l);
        return false;
      }
      else if (name == "interfaceId")
      {
        // type(I).interfaceId — nondet bytes4 (over-approximate)
        get_library_function_call_no_args(
          "_interfaceId",
          "c:@F@_interfaceId",
          unsignedbv_typet(32),
          l,
          new_expr);
        new_expr.location() = std::move(l);
        return false;
      }
      else if (name == "name")
      {
        // type(C).name returns the contract name as a string literal
        std::string ts = expr["expression"]["typeDescriptions"]["typeString"]
                           .get<std::string>();
        // Extract name from "type(contract MyContract)" or "type(interface I)"
        std::string cname;
        auto pos = ts.rfind(' ');
        if (pos != std::string::npos && ts.back() == ')')
          cname = ts.substr(pos + 1, ts.size() - pos - 2);
        else
          cname = ts;

        new_expr = string_constantt(cname);
        new_expr.location() = std::move(l);
        return false;
      }
      else if (name == "wrap" || name == "unwrap")
      {
        // do nothhing, return operands
        std::string udv = expr["expression"]["name"].get<std::string>();
        assert(UserDefinedVarMap.count(udv) > 0);
        typet t = UserDefinedVarMap[udv];
        new_expr = typecast_exprt(t); // we will set the op0 later
        new_expr.location() = std::move(l);
        return false;
      }
      else if (name == "length")
      {
        exprt base;
        if (get_expr(expr["expression"], base))
          return true;
        typet base_t;
        if (
          get_type_description(expr["expression"]["typeDescriptions"], base_t))
          return true;
        SolidityGrammar::SolType solt = get_sol_type(base_t);
        if (is_mapping_array_handle(base_t))
          new_expr = get_mapping_array_member(base, base_t, name, l);
        else if (
          solt == SolidityGrammar::SolType::ARRAY ||
          solt == SolidityGrammar::SolType::ARRAY_LITERAL ||
          solt == SolidityGrammar::SolType::DYNARRAY)
        {
          // mapping array: return the auxiliary _length variable
          if (
            solt == SolidityGrammar::SolType::DYNARRAY &&
            get_sol_mapping_array(base_t))
          {
            assert(base.is_symbol());
            std::string len_id =
              base.identifier().as_string() + "_mapping_arr_len";
            const symbolt *len_sym = ns.lookup(len_id);
            assert(len_sym);
            new_expr = symbol_expr(*len_sym);
          }
          // dynarray state var: return the auxiliary _dynarray_len variable
          else if (
            solt == SolidityGrammar::SolType::DYNARRAY && base.is_symbol() &&
            get_sol_dynarray_state(base.type()))
          {
            assert(base.is_symbol());
            std::string len_id =
              base.identifier().as_string() + "_dynarray_len";
            const symbolt *len_sym = ns.lookup(len_id);
            assert(len_sym);
            new_expr = symbol_expr(*len_sym);
          }
          // dynamic array (pointer model)
          else if (solt == SolidityGrammar::SolType::DYNARRAY)
          {
            side_effect_expr_function_callt length_expr;
            get_library_function_call_no_args(
              "_ESBMC_array_length",
              "c:@F@_ESBMC_array_length",
              uint_type(),
              l,
              length_expr);
            length_expr.arguments().push_back(base);
            new_expr = std::move(length_expr);
          }
          else
          {
            // static array:  uint[2] arr; arr.length = 2;
            std::string arr_size = get_sol_array_size(base_t);
            assert(!arr_size.empty());
            new_expr = constant_exprt(
              integer2binary(string2integer(arr_size), bv_width(uint_type())),
              arr_size,
              uint_type());
          }
        }
        else if (is_bytesN_type(base_t))
          new_expr =
            from_integer(std::stoul(get_sol_bytesn_size(base_t)), size_type());
        else if (is_bytes_type(base_t) && !is_byte_type(base.type()))
          // msg.data, address(x).code, type(C).creationCode: the models only
          // give an opaque integer, so any length is possible
          get_nondet_expr(size_type(), new_expr);
        else if (is_byte_type(base_t))
          new_expr = member_exprt(base, "length", size_type());
        else
        {
          log_error(
            "Unexpected length of {} type",
            SolidityGrammar::sol_type_to_str(solt));
          return true;
        }
        new_expr.location() = std::move(l);
        return false;
      }
      else if (name == "push" || name == "pop")
      {
        exprt base;
        if (get_expr(expr["expression"], base))
          return true;

        typet base_t;
        if (
          get_type_description(expr["expression"]["typeDescriptions"], base_t))
          return true;

        SolidityGrammar::SolType solt = get_sol_type(base_t);

        locationt l;
        get_location_from_node(expr, l);

        if (is_mapping_array_handle(base_t))
          new_expr = get_mapping_array_member(base, base_t, name, l);
        else if (
          solt == SolidityGrammar::SolType::DYNARRAY &&
          get_sol_mapping_array(base_t))
        {
          // mapping(K=>V)[]: push increments length, pop decrements.
          assert(base.is_symbol());
          std::string len_id =
            base.identifier().as_string() + "_mapping_arr_len";
          const symbolt *len_sym = ns.lookup(len_id);
          assert(len_sym);
          exprt len_ref = symbol_expr(*len_sym);
          exprt one = constant_exprt(
            integer2binary(1, bv_width(unsignedbv_typet(256))),
            "1",
            unsignedbv_typet(256));
          if (name == "push")
          {
            // length++
            new_expr = side_effect_exprt("assign", len_ref.type());
            new_expr.operands().push_back(len_ref);
            new_expr.operands().push_back(
              gen_binary("+", unsignedbv_typet(256), len_ref, one));
          }
          else
          {
            // length--
            new_expr = side_effect_exprt("assign", len_ref.type());
            new_expr.operands().push_back(len_ref);
            new_expr.operands().push_back(
              gen_binary("-", unsignedbv_typet(256), len_ref, one));
          }
        }
        else if (
          solt == SolidityGrammar::SolType::DYNARRAY && base.is_symbol() &&
          get_sol_dynarray_state(base.type()))
        {
          // Dynarray state var: write element at len, then increment len
          assert(base.is_symbol());
          std::string len_id = base.identifier().as_string() + "_dynarray_len";
          const symbolt *len_sym = ns.lookup(len_id);
          assert(len_sym);
          exprt len_ref = symbol_expr(*len_sym);
          exprt one = constant_exprt(
            integer2binary(1, bv_width(unsignedbv_typet(256))),
            "1",
            unsignedbv_typet(256));
          if (name == "push")
          {
            // Get the push argument value
            const nlohmann::json &func =
              find_last_parent(src_ast_json["nodes"], expr);
            assert(!func.empty());

            typet elem_type = base_t.subtype();

            // items[len] = value
            exprt idx_expr = index_exprt(base, len_ref, elem_type);
            exprt assign_elem = side_effect_exprt("assign", elem_type);

            if (func["arguments"].size() == 0)
            {
              // push() with no args: zero value
              exprt zero_val = gen_zero(elem_type);
              assign_elem.copy_to_operands(idx_expr, zero_val);
            }
            else
            {
              exprt val;
              if (get_expr(func["arguments"][0], expr["argumentTypes"][0], val))
                return true;
              val = make_struct_with_own_arrays(val, true, l);
              c_implicit_typecast(val, elem_type, ns);
              assign_elem.copy_to_operands(idx_expr, val);
            }
            convert_expression_to_code(assign_elem);
            move_to_front_block(assign_elem);

            // len = len + 1
            new_expr = side_effect_exprt("assign", len_ref.type());
            new_expr.operands().push_back(len_ref);
            new_expr.operands().push_back(
              gen_binary("+", unsignedbv_typet(256), len_ref, one));
          }
          else
          {
            // pop: len = len - 1
            new_expr = side_effect_exprt("assign", len_ref.type());
            new_expr.operands().push_back(len_ref);
            new_expr.operands().push_back(
              gen_binary("-", unsignedbv_typet(256), len_ref, one));
          }
        }
        else if (
          solt == SolidityGrammar::SolType::ARRAY ||
          solt == SolidityGrammar::SolType::ARRAY_LITERAL ||
          solt == SolidityGrammar::SolType::DYNARRAY)
        {
          // Original array push/pop logic (pointer-based model)
          assert(base_t.has_subtype());
          exprt size_of;
          get_size_of_expr(base_t.subtype(), size_of);

          const nlohmann::json &func =
            find_last_parent(src_ast_json["nodes"], expr);
          assert(!func.empty());
          exprt args;
          if (func["arguments"].size() == 0)
          {
            // Generate a default value for the element type
            exprt default_value = gen_zero(base_t.subtype());
            std::string aux_name = "_tmpzero#" + std::to_string(aux_counter++);
            std::string aux_id;
            std::string cname;
            get_current_contract_name(expr, cname);
            assert(!cname.empty());
            if (current_functionDecl)
              aux_id = "sol:@C@" + cname + "@F@" + current_functionName + "@" +
                       aux_name + "#" + std::to_string(aux_counter++);
            else
              aux_id = "sol:@C@" + cname + "@" + aux_name + "#" +
                       std::to_string(aux_counter++);

            symbolt aux_sym;
            get_default_symbol(
              aux_sym,
              get_modulename_from_path(absolute_path),
              base_t.subtype(),
              aux_name,
              aux_id,
              l);
            aux_sym.lvalue = true;
            aux_sym.file_local = true;

            auto &inserted = *move_symbol_to_context(aux_sym);
            inserted.set_value(migrate_expr(default_value));

            code_declt decl(symbol_expr(inserted));
            decl.operands().push_back(default_value);
            move_to_front_block(decl);

            args = address_of_exprt(symbol_expr(inserted));
          }
          else
          {
            if (get_expr(func["arguments"][0], expr["argumentTypes"][0], args))
              return true;

            std::string aux_name = "_idx#" + std::to_string(aux_counter++);
            std::string aux_id;
            std::string cname;
            get_current_contract_name(expr, cname);
            assert(!cname.empty());
            if (current_functionDecl)
              aux_id = "sol:@C@" + cname + "@F@" + current_functionName + "@" +
                       aux_name + "#" + std::to_string(aux_counter++);
            else
              aux_id = "sol:@C@" + cname + "@" + aux_name + "#" +
                       std::to_string(aux_counter++);
            symbolt aux_idx;
            get_default_symbol(
              aux_idx,
              get_modulename_from_path(absolute_path),
              args.type(),
              aux_name,
              aux_id,
              l);
            auto &added_aux = *move_symbol_to_context(aux_idx);
            code_declt decl(symbol_expr(added_aux));
            added_aux.set_value(migrate_expr(args));
            decl.operands().push_back(args);
            move_to_front_block(decl);
            args = address_of_exprt(symbol_expr(added_aux));
          }

          side_effect_expr_function_callt mem;
          get_library_function_call_no_args(
            "_ESBMC_array_" + name,
            "c:@F@_ESBMC_array_" + name,
            empty_typet(),
            l,
            mem);

          if (name == "push")
          {
            mem.arguments().push_back(base);
            mem.arguments().push_back(args);
            mem.arguments().push_back(size_of);
          }
          else
          {
            mem.arguments().push_back(base);
            mem.arguments().push_back(size_of);
          }

          new_expr = std::move(mem);
        }
        else if (is_bytes_type(base_t))
        {
          // Support for bytes.push / bytes.pop
          side_effect_expr_function_callt mem;
          std::string fname =
            (name == "push") ? "bytes_dynamic_push" : "bytes_dynamic_pop";
          get_library_function_call_no_args(
            fname, "c:@F@" + fname, empty_typet(), l, mem);

          const exprt pool_member = get_dynamic_pool();
          mem.arguments().push_back(address_of_exprt(base));
          if (name == "push")
          {
            exprt value_expr;
            const nlohmann::json &func =
              find_last_parent(src_ast_json["nodes"], expr);
            assert(!func.empty());

            if (func["arguments"].size() == 0)
              // x.push() == x.push(0x00)
              value_expr = gen_zero(uint_type());
            else
            {
              const nlohmann::json bytes1 = {
                {"typeIdentifier", "t_bytes1"}, {"typeString", "bytes1"}};
              const nlohmann::json &arg_type = expr["argumentTypes"][0];
              const bool is_string =
                arg_type["typeIdentifier"].get<std::string>().starts_with(
                  "t_stringliteral_");
              if (
                get_expr(
                  func["arguments"][0],
                  is_string ? bytes1 : arg_type,
                  value_expr))
                return true;
              if (is_bytesN_type(value_expr.type()))
                convert_type_expr(ns, value_expr, unsigned_char_type(), expr);
            }

            // push value must be byte-sized
            if (value_expr.type() != unsigned_char_type())
              c_implicit_typecast(value_expr, unsigned_char_type(), ns);
            mem.arguments().push_back(value_expr);
          }
          mem.arguments().push_back(pool_member);

          new_expr = std::move(mem);
        }
        else
        {
          log_error(
            "Unexpected .{}() on non-array/bytes type: {}",
            name,
            SolidityGrammar::sol_type_to_str(solt));
          return true;
        }
        new_expr.location() = std::move(l);
        return false;
      }
      else if (name == "concat")
      {
        // string.concat(...) or bytes.concat(...)
        // Determine base type name from the ElementaryTypeNameExpression
        std::string base_name;
        if (
          expr["expression"].contains("typeName") &&
          expr["expression"]["typeName"].contains("name"))
          base_name = expr["expression"]["typeName"]["name"].get<std::string>();
        else if (expr["expression"].contains("name"))
          base_name = expr["expression"]["name"].get<std::string>();
        else
          return true;

        // Get arguments from parent FunctionCall node
        const nlohmann::json &func_call =
          find_last_parent(src_ast_json["nodes"], expr);
        assert(!func_call.empty() && func_call.contains("arguments"));

        const auto &args_json = func_call["arguments"];
        size_t nargs = args_json.size();
        if (nargs < 2)
          return true;

        // Convert all arguments
        std::vector<exprt> args;
        for (const auto &arg : args_json)
        {
          exprt a;
          if (get_expr(arg, arg["typeDescriptions"], a))
            return true;
          args.push_back(a);
        }

        if (base_name == "string")
        {
          // string.concat: fold N-ary into nested binary string_concat calls
          const symbolt *sym = context.find_symbol("c:@F@string_concat");
          if (!sym)
            return true;

          side_effect_expr_function_callt first;
          get_library_function_call_no_args(
            "string_concat", "c:@F@string_concat", sym->get_type(), l, first);
          first.arguments().push_back(args[0]);
          first.arguments().push_back(args[1]);

          exprt result = first;
          for (size_t i = 2; i < nargs; i++)
          {
            side_effect_expr_function_callt next;
            get_library_function_call_no_args(
              "string_concat", "c:@F@string_concat", sym->get_type(), l, next);
            next.arguments().push_back(result);
            next.arguments().push_back(args[i]);
            result = next;
          }
          new_expr = std::move(result);
        }
        else if (base_name == "bytes")
        {
          // bytes.concat: fold into nested binary bytes_dynamic_concat calls
          const exprt pool_member = get_dynamic_pool();

          const symbolt *sym = context.find_symbol("c:@F@bytes_dynamic_concat");
          if (!sym)
            return true;

          side_effect_expr_function_callt first;
          get_library_function_call_no_args(
            "bytes_dynamic_concat",
            "c:@F@bytes_dynamic_concat",
            sym->get_type(),
            l,
            first);
          first.arguments().push_back(args[0]);
          first.arguments().push_back(args[1]);
          first.arguments().push_back(pool_member);

          exprt result = first;
          for (size_t i = 2; i < nargs; i++)
          {
            side_effect_expr_function_callt next;
            get_library_function_call_no_args(
              "bytes_dynamic_concat",
              "c:@F@bytes_dynamic_concat",
              sym->get_type(),
              l,
              next);
            next.arguments().push_back(result);
            next.arguments().push_back(args[i]);
            next.arguments().push_back(pool_member);
            result = next;
          }
          new_expr = std::move(result);
        }
        else
          return true;

        new_expr.location() = std::move(l);
        return false;
      }
    }
    if (expr["expression"].contains("name"))
      bs = expr["expression"]["name"].get<std::string>();
    else if (
      expr["expression"].contains("typeName") &&
      expr["expression"]["typeName"].contains("name"))
      bs = expr["expression"]["typeName"]["name"].get<std::string>();
    else
      // cannot get bs name;
      return true;

    std::string mem = expr["memberName"].get<std::string>();
    std::string id_var = "c:@" + bs + "_" + mem;
    std::string id_func = "c:@F@" + bs + "_" + mem;
    if (context.find_symbol(id_var) != nullptr)
    {
      symbolt &sym = *context.find_symbol(id_var);

      if (sym.get_value().is_empty() || sym.get_value().is_zero())
      {
        // update: set the value to rand (default 0）
        // since all the current support built-in vars are uint type.
        // we just set the value to c:@F@nondet_uint
        symbolt &r = *context.find_symbol("c:@F@nondet_uint");
        sym.set_value(r.get_value());
      }
      new_expr = symbol_expr(sym);
    }

    else if (context.find_symbol(id_func) != nullptr)
      new_expr = symbol_expr(*context.find_symbol(id_func));
    else
      return true;
  }
  else
    return true;

  new_expr.location() = std::move(l);
  return false;
}
