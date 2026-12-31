/// \file solidity_convert_expr.cpp
/// \brief Expression conversion for the Solidity frontend.
///
/// Converts Solidity expressions (binary/unary operations, assignments,
/// conditional expressions, index access, member access, type conversions,
/// function calls, and identifier references) from the solc JSON AST into
/// ESBMC's irep2 expression tree.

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

bool solidity_convertert::get_expr(const nlohmann::json &expr, exprt &new_expr)
{
  return get_expr(expr, nullptr, new_expr);
}

/**
 * @brief Populate the out parameter with the expression based on
 * the solidity expression grammar.
 *
 * More specifically, parse each expression in the AST json and
 * convert it to a exprt ("new_expr"). The expression may have sub-expression
 *
 * !Always check if the expression is a Literal before calling get_expr
 * !Unless you are 100% sure it will not be a constant
 *
 * This function is called through two paths:
 * 1. get_non_function_decl => get_var_decl => get_expr
 * 2. get_non_function_decl => get_function_definition => get_statement =>
 * get_expr
 *
 * @param expr The expression that is to be converted to the IR
 * @param literal_type Type information ast to create the the literal
 * type in the IR (only needed for when the expression is a literal).
 * A literal_type is a "typeDescriptions" ast_node.
 * we need this due to some info is missing in the child node.
 * @param new_expr Out parameter to hold the conversion
 * @return true iff the conversion has failed
 * @return false iff the conversion was successful
 */
bool solidity_convertert::get_expr(
  const nlohmann::json &expr,
  const nlohmann::json &literal_type,
  exprt &new_expr)
{
  assert(literal_type.is_null() || !literal_type.contains("typeDescriptions"));
  // For rule expression
  // We need to do location settings to match clang C's number of times to set
  // the locations when recurring
  locationt location;
  get_start_location_from_stmt(expr, location);

  std::string current_contractName;
  get_current_contract_name(expr, current_contractName);

  SolidityGrammar::ExpressionT type = SolidityGrammar::get_expression_t(expr);
  log_debug(
    "solidity",
    "  @@@ got Expr: SolidityGrammar::ExpressionT::{}",
    SolidityGrammar::expression_to_str(type));

  switch (type)
  {
  case SolidityGrammar::ExpressionT::BinaryOperatorClass:
  {
    if (get_binary_operator_expr(expr, new_expr))
      return true;

    break;
  }
  case SolidityGrammar::ExpressionT::UnaryOperatorClass:
  {
    if (get_unary_operator_expr(expr, literal_type, new_expr))
      return true;
    break;
  }
  case SolidityGrammar::ExpressionT::ConditionalOperatorClass:
  {
    // for Ternary Operator (...?...:...) only
    if (get_conditional_operator_expr(expr, new_expr))
      return true;
    break;
  }
  case SolidityGrammar::ExpressionT::DeclRefExprClass:
  {
    if (get_decl_ref_expr(expr, new_expr))
      return true;
    break;
  }
  case SolidityGrammar::ExpressionT::LiteralWithRational:
  {
    // extract integer literal
    std::string typeString = expr["typeDescriptions"]["typeString"];
    // Remove "int_const " prefix
    std::string value_str = typeString.substr(10);

    BigInt z_ext_value = string2integer(value_str);
    unsignedbv_typet type(256);
    new_expr = constant_exprt(
      integer2binary(z_ext_value, bv_width(type)),
      integer2string(z_ext_value),
      type);

    break;
  }
  case SolidityGrammar::ExpressionT::Literal:
  {
    if (get_literal_expr(expr, literal_type, new_expr))
      return true;
    break;
  }
  case SolidityGrammar::ExpressionT::LiteralWithWei:
  case SolidityGrammar::ExpressionT::LiteralWithGwei:
  case SolidityGrammar::ExpressionT::LiteralWithSzabo:
  case SolidityGrammar::ExpressionT::LiteralWithFinney:
  case SolidityGrammar::ExpressionT::LiteralWithEther:
  case SolidityGrammar::ExpressionT::LiteralWithSeconds:
  case SolidityGrammar::ExpressionT::LiteralWithMinutes:
  case SolidityGrammar::ExpressionT::LiteralWithHours:
  case SolidityGrammar::ExpressionT::LiteralWithDays:
  case SolidityGrammar::ExpressionT::LiteralWithWeeks:
  case SolidityGrammar::ExpressionT::LiteralWithYears:
  {
    // e.g. _ESBMC_ether(1);
    assert(expr.contains("subdenomination"));
    std::string unit_name = expr["subdenomination"];

    nlohmann::json node = expr; // do copy
    // remove unit
    //! note that this will leads to "failed to get current contract name" error
    // however, since this can only be int_literal, we should be safe to do so
    node.erase("subdenomination");
    exprt l_expr;
    if (get_expr(node, literal_type, l_expr))
      return true;

    std::string f_name = "_ESBMC_" + unit_name;
    std::string f_id = "c:@F@" + f_name;

    side_effect_expr_function_callt call;
    get_library_function_call_no_args(
      f_name, f_id, unsignedbv_typet(256), location, call);
    call.arguments().push_back(l_expr);

    new_expr = std::move(call);
    break;
  }
  case SolidityGrammar::ExpressionT::Tuple:
  {
    if (get_tuple_expr(expr, literal_type, new_expr))
      return true;
    break;
  }
  case SolidityGrammar::ExpressionT::CallOptionsExprClass:
  {
    // e.g.
    // 1.
    // address(tmp).call{gas: 1000000, value: 1
    // ether}(abi.encodeWithSignature("register(string)", "MyName")); 2.
    // function foo(uint a, uint b) public pure returns (uint) {
    //   return a + b;
    // }
    // function callFoo() public pure returns (uint) {
    //     return foo({a: 1, b: 2});
    // }
    assert(expr.contains("expression"));
    nlohmann::json callee_expr_json = expr["expression"];

    // Extract only the "value" option by matching names[].
    // The AST has parallel arrays: names=["value","gas"],
    // options=[expr1,expr2]. We look up "value" by name so the order doesn't
    // matter.
    nlohmann::json value_opts = empty_json;
    if (expr.contains("names") && expr.contains("options"))
    {
      const auto &names = expr["names"];
      const auto &opts = expr["options"];
      for (size_t i = 0; i < names.size(); ++i)
      {
        if (names[i] == "value")
        {
          value_opts = nlohmann::json::array();
          value_opts.push_back(opts[i]);
          break;
        }
      }
    }

    if (SolidityGrammar::is_address_member_call(callee_expr_json))
    {
      if (!is_bound)
      {
        if (get_unbound_expr(expr, current_contractName, new_expr))
          return true;

        symbolt dump;
        get_llc_ret_tuple(dump);
        new_expr = symbol_expr(dump);
      }
      else
      {
        if (get_expr(callee_expr_json, value_opts, new_expr))
          return true;
      }
    }
    else
    {
      if (!is_bound)
      {
        if (get_unbound_expr(expr, current_contractName, new_expr))
          return true;

        break;
      }
      else
      {
        // e.g. target.deposit{value: msg.value}();
        exprt memcall;
        // target.deposit
        if (get_expr(callee_expr_json, value_opts, memcall))
          return true;

        new_expr = std::move(memcall);
      }
    }

    break;
  }
  case SolidityGrammar::ExpressionT::CallExprClass:
  {
    if (get_call_expr(expr, literal_type, new_expr))
      return true;
    break;
  }
  case SolidityGrammar::ExpressionT::ContractMemberCall:
  {
    if (get_contract_member_call_expr(expr, literal_type, new_expr))
      return true;
    break;
  }
  case SolidityGrammar::ExpressionT::ImplicitCastExprClass:
  {
    if (get_cast_expr(expr, new_expr, literal_type))
      return true;
    break;
  }
  case SolidityGrammar::ExpressionT::IndexAccess:
  {
    if (get_index_access_expr(expr, literal_type, new_expr))
      return true;
    break;
  }
  case SolidityGrammar::ExpressionT::IndexRangeAccess:
  {
    if (get_index_range_access_expr(expr, literal_type, new_expr))
      return true;
    break;
  }
  case SolidityGrammar::ExpressionT::NewExpression:
  {
    if (get_new_object_expr(expr, literal_type, new_expr))
      return true;
    break;
  }

  // 1. ContractMemberCall: contractInstance.call()
  //                        contractInstanceArray[0].call()
  //                        contractInstance.x
  //    this should be handled in CallExprClass
  // 2. StructMemberCall: struct.member
  // 3. EnumMemberCall: enum.member
  // 4. AddressMemberCall: tx.origin, msg.sender, ...
  case SolidityGrammar::ExpressionT::StructMemberCall:
  {
    assert(expr.contains("expression"));
    const nlohmann::json caller_expr_json = expr["expression"];

    exprt base;
    if (get_expr(caller_expr_json, base))
      return true;

    const int struct_var_id = expr["referencedDeclaration"].get<int>();
    const nlohmann::json &struct_var_ref = find_decl_ref(struct_var_id);
    if (struct_var_ref == empty_json)
    {
      log_error("cannot find struct member reference");
      return true;
    }
    exprt comp;
    if (get_var_decl_ref(struct_var_ref, true, comp))
      return true;

    assert(comp.name() == expr["memberName"]);

    // If the member is a mapping (infinite array in --bound mode),
    // it was skipped from the struct type definition (breaks padding/gen_zero).
    // Redirect to a global infinite array keyed by the struct variable path.
    if (
      get_sol_type(comp.type()) == SolidityGrammar::SolType::MAPPING &&
      comp.type().is_array())
    {
      // Build path: base_name + "$" + field_name
      std::string base_name;
      if (caller_expr_json.contains("name"))
        base_name = caller_expr_json["name"].get<std::string>();
      else if (caller_expr_json.contains("memberName"))
        base_name = caller_expr_json["memberName"].get<std::string>();
      else
        base_name = std::to_string(expr["referencedDeclaration"].get<int>());

      std::string field_name = expr["memberName"].get<std::string>();
      std::string path_name = base_name + "$" + field_name;

      std::string current_cName;
      get_current_contract_name(expr, current_cName);

      std::string arr_name;
      std::string arr_id;
      get_mapping_inf_arr_name(current_cName, path_name, arr_name, arr_id);

      if (context.find_symbol(arr_id) == nullptr)
      {
        locationt loc;
        get_start_location_from_stmt(expr, loc);
        std::string mod = get_modulename_from_path(absolute_path);

        // Populate the array subtype by walking the valueType chain,
        // same as get_var_decl() does for direct mapping state variables.
        typet arr_t = comp.type();
        assert(struct_var_ref.contains("typeName"));
        {
          typet *cur_type = &arr_t;
          const nlohmann::json *cur_node = &struct_var_ref["typeName"];
          while (true)
          {
            const auto &val_json = (*cur_node)["valueType"];
            typet val_t;
            if (get_type_description(val_json["typeDescriptions"], val_t))
              return true;
            cur_type->subtype() = val_t;

            if (
              get_sol_type(val_t) == SolidityGrammar::SolType::MAPPING &&
              val_t.is_array())
            {
              cur_type = &cur_type->subtype();
              cur_node = &val_json;
            }
            else
              break;
          }
        }

        symbolt arr_sym;
        get_default_symbol(arr_sym, mod, arr_t, arr_name, arr_id, loc);
        arr_sym.static_lifetime = true;
        arr_sym.file_local = true;
        arr_sym.lvalue = true;
        auto &added = *move_symbol_to_context(arr_sym);
        added.set_value(gen_zero(get_complete_type(arr_t, ns), true));
      }

      new_expr = symbol_expr(*context.find_symbol(arr_id));
      break;
    }

    new_expr = member_exprt(base, comp.name(), comp.type());

    break;
  }
  case SolidityGrammar::ExpressionT::EnumMemberCall:
  {
    assert(expr.contains("expression"));
    const int enum_id = expr["referencedDeclaration"].get<int>();
    const nlohmann::json &enum_member_ref =
      find_node_by_id(src_ast_json, enum_id);
    if (enum_member_ref == empty_json)
    {
      log_error("cannot find enum member reference for id {}", enum_id);
      return true;
    }

    if (get_enum_member_ref(enum_member_ref, new_expr))
      return true;

    break;
  }
  case SolidityGrammar::ExpressionT::AddressMemberCall:
  {
    // property: <address>.balance
    // function_call: <address>.transfer()
    // examples:
    // 1. address(this).balance;
    // 2.  A tmp = new A();
    //    address(tmp).balance;
    // 3. address x;
    //    x.balance;
    //    msg.sender.balance;
    //! Note that member call like msg.sender will not be handled here
    // The main difference is that, for case 1 we do not need to guess the
    // contract instance While in case 2, we need to utilize over-approximate
    // modelling to bind the all possible instance
    //
    // algo:
    // 1. we add the property and function to the contract definition (not
    // handled here)
    // 2. we create an auxiliary mapping to store the <addr,
    // contract-instance-ptr> pair (not handled here)
    // 3. For case 2, where we only have the address, we need to obtain the
    // object from the mapping For case 1: => this->balance For case 3: =>
    // tmp.balance
    const nlohmann::json &caller_expr_json = expr["expression"];
    const std::string mem_name = expr["memberName"].get<std::string>();

    SolidityGrammar::ExpressionT _type =
      SolidityGrammar::get_expression_t(caller_expr_json);
    log_debug(
      "solidity",
      "\t\t@@@ got = {}",
      SolidityGrammar::expression_to_str(_type));

    exprt base;
    switch (_type)
    {
    case SolidityGrammar::TypeConversionExpression:
    case SolidityGrammar::DeclRefExprClass:
    case SolidityGrammar::BuiltinMemberCall:
    {
      // e.g.
      // - address(msg.sender)
      if (get_expr(caller_expr_json, base))
        return true;
      break;
    }
    default:
    {
      log_error(
        "unexpected address member access, got {}",
        SolidityGrammar::expression_to_str(_type));
      return true;
    }
    }

    // case 1, which is a type conversion node
    if (is_low_level_call(mem_name))
    {
      if (!is_bound)
      {
        if (get_unbound_expr(expr, current_contractName, new_expr))
          return true;

        if (mem_name == "send")
          new_expr = nondet_bool_expr;
        else
        {
          // call, staticcall ...
          symbolt dump;
          get_llc_ret_tuple(dump);
          new_expr = symbol_expr(dump);
        }
      }
      else
      {
        if (
          get_bound_low_level_call(
            expr, literal_type, mem_name, base, new_expr))
          return true;
      }
    }
    else if (is_low_level_property(mem_name))
    {
      // property i.e balance/codehash
      if (!is_bound)
        new_expr = get_unknown_property_expr(mem_name, base, location);
      else
        get_builtin_property_expr(
          current_contractName, mem_name, base, location, new_expr);
    }
    else
    {
      log_error("unexpected address member access");
      return true;
    }

    break;
  }
  case SolidityGrammar::ExpressionT::LibraryMemberCall:
  case SolidityGrammar::ExpressionT::TypeMemberCall:
  {
    // TypeMemberCall
    // - A.call(); // A is a contract or library
    // - enum ActionChoices { GoLeft, GoRight, GoStraight, SitStill }
    //   ActionChoices constant defaultChoice = ActionChoices.GoStraight;
    exprt base;
    const nlohmann::json caller_expr_json = expr["expression"];
    typet t;
    if (get_type_description(caller_expr_json["typeDescriptions"], t))
      return true;
    const auto &func_ref =
      find_node_by_id(src_ast_json, expr["referencedDeclaration"].get<int>());

    if (get_sol_type(t) == SolidityGrammar::SolType::ENUM)
    {
      /*
      "expression": {
          "id": 12,
          "name": "ActionChoices",
          "nodeType": "Identifier",
          "overloadedDeclarations": [],
          "referencedDeclaration": 6,
          "typeDescriptions": {
              "typeIdentifier": "t_type$_t_enum$_ActionChoices_$6_$",
              "typeString": "type(enum test.ActionChoices)"
          }
      },
      "memberName": "GoStraight",
      "nodeType": "MemberAccess",
      "referencedDeclaration": 4,
      "typeDescriptions": {
          "typeIdentifier": "t_enum$_ActionChoices_$6",
          "typeString": "enum test.ActionChoices"
      }
      */
      if (get_enum_member_ref(func_ref, new_expr))
        return true;
      break;
    };

    const std::string ref_type = func_ref.value("nodeType", "");
    if (
      ref_type == "VariableDeclaration" || ref_type == "EventDefinition" ||
      ref_type == "ErrorDefinition" || ref_type == "StructDefinition")
    {
      // e.g. A.x, emit A.E(1), revert A.Err(1), L.S(1)
      // Prefer the copy of the declaration merged into the current contract.
      const nlohmann::json &scoped = find_decl_ref(func_ref["id"].get<int>());
      const nlohmann::json &decl = scoped.empty() ? func_ref : scoped;
      if (ref_type == "VariableDeclaration")
      {
        if (get_var_decl_ref(decl, true, new_expr))
          return true;
        break;
      }

      exprt callee;
      if (get_noncontract_decl_ref(decl, callee))
        return true;
      if (ref_type == "StructDefinition")
      {
        new_expr = std::move(callee);
        break;
      }

      side_effect_expr_function_callt call;
      if (
        get_library_function_call(
          callee,
          to_code_type(callee.type()).return_type(),
          decl,
          find_last_parent(src_ast_json["nodes"], expr),
          call))
        return true;
      new_expr = std::move(call);
      break;
    }

    if (get_expr(caller_expr_json, literal_type, base))
      return true;

    side_effect_expr_function_callt call;

    const nlohmann::json &args_json =
      find_last_parent(src_ast_json["nodes"], expr);
    assert(args_json.contains("arguments"));
    bool is_using_for =
      !(base.is_code() &&
        get_sol_type(base.type()) == SolidityGrammar::SolType::LIBRARY);
    if (get_library_function_call(func_ref, args_json, call, is_using_for))
      return true;

    if (is_using_for)
      // this means it is a using for library
      call.arguments().insert(call.arguments().begin(), base);

    new_expr = copy_back_storage_args(func_ref, call);
    break;
  }
  case SolidityGrammar::ExpressionT::BuiltinMemberCall:
  {
    if (get_sol_builtin_ref(expr, new_expr))
      return true;
    break;
  }
  case SolidityGrammar::ExpressionT::TypePropertyExpression:
  {
    // e.g.
    // Integers: 'type(uint256)'.max/min
    // Contracts: 'type(MyContract)'.creationCode/runtimecode

    // create a dump expr with no value, but set the correct type
    assert(
      expr.contains("expression") &&
      expr["expression"].contains("argumentTypes"));
    const auto &json = expr["expression"]["argumentTypes"];

    /*
    e.g.
      "argumentTypes": [
          {
              "typeIdentifier": "t_type$_t_int256_$",
              "typeString": "type(int256)"
          }
      ],
    */
    typet t;
    if (get_type_description(json[0], t))
      return true;

    exprt dump;
    dump.type() = std::move(t);

    new_expr = std::move(dump);
    break;
  }
  case SolidityGrammar::ExpressionT::TypeConversionExpression:
  {
    // perform type conversion
    // e.g.
    // address payable public owner = payable(msg.sender);
    // or
    // uint32 a = 0x432178;
    // uint16 b = uint16(a); // b will be 0x2178 now

    assert(expr.contains("expression"));
    const nlohmann::json conv_expr = expr["expression"];
    typet type;
    exprt from_expr;

    // 1. get source expr
    //! assume: only one argument
    assert(expr["arguments"].size() == 1);
    // A literal takes the type of this conversion: in bytes32(bytes4(0x1234))
    // the type wanted from the outer one does not apply to it.
    const nlohmann::json &arg = expr["arguments"][0];
    const nlohmann::json &arg_type = arg.value("nodeType", "") == "Literal"
                                       ? expr["typeDescriptions"]
                                       : arg["typeDescriptions"];
    if (get_expr(arg, arg_type, from_expr))
      return true;

    // 2. get target type
    if (get_type_description(conv_expr["typeDescriptions"], type))
      return true;

    // 3. generate the type casting expr
    if (
      get_sol_type(type) == SolidityGrammar::SolType::ENUM &&
      get_sol_type(from_expr.type()) != SolidityGrammar::SolType::ENUM)
    {
      // Converting an integer without a matching member reverts. The check is
      // in the call so that it only happens when the operand is evaluated.
      size_t count;
      if (get_enum_member_count(expr["typeDescriptions"], count))
        return true;
      side_effect_expr_function_callt call;
      get_library_function_call_no_args(
        "_ESBMC_to_enum",
        "c:@F@_ESBMC_to_enum",
        unsignedbv_typet(256),
        location,
        call);
      c_implicit_typecast(from_expr, unsignedbv_typet(256), ns);
      call.arguments().push_back(from_expr);
      call.arguments().push_back(from_integer(count, unsignedbv_typet(256)));
      from_expr = std::move(call);
    }
    convert_type_expr(ns, from_expr, type, expr);

    new_expr = std::move(from_expr);
    break;
  }
  case SolidityGrammar::ExpressionT::NullExpr:
  {
    // e.g. (, x) = (1, 2);
    // the first component in lhs is nil
    new_expr = nil_exprt();
    break;
  }
  default:
  {
    log_error(
      "Unimplemented expression type: {}",
      SolidityGrammar::expression_to_str(type));
    return true;
  }
  }

  new_expr.location() = std::move(location);

  log_debug(
    "solidity",
    "@@@ Finish parsing expresion = {}",
    SolidityGrammar::expression_to_str(type));
  return false;
}

bool solidity_convertert::get_decl_ref_expr(
  const nlohmann::json &expr,
  exprt &new_expr)
{
  if (expr["referencedDeclaration"] > 0)
  {
    // Delegate-shadow parameter remap: when inlining a target function
    // body at a .delegatecall(...) call site, references to the target's
    // formal parameters are redirected to pre-declared locals in the
    // caller's scope. Check this first so we never even look up the
    // target function's parameter symbol (which would be out of scope).
    int ref_id = expr["referencedDeclaration"].get<int>();
    if (!delegate_shadow_param_remap.empty())
    {
      auto it = delegate_shadow_param_remap.find(ref_id);
      if (it != delegate_shadow_param_remap.end())
      {
        if (context.find_symbol(it->second) == nullptr)
        {
          log_error(
            "delegate_shadow_param_remap target {} not in symbol table",
            it->second);
          return true;
        }
        new_expr = symbol_expr(*context.find_symbol(it->second));
        return false;
      }
    }

    // Resolve storage reference aliases: if this identifier refers to a
    // local storage variable that aliases another, redirect to the source.
    // Loop handles chained aliases (Wrapper storage a = b; ... = a;).
    for (auto it = storage_ref_aliases.find(ref_id);
         it != storage_ref_aliases.end();
         it = storage_ref_aliases.find(ref_id))
      ref_id = it->second;

    const auto element = storage_ref_elements.find(ref_id);
    if (element != storage_ref_elements.end())
    {
      new_expr = element->second;
      return false;
    }

    // Solidity uses +ve odd numbers to refer to var or functions declared in
    // the contract
    nlohmann::json decl = find_decl_ref(ref_id);
    if (decl.empty())
    {
      log_error(
        "failed to find the reference AST node, base contract name {}, "
        "reference id {}",
        current_baseContractName,
        std::to_string(expr["referencedDeclaration"].get<int>()));
      return true;
    }

    if (!check_intrinsic_function(decl))
    {
      log_debug(
        "solidity",
        "\t\t@@@ got nodeType={}",
        decl["nodeType"].get<std::string>());
      if (decl["nodeType"] == "VariableDeclaration")
      {
        if (get_var_decl_ref(decl, true, new_expr))
          return true;
      }
      else if (decl["nodeType"] == "FunctionDefinition")
      {
        if (get_func_decl_ref(decl, new_expr))
          return true;
      }
      else if (
        decl["nodeType"] == "StructDefinition" ||
        decl["nodeType"] == "ErrorDefinition" ||
        decl["nodeType"] == "EventDefinition" ||
        (decl["nodeType"] == "ContractDefinition" &&
         decl["contractKind"] == "library"))
      {
        if (get_noncontract_decl_ref(decl, new_expr))
          return true;
      }
      else if (decl["nodeType"] == "ContractDefinition")
      {
        if (current_functionDecl)
        {
          if (get_func_decl_this_ref(*current_functionDecl, new_expr))
            return true;
        }
        else if (!expr.empty())
        {
          if (get_ctor_decl_this_ref(expr, new_expr))
            return true;
        }
      }
      else
      {
        log_error(
          "Unsupported DeclRefExprClass type, got nodeType={}",
          decl["nodeType"].get<std::string>());
        return true;
      }
    }
    else
    {
      // for special functions, we need to deal with it separately
      if (get_esbmc_builtin_ref(expr, new_expr))
        return true;
    }
  }
  else
  {
    if (expr.contains("name") && expr["name"] == "this")
    {
      log_debug("solidity", "\t\tgot this ref");

      exprt this_expr;
      assert(current_functionDecl);
      if (get_func_decl_this_ref(*current_functionDecl, this_expr))
        return true;
      new_expr = std::move(this_expr);
    }
    else
    {
      // Solidity uses -ve odd numbers to refer to built-in var or functions
      // that are NOT declared in the contract
      if (get_esbmc_builtin_ref(expr, new_expr))
        return true;
    }
  }

  return false;
}

bool solidity_convertert::get_literal_expr(
  const nlohmann::json &expr,
  const nlohmann::json &literal_type,
  exprt &new_expr)
{
  locationt location;
  get_start_location_from_stmt(expr, location);

  std::string current_contractName;
  get_current_contract_name(expr, current_contractName);

  // make a type-name json for integer literal conversion
  std::string the_value = get_literal_value(expr);
  const nlohmann::json &literal = expr["typeDescriptions"];
  SolidityGrammar::ElementaryTypeNameT type_name =
    SolidityGrammar::get_elementary_type_name_t(literal);
  log_debug(
    "solidity",
    "	@@@ got Literal: SolidityGrammar::ElementaryTypeNameT::{}",
    SolidityGrammar::elementary_type_name_to_str(type_name));

  if (
    literal_type != nullptr && literal_type.contains("typeString") &&
    literal_type["typeString"].get<std::string>().find("bytes") !=
      std::string::npos)
  {
    // e.g.
    // bytes a = hex"1234";
    // bytes2 b = hex"1234";
    typet byte_t;
    if (get_type_description(literal_type, byte_t))
      return true;
    assert(is_byte_type(byte_t));
    std::string fname = is_bytesN_type(byte_t) ? "static" : "dynamic";
    bool is_static = fname == "static";
    std::string expected_size;
    if (is_static)
    {
      assert(has_sol_bytesn_size(byte_t));
      expected_size = get_sol_bytesn_size(byte_t);
    }

    if (type_name == SolidityGrammar::ElementaryTypeNameT::INT_LITERAL)
    {
      assert(is_static);
      side_effect_expr_function_callt call;
      std::string val_str = expr["value"].get<std::string>();
      val_str.erase(
        std::remove(val_str.begin(), val_str.end(), '_'), val_str.end());

      if (val_str.starts_with("0x"))
      {
        // e.g. 0x12, expected size is 2 → pad to 0x0012
        std::string hex_part = val_str.substr(2);
        size_t actual_len = hex_part.length() / 2; // actual bytes
        size_t expected_len = std::stoul(expected_size);

        if (actual_len < expected_len)
        {
          size_t missing = expected_len - actual_len;
          std::string padding(missing * 2, '0');
          hex_part = padding + hex_part;
          val_str = "0x" + hex_part;
        }

        get_library_function_call_no_args(
          "bytes_static_from_hex",
          "c:@F@bytes_static_from_hex",
          byte_t,
          location,
          call);

        exprt str = string_constantt(val_str);
        call.arguments().push_back(str);
        call.arguments().push_back(from_integer(val_str.length(), uint_type()));
      }
      else if (val_str == "0")
      {
        // e.g. bytes32 data3 = 0;
        get_library_function_call_no_args(
          "bytes_static_init_zero",
          "c:@F@bytes_static_init_zero",
          byte_t,
          location,
          call);
        assert(has_sol_bytesn_size(byte_t));
        exprt len = from_integer(std::stoul(expected_size), uint_type());
        call.arguments().push_back(len);
      }
      else
      {
        log_error(
          "Unsupported bytes literal type in expression: {}", expr.dump());
        return true;
      }
      set_sol_type(call.type(), SolidityGrammar::SolType::BYTES_STATIC);
      set_sol_bytesn_size(call.type(), expected_size);
      new_expr = make_aux_var(call, location);
      return false;
    }
    else if (type_name == SolidityGrammar::ElementaryTypeNameT::STRING_LITERAL)
    {
      assert(expr.contains("kind") && expr.contains("hexValue"));
      std::string val_str;
      bool is_hex_string = expr["kind"] == "hexString";
      if (is_hex_string)
        val_str = expr["hexValue"].get<std::string>();
      else
        val_str = the_value;

      // add padding
      if (is_static && is_hex_string)
      {
        assert(has_sol_bytesn_size(byte_t));
        size_t actual_len = val_str.length() / 2;
        size_t expected_len = std::stoul(expected_size);

        if (actual_len < expected_len)
        {
          size_t missing = expected_len - actual_len;
          std::string padding(missing * 2, '0');
          val_str = padding + val_str;
        }
        else if (actual_len > expected_len)
        {
          log_error(
            "String literal is longer than target bytesN size ({} > {})",
            actual_len,
            expected_len);
          return true;
        }
      }
      if (is_hex_string)
        val_str = "0x" + val_str;

      exprt str = string_constantt(val_str);
      std::string posfix = is_hex_string ? "hex" : "string";

      side_effect_expr_function_callt str_call;
      get_library_function_call_no_args(
        "bytes_" + fname + "_from_" + posfix,
        "c:@F@bytes_" + fname + "_from_" + posfix,
        byte_t,
        location,
        str_call);

      str_call.arguments().push_back(str);
      if (is_hex_string)
        str_call.arguments().push_back(
          from_integer(val_str.length(), uint_type()));
      else if (is_static)
        str_call.arguments().push_back(
          from_integer(std::stoul(expected_size), uint_type()));
      if (!is_static)
      {
        const exprt dynamic_pool = get_dynamic_pool();
        set_sol_type(str_call.type(), SolidityGrammar::SolType::BYTES_DYN);
        str_call.arguments().push_back(dynamic_pool);
      }
      else
      {
        set_sol_type(str_call.type(), SolidityGrammar::SolType::BYTES_STATIC);
        set_sol_bytesn_size(str_call.type(), get_sol_bytesn_size(byte_t));
      }
      new_expr = make_aux_var(str_call, location);
      return false;
    }

    log_error("Unsupported bytes literal type in expression: {}", expr.dump());
    return true;
  }

  switch (type_name)
  {
  case SolidityGrammar::ElementaryTypeNameT::INT_LITERAL:
  {
    bool is_hex = false;
    if (the_value.length() >= 2 && the_value.starts_with("0x"))
      is_hex = true;
    else if (expr["kind"] == "hexString")
    {
      the_value = expr["hexValue"];
      is_hex = true;
    }

    if (is_hex) // meaning hex-string
    {
      if (convert_hex_literal(the_value, new_expr))
        return true;
      set_sol_type(new_expr.type(), SolidityGrammar::SolType::INT_CONST);
    }
    else if (
      convert_integer_literal(
        literal_type.is_null() ? literal : literal_type, the_value, new_expr))
      return true;

    break;
  }
  case SolidityGrammar::ElementaryTypeNameT::BOOL:
  {
    if (convert_bool_literal(literal, the_value, new_expr))
      return true;
    break;
  }
  case SolidityGrammar::ElementaryTypeNameT::STRING_LITERAL:
  {
    if (convert_string_literal(the_value, new_expr))
      return true;

    break;
  }
  case SolidityGrammar::ElementaryTypeNameT::ADDRESS:
  {
    if (convert_hex_literal(the_value, new_expr, 160))
      return true;
    set_sol_type(new_expr.type(), SolidityGrammar::SolType::ADDRESS);
    break;
  }
  case SolidityGrammar::ElementaryTypeNameT::ADDRESS_PAYABLE:
  {
    // 20 bytes
    if (convert_hex_literal(the_value, new_expr, 160))
      return true;
    set_sol_type(new_expr.type(), SolidityGrammar::SolType::ADDRESS_PAYABLE);
    break;
  }
  default:
    log_error("Unimplemented literal type");
    return true;
  }

  return false;
}

bool solidity_convertert::get_tuple_expr(
  const nlohmann::json &expr,
  const nlohmann::json &literal_type,
  exprt &new_expr)
{
  // "nodeType": "TupleExpression":
  //    1. InitList: uint[3] x = [1, 2, 3];
  //                         x = [1];  x = [1,2];
  //    2. Operator:
  //        - (x+1) % 2
  //        - if( x && (y || z) )
  //    3. TupleExpr:
  //        - multiple returns: return (x, y);
  //        - swap: (x, y) = (y, x)
  //        - constant: (1, 2)

  if (!expr.contains("components"))
  {
    log_error("Unexpected ast json structure, expecting component");
    abort();
  }
  // parentheses: ((x)), ((x, y))
  if (&strip_parentheses(expr) != &expr)
    return get_expr(strip_parentheses(expr), literal_type, new_expr);

  SolidityGrammar::TypeNameT type =
    SolidityGrammar::get_type_name_t(expr["typeDescriptions"]);

  switch (type)
  {
  // case 1
  case SolidityGrammar::TypeNameT::ArrayTypeName:
  {
    assert(literal_type != nullptr);

    // get elem type
    nlohmann::json elem_literal_type = make_array_elementary_type(literal_type);

    // get size
    exprt size;
    size = constant_exprt(
      integer2binary(expr["components"].size(), bv_width(int_type())),
      integer2string(expr["components"].size()),
      int_type());

    // get array type
    typet arr_type;
    if (get_type_description(literal_type, arr_type))
      return true;

    // reallocate array size
    arr_type = array_typet(arr_type.subtype(), size);

    // declare static array tuple
    exprt inits;
    inits = gen_zero(arr_type);
    set_sol_type(inits.type(), SolidityGrammar::SolType::ARRAY_LITERAL);
    set_sol_array_size(inits.type(), size.cformat().as_string());

    // populate array
    int i = 0;
    for (const auto &arg : expr["components"].items())
    {
      exprt init;
      if (get_expr(arg.value(), elem_literal_type, init))
        return true;

      inits.operands().at(i) = init;
      i++;
    }
    inits.id("array");

    // They will be covnerted to an aux array in convert_type_expr() function
    new_expr = std::move(inits);
    break;
  }

  // case 3
  case SolidityGrammar::TypeNameT::TupleTypeName: // case 3
  {
    /*
      we assume there are three types of tuple expr:
      0. dump: (x,y);
      1. fixed: (x,y) = (y,x);
      2. function-related:
          2.1. (x,y) = func();
          2.2. return (x,y);

      case 0:
        1. create a struct type
        2. create a struct type instance
        3. new_expr = instance
        e.g.
        (x , y) ==>
        struct Tuple
        {
          uint x,
          uint y
        };
        Tuple tuple;

      case 1:
        1. add special handling in binary operation.
           when matching struct_expr A = struct_expr B,
           divided into A.operands()[i] = B.operands()[i]
           and populated into a code_block.
        2. new_expr = code_block
        e.g.
        (x, y) = (1, 2) ==>
        {
          tuple.x = 1;
          tuple.y = 2;
        }

      case 2:
        1. when parsing the function definition, if the returnParam > 1
           make the function return void instead, and create a struct type
        2. when parsing the return statement, if the return value is a tuple,
           create a struct type instance, do assignments,  and return empty;
        3. when the lhs is tuple and rhs is func_call, get_tuple_instance_expr
      based on the func_call, and do case 1. e.g. function test() returns (uint,
      uint)
        {
          return (1,2);
        }
        ==>
        struct Tuple
        {
          uint x;
          uint y;
        }
        function test()
        {
          Tuple tuple;
          tuple.x = 1;
          tuple.y = 2;
          return;
        }
      */

    if (current_lhsDecl)
    {
      // avoid nested
      assert(!current_rhsDecl);

      // we do not create struct-tuple instance for lhs
      // Null components (omitted positions like `(x, , y)`) become nil_exprt
      // to preserve positional alignment with the RHS tuple struct.
      code_blockt _block;
      for (const auto &i : expr["components"])
      {
        if (i.is_null() || !i.contains("typeDescriptions"))
        {
          _block.operands().push_back(nil_exprt());
          continue;
        }
        exprt op;
        if (get_expr(i, i["typeDescriptions"], op))
          return true;
        _block.operands().push_back(op);
      }
      new_expr = std::move(_block);
    }
    else
    {
      // 1. construct struct type
      if (get_tuple_definition(expr))
        return true;

      // 2. construct struct_type instance
      if (get_tuple_instance(expr, new_expr))
        return true;
    }

    break;
  }

  // case 2
  default:
  {
    if (get_expr(expr["components"][0], literal_type, new_expr))
      return true;
    break;
  }
  }

  return false;
}

// Which Solidity spelling produced a call. `require` and `revert` both lower to
// __ESBMC_assume, so the symbol does not distinguish them; the name is read off
// the callee's AST node rather than from an attribute on the type, which IREP2
// cannot carry (docs/roadmap/scope-solidity-irep2.md §11).
static std::string sol_builtin_spelling(const nlohmann::json &callee)
{
  return callee.contains("name") ? callee["name"].get<std::string>()
                                 : std::string();
}

// The size in bytes of an encoding, or "" when it depends on the values
static std::string get_abi_encoded_size(
  const std::string &encoder,
  const nlohmann::json &arguments)
{
  const bool packed = encoder == "encodePacked";
  if (!packed && encoder != "encode")
    return "";

  size_t size = 0;
  for (const auto &arg : arguments)
  {
    const std::string type =
      arg["typeDescriptions"]["typeIdentifier"].get<std::string>();
    std::smatch match;
    size_t packed_size;
    if (std::regex_match(type, match, std::regex("t_u?int(\\d+)")))
      packed_size = std::stoul(match[1].str()) / 8;
    else if (std::regex_match(type, match, std::regex("t_bytes(\\d+)")))
      packed_size = std::stoul(match[1].str());
    else if (type == "t_bool")
      packed_size = 1;
    else if (type == "t_address" || type == "t_address_payable")
      packed_size = 20;
    else
      return "";
    size += packed ? packed_size : 32;
  }
  return std::to_string(size);
}

bool solidity_convertert::get_call_expr(
  const nlohmann::json &expr,
  const nlohmann::json &literal_type,
  exprt &new_expr)
{
  side_effect_expr_function_callt call;
  const nlohmann::json &callee_expr_json = expr["expression"];
  // * check if it's a low-level call
  if (SolidityGrammar::is_address_member_call(callee_expr_json))
  {
    log_debug("solidity", "\t\t@@@ got address member call");
    if (get_expr(callee_expr_json, new_expr))
      return true;
    return false;
  }

  // * delegate-shadow helper inlining
  // If we're currently inlining a target contract's body and this call
  // resolves to a FunctionDefinition inside that same target contract,
  // inline the helper body instead of emitting a `(Target*)this` call.
  // The cast-based call silently depends on struct layout coincidences
  // between caller and target and is unsound for proxies with different
  // field order.
  if (!delegate_shadow_target_cname.empty())
  {
    int ref_id = -1;
    if (
      callee_expr_json.is_object() &&
      callee_expr_json.contains("referencedDeclaration") &&
      callee_expr_json["referencedDeclaration"].is_number_integer())
      ref_id = callee_expr_json["referencedDeclaration"].get<int>();
    if (ref_id > 0)
    {
      const nlohmann::json &fdecl = find_decl_ref(ref_id);
      if (
        !fdecl.empty() && !fdecl.is_null() &&
        fdecl.value("nodeType", "") == "FunctionDefinition" &&
        fdecl.contains("scope"))
      {
        // Only inline if the helper lives in the target contract we're
        // currently shadowing. External/library functions still go
        // through the normal path.
        const nlohmann::json &owner =
          find_node_by_id(src_ast_json, fdecl["scope"].get<int>());
        if (
          !owner.empty() && !owner.is_null() &&
          owner.value("nodeType", "") == "ContractDefinition" &&
          owner.value("name", "") == delegate_shadow_target_cname)
        {
          if (!try_inline_delegate_shadow_helper_call(expr, fdecl, new_expr))
            return false;
          // Fall through on failure — normal call path will take over.
        }
      }
    }
  }

  // * check if it's a solidity built-in function
  if (
    !get_esbmc_builtin_ref(callee_expr_json, new_expr) ||
    !get_sol_builtin_ref(expr, new_expr))
  {
    log_debug("solidity", "\t\t@@@ got builtin function call");
    if (new_expr.id() == "typecast")
    {
      // assume it's a wrap/unwrap
      exprt args;
      const nlohmann::json &arg0 = expr["arguments"][0];
      if (get_expr(arg0, arg0["typeDescriptions"], args))
        return true;
      new_expr.op0() = std::move(args);
      return false;
    }

    // push() on a mapping_t array: already the new element
    if (
      new_expr.id() == "dereference" &&
      callee_expr_json.value("memberName", "") == "push")
      return false;

    if (new_expr.id() == "sideeffect")
    {
      // mapping(K=>V)[] push/pop: already a complete assign expression
      if (new_expr.statement() == "assign")
        return false;

      std::string func_id = new_expr.op0().identifier().as_string();
      if (func_id == "c:@F@_ESBMC_array_push")
      {
        // signed short _tmpzero#5 = 0;
        // this->data1 = _ESBMC_array_push((void *)this->data1, (void
        // *)&_tmpzero#5, 2);
        exprt base;
        if (get_expr(callee_expr_json["expression"], base))
          return true;

        typet base_t;
        if (
          get_type_description(
            callee_expr_json["expression"]["typeDescriptions"], base_t))
          return true;

        exprt tmp = side_effect_exprt("assign", base_t);
        convert_type_expr(ns, new_expr, base_t, expr);
        tmp.copy_to_operands(base, new_expr);
        new_expr = std::move(tmp);
        return false;
      }
      if (
        func_id == "c:@F@_ESBMC_array_pop" ||
        func_id == "c:@F@map_mapping_array_pop" ||
        func_id == "c:@F@_ESBMC_array_length")
        return false;
      if (func_id.starts_with("c:@F@bytes_"))
        return false;
      if (func_id == "c:@F@string_concat")
        return false;
    }
    if (new_expr.is_member() && new_expr.component_name() == "length")
      return false;

    const std::string sol_name = sol_builtin_spelling(callee_expr_json);
    if (sol_name == "revert")
    {
      // Special case: revert
      // insert a bool false as the first argument.
      // drop the rest of params.
      call.function() = new_expr;
      call.type() = to_code_type(new_expr.type()).return_type();
      call.arguments().resize(1);
      call.arguments().at(0) = false_exprt();
    }
    else if (sol_name == "require")
    {
      // Special case: require
      // __ESBMC_assume only handle one param.
      // drop the potential second param.
      exprt single_arg;
      if (
        get_expr(
          expr["arguments"].at(0),
          expr["arguments"].at(0)["typeDescriptions"],
          single_arg))
        return true;
      call.function() = new_expr;
      call.type() = to_code_type(new_expr.type()).return_type();
      call.arguments().resize(1);
      call.arguments().at(0) = single_arg;
    }
    else
    {
      // other solidity built-in functions
      std::string func_id_str = new_expr.identifier().as_string();
      bool is_abi_func = func_id_str.starts_with("c:@F@abi_");

      if (is_abi_func)
      {
        // ABI C model functions accept a single uint256_t argument and
        // use an identity abstraction. We need to pick the right Solidity
        // argument to pass (skipping type expressions, function refs, etc.)
        // and cast it to uint256_t.
        call.function() = new_expr;
        call.type() = to_code_type(new_expr.type()).return_type();
        typet target_type = unsignedbv_typet(256);

        bool found_arg = false;
        for (const auto &arg : expr["arguments"])
        {
          std::string tid =
            arg.value("typeDescriptions", nlohmann::json::object())
              .value("typeIdentifier", "");
          // Skip type expressions and function declarations
          if (
            tid.starts_with("t_type$") ||
            tid.starts_with("t_function_declaration_"))
            continue;
          // Skip dynamic bytes (t_bytes_memory_ptr etc.) — struct in ESBMC
          if (tid.starts_with("t_bytes_"))
            continue;
          // Skip fixed bytesN (t_bytes1..t_bytes32) — struct in ESBMC
          if (
            tid.starts_with("t_bytes") && tid.size() > 7 &&
            std::isdigit(tid[7]))
            continue;

          exprt single_arg;
          if (get_expr(arg, arg["typeDescriptions"], single_arg))
            return true;

          // Cast to uint256 if needed (e.g. string → uint256)
          if (single_arg.type() != target_type)
            c_implicit_typecast(single_arg, target_type, ns);

          call.arguments().push_back(single_arg);
          found_arg = true;
          break; // C model only takes one argument
        }

        if (!found_arg)
        {
          // No compatible argument found. Pass a nondet uint256
          // (e.g. abi.decode where all args are type expressions).
          exprt nondet_arg = exprt("sideeffect");
          nondet_arg.type() = std::move(target_type);
          nondet_arg.statement("nondet");
          call.arguments().push_back(nondet_arg);
        }
        call.set(
          "#sol_abi_size",
          get_abi_encoded_size(func_id_str.substr(9), expr["arguments"]));
        call.set("#sol_abi_exact", found_arg && expr["arguments"].size() == 1);
      }
      else
      {
        if (
          get_library_function_call(
            new_expr, new_expr.type(), empty_json, expr, call))
          return true;

        // the hash models take a uint256
        if (
          sol_name == "keccak256" || sol_name == "sha256" ||
          sol_name == "ripemd160")
        {
          exprt &arg = call.arguments().at(0);
          if (arg.id() == "string-constant")
            convert_type_expr(ns, arg, byte_dynamic_t, expr);
          if (is_bytes_type(arg.type()))
          {
            locationt loc;
            get_location_from_node(expr, loc);
            side_effect_expr_function_callt input;
            get_library_function_call_no_args(
              "bytes_dynamic_to_hash_input",
              "c:@F@bytes_dynamic_to_hash_input",
              unsignedbv_typet(256),
              loc,
              input);
            input.arguments().push_back(arg);
            input.arguments().push_back(get_dynamic_pool());
            arg = std::move(input);
          }
        }
      }
    }

    new_expr = std::move(call);
    return false;
  }

  // * check if its a call-with-options
  if (
    !expr.contains("name") && callee_expr_json.contains("nodeType") &&
    callee_expr_json["nodeType"] == "FunctionCallOptions")
  {
    if (get_expr(callee_expr_json, new_expr))
      return true;
    return false;
  }

  // * check if it's a member access call
  if (
    callee_expr_json.contains("nodeType") &&
    callee_expr_json["nodeType"] == "MemberAccess" &&
    expr.value("kind", "") != "structConstructorCall")
  {
    // super.method() — bypass override map and call the base function directly
    if (
      callee_expr_json.contains("expression") &&
      callee_expr_json["expression"].contains("name") &&
      callee_expr_json["expression"]["name"] == "super")
    {
      return get_super_function_call(callee_expr_json, expr, new_expr);
    }

    if (get_expr(callee_expr_json, literal_type, new_expr))
      return true;
    return false;
  }

  // wrap it in an ImplicitCastExpr to perform conversion of
  // FunctionToPointerDecay
  nlohmann::json implicit_cast_expr =
    make_implicit_cast_expr(callee_expr_json, "FunctionToPointerDecay");
  exprt callee_expr;
  if (get_expr(implicit_cast_expr, callee_expr))
    return true;

  if (
    callee_expr.is_code() && callee_expr.statement() == "function_call" &&
    callee_expr.op1().name() == "_ESBMC_Nondet_Extcall")
  {
    new_expr = std::move(callee_expr);
    return false;
  }

  // * check if it's a struct call
  if (expr.contains("kind") && expr["kind"] == "structConstructorCall")
  {
    log_debug("solidity", "\t\t@@@ got struct constructor call");
    // e.g. Book book = Book('Learn Java', 'TP', 1);
    if (callee_expr.type().id() != irept::id_struct)
    {
      log_error("expected struct type for struct constructor call");
      return true;
    }

    typet t = callee_expr.type();
    exprt inits = gen_zero(t);
    locationt location;
    get_location_from_node(expr, location);

    int ref_id = callee_expr_json["referencedDeclaration"].get<int>();
    const nlohmann::json &struct_ref = find_decl_ref(ref_id);
    if (struct_ref == empty_json)
    {
      log_error("cannot find struct definition for ref_id {}", ref_id);
      return true;
    }

    const nlohmann::json members = struct_ref["members"];
    const nlohmann::json args =
      expr.contains("names") && !expr["names"].empty()
        ? reorder_arguments(expr, callee_expr_json)["arguments"]
        : expr["arguments"];

    // popluate components
    for (size_t i = 0; i < inits.operands().size() && i < args.size(); i++)
    {
      exprt init;
      if (get_expr(args.at(i), members.at(i)["typeDescriptions"], init))
        return true;

      const struct_union_typet::componentt *c =
        &to_struct_type(t).components().at(i);
      typet elem_type = c->type();

      const bool is_storage = get_data_location(args.at(i)["typeDescriptions"])
                                .starts_with("storage");
      if (
        get_sol_type(elem_type) == SolidityGrammar::SolType::ARRAY &&
        (init.id() == irept::id_array || is_storage))
        init = copy_static_array(init, elem_type, location);
      else if (is_storage)
        init = make_struct_with_own_arrays(init, true, location);
      c_implicit_typecast(init, elem_type, ns);
      inits.operands().at(i) = init;
    }

    new_expr = std::move(inits);
    return false;
  }

  // function call expr
  assert(callee_expr.type().is_code());
  typet type = to_code_type(callee_expr.type()).return_type();

  assert(
    callee_expr_json.contains("referencedDeclaration") &&
    !callee_expr_json["referencedDeclaration"].is_null());
  const auto &decl_ref =
    find_decl_ref(callee_expr_json["referencedDeclaration"].get<int>());
  std::string node_type = decl_ref["nodeType"].get<std::string>();

  // * check if it's a event, error function call
  if (node_type == "EventDefinition" || node_type == "ErrorDefinition")
  {
    log_debug("solidity", "\t\t@@@ got event/error function call");
    assert(expr.contains("arguments"));
    if (get_library_function_call(callee_expr, type, decl_ref, expr, call))
      return true;
    new_expr = std::move(call);
    return false;
  }

  // * check if it's the function inside library node
  // Library functions have no this-pointer parameter, so use
  // get_library_function_call instead of get_non_library_function_call.
  if (
    SolidityGrammar::is_sol_library_function(
      callee_expr_json["referencedDeclaration"].get<int>()))
  {
    log_debug("solidity", "\t\t@@@ got library-internal function call");
    assert(expr.contains("arguments"));
    if (get_library_function_call(callee_expr, type, decl_ref, expr, call))
      return true;
    new_expr = std::move(call);
    return false;
  }

  log_debug("solidity", "\t\t@@@ got normal function call");
  // * we had ruled out all the special cases
  // * we now confirm it is called by another contract inside current contract
  // * func() ==> current_func_this.func(&current_func_this);

  // * check if the function call has named arguments
  // e.g. func({a: 1, b: 2});
  // reorder the arguments based on the parameter order
  auto it = expr.find("names");
  if (it != expr.end() && it->is_array() && !it->empty())
  {
    nlohmann::json clean_expr = reorder_arguments(expr, callee_expr_json);
    if (get_non_library_function_call(decl_ref, clean_expr, call))
      return true;

    new_expr = std::move(call);
    return false;
  }

  if (get_non_library_function_call(decl_ref, expr, call))
    return true;

  new_expr = std::move(call);

  return false;
}

bool solidity_convertert::get_contract_member_call_expr(
  const nlohmann::json &expr,
  const nlohmann::json &literal_type,
  exprt &new_expr)
{
  locationt location;
  get_start_location_from_stmt(expr, location);

  std::string current_contractName;
  get_current_contract_name(expr, current_contractName);

  // ContractMemberCall
  // - x.setAddress();
  // - x.address();
  // - x.val(); ==> property
  // The later one is quite special, as in Solidity variables behave like
  // functions from the perspective of other contracts. e.g. b._addr is not an
  // address, but a function that returns an address.

  // find the parent json which contains arguments
  const auto &func_call_json = find_last_parent(src_ast_json["nodes"], expr);
  assert(!func_call_json.empty());

  auto callee_expr_json = expr;
  const nlohmann::json &caller_expr_json = callee_expr_json["expression"];
  assert(callee_expr_json.contains("referencedDeclaration"));

  // The caller expression is normally an Identifier with referencedDeclaration
  // (e.g. `creator.method()`). But it can also be an inline type cast like
  // `TokenCreator(address(creator)).method()`, which is a FunctionCall with
  // kind "typeConversion". In that case, unwrap the cast chain to find the
  // innermost contract variable reference.
  nlohmann::json resolved_caller = caller_expr_json;
  while (SolidityGrammar::get_expression_t(resolved_caller) ==
         SolidityGrammar::TypeConversionExpression)
  {
    resolved_caller = resolved_caller["arguments"][0];
  }

  // `IReceiver(msg.sender).method()` casts an address, so there is no contract
  // variable to find: the object is the cast itself.
  const std::string resolved_type =
    resolved_caller["typeDescriptions"].value("typeIdentifier", "");
  const bool is_address_cast =
    SolidityGrammar::get_expression_t(caller_expr_json) ==
      SolidityGrammar::TypeConversionExpression &&
    !resolved_type.starts_with("t_contract");

  // 0 is no declaration's id
  const int contract_var_id = resolved_caller.value("referencedDeclaration", 0);

  side_effect_expr_function_callt call;
  assert(!current_baseContractName.empty());
  const nlohmann::json &base_expr_json =
    find_decl_ref(contract_var_id); // contract

  // contract C{ Base x; x.call();} where base.contractname !=
  // current_ContractName; therefore, we need to extract the based contract name
  exprt base;
  std::string base_cname = "";
  if (is_address_cast)
  {
    if (get_expr(caller_expr_json, base))
      return true;
    base_cname = get_sol_contract(base.type());
    assert(!base_cname.empty());
    // The object modelling another instance of this contract is `this`, which
    // would prove what only holds when the address is address(this).
    if (base_cname == current_contractName)
    {
      log_error("Casting an address to the enclosing contract is unsupported");
      return true;
    }
  }
  else if (contract_var_id == 0)
  {
    log_error("cannot resolve contract variable reference in inline type cast");
    return true;
  }
  else if (base_expr_json.empty())
  {
    // assume it's 'this'
    if (contract_var_id < 0 && resolved_caller.value("name", "") == "this")
    {
      exprt this_expr;
      assert(current_functionDecl);
      if (get_func_decl_this_ref(*current_functionDecl, this_expr))
        return true;
      base = this_expr;

      assert(!current_contractName.empty());
      base_cname = current_contractName;
    }
    else
    {
      log_error("Unexpect base expression");
      return true;
    }
  }
  else
  {
    if (get_var_decl_ref(base_expr_json, true, base))
      return true;
    base_cname = get_sol_contract(base.type());
    assert(!base_cname.empty());
  }

  const int member_id = callee_expr_json["referencedDeclaration"].get<int>();
  const nlohmann::json *member_decl_ptr;
  {
    ScopeGuard<std::string> guard(current_baseContractName, base_cname);
    member_decl_ptr = &find_decl_ref(member_id); // methods or variables
  }
  const nlohmann::json &member_decl_ref = *member_decl_ptr;

  if (member_decl_ref.empty())
  {
    log_error("cannot find member json node reference");
    return true;
  }

  auto elem_type =
    SolidityGrammar::get_contract_body_element_t(member_decl_ref);
  log_debug(
    "solidity",
    "\t\t@@@ got contrant body element = {}",
    SolidityGrammar::contract_body_element_to_str(elem_type));
  switch (elem_type)
  {
  case SolidityGrammar::VarDecl:
  {
    // e.g. x.data()
    // ==> x.data, where data is a state variable in the contract
    // in Solidity the x.data() is read-only
    exprt comp;
    if (get_var_decl_ref(member_decl_ref, false, comp))
      return true;
    const irep_idt comp_name = comp.name();

    // special checks for mapping, whose getter takes one argument per level
    // e.g. _b.map(0)
    // => map[0] or map_uint_get(ins , 0);
    if (get_sol_type(comp.type()) == SolidityGrammar::SolType::MAPPING)
    {
      const bool is_new_expr =
        should_treat_as_new(base_cname) || is_mapping_array_handle(comp.type());
      const nlohmann::json *type_name = &member_decl_ref["typeName"];
      exprt value = comp;
      if (is_new_expr)
        value = member_exprt(base, comp.name(), comp.type());
      typet value_t = comp.type();
      for (const auto &arg : func_call_json["arguments"])
      {
        exprt pos;
        if (get_expr(arg, arg["typeDescriptions"], pos))
          return true;

        if (is_mapping_array_handle(value_t))
        {
          value = get_mapping_array_element(value, value_t, pos, location);
          type_name = &(*type_name)["baseType"];
          if (get_type_description((*type_name)["typeDescriptions"], value_t))
            return true;
          continue;
        }

        if (!type_name->contains("keyType"))
        {
          // the index into an array held by the mapping
          if (!value_t.is_pointer() || !type_name->contains("baseType"))
          {
            log_error("Unsupported value type in the getter of a mapping");
            return true;
          }
          value_t = typet(value_t.subtype());
          value = index_exprt(value, pos, value_t);
          type_name = &(*type_name)["baseType"];
          continue;
        }

        typet key_t;
        SolidityGrammar::SolType key_sol_type;
        SolidityGrammar::SolType val_sol_type;
        if (
          get_mapping_key_value_type(
            *type_name, key_t, value_t, key_sol_type, val_sol_type))
        {
          log_error("cannot get mapping key/value type");
          return true;
        }
        gen_mapping_key_typecast(pos, location, key_t);

        if (!is_new_expr)
        {
          assert(value.type().is_array());
          xor_fold_key_to_64bit(pos);
          const typet elem_t = value.type().subtype();
          value = index_exprt(value, pos, elem_t);
        }
        else
        {
          const exprt mapping = value;
          if (
            get_new_mapping_index_access(
              value_t, val_sol_type, false, mapping, pos, location, value))
            return true;
        }
        type_name = &(*type_name)["valueType"];
      }

      if (is_bound)
        new_expr = std::move(value);
      else
        // x.member(); ==> nondet();
        get_nondet_expr(value_t, new_expr);
      break;
    }

    if (get_sol_type(comp.type()) == SolidityGrammar::SolType::STRUCT)
    {
      if (
        get_struct_getter_value(
          func_call_json,
          member_exprt(base, comp_name, comp.type()),
          !is_bound && current_contractName != base_cname,
          new_expr))
        return true;
      break;
    }

    if (current_contractName == base_cname)
      // this.member();
      // comp can be either symbol_expr or member_expr
      new_expr = member_exprt(base, comp_name, comp.type());
    else if (!is_bound)
      // x.member(); ==> nondet();
      get_nondet_expr(comp.type(), new_expr);
    else
    {
      assert(!comp.is_member());
      auto _mem_call = member_exprt(base, comp_name, comp.type());
      if (
        get_high_level_member_access(
          func_call_json, base, comp, _mem_call, false, new_expr))
        return true;
    }

    break;
  }
  case SolidityGrammar::FunctionDef:
  {
    // e.g. x.func()
    // x    --> base
    // func --> comp
    exprt comp;
    if (get_func_decl_ref(member_decl_ref, comp))
      return true;

    if (get_non_library_function_call(member_decl_ref, func_call_json, call))
      return true;
    call.arguments().at(0) = base;

    if (current_contractName == base_cname)
    {
      // this.init(); we know the implementation thus cannot model it as
      // unbound_harness note that here is comp.identifier not comp.name in
      // unbound mode, we cannot determine the sender wrap with msg_sender
      // update:
      //  old_sender = msg_sender
      //  msg_sender = this.address
      //  ...
      //  msg_sender = old_sender
      // uint160_t old_sender =  msg_sender;
      std::string debug_modulename = get_modulename_from_path(absolute_path);
      exprt msg_sender = symbol_expr(*context.find_symbol("c:@msg_sender"));
      exprt this_expr;
      assert(current_functionDecl);
      if (get_func_decl_this_ref(*current_functionDecl, this_expr))
        return true;

      symbolt old_sender;
      get_default_symbol(
        old_sender,
        debug_modulename,
        addr_t,
        "old_sender",
        "sol:@C@" + current_contractName + "@F@old_sender#" +
          std::to_string(aux_counter++),
        locationt());
      symbolt &added_old_sender = *move_symbol_to_context(old_sender);
      code_declt old_sender_decl(symbol_expr(added_old_sender));
      added_old_sender.set_value(migrate_expr(msg_sender));
      old_sender_decl.operands().push_back(msg_sender);
      move_to_front_block(old_sender_decl);

      // msg_sender = this.address;
      exprt this_address = member_exprt(this_expr, "$address", addr_t);
      exprt assign_sender = side_effect_exprt("assign", addr_t);
      assign_sender.copy_to_operands(msg_sender, this_address);
      convert_expression_to_code(assign_sender);
      move_to_front_block(assign_sender);

      // msg_sender = old_sender;
      exprt assign_sender_restore = side_effect_exprt("assign", addr_t);
      assign_sender_restore.copy_to_operands(
        msg_sender, symbol_expr(added_old_sender));
      convert_expression_to_code(assign_sender_restore);
      move_to_back_block(assign_sender_restore);

      new_expr = std::move(call);
    }
    else if (!is_bound)
    {
      if (get_unbound_expr(func_call_json, current_contractName, new_expr))
        return true;

      typet t = to_code_type(comp.type()).return_type();
      get_nondet_expr(t, new_expr);
    }
    else
    {
      assert(!comp.is_member());
      if (
        get_high_level_member_access(
          func_call_json, literal_type, base, comp, call, true, new_expr))
        return true;
    }

    break;
  }
  default:
  {
    log_error(
      "Unexpected Member Access Element Type, Got {}",
      SolidityGrammar::contract_body_element_to_str(elem_type));
    return true;
  }
  }

  return false;
}

// A library or free function changes copies of its storage parameters, which it
// leaves in the $out bridges (see get_storage_param_copies). Turn the call into
//   ({ T result = call; arg = param$out; ...; result; })
// so that the rest of the statement already sees the changes.
exprt solidity_convertert::copy_back_storage_args(
  const nlohmann::json &func_ref,
  const side_effect_expr_function_callt &call)
{
  const int func_id = func_ref["id"].get<int>();
  const std::string mutability = func_ref.value("stateMutability", "");
  if (
    mutability == "view" || mutability == "pure" ||
    (!SolidityGrammar::is_sol_library_function(func_id) &&
     !SolidityGrammar::is_sol_free_function(func_id)))
    return call;

  const std::string lib_cname = find_contract_name_for_id(func_id);
  code_blockt alias_checks;
  code_blockt tail;
  exprt::operandst targets;
  const auto &params = func_ref["parameters"]["parameters"];
  const size_t count = std::min(params.size(), call.arguments().size());
  for (size_t i = 0; i < count; ++i)
  {
    const auto &p = params[i];
    if (p.value("storageLocation", "") != "storage")
      continue;

    const std::string param_id = get_library_param_id(
      lib_cname,
      func_ref["name"].get<std::string>(),
      p["name"].get<std::string>(),
      p["id"].get<int>());
    const symbolt *out_sym = context.find_symbol(param_id + "$out");
    const exprt &arg = call.arguments()[i];
    if (!out_sym || arg.type() != out_sym->get_type())
      continue;

    // Separate copies of one object cannot be merged
    for (const exprt &other : targets)
    {
      if (other.type() != arg.type())
        continue;
      const exprt same =
        equality_exprt(address_of_exprt(other), address_of_exprt(arg));
      code_assertt check{not_exprt(same)};
      check.location() = call.location();
      check.location().comment("unsupported: storage arguments alias");
      alias_checks.copy_to_operands(check);
    }
    targets.push_back(arg);
    tail.copy_to_operands(code_assignt(arg, symbol_expr(*out_sym)));
  }
  if (targets.empty())
    return call;

  // the assignment of a returned tuple needs the call itself
  if (get_sol_type(call.type()) == SolidityGrammar::SolType::TUPLE_RETURNS)
  {
    move_to_front_block(alias_checks);
    move_to_back_block(tail);
    return call;
  }

  code_blockt block;
  block.copy_to_operands(alias_checks);
  if (call.type().is_empty())
  {
    exprt code = call;
    convert_expression_to_code(code);
    block.copy_to_operands(code);
  }
  else
  {
    symbolt sym;
    std::string name;
    std::string id;
    get_aux_var(name, id);
    get_default_symbol(
      sym,
      get_modulename_from_path(absolute_path),
      call.type(),
      name,
      id,
      call.location());
    sym.lvalue = true;
    sym.file_local = true;
    exprt result = symbol_expr(*move_symbol_to_context(sym));
    code_declt decl(result);
    decl.copy_to_operands(call);
    block.copy_to_operands(decl);
    convert_expression_to_code(result);
    tail.copy_to_operands(result);
  }
  for (const exprt &op : tail.operands())
    block.copy_to_operands(op);

  side_effect_exprt expr("statement_expression", call.type());
  expr.copy_to_operands(block);
  expr.location() = call.location();
  return expr;
}

// The getter of a struct returns its members, without arrays and mappings
bool solidity_convertert::get_struct_getter_value(
  const nlohmann::json &call,
  const exprt &object,
  bool is_unknown,
  exprt &new_expr)
{
  locationt location;
  get_location_from_node(call, location);
  const symbolt *def = context.find_symbol(object.type().identifier());
  if (!def)
  {
    log_error("cannot find the struct returned by a getter");
    return true;
  }

  struct_typet tuple;
  for (const auto &comp : to_struct_type(def->get_type()).components())
  {
    const SolidityGrammar::SolType kind = get_sol_type(comp.type());
    if (
      kind != SolidityGrammar::SolType::ARRAY &&
      kind != SolidityGrammar::SolType::DYNARRAY &&
      kind != SolidityGrammar::SolType::MAPPING)
      tuple.components().push_back(comp);
  }

  const auto get_member = [&](const struct_typet::componentt &comp) {
    exprt value;
    if (is_unknown)
      get_nondet_expr(comp.type(), value);
    else
      value = member_exprt(object, comp.name(), comp.type());
    return value;
  };
  if (tuple.components().size() == 1)
  {
    new_expr = get_member(tuple.components()[0]);
    return false;
  }

  tuple.tag(def->get_type().tag().as_string() + "$getter");
  set_sol_type(tuple, SolidityGrammar::SolType::TUPLE_INSTANCE);
  exprt values = struct_exprt(tuple);
  for (const auto &comp : tuple.components())
    values.copy_to_operands(get_member(comp));
  new_expr = make_aux_var(values, location);
  return false;
}

bool solidity_convertert::get_index_access_expr(
  const nlohmann::json &expr,
  const nlohmann::json &literal_type,
  exprt &new_expr)
{
  locationt location;
  get_start_location_from_stmt(expr, location);

  std::string current_contractName;
  get_current_contract_name(expr, current_contractName);

  const nlohmann::json &base_json = expr["baseExpression"];
  const nlohmann::json &index_json = expr["indexExpression"];

  // 1. get type, this is the base type of array
  typet t;
  if (get_type_description(expr["typeDescriptions"], t))
    return true;

  // 2. get the decl ref of the array
  exprt array;

  // 2.1 arr[n] / x.arr[n]
  if (base_json.contains("referencedDeclaration"))
  {
    if (get_expr(base_json, literal_type, array))
      return true;
  }
  // 2.2 nested mapping: m[k1][k2] — base is itself an IndexAccess
  else if (base_json.value("nodeType", "") == "IndexAccess")
  {
    if (get_expr(base_json, literal_type, array))
      return true;
  }
  // 2.3 inline array: [1, 2, 3][n]
  else if (base_json.value("isInlineArray", false))
  {
    exprt inline_array;
    if (get_expr(base_json, base_json["typeDescriptions"], inline_array))
      return true;
    get_aux_array(inline_array, inline_array.type().subtype(), array);
  }
  else
  {
    // 2.4 func()[n]
    const nlohmann::json &decl = base_json;
    nlohmann::json implicit_cast_expr =
      make_implicit_cast_expr(decl, "ArrayToPointerDecay");
    if (get_expr(implicit_cast_expr, literal_type, array))
      return true;
  }

  // 3. get the position index
  exprt pos;
  if (get_expr(index_json, index_json["typeDescriptions"], pos))
    return true;

  // for MAPPING
  typet base_t;
  if (get_type_description(base_json["typeDescriptions"], base_t))
    return true;
  if (is_mapping_array_handle(base_t))
  {
    new_expr = get_mapping_array_element(array, base_t, pos, location);
    return false;
  }
  if (get_sol_type(base_t) == SolidityGrammar::SolType::MAPPING)
  {
    // An element of a mapping_t array is a mapping_t in any contract.
    bool is_new_expr =
      should_treat_as_new(current_contractName) || !array.type().is_array();

    if (is_new_expr || base_json.contains("referencedDeclaration"))
    {
      // Direct mapping access: m[k]. A nested one, m[k1][k2], also comes here
      // when each contract instance keeps its own mappings.
      const nlohmann::json &type_name = get_mapping_type_name(base_json);
      if (!type_name.contains("keyType"))
      {
        log_error("cannot find the type of the mapping being accessed");
        return true;
      }

      // get key/value type
      typet key_t;
      typet value_t;
      SolidityGrammar::SolType key_sol_type;
      SolidityGrammar::SolType val_sol_type;
      if (
        get_mapping_key_value_type(
          type_name, key_t, value_t, key_sol_type, val_sol_type))
      {
        log_error("cannot get mapping key/value type");
        return true;
      }
      gen_mapping_key_typecast(pos, location, key_t);

      if (
        !array.type().is_array() &&
        val_sol_type == SolidityGrammar::SolType::STRUCT &&
        !should_treat_as_new(current_contractName))
      {
        // As in get_new_mapping_index_access: a write would reach a copy.
        log_error(
          "Mappings to structs are not supported in an array of mappings that "
          "is passed to a function");
        return true;
      }

      if (!is_new_expr)
      {
        assert(array.type().is_array());
        xor_fold_key_to_64bit(pos);
        // Use the array's declared subtype rather than `t` from
        // get_type_description, which may lack subtypes for nested mappings.
        new_expr = index_exprt(array, pos, array.type().subtype());
      }
      else
      {
        bool is_mapping_set = is_mapping_set_lvalue(expr);
        if (
          get_new_mapping_index_access(
            value_t,
            val_sol_type,
            is_mapping_set,
            array,
            pos,
            location,
            new_expr))
          return true;
      }
    }
    else
    {
      // Nested mapping access: m[k1][k2] — base is itself an IndexAccess
      // The inner access was already resolved; just index into the result.
      c_implicit_typecast(pos, unsignedbv_typet(256), ns);
      xor_fold_key_to_64bit(pos);
      new_expr = index_exprt(array, pos, t);
    }
    return false;
  }

  // for BYTESN or BYTES, read-only access
  if (is_byte_type(base_t))
  {
    bool is_bytes_set = is_mapping_set_lvalue(expr); // set vs get
    typet result_type = byte_static_t;
    set_sol_bytesn_size(result_type, 1);

    std::string aux_name;
    std::string aux_id;
    get_aux_var(aux_name, aux_id);
    std::string mod_name = get_modulename_from_path(absolute_path);
    symbolt aux_sym;
    get_default_symbol(
      aux_sym, mod_name, result_type, aux_name, aux_id, location);
    aux_sym.file_local = true;
    aux_sym.lvalue = true;
    auto &added_sym = *move_symbol_to_context(aux_sym);

    exprt arg_val = array;

    if (!arg_val.is_symbol())
    {
      std::string temp_name;
      std::string temp_id;
      get_aux_var(temp_name, temp_id);
      symbolt temp_sym;
      get_default_symbol(
        temp_sym, mod_name, array.type(), temp_name, temp_id, location);
      temp_sym.file_local = true;
      temp_sym.lvalue = true;
      auto &tmp_added_sym = *move_symbol_to_context(temp_sym);
      tmp_added_sym.set_value(migrate_expr(array));
      code_declt decl(symbol_expr(tmp_added_sym));
      decl.operands().push_back(array);
      move_to_front_block(decl);
      arg_val = symbol_expr(tmp_added_sym);
    }

    // static bytes (bytesN)
    if (is_bytesN_type(base_t))
    {
      if (!is_bytes_set)
      {
        side_effect_expr_function_callt get_call;
        get_library_function_call_no_args(
          "bytes_static_get",
          "c:@F@bytes_static_get",
          result_type,
          location,
          get_call);
        get_call.arguments().push_back(address_of_exprt(arg_val));
        get_call.arguments().push_back(pos);
        added_sym.set_value(migrate_expr(get_call));

        code_declt decl(symbol_expr(added_sym));
        decl.operands().push_back(get_call);
        move_to_front_block(decl);

        new_expr = symbol_expr(added_sym);
      }
      else
      {
        side_effect_expr_function_callt set_call;
        get_library_function_call_no_args(
          "bytes_static_set",
          "c:@F@bytes_static_set",
          empty_typet(),
          location,
          set_call);
        set_call.arguments().push_back(address_of_exprt(arg_val));
        set_call.arguments().push_back(pos);
        set_call.arguments().push_back(symbol_expr(added_sym));
        move_to_back_block(set_call);

        new_expr = symbol_expr(added_sym);
      }
    }
    // dynamic bytes
    else
    {
      const exprt dynamic_pool = get_dynamic_pool();

      if (!is_bytes_set)
      {
        side_effect_expr_function_callt get_call;
        get_library_function_call_no_args(
          "bytes_dynamic_get",
          "c:@F@bytes_dynamic_get",
          result_type,
          location,
          get_call);
        get_call.arguments().push_back(address_of_exprt(arg_val));
        get_call.arguments().push_back(dynamic_pool);
        get_call.arguments().push_back(pos);
        added_sym.set_value(migrate_expr(get_call));

        code_declt decl(symbol_expr(added_sym));
        decl.operands().push_back(get_call);
        move_to_front_block(decl);

        new_expr = symbol_expr(added_sym);
      }
      else
      {
        side_effect_expr_function_callt set_call;
        get_library_function_call_no_args(
          "bytes_dynamic_set",
          "c:@F@bytes_dynamic_set",
          empty_typet(),
          location,
          set_call);
        set_call.arguments().push_back(address_of_exprt(arg_val));
        set_call.arguments().push_back(pos);
        set_call.arguments().push_back(symbol_expr(added_sym));
        set_call.arguments().push_back(dynamic_pool);
        move_to_back_block(set_call);
        new_expr = symbol_expr(added_sym);
      }
    }
    return false;
  }

  // For mapping arrays (mapping(K=>V)[]), use the array's declared subtype
  // which has fully populated mapping subtypes, rather than `t` which lacks
  // them.  This ensures the result carries the inner mapping's element type
  // so that subsequent m[k] indexing works correctly.
  if (
    array.type().is_array() && get_sol_mapping_array(array.type()) &&
    array.type().has_subtype())
  {
    new_expr = index_exprt(array, pos, array.type().subtype());
  }
  else
    new_expr = index_exprt(array, pos, t);

  return false;
}

bool solidity_convertert::get_index_range_access_expr(
  const nlohmann::json &expr,
  const nlohmann::json & /*literal_type*/,
  exprt &new_expr)
{
  // IndexRangeAccess: data[start:end] on calldata arrays/bytes
  // Model as nondet array of the result type (over-approximation).
  // The slice is a read-only view into calldata, which is already
  // nondeterministic in --function mode.
  locationt location;
  get_start_location_from_stmt(expr, location);

  typet t;
  if (get_type_description(expr["typeDescriptions"], t))
    return true;

  // For bytes calldata slices: result is bytes (dynamic)
  // For T[] calldata slices: result is T[] (dynamic)
  // Both are modeled as nondet values of the result type.
  new_expr = exprt("sideeffect", t);
  new_expr.statement("nondet");
  new_expr.location() = std::move(location);

  return false;
}

bool solidity_convertert::get_new_object_expr(
  const nlohmann::json &expr,
  const nlohmann::json & /*literal_type*/,
  exprt &new_expr)
{
  locationt location;
  get_start_location_from_stmt(expr, location);

  // 1. new dynamic array, e.g.
  //    uint[] memory a = new uint[](7);
  //    uint[] memory a = new uint[](len);
  // 2. new bytes array e.g.
  //    bytes memory b = new bytes(7)
  // 3. new object, e.g.
  //    Base x = new Base(1, 2);
  // 4. new object with options, e.g.
  //    Base x = new Base{value: 1 ether}(1, 2);
  nlohmann::json callee_expr_json;
  if (
    expr.contains("expression") &&
    expr["expression"]["nodeType"] == "FunctionCallOptions")
  {
    callee_expr_json = expr["expression"]["expression"];
  }
  else
  {
    callee_expr_json = expr["expression"];
  }
  if (callee_expr_json.contains("typeName"))
  {
    // case 1
    // e.g.
    //    new uint[](7)
    // convert to
    //    uint y[7] = {0,0,0,0,0,0,0};
    if (is_dyn_array(callee_expr_json["typeName"]))
    {
      if (get_empty_array_ref(expr, new_expr))
        return true;
      return false;
    }
    // case 2
    // the contract/constructor name cannot be "bytes"
    if (
      callee_expr_json["typeName"]["typeDescriptions"]["typeString"]
        .get<std::string>() == "bytes")
    {
      // populate 0x00 to bytes array
      // same process in case SolidityGrammar::ExpressionT::Literal
      assert(expr.contains("arguments") && expr["arguments"].size() == 1);
      exprt size_expr;
      if (
        get_expr(
          expr["arguments"][0],
          expr["expression"]["argumentTypes"][0],
          size_expr))
        return true;

      // Prepare function call: bytes_dynamic_init_zero(len, pool)
      side_effect_expr_function_callt call;
      get_library_function_call_no_args(
        "bytes_dynamic_init_zero",
        "c:@F@bytes_dynamic_init_zero",
        byte_dynamic_t,
        location,
        call);

      call.arguments().push_back(size_expr);

      const exprt pool_member = get_dynamic_pool();
      call.arguments().push_back(pool_member);

      // assert(b[0] ==  (new bytes(4))[0]);
      new_expr = make_aux_var(call, location);
      set_sol_type(new_expr.type(), SolidityGrammar::SolType::BYTES_DYN);
      return false;
    }
  }
  // case 3
  // is equal to Base *x = new base(x);
  exprt call;
  if (get_new_object_ctor_call(expr, false, call))
    return true;

  new_expr = call;
  // check if the new expression has options
  // Options (e.g. {value: amount}) live in the FunctionCallOptions node,
  // which is expr["expression"] when present, not in the outer FunctionCall.
  const nlohmann::json &opts_src =
    (expr.contains("expression") &&
     expr["expression"]["nodeType"] == "FunctionCallOptions")
      ? expr["expression"]
      : expr;
  if (
    opts_src.contains("options") && opts_src.contains("names") &&
    !opts_src["options"].empty() && !opts_src["names"].empty())
  {
    const auto &options = opts_src["options"];
    const auto &names = opts_src["names"];

    for (size_t i = 0; i < options.size(); ++i)
    {
      const auto &opt = options[i];
      std::string opt_name = names[i];
      // model transaction when the option is "value"
      if (opt_name == "value")
      {
        exprt value_expr;
        const nlohmann::json val_type = {
          {"typeIdentifier", "t_uint256"}, {"typeString", "uint256"}};
        if (get_expr(opt, val_type, value_expr))
          return true;
        convert_type_expr(ns, value_expr, unsignedbv_typet(256), opt);

        exprt this_expr;
        if (current_functionDecl)
        {
          if (get_func_decl_this_ref(*current_functionDecl, this_expr))
            return true;
        }
        else
        {
          if (get_ctor_decl_this_ref(expr, this_expr))
            return true;
        }
        exprt front_block = code_blockt();
        exprt back_block = code_blockt();
        if (
          model_transaction(
            expr,
            this_expr,
            new_expr,
            value_expr,
            location,
            front_block,
            back_block))
          return true;

        // Remove the last front_block operand (base.$balance += value).
        // For contract creation, the recipient's $balance is initialized
        // to msg.value inside the payable constructor instead.
        if (!front_block.operands().empty())
          front_block.operands().pop_back();

        for (const auto &op : front_block.operands())
          move_to_front_block(op);
        for (const auto &op : back_block.operands())
          move_to_back_block(op);
        break;
      }
    }
  }

  if (is_bound)
  {
    // fix: x._ESBMC_bind_cname = Base
    // lhs
    exprt lhs;
    if (get_bind_cname_expr(expr, lhs))
      return false; // no lhs

    // rhs
    int ref_decl_id = callee_expr_json["typeName"]["referencedDeclaration"];
    const std::string contract_name = contractNamesMap[ref_decl_id];
    exprt rhs;
    get_cname_expr(contract_name, rhs);

    // do assignment
    exprt _assign = side_effect_exprt("assign", lhs.type());
    c_implicit_typecast(rhs, lhs.type(), ns);
    _assign.operands().push_back(lhs);
    _assign.operands().push_back(rhs);

    convert_expression_to_code(_assign);
    move_to_back_block(_assign);
  }

  return false;
}

// get the initial value for the variable declaration
bool solidity_convertert::get_init_expr(
  const nlohmann::json &init_value,
  const nlohmann::json &literal_type,
  const typet &dest_type,
  exprt &new_expr)
{
  if (literal_type == nullptr)
    return true;

  if (get_expr(init_value, literal_type, new_expr))
    return true;

  convert_type_expr(ns, new_expr, dest_type, init_value);
  return false;
}

// get the name of the contract that contains the target ast_node, including
// library note that the contract_name might be empty
void solidity_convertert::get_current_contract_name(
  const nlohmann::json &ast_node,
  std::string &contract_name)
{
  log_debug("solidity", "\tfinding current contract name");
  if (ast_node.is_null() || ast_node.empty())
  {
    log_debug("solidity", "got empty contract name");
    contract_name = "";
    return;
  }
  if (!ast_node.contains("id"))
  {
    // this could be manually created json.
    // TODO: avoid this kind of implementation
    if (ast_node.is_object() && ast_node["nodeType"] == "ImplicitCastExprClass")
    {
      get_current_contract_name(ast_node["subExpr"], contract_name);
    }
    else
    {
      log_warning("target node do not have id.");
      if (!ast_node.is_object())
        abort();
      log_status("{}", ast_node.dump());
    }
    return;
  }

  const auto &json = find_parent_contract(src_ast_json["nodes"], ast_node);
  if (json.empty() || json.is_null())
  {
    log_debug(
      "solidity",
      "failed to get current contract name, trying to "
      "find id {}, target json is \n{}\n",
      std::to_string(ast_node["id"].get<int>()),
      ast_node.dump());
    return;
  }

  assert(json.contains("name"));

  contract_name = json["name"].get<std::string>();
  log_debug("solidity", "\tcurrent contract name={}", contract_name);
}

// A checked ** overflows in the model exactly when the result does; an
// unchecked one wraps modulo 2^256.
static std::pair<std::string, typet>
pow_model(bool unchecked, const typet &result_type)
{
  if (unchecked)
    return {"sol_pow_wrap", unsignedbv_typet(256)};
  if (result_type.is_signedbv())
    return {"sol_pow_int", signedbv_typet(256)};
  return {"sol_pow_uint", unsignedbv_typet(256)};
}

bool solidity_convertert::get_binary_operator_expr(
  const nlohmann::json &expr,
  exprt &new_expr)
{
  // preliminary step for recursive BinaryOperation
  StackGuard<const nlohmann::json *> binop_guard(
    current_BinOp_type, &(expr["typeDescriptions"]));

  // 1. Convert LHS and RHS
  // For "Assignment" expression, it's called "leftHandSide" or "rightHandSide".
  // For "BinaryOperation" expression, it's called "leftExpression" or
  // "rightExpression"
  exprt lhs;
  exprt rhs;
  nlohmann::json rhs_json;
  locationt l;
  get_location_from_node(expr, l);

  // Nested tuple assignment: ((a,b), c) = (f(), 3)
  // Handled before the operands are converted, which would emit their side
  // effects a second time.
  if (expr.contains("leftHandSide"))
  {
    const nlohmann::json &lhs_json = strip_parentheses(expr["leftHandSide"]);
    if (
      is_tuple_literal(lhs_json) &&
      std::any_of(
        lhs_json["components"].begin(),
        lhs_json["components"].end(),
        [](const nlohmann::json &comp) {
          return !comp.is_null() && is_tuple_literal(strip_parentheses(comp));
        }))
    {
      if (
        flatten_nested_tuple_assignment(
          expr, lhs_json, strip_parentheses(expr["rightHandSide"])))
        return true;
      new_expr = code_skipt();
      return false;
    }
  }

  // data.push() = x; on a bytes array appends x
  if (expr.contains("leftHandSide"))
  {
    const nlohmann::json &call = strip_parentheses(expr["leftHandSide"]);
    if (
      call.value("nodeType", "") == "Identifier" &&
      storage_ref_elements.contains(call["referencedDeclaration"].get<int>()))
    {
      log_error("Reassigning a storage array reference is not supported");
      return true;
    }
    if (
      call.value("nodeType", "") == "FunctionCall" &&
      call["arguments"].empty() &&
      call["expression"].value("nodeType", "") == "MemberAccess" &&
      call["expression"]["memberName"] == "push")
    {
      const nlohmann::json &base_json = call["expression"]["expression"];
      typet base_t;
      if (get_type_description(base_json["typeDescriptions"], base_t))
        return true;
      if (is_bytes_type(base_t))
      {
        exprt base;
        exprt value;
        if (
          get_expr(base_json, base) ||
          get_expr(expr["rightHandSide"], call["typeDescriptions"], value))
          return true;
        convert_type_expr(ns, value, unsignedbv_typet(8), expr);
        side_effect_expr_function_callt push;
        get_library_function_call_no_args(
          "bytes_dynamic_push",
          "c:@F@bytes_dynamic_push",
          empty_typet(),
          l,
          push);
        push.arguments().push_back(address_of_exprt(base));
        push.arguments().push_back(value);
        push.arguments().push_back(get_dynamic_pool());
        new_expr = std::move(push);
        return false;
      }
    }
  }

  if (expr.contains("leftHandSide"))
  {
    nlohmann::json literalType_l = expr["leftHandSide"]["typeDescriptions"];
    nlohmann::json literalType_r = expr["rightHandSide"]["typeDescriptions"];

    current_lhsDecl = true;
    if (get_expr(expr["leftHandSide"], literalType_l, lhs))
      return true;
    current_lhsDecl = false;

    current_rhsDecl = true;
    if (get_expr(expr["rightHandSide"], literalType_r, rhs))
      return true;
    current_rhsDecl = false;

    rhs_json = expr["rightHandSide"];
  }
  else if (expr.contains("leftExpression"))
  {
    nlohmann::json literalType_l = expr["leftExpression"]["typeDescriptions"];
    nlohmann::json literalType_r = expr["rightExpression"]["typeDescriptions"];

    current_lhsDecl = true;
    if (get_expr(expr["leftExpression"], literalType_l, lhs))
      return true;
    current_lhsDecl = false;

    current_rhsDecl = true;
    const bool is_and = expr["operator"] == "&&";
    if (is_and || expr["operator"] == "||")
    {
      // what the right operand queues only runs when it is evaluated
      code_blockt front;
      code_blockt back;
      if (
        get_isolated_expr(
          expr["rightExpression"], literalType_r, rhs, front, back))
        return true;
      if (!front.operands().empty() || !back.operands().empty())
      {
        current_rhsDecl = false;
        const code_blockt none;
        new_expr = is_and ? queue_branches(
                              lhs,
                              bool_t,
                              {rhs, false_exprt()},
                              {front, none},
                              {back, none},
                              l)
                          : queue_branches(
                              lhs,
                              bool_t,
                              {true_exprt(), rhs},
                              {none, front},
                              {none, back},
                              l);
        return false;
      }
    }
    else if (get_expr(expr["rightExpression"], literalType_r, rhs))
      return true;
    current_rhsDecl = false;

    rhs_json = expr["rightExpression"];
  }
  else
    assert(!"should not be here - unrecognized LHS and RHS keywords in expression JSON");

  // 2. Get type
  typet t;
  assert(!current_BinOp_type.empty());
  const nlohmann::json &binop_type = *(current_BinOp_type.top());
  if (get_type_description(binop_type, t))
    return true;

  typet common_type;
  if (expr.contains("commonType"))
  {
    if (get_type_description(expr["commonType"], common_type))
      return true;
  }

  typet lt = lhs.type();
  typet rt = rhs.type();
  SolidityGrammar::SolType lt_sol = get_sol_type(lt);
  SolidityGrammar::SolType rt_sol = get_sol_type(rt);

  // 2.1 special handling for the sol_unbound harness
  convert_unboundcall_nondet(lhs, common_type, l);
  convert_unboundcall_nondet(rhs, common_type, l);

  // 3. Convert opcode
  SolidityGrammar::ExpressionT opcode =
    SolidityGrammar::get_expr_operator_t(expr);
  log_debug(
    "solidity",
    "	@@@ got binop.getOpcode: SolidityGrammar::{}",
    SolidityGrammar::expression_to_str(opcode));

  // keccak256(a) == keccak256(b): the hash models return integers, which are
  // compared as such; `==` is not defined on the BytesStatic struct.
  if (
    expr.contains("leftExpression") && is_bytesN_type(common_type) &&
    lhs.type().is_unsignedbv() && rhs.type().is_unsignedbv() &&
    expr["leftExpression"]["typeDescriptions"] ==
      expr["rightExpression"]["typeDescriptions"])
    common_type = unsignedbv_typet(256);

  if (is_byte_type(lhs.type()) || is_byte_type(rhs.type()))
  {
    log_debug("solidity", "\t\tHandling BYTES/BYTESN operators");

    bool is_static = is_bytesN_type(lt) && is_bytesN_type(rt);
    bool is_dynamic = is_bytes_type(lt) && is_bytes_type(rt);

    switch (opcode)
    {
    case SolidityGrammar::ExpressionT::BO_LT:
    case SolidityGrammar::ExpressionT::BO_GT:
    case SolidityGrammar::ExpressionT::BO_LE:
    case SolidityGrammar::ExpressionT::BO_GE:
    {
      // bytesN values are ordered by their big-endian value
      if (!is_bytesN_type(common_type))
      {
        log_error("Relational operators are only supported on bytesN types");
        return true;
      }
      const typet u256 = unsignedbv_typet(256);
      const auto to_uint = [&](exprt &op, const nlohmann::json &op_json) {
        if (
          !is_byte_type(op.type()) && get_expr(op_json, expr["commonType"], op))
          return true;
        convert_type_expr(ns, op, common_type, expr);
        op = make_aux_var(op, l);
        convert_type_expr(ns, op, u256, expr);
        return false;
      };
      if (
        to_uint(lhs, expr["leftExpression"]) ||
        to_uint(rhs, expr["rightExpression"]))
        return true;
      common_type = u256;
      break;
    }
    case SolidityGrammar::ExpressionT::BO_EQ:
    case SolidityGrammar::ExpressionT::BO_NE:
    {
      side_effect_expr_function_callt call_expr;
      std::string fname;
      std::string fid;
      if (is_static)
      {
        // the model compares lengths: widen the shorter operand first
        convert_type_expr(ns, lhs, common_type, expr);
        convert_type_expr(ns, rhs, common_type, expr);
        fname = "bytes_static_equal";
        fid = "c:@F@bytes_static_equal";
      }
      else if (is_dynamic)
      {
        fname = "bytes_dynamic_equal";
        fid = "c:@F@bytes_dynamic_equal";
      }
      else
      {
        assert(!common_type.id().empty());
        // try to convert non-bytes operand to matching type
        // e.g. data2 == 0x00746573
        if (!is_byte_type(rhs.type()))
        {
          current_rhsDecl = true;
          if (get_expr(expr["rightExpression"], expr["commonType"], rhs))
            return true;
          current_rhsDecl = false;
          convert_type_expr(ns, rhs, common_type, expr);
        }
        else
        {
          current_rhsDecl = true;
          if (get_expr(expr["leftExpression"], expr["commonType"], lhs))
            return true;
          current_rhsDecl = false;
          convert_type_expr(ns, lhs, common_type, expr);
        }

        lt_sol = get_sol_type(lhs.type());
        rt_sol = get_sol_type(rhs.type());
        is_static = is_bytesN_type(lhs.type()) && is_bytesN_type(rhs.type());
        is_dynamic = is_bytes_type(lhs.type()) && is_bytes_type(rhs.type());

        if (is_static)
        {
          fname = "bytes_static_equal";
          fid = "c:@F@bytes_static_equal";
        }
        else if (is_dynamic)
        {
          fname = "bytes_dynamic_equal";
          fid = "c:@F@bytes_dynamic_equal";
        }
        else
        {
          log_error(
            "Incompatible bytes comparison: {} vs {}",
            SolidityGrammar::sol_type_to_str(lt_sol),
            SolidityGrammar::sol_type_to_str(rt_sol));
          return true;
        }
      }

      get_library_function_call_no_args(fname, fid, bool_t, l, call_expr);

      exprt lhs_tmp = make_aux_var(lhs, l);
      exprt rhs_tmp = make_aux_var(rhs, l);

      call_expr.arguments().push_back(address_of_exprt(lhs_tmp));
      call_expr.arguments().push_back(address_of_exprt(rhs_tmp));

      if (is_dynamic)
      {
        const exprt pool_member = get_dynamic_pool();
        call_expr.arguments().push_back(pool_member);
      }

      if (opcode == SolidityGrammar::ExpressionT::BO_EQ)
        new_expr = std::move(call_expr);
      else
        new_expr = not_exprt(call_expr);
      new_expr.location() = std::move(l);
      return false;
    }

    case SolidityGrammar::ExpressionT::BO_Shl:
    case SolidityGrammar::ExpressionT::BO_Shr:
    {
      if (!is_bytesN_type(lt))
      {
        log_error(
          "Shift operations only supported on bytesN types, got {}",
          SolidityGrammar::sol_type_to_str(lt_sol));
        return true;
      }

      std::string fname = (opcode == SolidityGrammar::ExpressionT::BO_Shl)
                            ? "bytes_static_shl"
                            : "bytes_static_shr";

      side_effect_expr_function_callt call_expr;
      get_library_function_call_no_args(
        fname, "c:@F@" + fname, lhs.type(), l, call_expr);

      exprt lhs_tmp = make_aux_var(lhs, l);
      call_expr.arguments().push_back(address_of_exprt(lhs_tmp));
      call_expr.arguments().push_back(rhs);

      new_expr = std::move(call_expr);
      new_expr.location() = std::move(l);
      return false;
    }

    case SolidityGrammar::ExpressionT::BO_And:
    case SolidityGrammar::ExpressionT::BO_Or:
    case SolidityGrammar::ExpressionT::BO_Xor:
    {
      if (!is_static)
      {
        log_error("Bitwise operations only supported for static bytesN");
        return true;
      }

      std::string fname;
      std::string fid;
      if (opcode == SolidityGrammar::ExpressionT::BO_And)
      {
        fname = "bytes_static_and";
        fid = "c:@F@bytes_static_and";
      }
      else if (opcode == SolidityGrammar::ExpressionT::BO_Or)
      {
        fname = "bytes_static_or";
        fid = "c:@F@bytes_static_or";
      }
      else
      {
        fname = "bytes_static_xor";
        fid = "c:@F@bytes_static_xor";
      }

      side_effect_expr_function_callt call_expr;
      get_library_function_call_no_args(fname, fid, lhs.type(), l, call_expr);

      exprt lhs_tmp = make_aux_var(lhs, l);
      exprt rhs_tmp = make_aux_var(rhs, l);

      call_expr.arguments().push_back(address_of_exprt(lhs_tmp));
      call_expr.arguments().push_back(address_of_exprt(rhs_tmp));

      new_expr = std::move(call_expr);
      new_expr.location() = std::move(l);
      return false;
    }
    case SolidityGrammar::ExpressionT::BO_Assign:
    {
      // data2 = 0x0074657374;
      if (!is_byte_type(rhs.type()))
      {
        auto l_json = expr.contains("commonType") ? expr["commonType"]
                                                  : expr["typeDescriptions"];
        // redo get expr
        if (get_expr(expr["rightHandSide"], l_json, rhs))
          return true;
      }
      break;
    }
    default:
      break;
    }
  }

  switch (opcode)
  {
  case SolidityGrammar::ExpressionT::BO_Assign:
  {
    // Standard (non-nested) tuple assignment
    if (
      rt_sol == SolidityGrammar::SolType::TUPLE_INSTANCE ||
      rt_sol == SolidityGrammar::SolType::TUPLE_RETURNS)
    {
      construct_tuple_assigments(expr, lhs, rhs);
      new_expr = code_skipt();
      return false;
    }
    else if (
      (rt_sol == SolidityGrammar::SolType::ARRAY ||
       rt_sol == SolidityGrammar::SolType::ARRAY_LITERAL) &&
      lhs.is_symbol() && get_sol_dynarray_state(lt))
    {
      // Dynarray state var: element-wise assignment from array literal
      // e.g. items = [1,2,3] → items[0]=1; items[1]=2; items[2]=3; items_len=3
      typet elem_type = lt.subtype();
      const nlohmann::json &rhs_json = expr["rightHandSide"];
      unsigned count = 0;
      if (rhs_json.contains("components"))
      {
        for (unsigned i = 0; i < rhs_json["components"].size(); i++)
        {
          exprt val;
          if (
            get_expr(
              rhs_json["components"][i],
              rhs_json["components"][i]["typeDescriptions"],
              val))
            return true;
          c_implicit_typecast(val, elem_type, ns);
          exprt idx = constant_exprt(
            integer2binary(i, bv_width(unsignedbv_typet(256))),
            std::to_string(i),
            unsignedbv_typet(256));
          exprt elem_assign = side_effect_exprt("assign", elem_type);
          elem_assign.copy_to_operands(index_exprt(lhs, idx, elem_type), val);
          convert_expression_to_code(elem_assign);
          move_to_front_block(elem_assign);
          count++;
        }
      }
      // Set length
      std::string len_id = lhs.identifier().as_string() + "_dynarray_len";
      const symbolt *len_sym = ns.lookup(len_id);
      assert(len_sym);
      exprt len_ref = symbol_expr(*len_sym);
      exprt count_expr = constant_exprt(
        integer2binary(count, bv_width(unsignedbv_typet(256))),
        std::to_string(count),
        unsignedbv_typet(256));
      exprt len_assign = side_effect_exprt("assign", unsignedbv_typet(256));
      len_assign.copy_to_operands(len_ref, count_expr);
      convert_expression_to_code(len_assign);
      move_to_front_block(len_assign);
      new_expr = code_skipt();
      return false;
    }
    else if (
      rt.is_pointer() && lt.is_pointer() && has_sol_array_size(lt) &&
      has_sol_array_size(rt) &&
      (get_sol_array_size(lt) != get_sol_array_size(rt) ||
       lt.subtype() != rt.subtype() ||
       get_sol_bytesn_size(lt.subtype()) != get_sol_bytesn_size(rt.subtype())))
      // e.g. uint[4] a; uint8[2] b; a = b;
      rhs = allocate_static_array(rhs, lt, l);
    else if (
      rt_sol == SolidityGrammar::SolType::ARRAY ||
      rt_sol == SolidityGrammar::SolType::ARRAY_LITERAL)
    {
      if (rt_sol == SolidityGrammar::SolType::ARRAY_LITERAL)
        // construct aux_array while adding padding
        // e.g. data1 = [1,2] ==> data1 = aux_array$1
        convert_type_expr(ns, rhs, lhs, expr);

      // get size
      exprt size_expr;
      get_size_expr(rhs, size_expr);

      // get sizeof
      exprt size_of_expr;
      // e.g. uint[] public tt; t = [1, 2, 3];
      // lt.subtype = uint256
      // rt.subtype = uint8
      get_size_of_expr(lt.subtype(), size_of_expr);

      // do array copy
      side_effect_expr_function_callt acpy_call;
      get_arrcpy_function_call(lhs.location(), acpy_call);

      acpy_call.arguments().push_back(rhs);
      acpy_call.arguments().push_back(size_expr);
      acpy_call.arguments().push_back(size_of_expr);
      c_implicit_typecast(acpy_call, lt, ns);

      rhs = std::move(acpy_call);
    }
    else if (
      rt_sol == SolidityGrammar::SolType::DYNARRAY && lhs.is_symbol() &&
      get_sol_dynarray_state(lt))
    {
      // Dynarray state var: skip arrcpy, just note the assignment is handled
      // by the caller's existing mechanism (element-wise via loops would be
      // needed, but for now we just skip — this pattern is rare)
      new_expr = code_skipt();
      return false;
    }
    else if (rt_sol == SolidityGrammar::SolType::DYNARRAY)
    {
      /* e.g.
        int[] public data1;
        int[] memory ac;
        ac = new int[](10);
        data1 = ac;  // target

      we convert it as
        data1 = _ESBMC_arrcpy(ac, get_array_size(ac), type_size);
      */

      // get size
      exprt size_expr;
      get_size_expr(rhs, size_expr);

      // get sizeof
      exprt size_of_expr;
      get_size_of_expr(rt.subtype(), size_of_expr);

      // do array copy
      side_effect_expr_function_callt acpy_call;
      get_arrcpy_function_call(lhs.location(), acpy_call);
      acpy_call.arguments().push_back(rhs);
      acpy_call.arguments().push_back(size_expr);
      acpy_call.arguments().push_back(size_of_expr);
      c_implicit_typecast(acpy_call, lt, ns);

      rhs = std::move(acpy_call);
      // fall through to do assignment
    }
    else if (
      rt_sol == SolidityGrammar::SolType::ARRAY_CALLOC && lhs.is_symbol() &&
      get_sol_dynarray_state(lt))
    {
      // Dynarray state var: `items = new uint[](n)` → just set length = n
      exprt size_expr;
      if (!rhs_json.contains("arguments"))
        abort();
      nlohmann::json callee_arg_json = rhs_json["arguments"][0];
      const nlohmann::json lit_type = callee_arg_json["typeDescriptions"];
      if (get_expr(callee_arg_json, lit_type, size_expr))
        return true;
      c_implicit_typecast(size_expr, unsignedbv_typet(256), ns);

      std::string len_id = lhs.identifier().as_string() + "_dynarray_len";
      const symbolt *len_sym = ns.lookup(len_id);
      assert(len_sym);
      exprt len_ref = symbol_expr(*len_sym);
      exprt len_assign = side_effect_exprt("assign", unsignedbv_typet(256));
      len_assign.copy_to_operands(len_ref, size_expr);
      convert_expression_to_code(len_assign);
      move_to_front_block(len_assign);
      new_expr = code_skipt();
      return false;
    }
    else if (rt_sol == SolidityGrammar::SolType::ARRAY_CALLOC)
    {
      /* e.g.
        int[] memory ac;
        ac = new int[](10);
      */
      exprt size_expr;
      if (!rhs_json.contains("arguments"))
        abort();
      nlohmann::json callee_arg_json = rhs_json["arguments"][0];
      const nlohmann::json literal_type = callee_arg_json["typeDescriptions"];

      // get new array
      if (get_expr(callee_arg_json, literal_type, size_expr))
        return true;

      // rhs is the calloc, of type void *, so size by the target's elements
      exprt size_of_expr;
      get_size_of_expr(lt.subtype(), size_of_expr);

      // do array copy
      side_effect_expr_function_callt acpy_call;
      get_arrcpy_function_call(lhs.location(), acpy_call);

      acpy_call.arguments().push_back(rhs);
      acpy_call.arguments().push_back(size_expr);
      acpy_call.arguments().push_back(size_of_expr);
      c_implicit_typecast(acpy_call, lt, ns);

      rhs = std::move(acpy_call);
    }
    else if (lt_sol == SolidityGrammar::SolType::STRING)
    {
      evaluate_rhs_first(lhs, rhs, l);
      get_string_assignment(lhs, rhs, new_expr);
      return false;
    }
    copy_struct_across_storage(
      expr["leftHandSide"]["typeDescriptions"],
      expr["rightHandSide"]["typeDescriptions"],
      l,
      rhs,
      &lhs);

    new_expr = side_effect_exprt("assign", t);
    break;
  }
  case SolidityGrammar::ExpressionT::BO_Add:
  {
    if (t.is_floatbv())
      assert(!"Solidity does not support FP arithmetic as of v0.8.6.");
    else
      new_expr = exprt("+", t);
    break;
  }
  case SolidityGrammar::ExpressionT::BO_Sub:
  {
    if (t.is_floatbv())
      assert(!"Solidity does not support FP arithmetic as of v0.8.6.");
    else
      new_expr = exprt("-", t);
    break;
  }
  case SolidityGrammar::ExpressionT::BO_Mul:
  {
    if (t.is_floatbv())
      assert(!"Solidity does not support FP arithmetic as of v0.8.6.");
    else
      new_expr = exprt("*", t);
    break;
  }
  case SolidityGrammar::ExpressionT::BO_Div:
  {
    if (t.is_floatbv())
      assert(!"Solidity does not support FP arithmetic as of v0.8.6.");
    else
      new_expr = exprt("/", t);
    break;
  }
  case SolidityGrammar::ExpressionT::BO_Rem:
  {
    new_expr = exprt("mod", t);
    break;
  }
  case SolidityGrammar::ExpressionT::BO_Shl:
  {
    new_expr = exprt("shl", t);
    break;
  }
  case SolidityGrammar::ExpressionT::BO_Shr:
  {
    new_expr = exprt("shr", t);
    break;
  }
  case SolidityGrammar::BO_And:
  {
    new_expr = exprt("bitand", t);
    break;
  }
  case SolidityGrammar::BO_Xor:
  {
    new_expr = exprt("bitxor", t);
    break;
  }
  case SolidityGrammar::BO_Or:
  {
    new_expr = exprt("bitor", t);
    break;
  }
  case SolidityGrammar::ExpressionT::BO_GT:
  {
    new_expr = exprt(">", t);
    break;
  }
  case SolidityGrammar::ExpressionT::BO_LT:
  {
    new_expr = exprt("<", t);
    break;
  }
  case SolidityGrammar::ExpressionT::BO_GE:
  {
    new_expr = exprt(">=", t);
    break;
  }
  case SolidityGrammar::ExpressionT::BO_LE:
  {
    new_expr = exprt("<=", t);
    break;
  }
  case SolidityGrammar::ExpressionT::BO_NE:
  {
    new_expr = exprt("notequal", t);
    break;
  }
  case SolidityGrammar::ExpressionT::BO_EQ:
  {
    new_expr = exprt("=", t);
    break;
  }
  case SolidityGrammar::ExpressionT::BO_LAnd:
  {
    new_expr = exprt("and", t);
    break;
  }
  case SolidityGrammar::ExpressionT::BO_LOr:
  {
    new_expr = exprt("or", t);
    break;
  }
  case SolidityGrammar::ExpressionT::BO_Pow:
  {
    // lhs**rhs => pow(lhs, rhs)

    // optimization: if both base and exponent are constant, use bigint::power
    exprt new_lhs = lhs;
    exprt new_rhs = rhs;
    // remove typecast
    while (new_lhs.id() == "typecast")
      new_lhs = new_lhs.op0();
    while (new_rhs.id() == "typecast")
      new_rhs = new_rhs.op0();
    if (new_lhs.is_constant() && new_rhs.is_constant())
    {
      //? it seems the solc cannot generate ast_json for constant power like
      // 2**20
      BigInt base;
      if (to_integer(new_lhs, base))
      {
        log_error("failed to convert constant: {}", new_lhs.pretty());
        abort();
      }

      BigInt exp;
      if (to_integer(new_rhs, exp))
      {
        log_error("failed to convert constant: {}", new_rhs.pretty());
        abort();
      }

      BigInt res = ::power(base, exp);
      exprt tmp = from_integer(res, unsignedbv_typet(256));

      if (tmp.is_nil())
        return true;

      new_expr.swap(tmp);
    }
    else
    {
      // Use integer power function to avoid fixedbv/floatbv type mismatch.
      // Solidity ** is purely integer arithmetic.
      unsignedbv_typet u256(256);
      side_effect_expr_function_callt call_expr;
      const auto [pow_fn, pow_type] = pow_model(in_unchecked_block, t);
      get_library_function_call_no_args(
        pow_fn, "c:@F@" + pow_fn, pow_type, lhs.location(), call_expr);

      call_expr.arguments().push_back(typecast_exprt(lhs, call_expr.type()));
      call_expr.arguments().push_back(typecast_exprt(rhs, u256));

      new_expr = std::move(call_expr);
    }
    new_expr.location() = std::move(l);
    // do not fall through
    return false;
  }
  default:
  {
    evaluate_rhs_first(lhs, rhs, l);
    if (get_compound_assign_expr(expr, lhs, rhs, common_type, new_expr))
    {
      log_error("Unimplemented binary operator");
      return true;
    }

    return false;
  }
  }

  // 4.1 check if it needs implicit type conversion
  convert_operand_types(
    lhs,
    rhs,
    common_type,
    opcode == SolidityGrammar::ExpressionT::BO_Shl ||
      opcode == SolidityGrammar::ExpressionT::BO_Shr,
    expr);

  if (opcode == SolidityGrammar::ExpressionT::BO_Assign)
    evaluate_rhs_first(lhs, rhs, l);

  // 4.2 Copy to operands
  new_expr.copy_to_operands(lhs, rhs);

  switch (opcode)
  {
  case SolidityGrammar::ExpressionT::BO_Add:
  case SolidityGrammar::ExpressionT::BO_Sub:
  case SolidityGrammar::ExpressionT::BO_Mul:
  case SolidityGrammar::ExpressionT::BO_Div:
  case SolidityGrammar::ExpressionT::BO_Rem:
    // Keeps the C adjuster from promoting the operands to int.
    new_expr.type().set("#extint", true);
    break;
  default:
    break;
  }

  // Solidity has no integer promotion: the bits shifted out of the left
  // operand's type are lost. They are masked off, as --overflow-check reports
  // a cast that drops them.
  if (opcode == SolidityGrammar::ExpressionT::BO_Shl)
  {
    if (t.is_unsignedbv())
    {
      const typet u256 = unsignedbv_typet(256);
      new_expr.type() = u256;
      new_expr.op0() = typecast_exprt(new_expr.op0(), u256);
      new_expr = gen_binary(
        "bitand",
        u256,
        new_expr,
        from_integer(BigInt::power2(bv_width(t)) - 1, u256));
    }
    new_expr = typecast_exprt(new_expr, t);
  }

  return false;
}

bool solidity_convertert::get_compound_assign_expr(
  const nlohmann::json &expr,
  exprt &lhs,
  exprt &rhs,
  typet &common_type,
  exprt &new_expr)
{
  // equivalent to clang_c_convertert::get_compound_assign_expr
  SolidityGrammar::ExpressionT opcode =
    SolidityGrammar::get_expr_operator_t(expr);

  locationt location;
  get_location_from_node(expr, location);

  typet lt = lhs.type();

  if (is_bytesN_type(lt))
  {
    std::string fname;
    switch (opcode)
    {
    case SolidityGrammar::ExpressionT::BO_ShlAssign:
      fname = "bytes_static_shl";
      break;
    case SolidityGrammar::ExpressionT::BO_ShrAssign:
      fname = "bytes_static_shr";
      break;
    case SolidityGrammar::ExpressionT::BO_AndAssign:
      fname = "bytes_static_and";
      break;
    case SolidityGrammar::ExpressionT::BO_OrAssign:
      fname = "bytes_static_or";
      break;
    case SolidityGrammar::ExpressionT::BO_XorAssign:
      fname = "bytes_static_xor";
      break;
    default:
      log_error("Unsupported compound op for bytesN");
      return true;
    }

    side_effect_expr_function_callt call_expr;
    get_library_function_call_no_args(
      fname, "c:@F@" + fname, lt, location, call_expr);

    exprt lhs_tmp = make_aux_var(lhs, location);
    call_expr.arguments().push_back(address_of_exprt(lhs_tmp));

    if (
      opcode == SolidityGrammar::ExpressionT::BO_ShlAssign ||
      opcode == SolidityGrammar::ExpressionT::BO_ShrAssign)
    {
      call_expr.arguments().push_back(rhs);
    }
    else
    {
      exprt rhs_tmp = make_aux_var(rhs, location);
      call_expr.arguments().push_back(address_of_exprt(rhs_tmp));
    }

    code_assignt assign(lhs, call_expr);
    assign.location() = std::move(location);
    new_expr = std::move(assign);
    return false;
  }

  switch (opcode)
  {
  case SolidityGrammar::ExpressionT::BO_AddAssign:
  {
    new_expr = side_effect_exprt("assign+");
    break;
  }
  case SolidityGrammar::ExpressionT::BO_SubAssign:
  {
    new_expr = side_effect_exprt("assign-");
    break;
  }
  case SolidityGrammar::ExpressionT::BO_MulAssign:
  {
    new_expr = side_effect_exprt("assign*");
    break;
  }
  case SolidityGrammar::ExpressionT::BO_DivAssign:
  {
    new_expr = side_effect_exprt("assign_div");
    break;
  }
  case SolidityGrammar::ExpressionT::BO_RemAssign:
  {
    new_expr = side_effect_exprt("assign_mod");
    break;
  }
  case SolidityGrammar::ExpressionT::BO_ShlAssign:
  {
    new_expr = side_effect_exprt("assign_shl");
    break;
  }
  case SolidityGrammar::ExpressionT::BO_ShrAssign:
  {
    new_expr = side_effect_exprt("assign_shr");
    break;
  }
  case SolidityGrammar::ExpressionT::BO_AndAssign:
  {
    new_expr = side_effect_exprt("assign_bitand");
    break;
  }
  case SolidityGrammar::ExpressionT::BO_XorAssign:
  {
    new_expr = side_effect_exprt("assign_bitxor");
    break;
  }
  case SolidityGrammar::ExpressionT::BO_OrAssign:
  {
    new_expr = side_effect_exprt("assign_bitor");
    break;
  }
  default:
    log_error("Unimplemented compound assignment operator");
    return true;
  }

  convert_operand_types(
    lhs,
    rhs,
    common_type,
    opcode == SolidityGrammar::ExpressionT::BO_ShlAssign ||
      opcode == SolidityGrammar::ExpressionT::BO_ShrAssign,
    expr);

  new_expr.copy_to_operands(lhs, rhs);
  new_expr.location() = std::move(location);
  if (lhs.type() == rhs.type())
  {
    // Keeps the C adjuster from promoting the operands to int.
    typet computation_type = lhs.type();
    computation_type.set("#extint", true);
    new_expr.set("computation_type", computation_type);
  }
  return false;
}

void solidity_convertert::convert_operand_types(
  exprt &lhs,
  exprt &rhs,
  const typet &common_type,
  bool is_shift,
  const nlohmann::json &expr)
{
  if (!common_type.id().empty())
    convert_type_expr(ns, lhs, common_type, expr);

  // A shift's commonType is its left operand's type, but the count must not
  // be truncated to it (Solidity docs, Types, "Shifts").
  if (is_shift)
    convert_type_expr(ns, rhs, unsignedbv_typet(256), expr);
  else if (!common_type.id().empty())
    convert_type_expr(ns, rhs, common_type, expr);
  else if (lhs.type() != rhs.type())
    convert_type_expr(ns, rhs, lhs, expr);
}

bool solidity_convertert::get_unary_operator_expr(
  const nlohmann::json &expr,
  const nlohmann::json &literal_type,
  exprt &new_expr)
{
  // 1. get UnaryOperation opcode
  SolidityGrammar::ExpressionT opcode =
    SolidityGrammar::get_unary_expr_operator_t(expr, expr["prefix"]);
  log_debug(
    "solidity",
    "	@@@ got uniop.getOpcode: SolidityGrammar::{}",
    SolidityGrammar::expression_to_str(opcode));

  // Handle delete specially: its type is tuple() (void), not the operand type.
  // Solidity `delete x` resets x to its default value (0, false, address(0),
  // etc.)
  if (opcode == SolidityGrammar::ExpressionT::UO_Delete)
  {
    exprt unary_sub;
    if (get_expr(expr["subExpression"], literal_type, unary_sub))
      return true;

    // The entries of the mappings stay, so only the length is reset.
    typet array_t;
    if (
      get_mapping_array_handle_type(
        expr["subExpression"]["typeDescriptions"], array_t))
    {
      const locationt location = unary_sub.location();
      if (get_sol_array_size(array_t) == "0")
        new_expr =
          get_mapping_array_member(unary_sub, array_t, "clear", location);
      else
        new_expr = code_skipt();
      return false;
    }

    // Resolve symbol types (e.g. structs) to their underlying type for gen_zero
    typet resolved_type = unary_sub.type();
    if (resolved_type.id() == "symbol")
    {
      const symbolt *s = ns.lookup(resolved_type.identifier());
      if (s)
        resolved_type = s->get_type();
    }

    exprt zero = gen_zero(resolved_type);
    if (zero.is_nil())
    {
      log_error(
        "delete: cannot generate default value for type {}",
        resolved_type.id_string());
      return true;
    }

    // For symbol-typed structs, cast back to the original symbol type
    if (unary_sub.type().id() == "symbol" && resolved_type.id() == "struct")
      zero.type() = unary_sub.type();

    new_expr = side_effect_exprt("assign", unary_sub.type());
    new_expr.operands().push_back(unary_sub);
    new_expr.operands().push_back(zero);
    return false;
  }

  // 2. get type
  typet uniop_type;
  if (get_type_description(expr["typeDescriptions"], uniop_type))
    return true;

  // 3. get subexpr
  exprt unary_sub;
  if (get_expr(expr["subExpression"], literal_type, unary_sub))
    return true;

  switch (opcode)
  {
  case SolidityGrammar::ExpressionT::UO_PreDec:
  {
    new_expr = side_effect_exprt("predecrement", uniop_type);
    break;
  }
  case SolidityGrammar::ExpressionT::UO_PreInc:
  {
    new_expr = side_effect_exprt("preincrement", uniop_type);
    break;
  }
  case SolidityGrammar::UO_PostDec:
  {
    new_expr = side_effect_exprt("postdecrement", uniop_type);
    break;
  }
  case SolidityGrammar::UO_PostInc:
  {
    new_expr = side_effect_exprt("postincrement", uniop_type);
    break;
  }
  case SolidityGrammar::ExpressionT::UO_Minus:
  {
    new_expr = exprt("unary-", uniop_type);
    break;
  }
  case SolidityGrammar::ExpressionT::UO_Not:
  {
    new_expr = exprt("bitnot", uniop_type);
    break;
  }

  case SolidityGrammar::ExpressionT::UO_LNot:
  {
    new_expr = exprt("not", bool_t);
    break;
  }
  default:
  {
    log_error("Unimplemented unary operator");
    return true;
  }
  }

  new_expr.operands().push_back(unary_sub);
  // the C adjuster promotes the operand, so ~ would set the bits above it
  if (
    opcode == SolidityGrammar::ExpressionT::UO_Not &&
    uniop_type.is_unsignedbv())
    new_expr = gen_binary(
      "bitxor",
      uniop_type,
      unary_sub,
      from_integer(BigInt::power2(bv_width(uniop_type)) - 1, uniop_type));
  return false;
}

bool solidity_convertert::get_conditional_operator_expr(
  const nlohmann::json &expr,
  exprt &new_expr)
{
  exprt cond;
  if (get_expr(expr["condition"], cond))
    return true;

  exprt then;
  exprt else_expr;
  std::array<code_blockt, 2> front;
  std::array<code_blockt, 2> back;
  if (
    get_isolated_expr(
      expr["trueExpression"],
      expr["typeDescriptions"],
      then,
      front[0],
      back[0]) ||
    get_isolated_expr(
      expr["falseExpression"],
      expr["typeDescriptions"],
      else_expr,
      front[1],
      back[1]))
    return true;

  typet t;
  if (get_type_description(expr["typeDescriptions"], t))
    return true;

  // a static array in memory or storage is a pointer to its first element
  if (
    get_sol_type(t) == SolidityGrammar::SolType::ARRAY_LITERAL &&
    then.type().is_pointer() && else_expr.type().is_pointer())
    t = then.type();

  const auto is_empty = [](const code_blockt &block) {
    return block.operands().empty();
  };
  if (
    !std::all_of(front.begin(), front.end(), is_empty) ||
    !std::all_of(back.begin(), back.end(), is_empty))
  {
    locationt location;
    get_location_from_node(expr, location);
    new_expr =
      queue_branches(cond, t, {then, else_expr}, front, back, location);
    return false;
  }

  exprt if_expr("if", t);
  if_expr.copy_to_operands(cond, then, else_expr);

  new_expr = std::move(if_expr);

  return false;
}

bool solidity_convertert::get_cast_expr(
  const nlohmann::json &cast_expr,
  exprt &new_expr,
  const nlohmann::json literal_type)
{
  // 1. convert subexpr
  exprt expr;
  if (get_expr(cast_expr["subExpr"], literal_type, expr))
    return true;

  // 2. get type
  typet type;
  if (cast_expr["castType"].get<std::string>() == "ArrayToPointerDecay")
  {
    // Array's cast_expr will have cast_expr["subExpr"]["typeDescriptions"]:
    //  "typeIdentifier": "t_array$_t_uint8_$2_memory_ptr"
    //  "typeString": "uint8[2] memory"
    // For the data above, SolidityGrammar::get_type_name_t will return
    // ArrayTypeName. But we want Pointer type. Hence, adjusting the type
    // manually to make it like:
    //   "typeIdentifier": "ArrayToPtr",
    //   "typeString": "uint8[2] memory"
    nlohmann::json adjusted_type =
      make_array_to_pointer_type(cast_expr["subExpr"]["typeDescriptions"]);
    if (get_type_description(adjusted_type, type))
      return true;
  }
  // TODO: Maybe can just type = expr.type() for other types as well. Need to
  // make sure types are all set in get_expr (many functions are called multiple
  // times to perform the same action).
  else
  {
    type = expr.type();
  }

  // 3. get cast type and generate typecast
  SolidityGrammar::ImplicitCastTypeT cast_type =
    SolidityGrammar::get_implicit_cast_type_t(
      cast_expr["castType"].get<std::string>());
  switch (cast_type)
  {
  case SolidityGrammar::ImplicitCastTypeT::LValueToRValue:
  {
    c_implicit_typecast(expr, type, ns);
    break;
  }
  case SolidityGrammar::ImplicitCastTypeT::FunctionToPointerDecay:
  case SolidityGrammar::ImplicitCastTypeT::ArrayToPointerDecay:
  {
    break;
  }
  default:
  {
    log_error("Unimplemented implicit cast type");
    return true;
  }
  }

  new_expr = std::move(expr);
  return false;
}
