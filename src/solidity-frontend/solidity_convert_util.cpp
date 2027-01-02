/// \file solidity_convert_util.cpp
/// \brief Utility and helper functions for the Solidity converter.
///
/// Provides shared utility methods used across the converter: source location
/// extraction, AST node search by ID, parent node lookup, contract name
/// resolution, line number computation from source ranges, JSON AST traversal
/// helpers, and various name/ID construction routines.

#include <solidity-frontend/solidity_convert.h>
#include <util/lang/c_typecast.h>
#include <util/arith/arith_tools.h>
#include <util/arith/bitvector.h>
#include <util/lang/c_sizeof.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <util/base/i2string.h>
#include <util/arith/mp_arith.h>
#include <util/irep/std_expr.h>
#include <util/message/message.h>
#include <clang-c-frontend/padding.h>
#include <algorithm>
#include <regex>
#include <optional>

#include <fstream>

// The converter lowers a.pop() to `length = length - 1`, an operator the source
// does not have.
static bool is_array_pop(const nlohmann::json &ast_node)
{
  const nlohmann::json *call = &ast_node;
  if (call->value("nodeType", "") == "ExpressionStatement")
    call = &call->at("expression");
  return call->value("nodeType", "") == "FunctionCall" &&
         call->at("expression").value("memberName", "") == "pop";
}

void solidity_convertert::get_location_from_node(
  const nlohmann::json &ast_node,
  locationt &location)
{
  location.set_line(get_line_number(ast_node));
  location.set_file(
    absolute_path); // assume absolute_path is the name of the contrace file,
                    // since we ran solc in the same directory
  if (in_unchecked_block)
    location.set("#sol_unchecked", "1");
  else if (has_checked_arithmetic && !is_array_pop(ast_node))
    location.set("#sol_checked", "1");

  // To annotate local declaration within a function
  if (current_functionDecl)
  {
    location.set_function(current_functionName); // set the function where this
                                                 // local variable belongs to
  }
}

void solidity_convertert::get_start_location_from_stmt(
  const nlohmann::json &ast_node,
  locationt &location)
{
  std::string function_name;

  if (current_functionDecl)
    function_name = current_functionName;

  // The line number is derived from the Solidity AST JSON source range.
  location.set_line(get_line_number(ast_node));
  location.set_file(
    absolute_path); // assume absolute_path is the name of the contrace file,
                    // since we ran solc in the same directory

  if (!function_name.empty())
    location.set_function(function_name);
}

void solidity_convertert::get_final_location_from_stmt(
  const nlohmann::json &ast_node,
  locationt &location)
{
  std::string function_name;

  if (current_functionDecl)
    function_name = current_functionName;

  // The line number is derived from the Solidity AST JSON source range.
  location.set_line(get_line_number(ast_node, true));
  location.set_file(
    absolute_path); // assume absolute_path is the name of the contrace file,
                    // since we ran solc in the same directory

  if (!function_name.empty())
    location.set_function(function_name);
}

unsigned int solidity_convertert::get_line_number(
  const nlohmann::json &ast_node,
  bool final_position)
{
  // Solidity src means "start:length:index", where "start" represents the
  // position of the first char byte of the identifier.
  std::string src = ast_node.contains("src")
                      ? ast_node["src"].get<std::string>()
                      : get_src_from_json(ast_node);

  std::string position = src.substr(0, src.find(':'));
  // size_t, not unsigned int: narrowing here would wrap an out-of-range offset
  // back into the buffer and silently bypass the clamp below.
  size_t byte_position = std::stoul(position) + 1;

  if (final_position)
    byte_position = add_offset(src, byte_position);

  // A `src` range can point past the end of contract_contents when the .solast
  // was generated from another revision of the source or from a multi-source
  // compilation. Walking there is an out-of-bounds read whose
  // result varies per run (esbmc/esbmc#6760); clamping reports the line just
  // past the last one instead.
  byte_position = std::min(byte_position, contract_contents.size());

  // the line number can be calculated by counting the number of line breaks
  // prior to the identifier.
  unsigned int loc = std::count(
                       contract_contents.begin(),
                       (contract_contents.begin() + byte_position),
                       '\n') +
                     1;
  return loc;
}

size_t
solidity_convertert::add_offset(const std::string &src, size_t start_position)
{
  // extract the length from "start:length:index"
  const std::string length = src.substr(src.find(':') + 1);
  // start_position is already one past the first byte
  return start_position + std::stoul(length) - 1;
}

std::string
solidity_convertert::get_src_from_json(const nlohmann::json &ast_node)
{
  // some nodes may have "src" inside a member json object
  // we need to deal with them case by case based on the node type
  SolidityGrammar::ExpressionT type =
    SolidityGrammar::get_expression_t(ast_node);
  switch (type)
  {
  case SolidityGrammar::ExpressionT::ImplicitCastExprClass:
  {
    assert(ast_node.contains("subExpr"));
    assert(ast_node["subExpr"].contains("src"));
    return ast_node["subExpr"]["src"].get<std::string>();
  }
  case SolidityGrammar::ExpressionT::NullExpr:
  {
    // empty address
    return "-1:-1:-1";
  }
  default:
  {
    log_error("Unsupported node type when getting src from JSON");
    abort();
  }
  }
}

void solidity_convertert::get_default_symbol(
  symbolt &symbol,
  std::string module_name,
  typet type,
  std::string name,
  std::string id,
  locationt location)
{
  symbol.mode = mode;
  symbol.module = module_name;
  symbol.location = std::move(location);
  symbol.set_type(std::move(type));
  symbol.name = name;
  symbol.id = id;
}

symbolt *solidity_convertert::move_symbol_to_context(symbolt &symbol)
{
  return context.move_symbol_to_context(symbol);
}

bool solidity_convertert::check_intrinsic_function(
  const nlohmann::json &ast_node)
{
  // function to detect special intrinsic functions, e.g. ___ESBMC_assume
  return (
    ast_node.contains("name") && (ast_node["name"] == "__ESBMC_assume" ||
                                  ast_node["name"] == "__VERIFIER_assume" ||
                                  ast_node["name"] == "__ESBMC_assert" ||
                                  ast_node["name"] == "__VERIFIER_assert"));
}

nlohmann::json solidity_convertert::make_implicit_cast_expr(
  const nlohmann::json &sub_expr,
  std::string cast_type)
{
  log_debug("solidity", "\t@@@ make_implicit_cast_expr");
  // Since Solidity AST does not have type cast information about return values,
  // we need to manually make a JSON object and wrap the return expression in
  // it.
  std::map<std::string, std::string> m = {
    {"nodeType", "ImplicitCastExprClass"},
    {"castType", cast_type},
    {"subExpr", {}}};
  nlohmann::json implicit_cast_expr = m;
  implicit_cast_expr["subExpr"] = sub_expr;

  return implicit_cast_expr;
}

nlohmann::json
solidity_convertert::make_pointee_type(const nlohmann::json &sub_expr)
{
  // Since Solidity function call node does not have enough information, we need
  // to make a JSON object manually create a JSON object to complete the
  // conversions of function to pointer decay

  // make a mapping for JSON object creation latter
  // based on the usage of get_func_decl_ref_t() in get_func_decl_ref_type()
  nlohmann::json adjusted_expr;

  if (
    sub_expr["typeString"].get<std::string>().find("function") !=
    std::string::npos)
  {
    // Add more special functions here
    if (
      sub_expr["typeString"].get<std::string>().find("function ()") !=
        std::string::npos ||
      sub_expr["typeIdentifier"].get<std::string>().find(
        "t_function_assert_pure$") != std::string::npos ||
      sub_expr["typeIdentifier"].get<std::string>().find(
        "t_function_internal_pure$") != std::string::npos)
    {
      // e.g. FunctionNoProto: "typeString": "function () returns (uint8)" with
      // () empty after keyword 'function' "function ()" contains the function
      // args in the parentheses. make a type to behave like
      // SolidityGrammar::FunctionDeclRefT::FunctionNoProto Note that when
      // calling "assert(.)", it's like "typeIdentifier":
      // "t_function_assert_pure$......",
      //  it's also treated as "FunctionNoProto".
      auto j2 = R"(
            {
              "nodeType": "FunctionDefinition",
              "parameters":
                {
                  "parameters" : []
                }
            }
          )"_json;
      adjusted_expr = j2;

      if (
        sub_expr["typeString"].get<std::string>().find("returns") !=
        std::string::npos)
      {
        adjusted_expr = R"(
            {
              "nodeType": "FunctionDefinition",
              "parameters":
                {
                  "parameters" : []
                }
            }
          )"_json;
        // e.g. for typeString like:
        // "typeString": "function () returns (uint8)"
        // use regex to capture the type and convert it to shorter form.
        std::smatch matches;
        std::regex e(R"(returns \((\w+)\))");
        std::string typeString = sub_expr["typeString"].get<std::string>();
        if (std::regex_search(typeString, matches, e))
        {
          auto j2 = nlohmann::json::parse(
            R"({
                "typeIdentifier": "t_)" +
            matches[1].str() + R"(",
                "typeString": ")" +
            matches[1].str() + R"("
              })");
          adjusted_expr["returnParameters"]["parameters"][0]
                       ["typeDescriptions"] = j2;
        }
        else if (
          sub_expr["typeString"].get<std::string>().find("returns (contract") !=
          std::string::npos)
        {
          // TODO: Fix me
          auto j2 = R"(
              {
                "nodeType": "ParameterList",
                "parameters": []
              }
            )"_json;
          adjusted_expr["returnParameters"] = j2;
        }
        else
          assert(!"Unsupported return types in pointee");
      }
      else
      {
        // e.g. for typeString like:
        // "typeString": "function (bool) pure"
        auto j2 = R"(
              {
                "nodeType": "ParameterList",
                "parameters": []
              }
            )"_json;
        adjusted_expr["returnParameters"] = j2;
      }
    }
    else
      assert(!"Unsupported - detected function call with parameters");
  }
  else
    assert(!"Unsupported pointee - currently we only support the semantics of function to pointer decay");

  return adjusted_expr;
}

// Parse typet object into a typeDescriptions json
nlohmann::json solidity_convertert::make_return_type_from_typet(typet type)
{
  // Useful to get the width of a int literal type for return statement
  nlohmann::json adjusted_expr;
  if (type.is_signedbv() || type.is_unsignedbv())
  {
    std::string width = type.width().as_string();
    std::string type_name = (type.is_signedbv() ? "int" : "uint") + width;
    auto j2 = nlohmann::json::parse(
      R"({
              "typeIdentifier": "t_)" +
      type_name + R"(",
              "typeString": ")" +
      type_name + R"("
            })");
    adjusted_expr = j2;
  }
  return adjusted_expr;
}

nlohmann::json solidity_convertert::make_array_elementary_type(
  const nlohmann::json &type_descrpt)
{
  // Function used to extract the type of the array and its elements
  // In order to keep the consistency and maximum the reuse of
  // get_type_description function, we used ["typeDescriptions"] instead of
  // ["typeName"], despite the fact that the latter contains more information.
  // Although ["typeDescriptions"] also contains all the information needed, we
  // have to do some pre-processing

  // e.g.
  //   "typeDescriptions": {
  //     "typeIdentifier": "t_array$_t_uint256_$dyn_memory_ptr",
  //     "typeString": "uint256[] memory"
  //      }
  //
  // convert to
  //
  //   "typeDescriptions": {
  //     "typeIdentifier": "t_uint256",
  //     "typeString": "uint256"
  //     }

  //! current implement does not consider Multi-Dimensional Arrays

  // 1. declare an empty json node
  nlohmann::json elementary_type;
  const std::string typeIdentifier =
    type_descrpt["typeIdentifier"].get<std::string>();

  // 2. extract type info
  // e.g.
  //  bytes[] memory x => "t_array$_t_bytes_$dyn_storage_ptr"  => t_bytes
  //  [1,2,3]          => "t_array$_t_uint8_$3_memory_ptr      => t_uint8
  //  struct S[2] memory => "t_array$_t_struct$_S_$5_memory_ptr_$2_memory_ptr"
  //                                               => t_struct$_S_$5_memory_ptr
  const std::string prefix = "t_array$_";
  assert(typeIdentifier.compare(0, prefix.size(), prefix) == 0);
  // the last "_$" introduces this array's own length
  const std::string t_type = typeIdentifier.substr(
    prefix.size(), typeIdentifier.rfind("_$") - prefix.size());
  const std::string typeString = type_descrpt["typeString"].get<std::string>();
  const std::string type = typeString.substr(0, typeString.rfind('['));

  // 3. populate node
  elementary_type = {{"typeIdentifier", t_type}, {"typeString", type}};

  return elementary_type;
}

nlohmann::json solidity_convertert::make_array_to_pointer_type(
  const nlohmann::json &type_descrpt)
{
  // Function to replace the content of ["typeIdentifier"] with "ArrayToPtr"
  // All the information in ["typeIdentifier"] should also be available in
  // ["typeString"]
  std::string type_identifier = "ArrayToPtr";
  std::string type_string = type_descrpt["typeString"].get<std::string>();

  std::map<std::string, std::string> m = {
    {"typeIdentifier", type_identifier}, {"typeString", type_string}};
  nlohmann::json adjusted_type = m;

  return adjusted_type;
}

std::string
solidity_convertert::get_array_size(const nlohmann::json &type_descrpt)
{
  const std::string s = type_descrpt["typeString"].get<std::string>();
  std::regex rgx(".*\\[([0-9]+)\\]");
  std::string the_size;

  std::smatch match;
  if (std::regex_search(s.begin(), s.end(), match, rgx))
  {
    std::ssub_match sub_match = match[1];
    the_size = sub_match.str();
  }
  else
    assert(!"Unsupported - Missing array size in type descriptor. Detected dynamic array?");

  return the_size;
}

bool solidity_convertert::is_dyn_array(const nlohmann::json &ast_node)
{
  // the type identifier of a nested array does not tell which level is dynamic
  return ast_node.value("nodeType", "") == "ArrayTypeName" &&
         !ast_node.contains("length");
}

// Solidity passes an array by reference. An array of arrays or strings would
// need its elements allocated by the harness, so it is still passed by value.
bool solidity_convertert::is_static_array_by_reference(const typet &t)
{
  return get_sol_type(t) == SolidityGrammar::SolType::ARRAY_LITERAL &&
         t.is_array() && !t.subtype().is_pointer() && !t.subtype().is_array();
}

// Allocate a static array of type @p dest_type that starts with the elements of
// @p src, itself an array literal or a pointer to a static array
exprt solidity_convertert::allocate_static_array(
  const exprt &src,
  const typet &dest_type,
  const locationt &location)
{
  const typet elem_type = dest_type.subtype();
  const unsigned long src_size = std::stoul(get_sol_array_size(src.type()));
  const unsigned long dest_size = std::stoul(get_sol_array_size(dest_type));
  const exprt from =
    src.id() == irept::id_array ? src : make_aux_var(src, location);

  exprt size_of;
  get_size_of_expr(elem_type, size_of);
  side_effect_expr_function_callt alloc;
  get_calloc_function_call(location, alloc);
  alloc.arguments() = {from_integer(dest_size, size_type()), size_of};
  exprt value = alloc;
  c_implicit_typecast(value, dest_type, ns);
  const exprt to = make_aux_var(value, location);

  for (unsigned long i = 0; i < dest_size; i++)
  {
    const exprt index = from_integer(i, size_type());
    exprt elem;
    if (i < src_size)
    {
      elem = from.id() == irept::id_array
               ? from.operands()[i]
               : index_exprt(from, index, src.type().subtype());
      convert_type_expr(ns, elem, elem_type, empty_json);
    }
    else if (is_bytesN_type(elem_type))
    {
      side_effect_expr_function_callt zero;
      get_library_function_call_no_args(
        "bytes_static_init_zero",
        "c:@F@bytes_static_init_zero",
        elem_type,
        location,
        zero);
      zero.arguments().push_back(
        from_integer(std::stoul(get_sol_bytesn_size(elem_type)), size_type()));
      elem = zero;
    }
    else
      continue;
    exprt assign = side_effect_exprt("assign", elem_type);
    assign.copy_to_operands(index_exprt(to, index, elem_type), elem);
    assign.location() = location;
    convert_expression_to_code(assign);
    move_to_front_block(assign);
  }
  return to;
}

// "storage_ptr" for t_struct$_S_$5_storage_ptr, a reference held in a variable
std::string
solidity_convertert::get_data_location(const nlohmann::json &type_descrpt)
{
  const std::string id = type_descrpt.value("typeIdentifier", "");
  const auto pos = id.find('_', id.rfind('$') + 1);
  return pos == std::string::npos ? "" : id.substr(pos + 1);
}

bool solidity_convertert::has_static_array_member(const typet &t) const
{
  const typet type = t.is_symbol() ? ns.follow(t) : t;
  if (!type.is_struct() || get_sol_type(t) != SolidityGrammar::SolType::STRUCT)
    return false;
  const auto &comps = to_struct_type(type).components();
  return std::any_of(comps.begin(), comps.end(), [this](const auto &comp) {
    return get_sol_type(comp.type()) == SolidityGrammar::SolType::ARRAY ||
           has_static_array_member(comp.type());
  });
}

// A fixed-size array member is a pointer. Point each of those of @p object to
// an array of its own, holding zeros or, if @p is_copy, the current elements.
void solidity_convertert::allocate_member_arrays(
  const exprt &object,
  bool is_copy,
  const locationt &location,
  code_blockt &block)
{
  const typet type =
    object.type().is_symbol() ? ns.follow(object.type()) : object.type();
  for (const auto &comp : to_struct_type(type).components())
  {
    const member_exprt member(object, comp.name(), comp.type());
    if (has_static_array_member(comp.type()))
      allocate_member_arrays(member, is_copy, location, block);
    if (get_sol_type(comp.type()) != SolidityGrammar::SolType::ARRAY)
      continue;

    code_blockt body;
    exprt array;
    if (is_copy)
    {
      std::swap(body, expr_frontBlockDecl);
      array = allocate_static_array(member, comp.type(), location);
      std::swap(body, expr_frontBlockDecl);
    }
    else
    {
      exprt size;
      exprt size_of;
      get_size_expr(member, size);
      get_size_of_expr(comp.type().subtype(), size_of);
      side_effect_expr_function_callt alloc;
      get_calloc_function_call(location, alloc);
      alloc.arguments() = {size, size_of};
      array = alloc;
      c_implicit_typecast(array, comp.type(), ns);
    }
    code_assignt assign(member, array);
    assign.location() = location;
    body.move_to_operands(assign);

    if (has_static_array_member(comp.type().subtype()))
      for (unsigned long i = 0; i < std::stoul(get_sol_array_size(comp.type()));
           i++)
        allocate_member_arrays(
          index_exprt(
            member, from_integer(i, size_type()), comp.type().subtype()),
          is_copy,
          location,
          body);

    if (!is_copy)
    {
      for (exprt &op : body.operands())
        block.move_to_operands(op);
      continue;
    }
    // storage starts without arrays
    code_ifthenelset guard;
    guard.cond() = not_exprt(equality_exprt(member, gen_zero(comp.type())));
    guard.then_case() = body;
    guard.location() = location;
    block.move_to_operands(guard);
  }
}

// Write the arrays of @p copy into those that @p target already has, which
// other storage references may point to
void solidity_convertert::keep_member_arrays(
  const exprt &target,
  const exprt &copy,
  const locationt &location,
  code_blockt &block)
{
  const typet type =
    copy.type().is_symbol() ? ns.follow(copy.type()) : copy.type();
  for (const auto &comp : to_struct_type(type).components())
  {
    const member_exprt member(target, comp.name(), comp.type());
    const member_exprt from(copy, comp.name(), comp.type());
    if (has_static_array_member(comp.type()))
      keep_member_arrays(member, from, location, block);
    if (get_sol_type(comp.type()) != SolidityGrammar::SolType::ARRAY)
      continue;

    const exprt to = new_aux_symbol(comp.type(), location);
    code_declt decl(to);
    decl.copy_to_operands(member);
    decl.location() = location;
    block.move_to_operands(decl);

    code_blockt body;
    const typet &elem_type = comp.type().subtype();
    const unsigned long size = std::stoul(get_sol_array_size(comp.type()));
    for (unsigned long i = 0; i < size; i++)
    {
      const exprt index = from_integer(i, size_type());
      const index_exprt to_elem(to, index, elem_type);
      const index_exprt from_elem(from, index, elem_type);
      if (has_static_array_member(elem_type))
        keep_member_arrays(to_elem, from_elem, location, body);
      body.copy_to_operands(code_assignt(to_elem, from_elem));
    }
    body.copy_to_operands(code_assignt(from, to));

    const exprt null = gen_zero(comp.type());
    code_ifthenelset guard;
    guard.cond() = and_exprt(
      not_exprt(equality_exprt(to, null)),
      not_exprt(equality_exprt(from, null)));
    guard.then_case() = body;
    guard.location() = location;
    block.move_to_operands(guard);
  }
}

// Copy @p value, giving the copy arrays of its own: see allocate_member_arrays.
// The copy is made where the expression is evaluated, after the operands and
// arguments before it. @p target is the storage it is assigned to, if any.
exprt solidity_convertert::make_struct_with_own_arrays(
  const exprt &value,
  bool is_copy,
  const locationt &location,
  const exprt &target)
{
  if (!has_static_array_member(value.type()))
    return value;
  const exprt object = new_aux_symbol(value.type(), location);
  code_declt decl(object);
  decl.copy_to_operands(value);
  decl.location() = location;
  code_blockt block;
  block.move_to_operands(decl);
  allocate_member_arrays(object, is_copy, location, block);
  if (target.is_not_nil())
    keep_member_arrays(target, object, location, block);
  return make_statement_expr(block, object);
}

exprt solidity_convertert::make_statement_expr(
  code_blockt block,
  const exprt &value)
{
  exprt last = value;
  convert_expression_to_code(last);
  block.move_to_operands(last);
  side_effect_exprt result("statement_expression", value.type());
  result.move_to_operands(block);
  return result;
}

// Structs in memory are references that share their arrays, but a struct copied
// to or from storage does not. A storage pointer is bound, not copied to.
void solidity_convertert::copy_struct_across_storage(
  const nlohmann::json &dest_type,
  const nlohmann::json &src_type,
  const locationt &location,
  exprt &value,
  exprt *target)
{
  const std::string dest = get_data_location(dest_type);
  const std::string src = get_data_location(src_type);
  if (
    !has_static_array_member(value.type()) ||
    (dest != "storage" &&
     (dest != "memory_ptr" || !src.starts_with("storage"))))
    return;
  if (dest != "storage" || !target)
  {
    value = make_struct_with_own_arrays(value, true, location);
    return;
  }
  // the target is read more than once, e.g. list[i++] = s
  for (exprt *e = target; e->has_operands(); e = &e->op0())
    if (e->is_index() && has_side_effect(e->op1()))
      e->op1() = make_aux_var(e->op1(), location);
  value = make_struct_with_own_arrays(value, true, location, *target);
}

// allocate_static_array, run where the expression is evaluated
exprt solidity_convertert::copy_static_array(
  const exprt &src,
  const typet &dest_type,
  const locationt &location)
{
  code_blockt block;
  std::swap(block, expr_frontBlockDecl);
  const exprt copy = allocate_static_array(src, dest_type, location);
  std::swap(block, expr_frontBlockDecl);
  return make_statement_expr(block, copy);
}

bool solidity_convertert::convert_array_argument(
  const nlohmann::json &param,
  const nlohmann::json &arg_json,
  bool is_external,
  exprt &arg)
{
  locationt location;
  get_location_from_node(arg_json, location);
  copy_struct_across_storage(
    param["typeDescriptions"], arg_json["typeDescriptions"], location, arg);

  typet t;
  if (get_type_description(param["typeDescriptions"], t))
    return true;
  if (!is_static_array_by_reference(t) || !param.contains("typeName"))
    return false;
  if (get_type_description(param, param["typeName"]["typeDescriptions"], t))
    return true;
  if (arg.type().is_array())
  {
    convert_type_expr(ns, arg, t, arg_json);
    return false;
  }

  const std::string arg_id = arg_json["typeDescriptions"]["typeIdentifier"];
  if (
    is_external || (param.value("storageLocation", "") == "memory" &&
                    arg_id.find("_storage") != std::string::npos))
  {
    // an external call and a move from storage to memory copy the array
    exprt size;
    exprt size_of;
    get_size_expr(arg, size);
    get_size_of_expr(t.subtype(), size_of);
    side_effect_expr_function_callt copy;
    get_arrcpy_function_call(location, copy);
    copy.arguments() = {arg, size, size_of};
    arg = std::move(copy);
  }
  c_implicit_typecast(arg, t, ns);
  return false;
}

// The adjuster pads structs once the conversion is over, but a size is needed
// now. The symbol keeps its type, whose components match the AST's members.
typet solidity_convertert::get_padded_type(const typet &t) const
{
  typet type = t.is_symbol() ? ns.follow(t) : t;
  if (type.is_array())
    type.subtype() = get_padded_type(type.subtype());
  else if (type.is_struct())
  {
    for (auto &comp : to_struct_type(type).components())
      comp.type() = get_padded_type(comp.type());
    add_padding(type, ns);
  }
  return type;
}

void solidity_convertert::get_size_of_expr(const typet &t, exprt &size_of_expr)
{
  // Emit a `sizeof` node carrying the measured type as the type of its first
  // operand (a type_exprt) and the byte size as a second operand, mirroring the
  // C frontend; the type lets get_alloc_type recover the allocated type and the
  // value gives a sound, fully-evaluated size (esbmc/esbmc#5337).
  typet elem_type = t;
  if (elem_type.is_struct())
  {
    struct_union_typet st = to_struct_union_type(elem_type);
    elem_type = symbol_typet(prefix + st.tag().as_string());
  }
  exprt value = c_sizeof(get_padded_type(elem_type), ns);
  if (value.is_nil())
  {
    log_error("sizeof: type has no size, {}", elem_type.name());
    abort();
  }
  size_of_expr = exprt("sizeof", size_type());
  size_of_expr.copy_to_operands(type_exprt(elem_type));
  size_of_expr.copy_to_operands(value);
}

// check if the abi.encodedSignature is the same
// note that internal/private function do not have abi signature
bool solidity_convertert::is_func_sig_cover(
  const std::string &derived,
  const std::string &base)
{
  // function signature coverage‐check lambda: name + ordered argument types
  auto covers =
    [&](const std::string &derived, const std::string &base) -> bool {
    const auto &dSigs = funcSignatures.at(derived);
    const auto &bSigs = funcSignatures.at(base);

    // Every base sig must have a matching derived sig
    for (const auto &ds : dSigs)
    {
      if (ds.name == derived)
        // skip ctor
        continue;

      if (ds.visibility == "private" || ds.visibility == "internal")
        // cannot be called via abi
        continue;

      // TODO: skip interface, abstract contract

      bool foundMatch = false;

      for (const auto &bs : bSigs)
      {
        // 1) same name?
        if (ds.name != bs.name)
          continue;

        // 2) internal or private?
        if (bs.visibility == "private" || bs.visibility == "internal")
          continue;

        // 3) same number of params?
        const auto &dArgs = to_code_type(ds.type).arguments();
        const auto &bArgs = to_code_type(bs.type).arguments();
        if (dArgs.size() != bArgs.size())
          continue;
        if (
          to_code_type(ds.type).has_ellipsis() &&
          !to_code_type(bs.type).has_ellipsis())
          continue;
        if (
          to_code_type(bs.type).has_ellipsis() &&
          !to_code_type(ds.type).has_ellipsis())
          continue;

        // 4) each parameter's type must match, in order
        bool argsMatch = true;
        for (size_t idx = 0; idx < dArgs.size(); ++idx)
        {
          if (dArgs[idx].type() != bArgs[idx].type())
          {
            argsMatch = false;
            break;
          }
        }

        if (argsMatch)
        {
          log_debug("solidity", "function {} matched", ds.name);
          foundMatch = true;
          break;
        }
      }

      // if any base‐fn had no match, derived does NOT cover base
      if (!foundMatch)
        return false;
    }

    return true;
  };

  return covers(derived, base);
}

// check if the target contract contains any public var with matched name and
// type, which can be accessed via abi
bool solidity_convertert::is_var_getter_matched(
  const std::string &cname,
  const std::string &tname,
  const typet &ttype)
{
  log_debug(
    "solidity",
    "heck if the target contract {} contains any public var {} with matched "
    "name and type",
    cname,
    tname);
  // 1) get contract body
  nlohmann::json contract_ref;
  for (auto &nodes : src_ast_json["nodes"])
  {
    if (
      nodes.contains("nodeType") && nodes["nodeType"] == "ContractDefinition" &&
      nodes["name"] == cname)
      contract_ref = nodes;
  }
  if (contract_ref.empty())
  {
    log_error("cannot find contract definition ref");
    abort();
  }

  const nlohmann::json body = contract_ref["nodes"];
  for (const auto &node : body)
  {
    if (
      SolidityGrammar::get_contract_body_element_t(node) ==
      SolidityGrammar::VarDecl)
    {
      assert(node.contains("visibility"));
      std::string access = node["visibility"].get<std::string>();
      if (access != "public")
        continue;

      exprt comp;
      if (get_var_decl_ref(node, false, comp))
      {
        log_error("failed to get variable reference");
        abort();
      }

      if (comp.name().as_string() == tname && comp.type() == ttype)
        return true;
    }
  }

  return false;
}

void solidity_convertert::get_unique_name(
  const std::string &name_prefix,
  const std::string &id_prefix,
  std::string &aux_name,
  std::string &aux_id)
{
  do
  {
    aux_name = name_prefix + std::to_string(aux_counter);
    aux_id = id_prefix + aux_name;
    ++aux_counter;
  } while (context.find_symbol(aux_id) != nullptr);
}

void solidity_convertert::get_aux_var(
  std::string &aux_name,
  std::string &aux_id)
{
  get_unique_name("_ESBMC_aux", "sol:@", aux_name, aux_id);
}

void solidity_convertert::get_aux_array_name(
  std::string &aux_name,
  std::string &aux_id)
{
  get_unique_name("aux_array", "sol:@", aux_name, aux_id);
}

void solidity_convertert::get_aux_array(
  const exprt &src_expr,
  const typet &sub_t,
  exprt &new_expr)
{
  log_debug("solidity", "\t\t@@@ getting auxiliary array variable");
  if (src_expr.name().as_string().find("aux_array") != std::string::npos)
  {
    // skip if it's already a aux array
    new_expr = src_expr;
    return;
  }

  // typecast for element
  exprt new_src_expr = src_expr;
  new_src_expr.type().subtype() = sub_t;
  set_sol_type(new_src_expr.type(), SolidityGrammar::SolType::ARRAY);
  for (exprt &op : new_src_expr.operands())
    c_implicit_typecast(op, sub_t, ns);

  std::string aux_name;
  std::string aux_id;
  get_aux_array_name(aux_name, aux_id);

  locationt loc = new_src_expr.location();
  std::string debug_modulename =
    get_modulename_from_path(loc.file().as_string());

  assert(has_sol_array_size(new_src_expr.type()));
  typet t = new_src_expr.type();

  symbolt sym;
  get_default_symbol(sym, debug_modulename, t, aux_name, aux_id, loc);
  sym.static_lifetime = true;
  sym.lvalue = true;

  symbolt &added_symbol = *move_symbol_to_context(sym);

  new_expr = symbol_expr(added_symbol);
  if (
    std::all_of(
      new_src_expr.operands().begin(),
      new_src_expr.operands().end(),
      [](const exprt &op) {
        const exprt &value = op.is_typecast() ? op.op0() : op;
        return value.is_constant() || value.id() == "string-constant";
      }))
  {
    added_symbol.set_value(new_src_expr);
    return;
  }

  // A static array is initialized once, before the program starts. Elements
  // such as local variables are stored where the literal is evaluated.
  added_symbol.set_value(gen_zero(get_complete_type(t, ns), true));
  for (size_t i = 0; i < new_src_expr.operands().size(); i++)
  {
    exprt assign = side_effect_exprt("assign", sub_t);
    assign.copy_to_operands(
      index_exprt(new_expr, from_integer(i, size_type()), sub_t),
      new_src_expr.operands()[i]);
    assign.location() = loc;
    convert_expression_to_code(assign);
    move_to_front_block(assign);
  }
}

void solidity_convertert::get_size_expr(const exprt &rhs, exprt &size_expr)
{
  typet rt = rhs.type();

  unsigned int arr_size = 0;
  if (has_sol_array_size(rt))
    arr_size = std::stoi(get_sol_array_size(rt));
  else if (rt.has_subtype() && has_sol_array_size(rt.subtype()))
    arr_size = std::stoi(get_sol_array_size(rt.subtype()));
  else
  {
    // arr_size = _ESBMC_array_length(rhs);
    side_effect_expr_function_callt length_expr;
    get_library_function_call_no_args(
      "_ESBMC_array_length",
      "c:@F@_ESBMC_array_length",
      uint_type(),
      rhs.location(),
      length_expr);
    length_expr.arguments().push_back(rhs);
    size_expr = std::move(length_expr);

    // not fall through
    return;
  }

  size_expr = constant_exprt(
    integer2binary(arr_size, bv_width(uint_type())),
    integer2string(arr_size),
    uint_type());
}

void solidity_convertert::store_update_dyn_array(
  const exprt &dyn_arr,
  const exprt &size_expr,
  exprt &store_call)
{
  // void _ESBMC_store_array(void *array, size_t length)
  side_effect_expr_function_callt length_expr;
  get_library_function_call_no_args(
    "_ESBMC_store_array",
    "c:@F@_ESBMC_store_array",
    empty_typet(),
    dyn_arr.location(),
    length_expr);
  length_expr.arguments().push_back(dyn_arr);
  length_expr.arguments().push_back(size_expr);
  store_call = std::move(length_expr);
}

// convert new array rhs
// e.g. uint* x = calloc();
bool solidity_convertert::get_empty_array_ref(
  const nlohmann::json &expr,
  exprt &new_expr)
{
  // Get Name
  nlohmann::json callee_expr_json = expr["expression"];
  nlohmann::json callee_arg_json = expr["arguments"][0];

  // Get name, id;
  std::string name;
  std::string id;
  get_aux_array_name(name, id);

  // Get Location
  locationt location_begin;
  get_location_from_node(callee_expr_json, location_begin);

  // Get Type
  // 1. get elem type
  typet elem_type;
  const nlohmann::json elem_node =
    callee_expr_json["typeName"]["baseType"]["typeDescriptions"];
  if (get_type_description(elem_node, elem_type))
    return true;

  // 2. get array size
  exprt size;
  const nlohmann::json literal_type = callee_arg_json["typeDescriptions"];
  if (get_expr(callee_arg_json, literal_type, size))
    return true;

  // 3. do calloc
  side_effect_expr_function_callt calc_call;
  get_calloc_function_call(location_begin, calc_call);

  exprt size_of_expr;
  get_size_of_expr(elem_type, size_of_expr);

  calc_call.arguments().push_back(size);
  calc_call.arguments().push_back(size_of_expr);
  new_expr = std::move(calc_call);
  set_sol_type(new_expr.type(), SolidityGrammar::SolType::ARRAY_CALLOC);

  return false;
}

exprt solidity_convertert::new_aux_symbol(
  const typet &type,
  const locationt &location)
{
  std::string name;
  std::string id;
  get_aux_var(name, id);
  symbolt sym;
  get_default_symbol(
    sym, get_modulename_from_path(absolute_path), type, name, id, location);
  sym.lvalue = true;
  sym.file_local = true;
  return symbol_expr(*move_symbol_to_context(sym));
}

exprt solidity_convertert::make_aux_var(
  const exprt &val,
  const locationt &location)
{
  // If val is already a symbol, no need to create an aux variable
  if (val.is_symbol())
    return val;

  std::string aux_name;
  std::string aux_id;
  get_aux_var(aux_name, aux_id);

  typet t = val.type();
  std::string debug_modulename = get_modulename_from_path(absolute_path);

  symbolt aux_sym;
  get_default_symbol(aux_sym, debug_modulename, t, aux_name, aux_id, location);
  aux_sym.lvalue = true;
  aux_sym.file_local = true;

  auto &added_sym = *move_symbol_to_context(aux_sym);
  added_sym.set_value(migrate_expr(val));

  code_declt decl(symbol_expr(added_sym));
  decl.operands().push_back(val);
  move_to_front_block(decl);

  return symbol_expr(added_sym);
}

void solidity_convertert::evaluate_rhs_first(
  const exprt &lhs,
  exprt &rhs,
  const locationt &location)
{
  if (has_side_effect(lhs) && has_side_effect(rhs))
    rhs = make_aux_var(rhs, location);
}

// Find the last parent json node
// It will not reliably find the correct parent if the same target appears under
// multiple different parent nodes. To enusre correctness, the input is expected
// to contain key "id" and, if possible, "is_inherit"
const nlohmann::json &solidity_convertert::find_last_parent(
  const nlohmann::json &root,
  const nlohmann::json &target)
{
  using Frame = const nlohmann::json *; // Pointer to a node
  std::stack<Frame> stack;
  stack.push(&root);

  while (!stack.empty())
  {
    const nlohmann::json *node = stack.top();
    stack.pop();

    if (node->is_object())
    {
      for (auto it = node->begin(); it != node->end(); ++it)
      {
        const auto &value = it.value();
        if (value == target)
          return *node;

        if (value.is_structured())
          stack.push(&value);
      }
    }
    else if (node->is_array())
    {
      for (const auto &element : *node)
      {
        if (element == target)
          return *node;

        if (element.is_structured())
          stack.push(&element);
      }
    }
  }

  return empty_json;
}

// return the parent contract definition node
// return empty_json if the target_json is outside of any contract
// this function dose not rely on current_baseContractName
// so we assume that the target provided is no ambiguous
const nlohmann::json &solidity_convertert::find_parent_contract(
  const nlohmann::json &root,
  const nlohmann::json &target)
{
  using Frame = std::pair<const nlohmann::json *, const nlohmann::json *>;
  std::stack<Frame> stack;
  // Begin with the root, with no current contract context.
  stack.emplace(&root, nullptr);

  while (!stack.empty())
  {
    auto [node, current_contract] = stack.top();
    stack.pop();

    if (
      node->is_object() && node->contains("nodeType") &&
      (*node)["nodeType"] == "ContractDefinition")
    {
      current_contract = node;
    }

    // check if this node is the target.
    // We use pointer identity comparison to ensure an exact match.
    if (*node == target)
    {
      return current_contract ? *current_contract : empty_json;
    }

    // If the node is an object, iterate over its values.
    if (node->is_object())
    {
      // Use reverse order for DFS consistency.
      for (auto it = node->rbegin(); it != node->rend(); ++it)
      {
        const auto &value = it.value();
        if (value.is_structured())
          stack.emplace(&value, current_contract);
      }
    }
    // If the node is an array, do the same.
    else if (node->is_array())
    {
      for (auto it = node->rbegin(); it != node->rend(); ++it)
      {
        if (it->is_structured())
          stack.emplace(&(*it), current_contract);
      }
    }
  }

  // If the target was not found, return an empty JSON.
  return empty_json;
}

// Pure DFS: find the first node with matching "id" field in any JSON subtree.
// This is the low-level building block used by find_decl_ref and external
// callers that need unscoped lookup (e.g., during inheritance merging).
const nlohmann::json &
solidity_convertert::find_node_by_id(const nlohmann::json &subtree, int ref_id)
{
  if (!subtree.is_structured())
    return empty_json;

  using Frame = const nlohmann::json *;
  std::stack<Frame> stack;
  stack.push(&subtree);

  while (!stack.empty())
  {
    const nlohmann::json *node = stack.top();
    stack.pop();

    if (node->is_object())
    {
      if (node->contains("id") && (*node)["id"] == ref_id)
        return *node;

      for (auto it = node->rbegin(); it != node->rend(); ++it)
      {
        if (it.value().is_structured())
          stack.push(&it.value());
      }
    }
    else if (node->is_array())
    {
      for (auto it = node->rbegin(); it != node->rend(); ++it)
      {
        if (it->is_structured())
          stack.push(&(*it));
      }
    }
  }

  return empty_json;
}

// Scoped declaration lookup.
// After inheritance merging, node IDs are not unique across contracts
// (inherited nodes are copied into derived contracts). This function
// restricts the search to the correct scope:
//   1. current_baseContractName (the contract being processed)
//   2. Library contracts
//   3. Global-scope nodes (structs, enums outside any contract)
// overrideMap redirects an overridden function to its override.
const nlohmann::json &solidity_convertert::find_decl_ref(int ref_id)
{
  log_debug(
    "solidity",
    "\tcurrent base contract name {}, ref_id {}",
    current_baseContractName,
    std::to_string(ref_id));

  if (!src_ast_json.contains("nodes"))
    return empty_json;

  auto search_scoped = [&](int id) -> const nlohmann::json & {
    for (const auto &node : src_ast_json["nodes"])
    {
      if (!node.is_object())
        continue;

      bool is_contract =
        node.contains("nodeType") && node["nodeType"] == "ContractDefinition";

      if (is_contract)
      {
        // Check if the contract node itself matches
        if (node.contains("id") && node["id"] == id)
          return node;

        bool is_library =
          node.contains("contractKind") && node["contractKind"] == "library";
        bool is_base = !current_baseContractName.empty() &&
                       node.contains("name") &&
                       node["name"] == current_baseContractName;

        // Only search inside matching contract or library
        if (is_base || is_library)
        {
          const auto &result = find_node_by_id(node, id);
          if (!result.empty())
            return result;
        }
        // Skip other contracts
      }
      else
      {
        // Global-scope node (struct, enum, etc.) — always search
        const auto &result = find_node_by_id(node, id);
        if (!result.empty())
          return result;
      }
    }
    return empty_json;
  };

  // An overridden function's id refers to its override. This comes first
  // because the contract also holds the overridden node, for `super`.
  auto override_it = overrideMap.find(current_baseContractName);
  if (override_it != overrideMap.end())
  {
    auto id_it = override_it->second.find(ref_id);
    if (id_it != override_it->second.end())
      return search_scoped(id_it->second);
  }

  return search_scoped(ref_id);
}
