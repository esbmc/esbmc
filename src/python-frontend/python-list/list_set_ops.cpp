#include "python_list_internal.h"

using namespace python_expr;

exprt python_list::build_set_membership_call(
  const symbolt &set,
  const nlohmann::json &op,
  const exprt &elem,
  const std::string &method_name)
{
  const std::string c_func = "c:@F@__ESBMC_set_" + method_name;
  const symbolt *func = converter_.symbol_table().find_symbol(c_func);
  if (!func)
    throw std::runtime_error(c_func + " function not found in symbol table");

  list_elem_info elem_info = get_list_element_info(op, elem);
  converter_.refuse_skipped_hash(
    elem.type(), "set or dict hashing", elem_info.location);

  exprt element_arg;
  if (const type2tc sym_type = migrate_symbol_type(*elem_info.elem_symbol);
      is_pointer_type(sym_type) &&
      to_pointer_type(sym_type).subtype == migrate_type(char_type()))
    element_arg = build_symbol(*elem_info.elem_symbol);
  else
    element_arg = build_address_of(build_symbol(*elem_info.elem_symbol));

  code_function_callt call;
  call.function() = build_symbol(*func);
  call.arguments().push_back(build_symbol(set));
  call.arguments().push_back(element_arg);
  call.arguments().push_back(build_symbol(*elem_info.elem_type_sym));
  call.arguments().push_back(elem_info.elem_size);
  call.type() = bool_type();
  call.location() = elem_info.location;

  const bool may_equal_other_number =
    may_equal_other_number_type(elem, build_symbol(set));

  // Track the new element's compile-time type info so subsequent ops
  // (`elem in set`, set comparisons) recognise it. Record the element's
  // original type (`elem.type()`) rather than the storage symbol's: a bool is
  // widened to a long by get_list_element_info, but the type map must keep the
  // logical bool type so bool-specific inference (e.g. isinstance) stays right.
  if (method_name == "add")
    elem_types().record(
      set.id.as_string(), elem_info.elem_symbol->id.as_string(), elem.type());

  if (!may_equal_other_number)
    return converter_.convert_expression_to_code(call);

  // 1, 1.0 and True are one element: look the number up by value. The push,
  // unlike __ESBMC_set_add, stores a float in the float buffer, where a later
  // lookup reads it as a constant.
  const exprt index = find_number(
    elem, build_symbol(set), "set." + method_name + "()", elem_info.location);
  code_ifthenelset guard;
  guard.location() = elem_info.location;
  if (method_name == "add")
  {
    guard.cond() = is_absent(index);
    guard.then_case() = to_code(build_push_list_call(set, op, elem));
    return guard;
  }
  const symbolt *remove_at =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_remove_at");
  assert(remove_at);
  code_function_callt remove_call;
  remove_call.function() = build_symbol(*remove_at);
  remove_call.arguments() = {build_symbol(set), index};
  remove_call.type() = bool_type();
  remove_call.location() = elem_info.location;
  guard.cond() = not_exprt(is_absent(index));
  guard.then_case() = remove_call;
  return guard;
}
