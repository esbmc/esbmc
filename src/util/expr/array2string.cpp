#include <util/expr/array2string.h>
#include <irep2/irep2_utils.h>

bool array2string(const symbolt &src, expr2tc &dest)
{
  const type2tc &type = src.get_type2();
  if (is_nil_type(type) || !is_array_type(type))
    return true;

  const type2tc &elem = to_array_type(type).subtype;
  if (!is_bv_type(elem) || elem->get_width() != 8) // TODO: wide strings
    return true;

  const expr2tc &value = src.get_value2();
  if (is_nil_expr(value) || !is_constant_array2t(value))
    return true;

  const std::vector<expr2tc> &members =
    to_constant_array2t(value).datatype_members;
  if (members.empty())
    return true;

  std::string value_str;
  for (size_t i = 0; i + 1 < members.size(); i++)
  {
    std::string op_str = is_constant_int2t(members[i])
                           ? to_constant_int2t(members[i]).cformat.as_string()
                           : std::string();
    value_str.push_back(op_str.size() > 1 ? op_str[1] : '\0');
  }

  dest = constant_string2tc(
    type, irep_idt(value_str), constant_string_kindt::DEFAULT);
  return false;
}
