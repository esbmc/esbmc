#include "string_builder.h"
#include "python_converter.h"
#include <python-frontend/type/type_handler.h>
#include <python-frontend/type/type_utils.h>
#include <python-frontend/python_expr_builder.h>
#include <util/arith/arith_tools.h>
#include <util/irep/std_code.h>
#include <util/expr/expr_util.h>
#include <irep2/irep2_utils.h>
#include <util/irep/migrate.h>
#include <python-frontend/python_frontend_limits.h>
#include <optional>
#include <stdexcept>
#include <limits>

using namespace python_expr;

string_builder::string_builder(python_converter &conv, string_handler *handler)
  : converter_(conv), str_handler_(handler)
{
}

contextt &string_builder::get_symbol_table() const
{
  return converter_.symbol_table();
}

type_handler &string_builder::get_type_handler()
{
  return converter_.get_type_handler();
}

exprt string_builder::make_null_terminator()
{
  BigInt zero(0);
  return constant_exprt(
    integer2binary(zero, 8), integer2string(zero), char_type());
}

exprt string_builder::make_char_constant(unsigned char ch)
{
  BigInt char_val(ch);
  return constant_exprt(
    integer2binary(char_val, 8), integer2string(char_val), char_type());
}

std::vector<exprt> string_builder::extract_string_chars(
  const exprt &expr,
  const nlohmann::json &json_node)
{
  std::vector<exprt> chars;

  // Handle JSON string constants first. Guard on is_string(): a numeric
  // Constant (e.g. the `1` in `1 + "s"`) reaching here would otherwise throw an
  // uncaught nlohmann::json type_error and crash the frontend. The binop path
  // now raises a catchable TypeError before this point (issue #5904); this is a
  // defensive fallback so any other caller degrades to the expr-based path
  // below instead of crashing.
  if (
    !json_node.is_null() && json_node.contains("_type") &&
    json_node["_type"] == "Constant" && json_node.contains("value") &&
    json_node["value"].is_string())
  {
    std::string str_value = json_node["value"].get<std::string>();
    chars.reserve(str_value.size());
    for (char c : str_value)
    {
      if (c == 0)
        break;
      chars.push_back(make_char_constant(static_cast<unsigned char>(c)));
    }
    return chars;
  }

  // Handle pointer types, we cannot extract
  if (expr.type().is_pointer())
    return chars;

  // Handle symbol expressions before checking array type
  // A symbol with array type has no operands in the expression itself;
  // the actual array data is stored in symbol->value
  if (expr.is_symbol())
  {
    symbolt *symbol =
      get_symbol_table().find_symbol(expr.identifier().as_string());

    if (symbol && symbol->get_value().type().is_array())
    {
      // Extract from the symbol's stored value
      const exprt &value = symbol->get_value();
      for (size_t i = 0; i < value.operands().size(); ++i)
      {
        const exprt &ch = value.operands()[i];

        // Skip null terminators if they're constant zeros
        if (ch.is_constant())
        {
          try
          {
            BigInt char_val = binary2integer(
              ch.value().as_string(),
              is_signedbv_type(python_expr::scalar_probe_type(ch.type())));
            if (char_val == 0)
              break;
          }
          catch (...)
          {
          }
        }

        chars.push_back(ch);
      }
    }
    return chars;
  }

  // Handle array expressions directly (non-symbol arrays with operands)
  if (expr.type().is_array())
  {
    for (size_t i = 0; i < expr.operands().size(); ++i)
    {
      const exprt &ch = expr.operands()[i];

      // Skip null terminators if they're constant zeros
      if (ch.is_constant())
      {
        try
        {
          BigInt char_val = binary2integer(
            ch.value().as_string(),
            is_signedbv_type(python_expr::scalar_probe_type(ch.type())));
          if (char_val == 0)
            break;
        }
        catch (...)
        {
        }
      }

      chars.push_back(ch);
    }
    return chars;
  }

  // Handle single character (constant or symbolic)
  const type2tc expr_type = python_expr::scalar_probe_type(expr.type());
  if (is_signedbv_type(expr_type) || is_unsignedbv_type(expr_type))
  {
    if (expr.is_constant())
    {
      try
      {
        BigInt char_val =
          binary2integer(expr.value().as_string(), is_signedbv_type(expr_type));
        if (char_val != 0)
          chars.push_back(expr);
      }
      catch (...)
      {
        chars.push_back(expr);
      }
    }
    else
    {
      // Symbolic character
      chars.push_back(expr);
    }
  }

  return chars;
}

exprt string_builder::build_null_terminated_string(
  const std::vector<exprt> &chars)
{
  // Calculate total size including null terminator
  size_t total_size = chars.size() + 1;

  // Create array type and expression
  typet string_type = get_type_handler().build_array(char_type(), total_size);
  exprt result = constant_exprt(
    array_typet(char_type(), from_integer(total_size, size_type())));
  result.type() = string_type;
  result.operands().resize(total_size);

  // Copy characters
  for (size_t i = 0; i < chars.size(); ++i)
    result.operands().at(i) = chars[i];

  // Add null terminator
  result.operands().at(chars.size()) = make_null_terminator();

  return result;
}

exprt string_builder::build_string_literal(const std::string &str)
{
  std::vector<exprt> chars;
  chars.reserve(str.size());
  for (char c : str)
    chars.push_back(make_char_constant(static_cast<unsigned char>(c)));

  return build_null_terminated_string(chars);
}

exprt string_builder::ensure_null_terminated_string(exprt &e)
{
  // Already a proper string array - return as is
  if (e.type().is_array() && type_utils::is_char_integer(e.type().subtype()))
    return e;

  // The C models read chars up to a NUL; a bytes object holds wider integers.
  if (
    (e.type().is_array() || e.type().is_pointer()) &&
    is_bv_type(type_utils::scalar_kind(e.type().subtype())) &&
    !type_utils::is_char_integer(e.type().subtype()))
    throw std::runtime_error(
      "unsupported: a str operation on a bytes object or an array");

  // Single character constant - convert to null-terminated string
  const type2tc e_type = python_expr::scalar_probe_type(e.type());
  if (
    e.is_constant() && (is_signedbv_type(e_type) || is_unsignedbv_type(e_type)))
  {
    BigInt char_val =
      binary2integer(e.value().as_string(), is_signedbv_type(e_type));

    std::vector<exprt> chars;
    chars.push_back(
      make_char_constant(static_cast<unsigned char>(char_val.to_uint64())));
    return build_null_terminated_string(chars);
  }

  // For other types, fallback to converter's ensure_string_array
  str_handler_->ensure_string_array(e);
  return e;
}

exprt string_builder::concatenate_strings(
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &left,
  const nlohmann::json &right)
{
  // Handle edge cases with empty strings
  bool lhs_is_empty =
    str_handler_->is_zero_length_array(lhs) ||
    (lhs.is_constant() && lhs.type().is_array() && lhs.operands().size() <= 1);
  bool rhs_is_empty =
    str_handler_->is_zero_length_array(rhs) ||
    (rhs.is_constant() && rhs.type().is_array() && rhs.operands().size() <= 1);

  if (lhs_is_empty && rhs_is_empty)
    return lhs;
  if (lhs_is_empty && !rhs_is_empty)
    return rhs;
  if (!lhs_is_empty && rhs_is_empty)
    return lhs;

  // Resolve symbols to their values if they point to constant arrays
  exprt resolved_lhs = lhs;
  exprt resolved_rhs = rhs;

  if (lhs.is_symbol())
  {
    symbolt *lhs_sym =
      converter_.find_symbol(to_symbol_expr(lhs).get_identifier().as_string());
    if (
      lhs_sym && lhs_sym->get_value().is_not_nil() &&
      lhs_sym->get_value().type().is_array() &&
      lhs_sym->get_value().is_constant())
      resolved_lhs = lhs_sym->get_value();
  }

  if (rhs.is_symbol())
  {
    symbolt *rhs_sym =
      converter_.find_symbol(to_symbol_expr(rhs).get_identifier().as_string());
    if (
      rhs_sym && rhs_sym->get_value().is_not_nil() &&
      rhs_sym->get_value().type().is_array() &&
      rhs_sym->get_value().is_constant())
      resolved_rhs = rhs_sym->get_value();
  }

  // Check if either operand contains non-deterministic/symbolic values
  auto has_nondet = [](const exprt &e) -> bool {
    if (!e.is_constant() && e.type().is_array())
      return true;
    return false;
  };

  if (has_nondet(resolved_lhs) || has_nondet(resolved_rhs))
    return concatenate_strings_via_c_function(lhs, rhs, left);

  // Extract characters from both operands
  std::vector<exprt> lhs_chars = extract_string_chars(resolved_lhs, left);
  std::vector<exprt> rhs_chars = extract_string_chars(resolved_rhs, right);

  // Combine character vectors
  std::vector<exprt> combined_chars;
  combined_chars.reserve(lhs_chars.size() + rhs_chars.size());
  combined_chars.insert(
    combined_chars.end(), lhs_chars.begin(), lhs_chars.end());
  combined_chars.insert(
    combined_chars.end(), rhs_chars.begin(), rhs_chars.end());

  // Only use direct concatenation if we successfully extracted chars from both
  // operands Otherwise, fall back to C function (for pointer types, symbolic
  // values, etc.)
  if (combined_chars.size() > 0 && lhs_chars.size() > 0 && rhs_chars.size() > 0)
  {
    // Build null-terminated result as a new array
    return build_null_terminated_string(combined_chars);
  }
  else
    return concatenate_strings_via_c_function(lhs, rhs, left);
}

exprt string_builder::handle_string_repetition(exprt &lhs, exprt &rhs)
{
  size_t size = 0;
  exprt str;
  exprt count_expr;

  auto get_repeat_count = [this](const exprt &e) -> std::optional<long long> {
    if (is_bool_type(python_expr::scalar_probe_type(e.type())))
    {
      if (e.is_constant())
        return e.is_true() ? 1 : 0;
      if (e.is_symbol())
      {
        symbolt *sym = converter_.find_symbol(
          to_symbol_expr(e).get_identifier().as_string());
        if (sym && sym->get_value().is_constant())
        {
          if (
            is_bool_type(
              python_expr::scalar_probe_type(sym->get_value().type())))
            return sym->get_value().is_true() ? 1 : 0;
          BigInt val;
          if (!to_integer(sym->get_value(), val))
            return val.to_int64();
        }
      }
      // Unknown boolean: treat as nondet -> do not fold
      return std::nullopt;
    }

    if (e.is_constant())
    {
      BigInt val;
      if (!to_integer(e, val) && val.is_int64())
        return val.to_int64();
      return std::nullopt;
    }

    if (e.is_symbol())
    {
      symbolt *sym =
        converter_.find_symbol(to_symbol_expr(e).get_identifier().as_string());
      if (sym && sym->get_value().is_constant())
      {
        BigInt val;
        if (!to_integer(sym->get_value(), val) && val.is_int64())
          return val.to_int64();
      }
    }

    return std::nullopt;
  };

  auto make_repeat_call = [&](exprt &str_expr, exprt &count) -> exprt {
    // Ensure string is null-terminated and get base address
    exprt str_nt = ensure_null_terminated_string(str_expr);
    exprt str_addr = str_handler_->get_array_base_address(str_nt);

    // Cast count to long long if needed
    const type2tc count_type = migrate_type(count.type());
    if (!(is_signedbv_type(count_type) || is_unsignedbv_type(count_type)))
    {
      exprt casted("typecast", long_long_int_type());
      casted.copy_to_operands(count);
      count = casted;
    }
    else if (is_bool_type(count_type))
    {
      exprt casted("typecast", long_long_int_type());
      casted.copy_to_operands(count);
      count = casted;
    }

    std::string func_name = "__python_str_repeat";
    std::string func_symbol_id = "c:@F@" + func_name;

    symbolt *repeat_symbol = get_symbol_table().find_symbol(func_symbol_id);
    if (!repeat_symbol)
    {
      symbolt new_symbol;
      new_symbol.name = func_name;
      new_symbol.id = func_symbol_id;
      new_symbol.mode = "C";
      new_symbol.is_extern = true;

      code_typet repeat_type;
      typet char_ptr = gen_pointer_type(char_type());
      repeat_type.return_type() = char_ptr;

      code_typet::argumentt arg1(char_ptr);
      code_typet::argumentt arg2(long_long_int_type());
      repeat_type.arguments().push_back(arg1);
      repeat_type.arguments().push_back(arg2);

      new_symbol.set_type(migrate_type(repeat_type));
      get_symbol_table().add(new_symbol);
      repeat_symbol = get_symbol_table().find_symbol(func_symbol_id);
    }

    return build_call_expr(
      *repeat_symbol, gen_pointer_type(char_type()), {str_addr, count});
  };

  // Get size (e.g.: "a" * 3)
  const type2tc rhs_type = migrate_type(rhs.type());
  if (is_signedbv_type(rhs_type) || is_bool_type(rhs_type))
  {
    auto count = get_repeat_count(rhs);
    if (!count)
    {
      str_handler_->ensure_string_array(lhs);
      return make_repeat_call(lhs, rhs);
    }
    if (*count <= 0)
      size = 0;
    else
    {
      if (
        *count > static_cast<long long>(std::numeric_limits<size_t>::max()) ||
        *count > kMaxSequenceExpansion)
      {
        str_handler_->ensure_string_array(lhs);
        return make_repeat_call(lhs, rhs);
      }
      size = static_cast<size_t>(*count);
    }

    str_handler_->ensure_string_array(lhs);
    str = lhs;
    count_expr = rhs;
  }
  // Get size (e.g.: 3 * "a")
  else if (
    is_signedbv_type(migrate_type(lhs.type())) ||
    is_bool_type(migrate_type(lhs.type())))
  {
    auto count = get_repeat_count(lhs);
    if (!count)
    {
      str_handler_->ensure_string_array(rhs);
      return make_repeat_call(rhs, lhs);
    }
    if (*count <= 0)
      size = 0;
    else
    {
      if (
        *count > static_cast<long long>(std::numeric_limits<size_t>::max()) ||
        *count > kMaxSequenceExpansion)
      {
        str_handler_->ensure_string_array(rhs);
        return make_repeat_call(rhs, lhs);
      }
      size = static_cast<size_t>(*count);
    }

    str_handler_->ensure_string_array(rhs);
    str = rhs;
    count_expr = lhs;
  }
  else
    throw std::runtime_error("Unsupported string repetition type");

  std::vector<exprt> chars = extract_string_chars(str);
  if (
    size > 0 && chars.size() > (std::numeric_limits<size_t>::max() /
                                static_cast<size_t>(size)))
  {
    return make_repeat_call(str, count_expr);
  }
  std::vector<exprt> combined_chars;
  combined_chars.reserve(chars.size() * size);
  for (size_t i = 0; i < size; ++i)
  {
    combined_chars.insert(combined_chars.end(), chars.begin(), chars.end());
  }

  return build_null_terminated_string(combined_chars);
}

exprt string_builder::build_raw_byte_array(const std::vector<uint8_t> &bytes)
{
  // Get the proper bytes type from type_handler
  typet bytes_type = get_type_handler().get_typet("bytes", bytes.size());

  // Create zero-initialized array
  exprt result = gen_zero(bytes_type);

  // Get the element type from the bytes type's subtype
  const typet &element_type = bytes_type.subtype();

  // Copy bytes using the proper element type and width
  for (size_t i = 0; i < bytes.size(); ++i)
  {
    uint8_t byte = bytes[i];
    exprt byte_value = constant_exprt(
      integer2binary(BigInt(byte), bv_width(element_type)),
      integer2string(BigInt(byte)),
      element_type);
    result.operands().at(i) = byte_value;
  }

  return result;
}

exprt string_builder::concatenate_strings_via_c_function(
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &left)
{
  // Get location for the operation
  locationt location;
  if (!left.is_null() && left.contains("lineno"))
    location.set_line(std::to_string(left["lineno"].get<int>()));

  // Ensure both operands are null-terminated strings
  exprt lhs_str = ensure_null_terminated_string(const_cast<exprt &>(lhs));
  exprt rhs_str = ensure_null_terminated_string(const_cast<exprt &>(rhs));

  // Over a literal's address the model's copy runs to its 511-byte cap, and
  // a second concat of that result never stops unwinding (#10579).
  if (lhs_str.is_constant() && lhs_str.type().is_array())
    lhs_str =
      str_handler_->bind_string_to_tmp(lhs_str, "$concat_arg$", location);
  if (rhs_str.is_constant() && rhs_str.type().is_array())
    rhs_str =
      str_handler_->bind_string_to_tmp(rhs_str, "$concat_arg$", location);

  // Get base addresses (pointers) for the strings
  exprt lhs_addr = str_handler_->get_array_base_address(lhs_str);
  exprt rhs_addr = str_handler_->get_array_base_address(rhs_str);

  // Find or create the __python_str_concat function symbol
  std::string func_name = "__python_str_concat";
  std::string func_symbol_id = "c:@F@" + func_name;

  symbolt *concat_symbol = get_symbol_table().find_symbol(func_symbol_id);
  if (!concat_symbol)
  {
    // Create the function symbol if it doesn't exist
    symbolt new_symbol;
    new_symbol.name = func_name;
    new_symbol.id = func_symbol_id;
    new_symbol.mode = "C";
    new_symbol.is_extern = true;

    // Build function type: char* __python_str_concat(const char*, const char*)
    code_typet concat_type;
    typet char_ptr = gen_pointer_type(char_type());
    concat_type.return_type() = char_ptr;

    code_typet::argumentt arg1(char_ptr);
    code_typet::argumentt arg2(char_ptr);
    concat_type.arguments().push_back(arg1);
    concat_type.arguments().push_back(arg2);

    new_symbol.set_type(migrate_type(concat_type));

    get_symbol_table().add(new_symbol);
    concat_symbol = get_symbol_table().find_symbol(func_symbol_id);
  }

  // Create the function call: __python_str_concat(lhs, rhs)
  exprt concat_call = build_call_expr(
    *concat_symbol, gen_pointer_type(char_type()), {lhs_addr, rhs_addr});
  concat_call.location() = location;

  return concat_call;
}

exprt string_builder::build_runtime_str_conversion_call(
  const std::string &fn_name,
  const typet &arg_type,
  const exprt &arg)
{
  const std::string func_symbol_id = "c:@F@" + fn_name;
  symbolt *fn_symbol = get_symbol_table().find_symbol(func_symbol_id);
  if (!fn_symbol)
  {
    symbolt new_symbol;
    new_symbol.name = fn_name;
    new_symbol.id = func_symbol_id;
    new_symbol.mode = "C";
    new_symbol.is_extern = true;

    code_typet fn_type;
    fn_type.return_type() = gen_pointer_type(char_type());
    fn_type.arguments().push_back(code_typet::argumentt(arg_type));
    new_symbol.set_type(migrate_type(fn_type));

    get_symbol_table().add(new_symbol);
    fn_symbol = get_symbol_table().find_symbol(func_symbol_id);
  }

  exprt arg_expr = arg;
  if (arg_expr.type() != arg_type)
    arg_expr = build_typecast(arg_expr, arg_type);

  return build_call_expr(*fn_symbol, gen_pointer_type(char_type()), {arg_expr});
}

const symbolt &string_builder::char_ptr_model_function(
  const std::string &fn_name,
  const std::vector<typet> &arg_types)
{
  const std::string func_symbol_id = "c:@F@" + fn_name;
  if (const symbolt *fn_symbol = get_symbol_table().find_symbol(func_symbol_id))
    return *fn_symbol;

  symbolt new_symbol;
  new_symbol.name = fn_name;
  new_symbol.id = func_symbol_id;
  new_symbol.mode = "C";
  new_symbol.is_extern = true;
  code_typet fn_type;
  fn_type.return_type() = gen_pointer_type(char_type());
  for (const typet &arg_type : arg_types)
    fn_type.arguments().push_back(code_typet::argumentt(arg_type));
  new_symbol.set_type(migrate_type(fn_type));
  get_symbol_table().add(new_symbol);
  return *get_symbol_table().find_symbol(func_symbol_id);
}

exprt string_builder::list_model_argument(const exprt &list_expr)
{
  exprt list_arg =
    list_expr.type().is_pointer() ? list_expr : build_address_of(list_expr);
  if (!type_handler::is_list_type(list_arg.type()))
    list_arg = build_typecast(list_arg, get_type_handler().get_list_type());
  return list_arg;
}

bool string_builder::is_str_value(const exprt &value)
{
  return type_utils::is_string_type(value.type()) &&
         !type_utils::is_bytes_value(value.type());
}

exprt string_builder::build_runtime_str_join_call(
  const exprt &separator,
  const exprt &list_expr)
{
  if (is_str_value(list_expr))
    return build_str_join_chars_call(separator, list_expr);
  const typet char_ptr = gen_pointer_type(char_type());
  const symbolt &fn_symbol = char_ptr_model_function(
    "__python_str_join",
    {char_ptr,
     get_type_handler().get_list_type(),
     size_type(),
     size_type(),
     size_type()});

  const type_handler &types = get_type_handler();
  return build_call_expr(
    fn_symbol,
    char_ptr,
    {str_handler_->get_array_base_address(separator),
     list_model_argument(list_expr),
     types.tagged_scalar_type_id(long_long_int_type()),
     types.tagged_scalar_type_id(double_type()),
     types.tagged_scalar_type_id(bool_type())});
}

exprt string_builder::build_str_join_chars_call(
  const exprt &separator,
  const exprt &str)
{
  const typet char_ptr = gen_pointer_type(char_type());
  const symbolt &fn_symbol =
    char_ptr_model_function("__python_str_join_chars", {char_ptr, char_ptr});
  return build_call_expr(
    fn_symbol,
    char_ptr,
    {str_handler_->get_array_base_address(separator),
     str_handler_->get_array_base_address(str)});
}

exprt string_builder::build_runtime_list_repr_call(
  const exprt &list_expr,
  const std::string &model)
{
  const symbolt &fn_symbol = char_ptr_model_function(
    model,
    {get_type_handler().get_list_type(),
     size_type(),
     size_type(),
     size_type(),
     size_type(),
     size_type()});

  const type_handler &types = get_type_handler();
  return build_call_expr(
    fn_symbol,
    gen_pointer_type(char_type()),
    {list_model_argument(list_expr),
     types.tagged_scalar_type_id(long_long_int_type()),
     types.tagged_scalar_type_id(double_type()),
     types.tagged_scalar_type_id(bool_type()),
     types.tagged_scalar_type_id(types.get_typet("str", 0)),
     from_integer(string_handler::nondet_str_buffer_size(), size_type())});
}
