#include <python-frontend/converter/converter_internal.h>
#include <python-frontend/converter/value_kinds.h>
#include <python-frontend/function_call/expr.h>
#include <python-frontend/json_utils.h>
#include <python-frontend/numpy/ndarray_shape.h>
#include <python-frontend/lambda/python_lambda.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/python-dict/python_dict_handler.h>
#include <python-frontend/exception/python_exception_handler.h>
#include <python-frontend/python_expr_builder.h>
#include <python-frontend/python-list/python_list.h>
#include <python-frontend/math/python_math.h>
#include <util/expr/type_byte_size.h>
#include <util/base/host_rounding_mode.h>
#include <python-frontend/string/string_builder.h>
#include <python-frontend/string/string_handler.h>
#include <python-frontend/tuple/tuple_handler.h>
#include <python-frontend/dynamic_type/dynamic_type_handler.h>
#include <python-frontend/type/type_handler.h>
#include <python-frontend/type/type_utils.h>
#include <irep2/irep2_utils.h>
#include <util/arith/arith_tools.h>
#include <util/arith/ieee_float.h>
#include <util/lang/c_typecast.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <util/message/message.h>
#include <util/irep/migrate.h>
#include <util/lang/python_types.h>
#include <util/irep/std_code.h>
#include <util/symtab/replace_symbol.h>

#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <vector>
#include <util/irep/std_expr.h>
#include <algorithm>
#include <cctype>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <sstream>

using python_expr::cast_to;
using python_expr::is_void_pointer;
using python_expr::scalar_probe_type;
using python_frontend::has_bool_type;

namespace
{
/// A bool, an int or a float.
bool has_number_kind(const typet &t)
{
  return type_utils::is_number_type(scalar_probe_type(t));
}

/// The type two number types are compared in: a signed type holding every value
/// of two ints, as a float would round an int past 2**53, and double for any
/// other pair.
typet common_number_type(const typet &a, const typet &b)
{
  auto signed_width = [](const type2tc &t) -> unsigned {
    return is_bool_type(t) ? 2 : t->get_width() + is_unsignedbv_type(t);
  };
  const type2tc a_kind = scalar_probe_type(a);
  const type2tc b_kind = scalar_probe_type(b);
  if (is_floatbv_type(a_kind) || is_floatbv_type(b_kind))
    return double_type();
  return signedbv_typet(std::max(signed_width(a_kind), signed_width(b_kind)));
}

// Parse a constant integer from a Python AST argument node: a Constant int or
// bool, or a UnaryOp(USub) over one (the parser emits negative literals that
// way). Returns false when the node is not a compile-time integer.
bool py_const_int(const nlohmann::json &a, long long &out)
{
  if (!a.is_object())
    return false;
  const std::string t = a.value("_type", "");
  if (t == "Constant" && a.contains("value"))
  {
    if (a["value"].is_number_integer())
    {
      out = a["value"].get<long long>();
      return true;
    }
    if (a["value"].is_boolean())
    {
      out = a["value"].get<bool>() ? 1 : 0;
      return true;
    }
    return false;
  }
  if (
    t == "UnaryOp" && a.contains("operand") &&
    a.value("op", nlohmann::json::object()).value("_type", "") == "USub")
  {
    long long v;
    if (py_const_int(a["operand"], v))
    {
      out = -v;
      return true;
    }
  }
  return false;
}

// Parse a constant double from a Python AST argument node: a Constant float or
// integer/bool, or a UnaryOp(USub) over one. Returns false otherwise.
bool py_const_double(const nlohmann::json &a, double &out)
{
  if (!a.is_object())
    return false;
  const std::string t = a.value("_type", "");
  if (t == "Constant" && a.contains("value"))
  {
    if (a["value"].is_number_float())
    {
      out = a["value"].get<double>();
      return true;
    }
    if (a["value"].is_number_integer())
    {
      out = static_cast<double>(a["value"].get<long long>());
      return true;
    }
    if (a["value"].is_boolean())
    {
      out = a["value"].get<bool>() ? 1.0 : 0.0;
      return true;
    }
    return false;
  }
  if (
    t == "UnaryOp" && a.contains("operand") &&
    a.value("op", nlohmann::json::object()).value("_type", "") == "USub")
  {
    double v;
    if (py_const_double(a["operand"], v))
    {
      out = -v;
      return true;
    }
  }
  return false;
}

// Pad `body` to `width` per the % flags: '-' left-justifies; '0' zero-pads a
// numeric value (after any leading sign); otherwise space-pad on the left.
std::string pad_format_field(
  const std::string &body,
  int width,
  bool left,
  bool zero,
  bool numeric)
{
  if (static_cast<int>(body.size()) >= width)
    return body;
  const int n = width - static_cast<int>(body.size());
  if (left)
    return body + std::string(n, ' ');
  if (zero && numeric)
  {
    size_t sign =
      (!body.empty() && (body[0] == '-' || body[0] == '+' || body[0] == ' '))
        ? 1
        : 0;
    return body.substr(0, sign) + std::string(n, '0') + body.substr(sign);
  }
  return std::string(n, ' ') + body;
}

// Apply the +/space sign flags to a non-negative numeric string.
std::string apply_sign_flags(const std::string &s, bool plus, bool space)
{
  if (s.empty() || s[0] == '-')
    return s;
  if (plus)
    return "+" + s;
  if (space)
    return " " + s;
  return s;
}

// str() of a bool, None or str constant, as %s renders it.
std::optional<std::string> py_const_str(const nlohmann::json &a)
{
  if (a.value("_type", "") != "Constant" || !a.contains("value"))
    return std::nullopt;
  const nlohmann::json &v = a["value"];
  // CPython renders bool via str(): "True"/"False", not "1"/"0".
  if (v.is_boolean())
    return v.get<bool>() ? "True" : "False";
  if (v.is_null())
    return "None";
  if (v.is_string())
    return v.get<std::string>();
  return std::nullopt;
}

// The text a %s or %r conversion of the constant `a` renders, cut to `prec`
// characters when `prec` is not negative.
std::string percent_str_body(char c, const nlohmann::json &a, int prec)
{
  std::string body;
  long long v;
  if (c == 'r')
  {
    body = string_handler::fstring_repr_of_constant(a);
    if (body.empty())
      throw std::runtime_error(
        "unsupported conversion '%r' in str % formatting");
  }
  else if (const auto str = py_const_str(a))
    body = *str;
  else if (py_const_int(a, v))
    body = std::to_string(v);
  else
    throw std::runtime_error(
      "unsupported: non-constant argument in str % formatting");
  if (prec >= 0 && static_cast<int>(body.size()) > prec)
    body.resize(static_cast<size_t>(prec));
  return body;
}

// A conversion passed an operand it never takes, for which CPython raises
// TypeError.
struct percent_type_error : std::runtime_error
{
  using std::runtime_error::runtime_error;
};

// The code points of a str constant `a`, or nullopt when `a` is not one.
std::optional<size_t> const_str_length(const nlohmann::json &a)
{
  if (
    a.value("_type", "") != "Constant" || !a.contains("value") ||
    !a["value"].is_string())
    return std::nullopt;
  const std::string &s = a["value"].get_ref<const std::string &>();
  return std::count_if(s.begin(), s.end(), [](char ch) {
    return (static_cast<unsigned char>(ch) & 0xC0) != 0x80;
  });
}

// Throws percent_type_error when the operand the next conversion `c` would
// take is a str that conversion rejects. Consumes nothing.
void reject_str_operand(
  char c,
  const nlohmann::json *forced,
  const std::vector<nlohmann::json> &args,
  size_t argi)
{
  const nlohmann::json *operand =
    forced != nullptr ? forced : (argi < args.size() ? &args[argi] : nullptr);
  const std::optional<size_t> n =
    operand != nullptr ? const_str_length(*operand) : std::nullopt;
  if (!n)
    return;
  if (c == 'c' && *n != 1)
    throw percent_type_error(
      "%c requires an int or a unicode character, not a string of length " +
      std::to_string(*n));
  if (std::string("diuxXofFeEgG").contains(c))
    throw percent_type_error(
      std::string("%") + c + " format: a real number is required, not str");
}

constexpr int max_percent_field = 1000000;

int percent_digits(const std::string &fmt, size_t &i, int limit)
{
  int value = 0;
  while (i + 1 < fmt.size() &&
         std::isdigit(static_cast<unsigned char>(fmt[i + 1])))
    value = std::min(limit, (value * 10) + (fmt[++i] - '0'));
  return value;
}

// Constant-fold a printf-style ``str % args`` formatting, matching CPython for
// the supported conversions. Throws std::runtime_error for any unsupported
// conversion, flag/width/precision, or non-constant argument, so the caller
// surfaces a clean diagnostic instead of mis-lowering ``str % x`` to pointer
// arithmetic (which crashed the SMT backend, #5495).
std::string py_percent_format(
  const std::string &fmt,
  const std::vector<nlohmann::json> &args,
  const std::map<std::string, nlohmann::json> &mapping)
{
  std::string out;
  size_t argi = 0;
  // When a `%(name)` mapping key was just parsed, `forced` points at its value
  // node and next_arg() returns it (without consuming a positional argument).
  const nlohmann::json *forced = nullptr;
  auto next_arg = [&] -> const nlohmann::json & {
    if (forced != nullptr)
      return *forced;
    if (argi >= args.size())
      throw std::runtime_error(
        "TypeError: not enough arguments for format string");
    return args[argi++];
  };

  for (size_t i = 0; i < fmt.size(); ++i)
  {
    if (fmt[i] != '%')
    {
      out.push_back(fmt[i]);
      continue;
    }
    if (i + 1 >= fmt.size())
      throw std::runtime_error("ValueError: incomplete format");

    // Mapping form: %(name)<conv> looks `name` up in the right-hand dict.
    // Per CPython's %[(key)][flags][width][.precision]conv grammar the key
    // comes first, before any flags/width/precision.
    forced = nullptr;
    if (fmt[i + 1] == '(')
    {
      const size_t close = fmt.find(')', i + 2);
      if (close == std::string::npos)
        throw std::runtime_error("ValueError: incomplete format key");
      const std::string key = fmt.substr(i + 2, close - (i + 2));
      const auto it = mapping.find(key);
      if (it == mapping.end())
        throw std::runtime_error(
          "KeyError: '" + key + "' in str % mapping (or non-constant key)");
      forced = &it->second;
      i = close; // advance to ')'; the conversion spec follows
      if (i + 1 >= fmt.size())
        throw std::runtime_error("ValueError: incomplete format");
    }

    // Parse an optional conversion spec: %[flags][width][.precision]<conv>.
    // Cap width/precision so a pathological digit run cannot overflow int
    // (signed-overflow UB); any field this wide is rejected below.
    bool left = false;
    bool zero = false;
    bool plus = false;
    bool space = false;
    for (; i + 1 < fmt.size(); ++i)
    {
      const char f = fmt[i + 1];
      // '#' (alternate form) is not rendered, so do not accept it as a flag —
      // it falls through to the unknown-conversion reject rather than being
      // silently dropped (which would miscompile e.g. '%#x').
      if (f == '-')
        left = true;
      else if (f == '0')
        zero = true;
      else if (f == '+')
        plus = true;
      else if (f == ' ')
        space = true;
      else
        break;
    }
    const int width = percent_digits(fmt, i, max_percent_field);
    int prec = -1;
    if (i + 1 < fmt.size() && fmt[i + 1] == '.')
    {
      ++i;
      prec = percent_digits(fmt, i, max_percent_field);
    }
    if (width >= max_percent_field || prec >= max_percent_field)
      throw std::runtime_error(
        "unsupported: excessively large width/precision in str % formatting");
    if (i + 1 >= fmt.size())
      throw std::runtime_error("ValueError: incomplete format");
    const char c = fmt[++i];

    // Two-pass snprintf with a literal format (stays -Wformat-nonliteral-safe).
    auto fmt_double = [](char conv, int p, double d) -> std::string {
      // printf rounds %f/%e/%g per the host FP rounding mode, which the
      // pipeline can leave non-default; pin FE_TONEAREST across both snprintf
      // passes so the fold matches CPython's round-half-to-even.
      const host_rounding_mode guard(FE_TONEAREST);
      std::string b;
      int n = 0;
      if (conv == 'f' || conv == 'F')
        n = std::snprintf(nullptr, 0, "%.*f", p, d);
      else if (conv == 'e' || conv == 'E')
        n = std::snprintf(nullptr, 0, "%.*e", p, d);
      else
        n = std::snprintf(nullptr, 0, "%.*g", p, d);
      if (n < 0)
        return b;
      b.resize(static_cast<size_t>(n));
      if (conv == 'f' || conv == 'F')
        std::snprintf(b.data(), static_cast<size_t>(n) + 1, "%.*f", p, d);
      else if (conv == 'e' || conv == 'E')
        std::snprintf(b.data(), static_cast<size_t>(n) + 1, "%.*e", p, d);
      else
        std::snprintf(b.data(), static_cast<size_t>(n) + 1, "%.*g", p, d);
      if (conv == 'F' || conv == 'E' || conv == 'G')
        for (char &ch : b)
          ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
      return b;
    };

    if (c == '%')
    {
      out.push_back('%');
      continue;
    }

    std::string body;
    bool numeric = false;
    // For integer conversions, precision is a minimum digit count (zero-filled
    // after any sign) — distinct from the field width.
    auto apply_int_precision = [&](std::string mag) -> std::string {
      if (prec >= 0 && static_cast<int>(mag.size()) < prec)
        mag = std::string(prec - mag.size(), '0') + mag;
      return mag;
    };

    reject_str_operand(c, forced, args, argi);

    if (c == 'd' || c == 'i' || c == 'u')
    {
      long long v;
      if (!py_const_int(next_arg(), v))
        throw std::runtime_error(
          "unsupported: non-constant argument in str % formatting");
      // Split the sign off so precision zero-fill lands after it; to_string
      // avoids the INT64_MIN negation overflow of -v.
      std::string s = std::to_string(v);
      const bool neg = !s.empty() && s[0] == '-';
      std::string mag = apply_int_precision(neg ? s.substr(1) : s);
      const std::string sgn = neg ? "-" : (plus ? "+" : (space ? " " : ""));
      body = sgn + mag;
      numeric = true;
    }
    else if (c == 'x' || c == 'X' || c == 'o')
    {
      long long v;
      if (!py_const_int(next_arg(), v))
        throw std::runtime_error(
          "unsupported: non-constant argument in str % formatting");
      if (v < 0)
        throw std::runtime_error(
          "unsupported: negative argument in str % %x/%o formatting");
      std::ostringstream ss;
      if (c == 'o')
        ss << std::oct << v;
      else
        ss << (c == 'X' ? std::uppercase : std::nouppercase) << std::hex << v;
      body = apply_int_precision(ss.str());
      numeric = true;
    }
    else if (
      c == 'f' || c == 'F' || c == 'e' || c == 'E' || c == 'g' || c == 'G')
    {
      double d;
      if (!py_const_double(next_arg(), d))
        throw std::runtime_error(
          "unsupported: non-constant argument in str % formatting");
      body =
        apply_sign_flags(fmt_double(c, prec >= 0 ? prec : 6, d), plus, space);
      numeric = true;
    }
    else if (c == 's' || c == 'r')
      body = percent_str_body(c, next_arg(), prec);
    else if (c == 'c')
    {
      const nlohmann::json &a = next_arg();
      long long v;
      if (py_const_int(a, v))
      {
        if (v < 0 || v > 255)
          throw std::runtime_error(
            "unsupported: %c code points above 255 (non-ASCII) not modelled");
        body = std::string(1, static_cast<char>(v));
      }
      else if (
        a.value("_type", "") == "Constant" && a.contains("value") &&
        a["value"].is_string() && a["value"].get<std::string>().size() == 1)
        body = a["value"].get<std::string>();
      else
        throw std::runtime_error(
          "unsupported: %c argument in str % formatting");
    }
    else
      throw std::runtime_error(
        std::string("unsupported conversion '%") + c + "' in str % formatting");

    out += pad_format_field(body, width, left, zero, numeric);
  }

  if (argi != args.size())
    throw std::runtime_error(
      "TypeError: not all arguments converted during string formatting");
  return out;
}

// `%d` takes an int or bool only: int() of a float does not raise on inf/nan.
// A char is a one-character str (`s[i]`), not an int.
bool percent_d_accepts(const typet &t)
{
  const type2tc kind = scalar_probe_type(t);
  return (is_bv_type(kind) || is_bool_type(kind)) &&
         !type_utils::is_char_type(t);
}

// `%s` is limited to the types whose f-string lowering matches str().
bool percent_s_accepts(const typet &t)
{
  return percent_d_accepts(t) || type_utils::is_char_type(t) ||
         is_floatbv_type(scalar_probe_type(t)) || type_utils::is_string_type(t);
}

// `%s` and `%r` of a type whose f-string lowering matches; repr() of a char is
// not modelled.
bool percent_str_accepts(char c, const typet &t)
{
  if (c == 'r')
    return type_handler::is_list_type(t) ||
           (percent_s_accepts(t) && !type_utils::is_char_type(t));
  return c == 's' && percent_s_accepts(t);
}

int fstring_conversion_code(char c)
{
  return c == 'r' ? 'r' : -1;
}

nlohmann::json ast_node(const char *type, const nlohmann::json &loc)
{
  nlohmann::json node = {{"_type", type}};
  json_utils::copy_location(loc, node);
  return node;
}

// `builtin(value)`, as the conversion CPython applies before formatting.
nlohmann::json builtin_call(const char *builtin, const nlohmann::json &value)
{
  nlohmann::json call = ast_node("Call", value);
  call["func"] = ast_node("Name", value);
  call["func"]["id"] = builtin;
  call["func"]["ctx"] = {{"_type", "Load"}};
  call["args"] = nlohmann::json::array({value});
  call["keywords"] = nlohmann::json::array();
  return call;
}

// The operand of %f: a float as it is, an int or a bool through float().
std::optional<nlohmann::json>
percent_f_operand(const nlohmann::json &value, const typet &type)
{
  if (percent_d_accepts(type))
    return builtin_call("float", value);
  if (is_floatbv_type(scalar_probe_type(type)))
    return value;
  return std::nullopt;
}

bool is_percent_base(char conversion)
{
  return conversion == 'x' || conversion == 'X' || conversion == 'o';
}

// The f-string part for one %s/%d/%i/%f/%c/%r conversion of `value`;
// `precision` is that of a `%.<digits>f`, or -1 when the spec has none.
std::optional<nlohmann::json> formatted_part(
  char conversion,
  nlohmann::json value,
  const typet &type,
  int precision)
{
  if (precision >= 0 && conversion != 'f')
    return std::nullopt;
  if (conversion == 'f')
  {
    // The f-string lowering renders at most 15 fractional digits.
    const std::optional<nlohmann::json> operand =
      percent_f_operand(value, type);
    if (!operand || precision > 15)
      return std::nullopt;
    value = *operand;
  }
  else if (
    conversion == 'd' || conversion == 'i' || is_percent_base(conversion))
  {
    if (!percent_d_accepts(type))
      return std::nullopt;
    value = builtin_call("int", value);
  }
  else if (conversion == 'c')
  {
    if (!percent_d_accepts(type))
      return std::nullopt;
    value = builtin_call("chr", value);
  }
  else if (!percent_str_accepts(conversion, type))
    return std::nullopt;
  nlohmann::json part = ast_node("FormattedValue", value);
  part["value"] = value;
  part["conversion"] = fstring_conversion_code(conversion);
  if (conversion == 'f')
  {
    part["format_spec"] = ast_node("Constant", value);
    part["format_spec"]["value"] =
      "." + std::to_string(precision >= 0 ? precision : 6) + "f";
  }
  return part;
}

// At least one variable and nothing else but constants: all-constant formats
// fold exactly.
bool names_and_constants(const std::vector<nlohmann::json> &args)
{
  bool has_name = false;
  for (const nlohmann::json &a : args)
  {
    const std::string kind = a.value("_type", "");
    if (kind == "Constant")
      continue;
    if (
      kind != "Name" && kind != "Attribute" && kind != "Call" &&
      kind != "Subscript")
      return false;
    has_name = true;
  }
  return has_name;
}

// An attribute (a property getter), a call or a subscript (which may raise)
// may run code.
bool may_run_code(const std::vector<nlohmann::json> &args)
{
  return std::any_of(args.begin(), args.end(), [](const nlohmann::json &a) {
    const std::string kind = a.value("_type", "");
    return kind == "Attribute" || kind == "Call" || kind == "Subscript";
  });
}

// `"..." % right`, which converts `right` again from its AST (as an f-string
// or a constant fold) and formats an Optional operand itself.
bool is_literal_percent_format(const nlohmann::json &element, const exprt &lhs)
{
  if (!element.contains("left") || !element.contains("op"))
    return false;
  const nlohmann::json &left = element["left"];
  return element["op"].value("_type", "") == "Mod" &&
         left.value("_type", "") == "Constant" && left.contains("value") &&
         left["value"].is_string() && type_utils::is_string_type(lhs.type());
}

// The precision of a `.<digits>` that follows fmt[i], advancing `i` past it,
// or -1 when there is none. `%.f` has precision 0.
int percent_precision(const std::string &fmt, size_t &i)
{
  if (i + 1 >= fmt.size() || fmt[i + 1] != '.')
    return -1;
  ++i;
  return percent_digits(fmt, i, 100);
}

struct percent_field
{
  char conversion;
  int width;
  int precision;
  bool has_width;
  bool zero_pad;
};

percent_field read_percent_field(const std::string &fmt, size_t &i)
{
  const size_t start = i;
  const int width = percent_digits(fmt, i, max_percent_field);
  const bool has_width = i != start;
  const int precision = percent_precision(fmt, i);
  const char conversion = i + 1 < fmt.size() ? fmt[++i] : '\0';
  return {
    conversion,
    width,
    precision,
    has_width,
    has_width && fmt[start + 1] == '0'};
}

std::optional<nlohmann::json> formatted_percent_part(
  const percent_field &field,
  const nlohmann::json &value,
  const typet &type)
{
  if (
    field.has_width &&
    ((field.conversion != 'd' && field.conversion != 'i' &&
      !is_percent_base(field.conversion)) ||
     field.precision >= 0 || field.width >= max_percent_field))
    return std::nullopt;
  auto part = formatted_part(field.conversion, value, type, field.precision);
  if (part && (field.width > 0 || is_percent_base(field.conversion)))
  {
    (*part)["format_spec"] = ast_node("Constant", value);
    (*part)["format_spec"]["value"] =
      (field.zero_pad ? "0" : "") +
      (field.width > 0 ? std::to_string(field.width) : "") +
      (field.conversion == 'i' ? 'd' : field.conversion);
  }
  return part;
}

// \p args with each non-constant str-typed operand replaced by a str constant,
// which is all the TypeError of a numeric conversion depends on.
std::vector<nlohmann::json> with_str_constants(
  const std::vector<nlohmann::json> &args,
  const std::vector<typet> &arg_types)
{
  std::vector<nlohmann::json> out = args;
  if (args.size() != arg_types.size())
    return out;
  for (size_t i = 0; i < out.size(); ++i)
    if (
      type_utils::is_string_type(arg_types[i]) &&
      out[i].value("_type", "") != "Constant")
    {
      out[i] = ast_node("Constant", args[i]);
      out[i]["value"] = "a";
    }
  return out;
}

bool percent_raises_type_error(
  const std::string &fmt,
  const std::vector<nlohmann::json> &args,
  const std::map<std::string, nlohmann::json> &mapping)
{
  try
  {
    py_percent_format(fmt, args, mapping);
  }
  catch (const percent_type_error &)
  {
    return true;
  }
  catch (const std::runtime_error &)
  {
  }
  return false;
}

// `"id %d" % i` with a non-constant `i` as the f-string `f"id {int(i)}"`
// (#8224). Decimal %d/%i also accept a width with optional zero padding.
std::optional<nlohmann::json> percent_format_as_fstring(
  const nlohmann::json &left,
  const std::vector<nlohmann::json> &args,
  const std::vector<typet> &arg_types)
{
  if (args.size() != arg_types.size() || !names_and_constants(args))
    return std::nullopt;

  const std::string fmt = left["value"].get<std::string>();
  nlohmann::json joined = ast_node("JoinedStr", left);
  joined["values"] = nlohmann::json::array();
  std::string literal;
  auto flush = [&] {
    if (literal.empty())
      return;
    nlohmann::json part = ast_node("Constant", left);
    part["value"] = literal;
    joined["values"].push_back(part);
    literal.clear();
  };
  size_t argi = 0;
  for (size_t i = 0; i < fmt.size(); ++i)
  {
    if (fmt[i] != '%')
    {
      literal.push_back(fmt[i]);
      continue;
    }
    const percent_field field = read_percent_field(fmt, i);
    if (field.conversion == '%' && field.precision < 0 && !field.has_width)
    {
      literal.push_back('%');
      continue;
    }
    if (argi >= args.size())
      return std::nullopt;
    std::optional<nlohmann::json> part =
      formatted_percent_part(field, args[argi], arg_types[argi]);
    if (!part)
      return std::nullopt;
    ++argi;
    flush();
    joined["values"].push_back(*part);
  }
  flush();
  if (argi != args.size())
    return std::nullopt;
  return joined;
}
} // namespace

/// Whether the int of an int/float pair is \p lhs, or nullopt when the
/// operands are no such pair or one has a side effect, which the exact
/// comparison would evaluate twice; \p pure_reads says the side effects are
/// reads that may repeat.
static std::optional<bool>
int_float_pair(const exprt &lhs, const exprt &rhs, bool pure_reads)
{
  const type2tc lhs_kind = scalar_probe_type(lhs.type());
  const type2tc rhs_kind = scalar_probe_type(rhs.type());
  const bool int_lhs = is_bv_type(lhs_kind) && is_floatbv_type(rhs_kind);
  if (
    (!int_lhs && !(is_floatbv_type(lhs_kind) && is_bv_type(rhs_kind))) ||
    (!pure_reads && (has_side_effect(lhs) || has_side_effect(rhs))))
    return std::nullopt;
  return int_lhs;
}

/// i \p rel f, given the int rounded \p down and \p up to the float type.
static expr2tc bracketed_relation(
  const std::string &rel,
  const expr2tc &down,
  const expr2tc &up,
  const expr2tc &f)
{
  if (rel == "Lt")
    return lessthan2tc(down, f);
  if (rel == "LtE")
    return lessthanequal2tc(up, f);
  if (rel == "Gt")
    return greaterthan2tc(up, f);
  if (rel == "GtE")
    return greaterthanequal2tc(down, f);
  const expr2tc eq = and2tc(equality2tc(down, f), equality2tc(up, f));
  return rel == "Eq" ? eq : not2tc(eq);
}

/// Python compares an int with a float by exact value, so promoting the int to
/// the float type first, which rounds it, decides `2**53 + 1 == 2.0**53`
/// wrongly (#9359). The int rounded down and rounded up are the nearest floats
/// on either side of it: i < f iff down < f, i <= f iff up <= f, and i == f iff
/// both equal f. Nil when int_float_pair refuses the operands, and when
/// promoting is already exact (a constant int the float type holds).
expr2tc python_converter::exact_int_float_relation(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  bool pure_reads)
{
  const std::optional<bool> int_lhs = int_float_pair(lhs, rhs, pure_reads);
  if (!int_lhs)
    return expr2tc();

  // The relation as seen with the int on the left.
  static const std::map<std::string, std::string> mirrored = {
    {"Lt", "Gt"},
    {"LtE", "GtE"},
    {"Gt", "Lt"},
    {"GtE", "LtE"},
    {"Eq", "Eq"},
    {"NotEq", "NotEq"}};
  const auto it = mirrored.find(op);
  if (it == mirrored.end())
    return expr2tc();

  expr2tc i;
  expr2tc f;
  migrate_expr(*int_lhs ? lhs : rhs, i);
  migrate_expr(*int_lhs ? rhs : lhs, f);
  auto rounded = [&](ieee_floatt::rounding_modet rm) {
    return typecast2tc(
      f->type, i, constant_int2tc(get_int32_type(), BigInt(rm)));
  };
  const expr2tc down = rounded(ieee_floatt::ROUND_TO_MINUS_INF);
  const expr2tc up = rounded(ieee_floatt::ROUND_TO_PLUS_INF);
  expr2tc down_value = down;
  expr2tc up_value = up;
  simplify(down_value);
  simplify(up_value);
  if (is_constant_floatbv2t(down_value) && down_value == up_value)
    return expr2tc();

  return bracketed_relation(*int_lhs ? op : it->second, down, up, f);
}

// A Python name holds no '$'.
static void collect_assigned_tmps(const exprt &e, std::vector<exprt> &found)
{
  if (
    e.is_code() &&
    (e.statement() == "assign" || e.statement() == "function_call") &&
    e.op0().is_symbol() && id2string(e.op0().identifier()).contains('$'))
    found.push_back(e.op0());
  forall_operands (it, e)
    collect_assigned_tmps(*it, found);
}

// Each conversion of a term assigns temporaries of its own in it, such as the
// arguments convert_argument binds, so match them by position.
static bool is_same_term(const exprt &a, const exprt &b)
{
  if (a == b)
    return true;
  if (a.id() != b.id())
    return false;
  std::vector<exprt> a_tmps;
  std::vector<exprt> b_tmps;
  collect_assigned_tmps(a, a_tmps);
  collect_assigned_tmps(b, b_tmps);
  if (a_tmps.empty() || a_tmps.size() != b_tmps.size())
    return false;
  replace_symbolt rename;
  for (size_t i = 0; i < a_tmps.size(); ++i)
    rename.insert(a_tmps[i].identifier(), b_tmps[i]);
  // replace() gives an untyped node an empty type, so run it on both.
  exprt a_renamed = a;
  exprt b_renamed = b;
  rename.replace(a_renamed);
  rename.replace(b_renamed);
  return a_renamed == b_renamed;
}

// The last match: the left operand of a comparison may be the same term.
static exprt *find_subexpr(exprt &e, const exprt &what)
{
  if (is_same_term(e, what))
    return &e;
  if (!e.has_operands())
    return nullptr;
  exprt::operandst &operands = e.operands();
  for (auto it = operands.rbegin(); it != operands.rend(); ++it)
    if (exprt *found = find_subexpr(*it, what))
      return found;
  return nullptr;
}

// The str comparison rebuilds its operands through irep2, which can change
// their legacy form, so normalise both sides before matching.
static exprt *find_normalised_subexpr(exprt &e, exprt &what)
{
  expr2tc e2;
  expr2tc what2;
  migrate_expr(e, e2);
  migrate_expr(what, what2);
  e = migrate_expr_back(e2);
  what = migrate_expr_back(what2);
  return find_subexpr(e, what);
}

exprt python_converter::hoist_side_effecting_operand(
  const exprt &operand,
  const nlohmann::json &element,
  const std::string &prefix)
{
  return has_side_effect(operand) ? store_operand(operand, element, prefix)
                                  : operand;
}

exprt python_converter::store_operand(
  const exprt &operand,
  const nlohmann::json &element,
  const std::string &prefix)
{
  const locationt loc = get_location_from_decl(element);
  symbolt &tmp = create_tmp_symbol(element, prefix, operand.type(), exprt());
  code_declt decl(symbol_expr(tmp));
  decl.location() = loc;
  add_instruction(decl);
  code_assignt assign(symbol_expr(tmp), operand);
  assign.location() = loc;
  add_instruction(assign);
  return symbol_expr(tmp);
}

void python_converter::guard_attribute_on_none(
  const exprt &base,
  const std::string &attr_name,
  const nlohmann::json &element,
  bool is_self)
{
  const typet &type = base.type();
  const bool optional = type_utils::is_optional_struct(type);
  if (
    is_self || !(type.is_pointer() || optional) || has_side_effect(base) ||
    !can_emit_runtime_guard())
    return;

  exprt is_none("=", bool_type());
  if (optional)
    is_none = member_exprt(base, "is_none", bool_type());
  else
    is_none.copy_to_operands(base, gen_zero(type));
  emit_guarded_raise(
    is_none,
    "AttributeError",
    "'NoneType' object has no attribute '" + attr_name + "'",
    get_location_from_decl(element));
}

void python_converter::emit_guarded_raise(
  const exprt &cond,
  const std::string &exception,
  const std::string &message,
  const locationt &location)
{
  code_expressiont throw_code(
    get_exception_handler().gen_exception_raise(exception, message));
  code_ifthenelset guard;
  guard.cond() = cond;
  guard.then_case() = std::move(throw_code);
  guard.location() = location;
  guard.location().property("skipped");
  add_instruction(guard);
}

void python_converter::emit_guarded_raise(
  const expr2tc &cond,
  const std::string &exception,
  const std::string &message,
  const locationt &location)
{
  emit_guarded_raise(migrate_expr_back(cond), exception, message, location);
}

exprt python_converter::guard_operand(
  exprt operand,
  const nlohmann::json &element,
  const std::string &prefix,
  const std::function<void(const expr2tc &, const locationt &)> &emit_guards)
{
  // In an and/or tail or a while test the guard must run where the operand is
  // evaluated, not once ahead of the statement.
  const bool lazy = in_lazy_operand_;
  code_blockt lazy_block;
  code_blockt *const saved_block = current_block;
  if (lazy)
    current_block = &lazy_block;

  const locationt loc = get_location_from_decl(element);
  operand = store_call_result(operand, loc, prefix);
  operand = hoist_side_effecting_operand(operand, element, "$" + prefix + "$");
  expr2tc value;
  migrate_expr(operand, value);
  emit_guards(value, loc);
  current_block = saved_block;
  if (!lazy)
    return operand;

  code_expressiont result(operand);
  result.location() = loc;
  lazy_block.copy_to_operands(result);
  side_effect_exprt guarded("statement_expression", operand.type());
  guarded.copy_to_operands(lazy_block);
  guarded.location() = loc;
  return guarded;
}

exprt python_converter::guard_method_receiver(
  const exprt &receiver,
  const std::string &method,
  const nlohmann::json &element)
{
  if (
    !receiver.type().is_pointer() || !current_block ||
    !safe_to_emit_side_effecting_statement())
    return receiver;

  const bool old_in_lazy_operand = in_lazy_operand_;
  in_lazy_operand_ = true;
  const exprt guarded = guard_operand(
    receiver,
    element,
    "receiver",
    [&](const expr2tc &value, const locationt &loc) {
      emit_guarded_raise(
        equality2tc(value, gen_zero(value->type)),
        "AttributeError",
        "'NoneType' object has no attribute '" + method + "'",
        loc);
    });
  in_lazy_operand_ = old_in_lazy_operand;
  return guarded;
}

exprt python_converter::guard_nonfinite_float_to_int(
  exprt operand,
  const nlohmann::json &element,
  bool reject_none)
{
  const bool is_float = is_floatbv_type(scalar_probe_type(operand.type()));
  const bool may_be_none = reject_none && operand.type().is_pointer();
  if (
    (!is_float && !may_be_none) || !current_block ||
    !safe_to_emit_side_effecting_statement())
    return operand;

  return guard_operand(
    std::move(operand),
    element,
    "int_arg",
    [this, is_float](const expr2tc &value, const locationt &loc) {
      if (!is_float)
      {
        emit_guarded_raise(
          equality2tc(value, gen_zero(value->type)),
          "TypeError",
          "int() argument must be a string, a bytes-like object or a real "
          "number, not 'NoneType'",
          loc);
        return;
      }
      emit_guarded_raise(
        isinf2tc(value),
        "OverflowError",
        "cannot convert float infinity to integer",
        loc);
      emit_guarded_raise(
        isnan2tc(value),
        "ValueError",
        "cannot convert float NaN to integer",
        loc);
    });
}

// float(n), or n / divisor if there is one, rounds to nearest, so it overflows
// from halfway between the largest double and 2 ** 1024 on.
static expr2tc overflows_double(const exprt &n, const exprt &divisor)
{
  expr2tc value;
  expr2tc by = gen_one(int_type2());
  migrate_expr(n, value);
  if (divisor.is_not_nil())
    migrate_expr(divisor, by);
  // Folding wraps a constant to its type, so the type holds both sides.
  const type2tc wide =
    signedbv_type2tc(1088 + value->type->get_width() + by->type->get_width());
  const BigInt max = BigInt::power2(1024) - BigInt::power2(970);
  value = typecast2tc(wide, value);
  const expr2tc limit = mul2tc(
    wide, abs2tc(wide, typecast2tc(wide, by)), constant_int2tc(wide, max));
  expr2tc raises = or2tc(
    greaterthanequal2tc(value, limit),
    lessthanequal2tc(value, neg2tc(wide, limit)));
  simplify(raises);
  return raises;
}

bool python_converter::may_overflow_float(
  const exprt &operand,
  const exprt &divisor) const
{
  // Elsewhere an int has at most 64 bits, as a NumPy one always does.
  if (
    !config.options.get_bool_option("int-encoding") || in_rhs_type_probe_ ||
    in_contract_clause_ || !is_bv_type(scalar_probe_type(operand.type())) ||
    type_utils::is_numpy_numeric_element(operand.type()))
    return false;
  return !is_false(overflows_double(operand, divisor));
}

void python_converter::raise_if_overflows_float(
  const exprt &operand,
  const locationt &location,
  const exprt &divisor)
{
  if (!may_overflow_float(operand, divisor))
    return;
  emit_guarded_raise(
    overflows_double(operand, divisor),
    "OverflowError",
    divisor.is_nil() ? "int too large to convert to float"
                     : "integer division result too large for a float",
    location);
}

exprt python_converter::guard_int_to_float(
  exprt operand,
  const nlohmann::json &element)
{
  if (
    !may_overflow_float(operand) || !current_block ||
    !safe_to_emit_side_effecting_statement())
    return operand;

  return guard_operand(
    std::move(operand),
    element,
    "float_arg",
    [this](const expr2tc &value, const locationt &loc) {
      raise_if_overflows_float(migrate_expr_back(value), loc);
    });
}

exprt python_converter::guard_int_fits_bytes(
  exprt operand,
  std::size_t length,
  bool is_signed,
  const nlohmann::json &element)
{
  const type2tc type = scalar_probe_type(operand.type());
  if (
    !is_signedbv_type(type) || !current_block ||
    !safe_to_emit_side_effecting_statement())
    return operand;

  return guard_operand(
    std::move(operand),
    element,
    "to_bytes",
    [this, length, is_signed](const expr2tc &value, const locationt &loc) {
      const type2tc &type = value->type;
      if (!is_signed)
        emit_guarded_raise(
          lessthan2tc(value, gen_zero(type)),
          "OverflowError",
          "can't convert negative int to unsigned",
          loc);
      // Every value fits in as many bits as its type has.
      if (length >= type->get_width() / 8)
        return;
      const BigInt limit =
        BigInt::power2((8 * length) - (is_signed && length != 0));
      const BigInt least = is_signed && length != 0 ? -limit : BigInt(0);
      emit_guarded_raise(
        or2tc(
          greaterthanequal2tc(value, constant_int2tc(type, limit)),
          lessthan2tc(value, constant_int2tc(type, least))),
        "OverflowError",
        "int too big to convert",
        loc);
    });
}

void python_converter::guard_ints_to_float(
  exprt::operandst &args,
  const std::vector<bool> &converted,
  const nlohmann::json &element)
{
  bool overflows = false;
  bool effects = false;
  for (size_t i = 0; i < args.size(); ++i)
  {
    overflows |= converted[i] && may_overflow_float(args[i]);
    effects |= args.size() > 1 &&
               (args[i].is_function_call() || has_side_effect(args[i]));
  }
  if (!overflows)
    return;

  // Python evaluates every argument before it converts the first.
  if (effects)
  {
    // Nothing can be stored ahead of an operand evaluated conditionally, so an
    // overflow is missed there.
    if (!can_emit_runtime_guard())
      return;
    const locationt loc = get_location_from_decl(element);
    for (exprt &arg : args)
      if (!arg.is_constant())
        arg = store_operand(
          store_call_result(arg, loc, "float_arg"), element, "$float_arg$");
  }
  for (size_t i = 0; i < args.size(); ++i)
    if (converted[i])
      args[i] = guard_int_to_float(args[i], element);
}

exprt python_converter::guard_none_conversion(
  exprt operand,
  const std::string &message,
  const nlohmann::json &element)
{
  // An Optional[str] keeps its str pointer type and holds None as null.
  const bool may_be_none =
    type_utils::is_none_type(operand.type()) ||
    (operand.type().is_pointer() && type_utils::is_string_type(operand.type()));
  if (
    !may_be_none || !current_block || !safe_to_emit_side_effecting_statement())
    return operand;

  return guard_operand(
    std::move(operand),
    element,
    "conv_arg",
    [this, &message](const expr2tc &value, const locationt &loc) {
      emit_guarded_raise(
        equality2tc(value, gen_zero(value->type)), "TypeError", message, loc);
    });
}

/// A class constructor call standing as an and/or operand of an assignment to
/// a reference, built into a heap object of its own. The pointer is declared
/// in boolop_statement_block_, before the operation, so it outlives every
/// operand's block. Converted against the target itself, the call built into
/// the target while the operand read an unconstructed temporary. Nil for any
/// other operand.
exprt python_converter::constructed_boolop_operand(
  const nlohmann::json &operand)
{
  exprt *const target = current_lhs;
  code_blockt *const outer = boolop_statement_block_;
  if (
    !outer || !current_block || !target || !target->type().is_pointer() ||
    !type_handler_.is_constructor_call(operand))
    return nil_exprt();
  const typet class_type =
    type_handler_.get_typet(operand["func"].value("id", ""));
  if (!is_user_class_struct_type(class_type))
    return nil_exprt();

  symbolt &tmp = create_tmp_symbol(
    operand, "$boolop_object$", gen_pointer_type(class_type), exprt());
  exprt object = symbol_expr(tmp);
  code_declt decl(object);
  decl.location() = get_location_from_decl(operand);
  outer->copy_to_operands(decl);

  current_lhs = &object;
  const exprt call = get_value_expr(operand);
  current_lhs = target;
  if (call.is_code())
    current_block->copy_to_operands(call);
  return object;
}

/// Converts one and/or operand. An operand after the first runs only when the
/// earlier ones did not decide the result, so the statements its conversion
/// plants (an exception guard, a hoisted temporary) go into its own block in
/// \p effects for lower_short_circuit_boolop to place.
exprt python_converter::get_boolop_operand(
  const nlohmann::json &operand,
  std::vector<code_blockt> &effects)
{
  effects.emplace_back();
  code_blockt *saved_block = current_block;
  const bool saved_own_block = in_operand_effects_block_;
  if (current_block && effects.size() > 1)
  {
    current_block = &effects.back();
    in_operand_effects_block_ = true;
  }
  exprt operand_expr = constructed_boolop_operand(operand);
  if (operand_expr.is_nil())
    operand_expr = get_value_expr(operand);
  // A later operand that raises (#9838) is its raise statement, run only
  // where the operand is evaluated.
  const exprt *raised = python_frontend::raised_condition(operand_expr);
  if (raised && effects.size() > 1 && can_emit_operand_statement())
  {
    codet raise("expression");
    raise.copy_to_operands(*raised);
    raise.location() = get_location_from_decl(operand);
    current_block->copy_to_operands(raise);
    operand_expr = nil_exprt();
  }
  current_block = saved_block;
  in_operand_effects_block_ = saved_own_block;

  if (!operand_expr.is_code() || operand_expr.statement() != "function_call")
    return operand_expr;

  const code_function_callt &code_call =
    to_code_function_call(to_code(operand_expr));
  typet return_type = code_call.type();
  if (return_type.is_empty() || return_type.id() == typet::t_empty)
    return_type = type_handler_.get_typet("int", 0);
  side_effect_expr_function_callt side_effect_call;
  side_effect_call.function() = code_call.function();
  side_effect_call.arguments() = code_call.arguments();
  side_effect_call.type() = std::move(return_type);
  side_effect_call.location() = code_call.location();
  return side_effect_call;
}

/// When a later and/or operand planted statements, lowers the operation into
/// a result temporary updated by one guarded block per operand, so each
/// operand's statements run only when Python evaluates it (#8275). Returns nil
/// when nothing was planted, or, after emitting the planted statements
/// unconditionally as before, when the operation is itself evaluated lazily (an
/// and/or tail) or is an `and` asserted directly. When the operands do not
/// share a type whose truthiness is a plain condition, the planted statements
/// are guarded by guard_boolop_operands and nil is returned, so the caller
/// builds the value from the rewritten operands. An asserted `and` fails anyway
/// when a later operand is skipped, so its early guard matters only when the
/// exception is caught; guarding it made dict_update_kwargs' k-induction
/// forward condition go from 28s to over 20 minutes.
exprt python_converter::lower_short_circuit_boolop(
  exprt &logical_expr,
  const std::vector<code_blockt> &effects,
  const std::function<exprt(const exprt &)> &truthy,
  const nlohmann::json &element)
{
  const auto planted = [](const code_blockt &b) {
    return !b.operands().empty();
  };
  // The probe's statements are discarded; the real conversion plants them.
  if (in_type_probe() || std::none_of(effects.begin(), effects.end(), planted))
    return nil_exprt();

  // A call bound ahead of its operand may change what an earlier operand reads.
  const bool binds_call =
    std::any_of(effects.begin(), effects.end(), [](const code_blockt &b) {
      return std::any_of(
        b.operands().begin(), b.operands().end(), [](const exprt &statement) {
          return statement.statement() == "assign" &&
                 has_side_effect(statement.op1());
        });
    });
  const bool asserted_and = logical_expr.is_and() && &element == asserted_test_;
  if (
    binds_call ? !can_emit_operand_statement()
               : asserted_and || !can_emit_runtime_guard())
  {
    emit_unguarded_boolop_effects(effects);
    return nil_exprt();
  }

  const exprt::operandst &operands = logical_expr.operands();
  const typet &type = operands.front().type();
  const auto same_type = [&](const exprt &e) { return e.type() == type; };
  const typet cond_type = truthy(operands.front()).type();
  const type2tc cond_probe = python_expr::scalar_probe_type(cond_type);
  const bool plain_cond =
    is_bool_type(cond_probe) || is_floatbv_type(cond_probe) ||
    is_signedbv_type(cond_probe) || is_unsignedbv_type(cond_probe);
  if (plain_cond && std::all_of(operands.begin(), operands.end(), same_type))
    return emit_guarded_boolop(
      logical_expr, effects, truthy, get_location_from_decl(element));

  guard_boolop_operands(logical_expr, effects, truthy, element);
  return nil_exprt();
}

void python_converter::emit_unguarded_boolop_effects(
  const std::vector<code_blockt> &effects)
{
  const auto plants_raise = [](const code_blockt &b) {
    return std::any_of(
      b.operands().begin(), b.operands().end(), [](const exprt &statement) {
        return statement.statement() == "expression" &&
               statement.operands().size() == 1 &&
               statement.op0().statement() == "cpp-throw";
      });
  };
  // Unguarded, a planted raise would fire where Python short-circuits.
  if (std::any_of(effects.begin(), effects.end(), plants_raise))
    throw std::runtime_error(
      "an and/or operand that raises is not supported in this context");
  for (const code_blockt &block : effects)
    for (const exprt &statement : block.operands())
      current_block->copy_to_operands(statement);
}

/// Plants each later operand's statements in \p effects, and that operand's
/// evaluation, under the truth of the operands before it, binding an operand
/// with a side effect to a temporary so the value built from \p logical_expr
/// afterwards reads it without running it again.
void python_converter::guard_boolop_operands(
  exprt &logical_expr,
  const std::vector<code_blockt> &effects,
  const std::function<exprt(const exprt &)> &truthy,
  const nlohmann::json &element)
{
  exprt::operandst &operands = logical_expr.operands();
  const locationt location = get_location_from_decl(element);
  const auto guard_after = [&](const exprt &operand, code_blockt rest) {
    exprt cond = truthy(operand);
    if (!has_bool_type(cond))
      cond = typecast_exprt(cond, bool_type());
    if (!logical_expr.is_and())
      cond = not_exprt(cond);
    code_ifthenelset guarded;
    guarded.cond() = std::move(cond);
    guarded.then_case() = std::move(rest);
    guarded.location() = location;
    guarded.location().property("skipped");
    return guarded;
  };

  code_blockt rest;
  for (std::size_t i = operands.size() - 1; i > 0; --i)
  {
    code_blockt block = effects[i];
    operands[i] = bind_boolop_operand(operands[i], element, block);
    if (i + 1 < operands.size())
      block.copy_to_operands(guard_after(operands[i], rest));
    rest = block;
  }
  code_blockt first;
  operands.front() = bind_boolop_operand(operands.front(), element, first);
  for (const exprt &statement : first.operands())
    current_block->copy_to_operands(statement);
  current_block->copy_to_operands(guard_after(operands.front(), rest));
}

/// Lowers the and/or \p logical_expr into a result temporary that each later
/// operand updates in its own guarded block, after the statements its
/// conversion planted in \p effects.
exprt python_converter::emit_guarded_boolop(
  const exprt &logical_expr,
  const std::vector<code_blockt> &effects,
  const std::function<exprt(const exprt &)> &truthy,
  const locationt &location)
{
  const exprt::operandst &operands = logical_expr.operands();
  symbolt result_symbol = create_return_temp_variable(
    operands.front().type(), location, "boolop_result");
  symbol_table_.add(result_symbol);
  const exprt result = symbol_expr(result_symbol);
  record_boolop_list(result, operands);

  code_declt result_decl(result);
  result_decl.location() = location;
  current_block->copy_to_operands(result_decl);
  code_assignt result_init(result, operands.front());
  result_init.location() = location;
  current_block->copy_to_operands(result_init);

  exprt cond = truthy(result);
  if (!has_bool_type(cond))
    cond = typecast_exprt(cond, bool_type());
  if (!logical_expr.is_and())
    cond = not_exprt(cond);

  for (std::size_t i = 1; i < operands.size(); ++i)
  {
    code_blockt branch = effects[i];
    code_assignt update(result, operands[i]);
    update.location() = location;
    branch.copy_to_operands(update);

    code_ifthenelset short_circuit;
    short_circuit.cond() = cond;
    short_circuit.then_case() = branch;
    short_circuit.location() = location;
    short_circuit.location().property("skipped");
    current_block->copy_to_operands(short_circuit);
  }
  return result;
}

void python_converter::refuse_tagged_boolop_operand(const exprt &operand) const
{
  if (type_handler_.is_tagged_scalar_type(operand.type()))
    throw std::runtime_error(
      "a dynamically-typed variable as an and/or operand whose value is "
      "used is not yet supported");
}

// The result has one C type, and a bool cast to a list pointer is not a list
// (#10143).
void python_converter::refuse_bool_with_list_operand(
  const exprt &logical_expr) const
{
  const exprt::operandst &operands = logical_expr.operands();
  const auto is_list = [this](const exprt &e) {
    return is_list_value(e.type());
  };
  if (
    std::any_of(operands.begin(), operands.end(), has_bool_type) &&
    std::any_of(operands.begin(), operands.end(), is_list))
    throw std::runtime_error(
      "an and/or whose value is a list or a bool is not supported");
}

/// Whether \p e may be an empty str or list, or an Any value holding one.
static bool boolop_operand_may_be_empty(const exprt &e)
{
  const typet &t = e.type();
  if (
    is_void_pointer(t) || type_handler::is_list_type(t) ||
    (t.is_pointer() && type_handler::is_list_type(t.subtype())))
    return true;
  if (!type_utils::is_string_type(t))
    return false;
  // A literal's array size counts its terminator.
  BigInt size;
  return !e.is_constant() || !t.is_array() ||
         to_integer(to_array_type(t).size(), size) || size <= 1;
}

// An Any (void *) result holds each operand cast to a pointer, and a stored
// one is true when that pointer is non-null. A float loses its value in the
// cast, and an empty str or list is a non-null pointer, so it would read as
// true (#10143). A nested Any operand may hold either. Tested in place, the
// result keeps its `if` shape and its truth is read per operand instead. A
// returned value is refused when a bool is cast in next to a str (#10130).
void python_converter::refuse_lossy_any_boolop_operand(
  const exprt &logical_expr,
  const typet &result_type,
  const nlohmann::json &element) const
{
  const exprt::operandst &operands = logical_expr.operands();
  const bool has_bool =
    std::any_of(operands.begin(), operands.end(), has_bool_type);
  const bool returned = &element == returned_value_;
  const bool stored = &element == assigned_value_ || (has_bool && returned);
  const auto is_list = [](const exprt &e) {
    return type_handler::is_list_type(e.type());
  };
  // The call has the one type inferred for the function, and is compared as it.
  if (
    returned && is_void_pointer(result_type) &&
    std::any_of(operands.begin(), operands.end(), is_list))
    throw std::runtime_error(
      "returning an and/or whose value is a list or another type is not "
      "supported");
  if (!is_void_pointer(result_type) || !(stored || returned))
    return;
  for (std::size_t i = 0; i < operands.size(); ++i)
  {
    // An `or` stops at an earlier operand only when that operand is true.
    const bool result_when_false =
      logical_expr.is_and() || i + 1 == operands.size();
    if (
      is_floatbv_type(scalar_probe_type(operands[i].type())) ||
      (stored && result_when_false && boolop_operand_may_be_empty(operands[i])))
      throw std::runtime_error(
        "an and/or whose value may be a float, or an empty str or list, "
        "next to another type is not supported");
  }
}

/// Whether the stored and/or \p logical_expr, whose value is Any, has str and
/// bool or int operands only, none with a side effect. A tagged value holds
/// each, and keeps an empty str false (#10130).
bool python_converter::boolop_takes_tagged_value(
  const exprt &logical_expr,
  const typet &result_type,
  const nlohmann::json &element) const
{
  if (
    &element != assigned_value_ || !is_void_pointer(result_type) ||
    !current_block)
    return false;
  bool has_str = false;
  for (const exprt &operand : logical_expr.operands())
  {
    const type2tc probe = scalar_probe_type(operand.type());
    const bool is_str = type_utils::is_string_type(operand.type());
    if (
      has_side_effect(operand) ||
      !(is_str || is_bool_type(probe) || is_signedbv_type(probe)))
      return false;
    has_str |= is_str;
  }
  return has_str;
}

/// \p logical_expr as a tagged value: the first operand boxed, then each later
/// one boxed into it under the truth of the one before, so an operand Python
/// skips is not evaluated. The operands have no side effect, so testing one
/// again runs nothing twice.
exprt python_converter::build_tagged_boolop(
  const exprt &logical_expr,
  const std::function<exprt(const exprt &)> &truthy,
  const locationt &location)
{
  const exprt::operandst &operands = logical_expr.operands();
  const auto guard = [&](const exprt &operand, const code_blockt &rest) {
    exprt cond = truthy(operand);
    if (!has_bool_type(cond))
      cond = typecast_exprt(cond, bool_type());
    if (!logical_expr.is_and())
      cond = not_exprt(cond);
    code_ifthenelset guarded;
    guarded.cond() = std::move(cond);
    guarded.then_case() = rest;
    guarded.location() = location;
    guarded.location().property("skipped");
    return guarded;
  };
  const exprt result = dynamic_type_handler_.build_tagged_value(
    operands.front(), location, *current_block);
  code_blockt rest;
  for (std::size_t i = operands.size() - 1; i > 0; --i)
  {
    code_blockt block;
    code_assignt update(
      result,
      dynamic_type_handler_.build_tagged_value(operands[i], location, block));
    update.location() = location;
    block.copy_to_operands(update);
    if (i + 1 < operands.size())
      block.copy_to_operands(guard(operands[i], rest));
    rest = block;
  }
  current_block->copy_to_operands(guard(operands.front(), rest));
  return result;
}

// A stored and/or value has one C type. When its operands are not all
// instances of one class, a bool cast to an instance is not one, and an Any
// holding a false instance is a non-null pointer, so it would read as true.
void python_converter::refuse_lossy_instance_boolop_operand(
  const exprt &logical_expr,
  const typet &result_type,
  const nlohmann::json &element)
{
  if (&element != assigned_value_ && &element != returned_value_)
    return;
  const auto class_of = [this](const typet &t) {
    const typet &value = t.is_pointer() ? t.subtype() : t;
    return is_user_class_struct_type(value) ? class_name_of(value)
                                            : std::string();
  };
  const exprt::operandst &operands = logical_expr.operands();
  std::set<std::string> classes;
  for (const exprt &operand : operands)
    classes.insert(class_of(operand.type()));
  if (classes.size() < 2)
    return;
  const bool instance_result = !class_of(result_type).empty();
  for (std::size_t i = 0; i < operands.size(); ++i)
  {
    // An `or` stops at an earlier operand only when that operand is true.
    const bool result_when_false =
      logical_expr.is_and() || i + 1 == operands.size();
    if (
      (instance_result && has_bool_type(operands[i])) ||
      (result_when_false && instance_may_be_false(operands[i])))
      throw std::runtime_error(
        "an and/or whose value may be a class instance next to another type "
        "is not supported");
  }
}

exprt python_converter::boolop_string_truthiness(
  const exprt &value,
  const locationt &location)
{
  // An instance's __bool__ runs only where the operand is tested.
  const exprt bool_call = instance_bool_call(value, location);
  if (bool_call.is_not_nil())
    return bool_call;
  exprt cond = apply_string_truthiness(
    optional_or_instance_truth(value, location), location);
  // A str parameter may hold None, which is false; strlen must not read it.
  // A value with side effects is not read again.
  if (
    !cond.is_boolean() || !value.type().is_pointer() || has_side_effect(value))
    return cond;
  expr2tc value2;
  expr2tc cond2;
  migrate_expr(value, value2);
  migrate_expr(cond, cond2);
  exprt guarded = migrate_expr_back(
    and2tc(notequal2tc(value2, gen_zero(value2->type)), cond2));
  guarded.location() = location;
  return guarded;
}

// A chained comparison's own bindings are planted in each operand's block.
void python_converter::reject_walrus_in_boolop(const nlohmann::json &element)
{
  const bool own_bindings = std::exchange(lowering_chained_compare_, false);
  if (
    !own_bindings && element.contains("values") &&
    contains_named_expr(element["values"]))
    throw std::runtime_error(
      "Walrus operator ':=' in a boolean (and/or) operand is not supported");
}

/// Converts the operands of the and/or \p element into \p logical_expr.
/// Returns the raise when the first operand always raises, nil otherwise.
exprt python_converter::convert_boolop_operands(
  const nlohmann::json &element,
  exprt &logical_expr,
  std::vector<code_blockt> &effects,
  bool &contains_non_boolean)
{
  // Mark that we're processing operands in an expression context
  // This ensures boolean-returning function calls are converted to side-effect
  // expressions
  const bool old_is_converting_rhs = std::exchange(is_converting_rhs, true);
  const bool old_in_lazy_operand = in_lazy_operand_;
  exprt raised = nil_exprt();
  code_blockt *const old_statement_block = boolop_statement_block_;
  code_blockt *const statement_block =
    in_operand_effects_block_ ? boolop_statement_block_ : current_block;
  // A nested and/or evaluated lazily plants its later operands' statements
  // unguarded (lower_short_circuit_boolop): no object is built for those.
  const bool guards_operands = can_emit_runtime_guard();

  // Iterate over operands of logical operations (and/or)
  for (const auto &operand : element["values"])
  {
    boolop_statement_block_ =
      effects.empty() || guards_operands ? statement_block : nullptr;
    exprt operand_expr = get_boolop_operand(operand, effects);
    const exprt *raise = python_frontend::raised_condition(operand_expr);
    if (raise && effects.size() == 1)
    {
      raised = *raise;
      break;
    }
    // A planted raise: the operand's value is never read.
    if (operand_expr.is_nil())
      operand_expr = gen_zero(logical_expr.operands().front().type());
    refuse_tagged_boolop_operand(operand_expr);
    in_lazy_operand_ = true;
    logical_expr.copy_to_operands(operand_expr);
    contains_non_boolean |= !operand_expr.is_boolean();
  }

  // Restore the original flag state
  is_converting_rhs = old_is_converting_rhs;
  in_lazy_operand_ = old_in_lazy_operand;
  boolop_statement_block_ = old_statement_block;
  return raised;
}

/// A value-producing and/or operand is both tested and selected, so one with
/// a side effect (a call) is bound to a temporary in \p binding to run once.
exprt python_converter::bind_boolop_operand(
  const exprt &operand,
  const nlohmann::json &element,
  code_blockt &binding)
{
  if (
    !has_side_effect(operand) || operand.type().is_nil() ||
    operand.type().is_empty())
    return operand;
  // An `if` keeps its shape so its truth is read from the chosen branch
  // (#10130); only its condition is bound.
  if (
    operand.id() == "if" && !has_side_effect(operand.op1()) &&
    !has_side_effect(operand.op2()))
  {
    exprt bound = operand;
    bound.op0() = bind_boolop_operand(operand.op0(), element, binding);
    return bound;
  }
  const locationt loc = get_location_from_decl(element);
  symbolt &tmp =
    create_tmp_symbol(element, "$boolop_operand$", operand.type(), exprt());
  code_declt decl(symbol_expr(tmp));
  decl.location() = loc;
  binding.copy_to_operands(decl);
  code_assignt assign(symbol_expr(tmp), operand);
  assign.location() = loc;
  binding.copy_to_operands(assign);
  return symbol_expr(tmp);
}

/// Whether a call may change the value \p e reads. A side effect is evaluated
/// where it stands, and an address or an instance is passed as a reference.
bool python_converter::reads_shared_storage(const exprt &e)
{
  if (
    e.id() == "sideeffect" || e.is_address_of() || e.type().is_code() ||
    is_user_class_struct_type(e.type()))
    return false;
  if (e.is_symbol())
  {
    // A module-level variable has no static lifetime, but is not file local.
    const symbolt *symbol = ns.lookup(e.identifier());
    return symbol && (symbol->static_lifetime || !symbol->file_local ||
                      nonlocal_targets_.contains(symbol->id.as_string()));
  }
  return e.is_member() || e.is_index() || e.is_dereference() ||
         std::any_of(
           e.operands().begin(), e.operands().end(), [&](const exprt &op) {
             return reads_shared_storage(op);
           });
}

/// Whether running \p code may write a variable \p read reads: one it names, or
/// any of the program's when it runs a call. \p shared tells whether a call in
/// \p code can.
bool python_converter::may_write(
  const exprt &code,
  const exprt &read,
  bool shared)
{
  if (shared && (code.is_function_call() || code.id() == "sideeffect"))
    return true;
  if (
    code.is_code() && code.statement() == "assign" && code.op0().is_symbol() &&
    (mentions_symbol(read, {code.op0().identifier()}) ||
     (has_side_effect(read) &&
      !id2string(code.op0().identifier()).contains('$'))))
    return true;
  return std::any_of(
    code.operands().begin(), code.operands().end(), [&](const exprt &op) {
      return may_write(op, read, shared);
    });
}

/// \p value evaluated after \p binding, where it stands.
exprt python_converter::with_binding(code_blockt binding, const exprt &value)
{
  if (binding.operands().empty())
    return value;
  binding.copy_to_operands(code_expressiont(value));
  side_effect_exprt bound("statement_expression", value.type());
  bound.copy_to_operands(binding);
  return bound;
}

/// In \p logical_expr, None next to a list is the null list, as in
/// `xs if c else None`. In an `or`, a None name or constant before the last
/// operand is never the result, so it is False and leaves the type to the
/// other operands: `w or 1` is an int. A tuple's length is fixed by its type,
/// so its truth is known: one that cannot be the result is dropped, and one
/// that is the result ends the operands (`() or 1` is 1). Any other tuple
/// operand is refused.
void python_converter::type_none_operands_as_list(exprt &logical_expr) const
{
  exprt::operandst &operands = logical_expr.operands();
  const auto is_list = [](const exprt &e) {
    return type_handler::is_list_type(e.type());
  };
  const auto is_none = [](const exprt &e) {
    return type_utils::is_none_type(e.type());
  };
  if (std::any_of(operands.begin(), operands.end(), is_list))
    std::replace_if(
      operands.begin(),
      operands.end(),
      is_none,
      gen_zero(type_handler_.get_list_type()));
  const auto is_none_value = [&is_none](const exprt &e) {
    return is_none(e) && (e.is_symbol() || e.is_constant());
  };
  if (logical_expr.is_or())
    std::replace_if(
      operands.begin(),
      std::prev(operands.end()),
      is_none_value,
      false_exprt());

  exprt::operandst kept;
  for (const exprt &operand : operands)
  {
    const bool is_tuple = get_tuple_handler().is_tuple_type(operand.type()) &&
                          !has_side_effect(operand);
    const bool truthy =
      is_tuple &&
      !to_struct_type(ns.follow(operand.type())).components().empty();
    if (
      !is_tuple || truthy == logical_expr.is_or() ||
      &operand == &operands.back())
      kept.push_back(operand);
    if (is_tuple && truthy == logical_expr.is_or())
      break;
  }
  operands = kept;
  // What is left may pick a tuple or a value of another type at run time.
  if (
    operands.size() > 1 &&
    std::any_of(operands.begin(), operands.end(), [this](const exprt &e) {
      return get_tuple_handler().is_tuple_type(e.type());
    }))
    throw std::runtime_error(
      "an and/or whose value is a tuple or another value is not supported");
}

bool python_converter::is_list_value(const typet &type) const
{
  return type_handler::is_list_type(type) ||
         (type.is_pointer() && type_handler::is_list_type(type.subtype()));
}

/// bool(value), false when the list is None (a null pointer). The query stays
/// inside the expression, so a `while` test runs it each time.
exprt python_converter::list_truthiness(
  const exprt &value,
  const locationt &location)
{
  const symbolt *truthy_func =
    symbol_table_.find_symbol("c:@F@__ESBMC_list_truthy");
  if (!truthy_func)
    throw std::runtime_error(
      "__ESBMC_list_truthy not found for list truthiness check");

  expr2tc list2;
  migrate_expr(value, list2);
  if (!is_pointer_type(list2->type))
    list2 = address_of2tc(list2->type, list2);
  exprt cond = migrate_expr_back(side_effect_function_call2tc(
    get_bool_type(), symbol_expr2tc(*truthy_func), {list2}));
  cond.location() = location;
  return cond;
}

/// bool(value) for a dict or an Optional[dict], nil for any other value. As in
/// list_truthiness, the query stays inside the expression.
exprt python_converter::dict_truthiness(
  const exprt &value,
  const locationt &location)
{
  const auto has_items = [&](const exprt &dict) {
    return list_truthiness(
      python_expr::build_member(dict, "keys", type_handler_.get_list_type()),
      location);
  };
  if (is_dict(value.type()))
    return has_items(value);
  if (!is_optional_dict(value.type()))
    return nil_exprt();
  // An optional is read twice, so a call that gives it is bound.
  code_blockt binding;
  const exprt held = bind_boolop_operand(value, nlohmann::json(), binding);
  const exprt is_none = held.type().is_pointer()
                          ? exprt(equality_exprt(held, gen_zero(held.type())))
                          : exprt(member_exprt(held, "is_none", bool_type()));
  exprt truth = if_exprt(
    is_none, false_exprt(), has_items(value_held(held, nlohmann::json())));
  truth.location() = location;
  return with_binding(binding, truth);
}

/// The and/or nodes under \p test that only decide whether it is true.
std::set<const nlohmann::json *>
python_converter::boolops_tested_by(const nlohmann::json &test)
{
  std::set<const nlohmann::json *> found;
  std::vector<const nlohmann::json *> todo{&test};
  while (!todo.empty())
  {
    const nlohmann::json &node = *todo.back();
    todo.pop_back();
    const std::string kind = node.value("_type", "");
    if (kind == "UnaryOp" && node["op"]["_type"] == "Not")
      todo.push_back(&node["operand"]);
    else if (kind == "BoolOp" && found.insert(&node).second)
      for (const nlohmann::json &value : node["values"])
        todo.push_back(&value);
  }
  return found;
}

/// The value of an and/or has one C type, so it is a dict only when each
/// operand that \p logical_expr may yield is one. If a dict stands next to
/// another type, each operand is replaced by its truth when only that is
/// tested, and the and/or is refused otherwise.
void python_converter::take_dict_operand_truth(
  exprt &logical_expr,
  bool &contains_non_boolean,
  const std::function<exprt(const exprt &)> &truthy,
  const nlohmann::json &element)
{
  exprt::operandst &operands = logical_expr.operands();
  const auto takes_dict = [this](const exprt &e) {
    return is_dict(e.type()) || is_optional_dict(e.type());
  };
  const auto same_type = [&](const exprt &e) {
    return e.type() == operands.back().type();
  };
  // `d or {}`: an Optional[dict] that `or` yields is not None.
  const bool all_dicts =
    std::all_of(operands.begin(), operands.end(), takes_dict);
  if (
    std::none_of(operands.begin(), operands.end(), takes_dict) ||
    (all_dicts && logical_expr.is_or() && is_dict(operands.back().type())) ||
    std::all_of(operands.begin(), operands.end(), same_type))
    return;
  if (!tested_boolops_.count(&element))
    throw std::runtime_error(
      "an and/or whose value is a dict or another type is not supported");
  for (exprt &operand : operands)
  {
    operand = truthy(operand);
    if (!has_bool_type(operand))
      operand = typecast_exprt(operand, bool_type());
  }
  contains_non_boolean = false;
}

/// The value of an operand that is not None.
exprt python_converter::value_held(
  const exprt &value,
  const nlohmann::json &element)
{
  const typet pointee = nullable_dict_pointee(value.type());
  return pointee.id().empty() ? unwrap_optional_if_needed(value, element)
                              : python_expr::build_dereference(value, pointee);
}

// A truthy operand of `or` is not None, so an Optional scalar one that `or`
// can yield gives its value: type it so, and an Optional[dict] next to a dict.
exprt python_converter::or_yielded_types(const exprt &logical_expr) const
{
  exprt typed = logical_expr;
  exprt::operandst &ops = typed.operands();
  for (std::size_t i = 0; typed.is_or() && i + 1 < ops.size(); ++i)
  {
    if (is_optional_dict(ops[i].type()) && is_dict(ops.back().type()))
      ops[i] = ops.back();
    if (!type_utils::is_optional_struct(ops[i].type()))
      continue;
    const typet &value =
      to_struct_type(ops[i].type()).get_component("value").type();
    if (type_utils::is_optional_scalar(value))
      ops[i] = gen_zero(value);
  }
  return typed;
}

exprt python_converter::get_logical_operator_expr(const nlohmann::json &element)
{
  // `and`/`or` short-circuit: a later operand may not execute. get_named_expr
  // emits a walrus binding unconditionally, so a walrus inside any operand
  // would bind even when Python would skip it. Refuse with a clean diagnostic
  // rather than return an unsound verdict.
  reject_walrus_in_boolop(element);

  std::string op(element["op"]["_type"].get<std::string>());
  exprt logical_expr(
    python_frontend::map_operator(op, bool_type()), bool_type());
  bool contains_non_boolean = false;
  auto get_truthy_condition = [&](const exprt &value_expr) -> exprt {
    if (is_list_value(value_expr.type()))
      return list_truthiness(value_expr, get_location_from_decl(element));

    return boolop_string_truthiness(
      value_expr, get_location_from_decl(element));
  };

  std::vector<code_blockt> operand_effects;
  const exprt raised = convert_boolop_operands(
    element, logical_expr, operand_effects, contains_non_boolean);
  if (raised.is_not_nil())
    return raised;

  // A BoolOp must have at least two values, but AST rewrites (e.g. lowering
  // `x == []` to `len(x) == 0`) can produce a degenerate one-value node. A
  // single-operand `and`/`or` is malformed IR: the C adjuster reads op1() and
  // runs off the end of the operands vector. Collapse to the lone operand,
  // which is the correct result for a one-value boolean operation.
  if (logical_expr.operands().size() == 1)
    return logical_expr.operands().front();

  exprt lowered = lower_short_circuit_boolop(
    logical_expr, operand_effects, get_truthy_condition, element);
  if (lowered.is_not_nil())
    return lowered;

  // V.3: build the boolean `and`/`or` as the left-nested IREP2 and2t/or2t
  // chain that migrate splices the legacy n-ary node into (cf.
  // handle_chained_comparisons_logic), then back-migrate once. goto_convert's
  // mandatory IREP2 body round-trip normalises both forms identically, so
  // this is byte-identical. Operands are >= 2 here (the size()==1 degenerate
  // case returned above), so the loop always yields a binary node.
  auto build_boolean_chain = [](const exprt &e) -> exprt {
    expr2tc acc;
    migrate_expr(e.operands().front(), acc);
    for (std::size_t i = 1; i < e.operands().size(); ++i)
    {
      expr2tc op2;
      migrate_expr(e.operands()[i], op2);
      if (e.is_and())
        acc = and2tc(acc, op2);
      else
        acc = or2tc(acc, op2);
    }
    return migrate_expr_back(acc);
  };

  take_dict_operand_truth(
    logical_expr, contains_non_boolean, get_truthy_condition, element);

  // Shockingly enough, a BoolOp may not return a boolean.
  if (contains_non_boolean)
  {
    type_none_operands_as_list(logical_expr);
    const exprt yielded = or_yielded_types(logical_expr);
    typet t = extract_type_from_boolean_op(yielded).type();
    // Are we dealing with an actual bool expression?
    if (is_bool_type(scalar_probe_type(t)))
      return build_boolean_chain(logical_expr);
    refuse_bool_with_list_operand(logical_expr);
    if (boolop_takes_tagged_value(logical_expr, t, element))
      return build_tagged_boolop(
        logical_expr, get_truthy_condition, get_location_from_decl(element));
    refuse_lossy_any_boolop_operand(logical_expr, t, element);
    refuse_lossy_instance_boolop_operand(logical_expr, t, element);
    // Result expression starts from last operand as default else branch.
    const type2tc t2 = migrate_type(t);
    exprt result_expr = logical_expr.operands().back();
    for (int i = logical_expr.operands().size() - 2; i >= 0; i--)
    {
      code_blockt binding;
      const exprt bound =
        bind_boolop_operand(logical_expr.operands()[i], element, binding);
      exprt current_cond = get_truthy_condition(bound);
      const exprt current = yielded.operands()[i].type() == bound.type()
                              ? bound
                              : value_held(bound, element);
      // V.3: build the short-circuit select in IREP2 when both branches
      // share the result type-id. A mixed-type BoolOp keeps the result type
      // as any_type() while the operands stay concrete (extract_type_from_
      // boolean_op's "fall back to Any" path); if2t asserts type-id equality,
      // so those reconcile post-conversion via the legacy adjuster as before.
      expr2tc cond2;
      expr2tc current2;
      expr2tc result2;
      migrate_expr(current_cond, cond2);
      migrate_expr(current, current2);
      migrate_expr(result_expr, result2);
      if (
        current2->type->type_id == t2->type_id &&
        result2->type->type_id == t2->type_id)
      {
        // and: cond ? result : current  /  or: cond ? current : result
        result_expr = migrate_expr_back(
          logical_expr.is_and() ? if2tc(t2, cond2, result2, current2)
                                : if2tc(t2, cond2, current2, result2));
      }
      else
      {
        exprt if_expr("if", t);
        if (logical_expr.is_and())
          if_expr.copy_to_operands(current_cond, result_expr, current);
        else
          if_expr.copy_to_operands(current_cond, current, result_expr);
        result_expr = if_expr;
      }
      result_expr = with_binding(binding, result_expr);
    }
    return result_expr;
  }
  return build_boolean_chain(logical_expr);
}

// An unmodelled call stands for a nondet of no type. In arithmetic with a
// number it is an unknown number of that type; left untyped, it builds an
// arithmetic expression whose operand widths IREP2 cannot check.
static void
type_untyped_nondet_operand(const std::string &op, exprt &lhs, exprt &rhs)
{
  auto untyped_nondet = [](const exprt &e) {
    return e.type().is_empty() && e.statement() == "nondet";
  };
  if (type_utils::is_relational_op(op))
    return;
  if (untyped_nondet(lhs) && is_number(rhs.type()))
    lhs.type() = rhs.type();
  else if (untyped_nondet(rhs) && is_number(lhs.type()))
    rhs.type() = lhs.type();
}

static bool is_erased_operand(const exprt &e)
{
  return is_void_pointer(e.type()) || type_handler::is_list_type(e.type());
}

// Whether two objects at different addresses are equal is \p unknown, but an
// object equals itself.
static exprt compare_by_identity(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const exprt &unknown)
{
  if (op != "Eq" && op != "NotEq")
    return unknown;
  const exprt equal = or_exprt(
    equality_exprt(
      typecast_exprt(lhs, any_type()), typecast_exprt(rhs, any_type())),
    unknown);
  return op == "Eq" ? equal : not_exprt(equal);
}

// `x == b"ab"` with x a bytes parameter, which decays to a pointer to its
// elements: equal when the object x points into holds as many elements as the
// literal and each is equal (#13015). Nil for any other pair of operands.
static exprt compare_bytes_pointer_with_array(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const contextt &symbols)
{
  const exprt &ptr = lhs.type().is_pointer() ? lhs : rhs;
  const exprt &arr = lhs.type().is_pointer() ? rhs : lhs;
  const symbolt *size_fn = symbols.find_symbol("c:@F@__ESBMC_get_object_size");
  if (
    (op != "Eq" && op != "NotEq") || !size_fn ||
    !type_utils::is_bytes_value(ptr.type()) ||
    !type_utils::is_bytes_array(arr.type()) ||
    !to_array_type(arr.type()).size().is_constant())
    return nil_exprt();
  const exprt &size = to_array_type(arr.type()).size();
  const long long count =
    binary2integer(to_constant_expr(size).value().c_str(), false).to_int64();
  // The bound of the element-wise comparison of two bytes arrays.
  if (count > 4096)
    return nil_exprt();

  side_effect_expr_function_callt length;
  length.function() = symbol_expr(*size_fn);
  length.arguments().push_back(
    typecast_exprt(ptr, pointer_typet(empty_typet())));
  length.type() = size_type();
  exprt elements = true_exprt();
  for (long long i = 0; i < count; ++i)
  {
    const exprt idx = from_integer(i, index_type());
    elements = and_exprt(
      elements,
      equality_exprt(
        index_exprt(ptr, idx, long_long_int_type()),
        index_exprt(arr, idx, long_long_int_type())));
  }
  // The element reads run only once the lengths agree.
  const exprt equal = if_exprt(
    equality_exprt(length, typecast_exprt(size, size_type())),
    elements,
    false_exprt());
  return op == "Eq" ? equal : not_exprt(equal);
}

// Sound over-approximation for a relational comparison that cannot be lowered
// to a typed binop. Returns nil when the comparison lowers normally.
static exprt relational_nondet_fallback(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const locationt &loc,
  const contextt &symbols)
{
  auto nondet_comparison = [&loc](const char *reason) {
    log_debug(
      "python-binop",
      "{} at {}:{} -- falling back to nondet bool",
      reason,
      loc.is_nil() ? std::string("<unknown>") : loc.get_file().as_string(),
      loc.is_nil() ? std::string("?") : loc.get_line().as_string());
    side_effect_expr_nondett nondet(bool_type());
    nondet.location() = loc;
    return nondet;
  };

  auto unresolved = [](const exprt &e) {
    return e.type().is_empty() || e.type().is_nil();
  };
  // An operand whose type is unresolvable (e.g. the result of calling a
  // generator function). Aborting here loses an entire verification run for
  // what is often a frontend type-inference gap, not a real soundness issue.
  // See #4807.
  if (unresolved(lhs) || unresolved(rhs))
    return nondet_comparison(
      "unsupported comparison with unresolved operand type");

  // Both operands carry the Any representation (void*), so nothing here knows
  // whether they box numbers, strings or object references. Ordering them as
  // pointers asserts SAME-OBJECT on two boxed values and compares offsets
  // rather than the values (GitHub #7254); ordering them as integers would
  // silently truncate a boxed float. Equality is excluded: it compares the
  // handles, which is already correct for boxed values.
  if (
    type_utils::is_ordered_comparison(op) && is_void_pointer(lhs.type()) &&
    is_void_pointer(rhs.type()))
    return nondet_comparison("ordered comparison between type-erased values");

  // `xs or 'a'` holds a list or a str as a void*. Compared with a list, only
  // the addresses would be: two equal lists would differ.
  if (
    lhs.type() != rhs.type() && is_erased_operand(lhs) &&
    is_erased_operand(rhs))
    return compare_by_identity(
      op,
      lhs,
      rhs,
      nondet_comparison("comparison of a type-erased value with a list"));

  // One side is a pointer-backed value (e.g. a list/dict variable reassigned
  // across incompatible types in the same scope) and the other is not. A
  // bytes parameter and a bytes literal compare by their elements.
  if (lhs.type().is_pointer() != rhs.type().is_pointer())
  {
    const exprt bytes = compare_bytes_pointer_with_array(op, lhs, rhs, symbols);
    return bytes.is_nil() ? nondet_comparison(
                              "unsupported comparison between "
                              "pointer-backed and non-pointer "
                              "values")
                          : bytes;
  }

  return nil_exprt();
}

// Attach source location from symbol table if expr is a symbol
static void attach_symbol_location(exprt &expr, contextt &symbol_table)
{
  if (!expr.is_symbol())
    return;

  const irep_idt &id = expr.identifier();
  symbolt *sym = symbol_table.find_symbol(id);
  if (sym != nullptr)
    expr.location() = sym->location;
}

std::string python_converter::get_python_type_category(const typet &t) const
{
  // Unannotated any_type (void*) — caller keeps the existing coercion path.
  if (is_void_pointer(t))
    return "";

  // Python has no `char`: single-character results from `chr()` and string
  // indexing are 1-char strings. ESBMC models them as 8-bit integers tagged
  // with `#cpp_type==char` (set explicitly in type_handler::get_typet for
  // `chr()` and in python_list::index for string subscript). A bare width-8
  // int *without* the marker is something else (e.g. `dtype=np.int8`,
  // 8-bit user int annotation) and must remain in the numeric tower —
  // misclassifying it as "string" turns `np.add(127, 1, dtype=np.int8) ==
  // -128` into a spurious cross-type fold to False.
  if (type_utils::is_string_type(t) || type_utils::is_char_type(t))
    return "string";

  // Python's numeric tower coerces within itself; complex is checked first
  // because it is a struct and would otherwise fall through to class_inst.
  const type2tc probe = python_expr::scalar_probe_type(t);
  if (
    is_complex_type(t) || is_bool_type(probe) || is_floatbv_type(probe) ||
    is_signedbv_type(probe) || is_unsignedbv_type(probe))
    return "numeric";

  // Any remaining non-string array (e.g. bytes literal `b'A'`).
  if (t.is_array())
    return "bytes";

  if (type_handler::is_list_type(t))
    return "list";

  if (dict_handler_->is_dict_type(t))
    return "dict";

  if (tuple_handler_->is_tuple_type(t))
    return "tuple";

  // User-defined class instances are deliberately reported as unknown so the
  // caller falls through to `dispatch_dunder_operator`, which honours a
  // user-defined `__eq__`. A cross-type fold here would silently bypass it.
  return "";
}

exprt handle_float_vs_string(exprt &bin_expr, const std::string &op)
{
  if (op == "Eq")
  {
    // float == str → False (no exception)
    bin_expr.make_false();
  }
  else if (op == "NotEq")
  {
    // float != str → True (no exception)
    bin_expr.make_true();
  }
  else if (type_utils::is_ordered_comparison(op))
  {
    // Python-style error: float < str → TypeError
    std::string lower_op = op;
    std::transform(
      lower_op.begin(), lower_op.end(), lower_op.begin(), [](unsigned char c) {
        return std::tolower(c);
      });

    const auto &loc = bin_expr.location();
    const auto &op_map = python_frontend::operator_map();
    const auto it = op_map.find(lower_op);
    assert(it != op_map.end());

    std::ostringstream error;
    error << "'" << it->second
          << "' not supported between instances of 'float' and 'str'";

    if (loc.is_not_nil())
      error << " at " << loc.get_file() << ":" << loc.get_line();
    else
      error << " at <unknown location>";

    throw std::runtime_error(error.str());
  }

  return bin_expr;
}

void python_converter::convert_function_call_to_side_effect(exprt &expr)
{
  if (!expr.is_function_call())
    return;
  side_effect_expr_function_callt side_effect;
  code_function_callt &code = static_cast<code_function_callt &>(expr);
  side_effect.function() = code.function();
  side_effect.location() = code.location();
  side_effect.type() = code.type();
  side_effect.arguments() = code.arguments();
  expr = std::move(side_effect);
}

void python_converter::convert_function_calls_to_side_effects(
  exprt &lhs,
  exprt &rhs)
{
  convert_function_call_to_side_effect(lhs);
  convert_function_call_to_side_effect(rhs);
}

/// Handle chained comparisons
exprt python_converter::handle_chained_comparisons_logic(
  const nlohmann::json &element,
  exprt &bin_expr,
  exprt reuse)
{
  // Collect the per-pair comparisons (bin_expr is the first), then fold the
  // conjunction in IREP2 and back-migrate once. V.3: the legacy n-ary "and"
  // is spliced by migrate into exactly this left-nested and2t chain (and the
  // mandatory --irep2-bodies round-trip normalises both forms identically),
  // so building it directly is behaviour-preserving. The callers guarantee
  // comparators.size() > 1, so there are always at least two conjuncts.
  std::vector<exprt> conjuncts;
  conjuncts.push_back(bin_expr); // bin_expr compares left and comparators[0]

  // Each later comparison runs only if the earlier ones held.
  const bool old_in_lazy_operand = in_lazy_operand_;
  const bool old_own_block = in_operand_effects_block_;
  in_lazy_operand_ = true;
  in_operand_effects_block_ = false;
  for (size_t i = 0; i + 1 < element["comparators"].size(); ++i)
  {
    std::string op(element["ops"][i + 1]["_type"].get<std::string>());
    auto [op1, op2] =
      chained_pair_operands(element, i, conjuncts.front(), reuse);

    std::string op1_type = type_handler_.type_to_string(op1.type());
    std::string op2_type = type_handler_.type_to_string(op2.type());

    if (op1_type == "str" && op2_type == "str")
    {
      exprt string_expr = handle_string_comparison(op, op1, op2, element);
      if (string_expr.is_nil())
      {
        exprt expr(python_frontend::map_operator(op, bool_type()), bool_type());
        expr.copy_to_operands(op1, op2);
        conjuncts.push_back(expr);
      }
      else
      {
        conjuncts.push_back(string_expr);
      }
    }
    else
    {
      // Reconcile a pointer operand against an integer one before building the
      // comparison, mirroring the first comparison (bin_expr). An unannotated
      // param is typed as a pointer but holds an integer value round-tripped as
      // (int*)n; building `ptr <= int` raw here aborts in the SMT backend
      // (convert_ptr_cmp). Cast the pointer to the integer operand's type,
      // exactly as the reconciled first comparison does for an integer bound
      // (get_binary_operator_expr, "cast void* to integer"). Restricted to
      // integers: a float bound is reconciled differently there (the float is
      // bitcast to the pointer type), so folding it in here would make the two
      // conjuncts of `a <= x <= b` reconstruct x inconsistently. A
      // float-bounded chained comparison over an unannotated param stays a
      // pre-existing crash, unchanged by this patch.
      auto is_integer = [](const typet &t) {
        return is_bv_type(scalar_probe_type(t));
      };
      if (op1.type().is_pointer() && is_integer(op2.type()))
        op1 = typecast_exprt(op1, op2.type());
      else if (op2.type().is_pointer() && is_integer(op1.type()))
        op2 = typecast_exprt(op2, op1.type());
      if (const expr2tc exact = exact_int_float_relation(op, op1, op2); exact)
      {
        conjuncts.push_back(migrate_expr_back(exact));
        continue;
      }
      exprt unread = nil_exprt();
      if (
        exprt bound = bound_int_float_relation(op, op1, op2, element, unread);
        bound.is_not_nil())
      {
        conjuncts.push_back(bound);
        continue;
      }
      exprt logical_expr(
        python_frontend::map_operator(op, bool_type()), bool_type());
      logical_expr.copy_to_operands(op1, op2);
      conjuncts.push_back(logical_expr);
    }
  }
  in_lazy_operand_ = old_in_lazy_operand;
  in_operand_effects_block_ = old_own_block;

  expr2tc acc;
  migrate_expr(conjuncts.front(), acc);
  for (size_t i = 1; i < conjuncts.size(); ++i)
  {
    expr2tc c2;
    migrate_expr(conjuncts[i], c2);
    acc = and2tc(acc, c2);
  }
  return migrate_expr_back(acc);
}

static bool has_call_in_expression(const nlohmann::json &comparator);

[[noreturn]] static void refuse_chained_compare_call()
{
  throw std::runtime_error(
    "TypeError: a call inside a term of a chained comparison where nothing "
    "can be bound first, such as a loop condition, is not supported");
}

std::pair<exprt, exprt> python_converter::chained_pair_operands(
  const nlohmann::json &element,
  size_t i,
  exprt &first_pair,
  exprt &reuse)
{
  // A comparator is read by two adjacent pairs but evaluated once in Python.
  const nlohmann::json &comparators = element["comparators"];
  exprt op1 = reuse;
  if (op1.is_nil())
  {
    const size_t planted = current_block ? current_block->operands().size() : 0;
    op1 = get_expr(comparators[i]);
    convert_function_call_to_side_effect(op1);
    const bool runs_again =
      has_side_effect(op1) ||
      (current_block && current_block->operands().size() != planted);
    // first_pair already evaluates comparators[0]; bind it there.
    exprt *first = i == 0 ? find_normalised_subexpr(first_pair, op1) : nullptr;
    exprt bound =
      first ? bind_chained_comparator(op1, element, reuse) : nil_exprt();
    if (bound.is_not_nil())
    {
      *first = std::move(bound);
      op1 = reuse;
    }
    else if (
      runs_again && !in_rhs_type_probe_ &&
      has_call_in_expression(comparators[i]) && calls_user_code(comparators[i]))
      refuse_chained_compare_call();
  }

  exprt op2 = get_expr(comparators[i + 1]);
  convert_function_call_to_side_effect(op2);
  reuse = nil_exprt();
  if (i + 2 < comparators.size())
  {
    exprt bound = bind_chained_comparator(op2, element, reuse);
    if (bound.is_not_nil())
      op2 = std::move(bound);
  }
  return {op1, op2};
}

exprt python_converter::bound_int_float_relation(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &element,
  exprt &rhs_reuse)
{
  if (!int_float_pair(lhs, rhs, true))
    return nil_exprt();
  exprt lhs_reuse = nil_exprt();
  const exprt bound_lhs = bind_chained_comparator(lhs, element, lhs_reuse);
  const exprt bound_rhs = bind_chained_comparator(rhs, element, rhs_reuse);
  const expr2tc exact = exact_int_float_relation(
    op,
    lhs_reuse.is_nil() ? lhs : lhs_reuse,
    rhs_reuse.is_nil() ? rhs : rhs_reuse);
  if (!exact)
  {
    rhs_reuse = nil_exprt();
    return nil_exprt();
  }

  code_blockt block;
  for (const exprt &bound : {bound_lhs, bound_rhs})
    if (bound.is_not_nil())
      block.copy_to_operands(code_expressiont(bound));
  block.copy_to_operands(code_expressiont(migrate_expr_back(exact)));
  side_effect_exprt relation("statement_expression", bool_type());
  relation.copy_to_operands(block);
  relation.location() = get_location_from_decl(element);
  return relation;
}

exprt python_converter::bind_chained_comparator(
  const exprt &operand,
  const nlohmann::json &element,
  exprt &reuse)
{
  if (
    !current_block || !safe_to_emit_side_effecting_statement() ||
    operand.type().is_array() || !has_side_effect(operand))
    return nil_exprt();

  const locationt loc = get_location_from_decl(element);
  symbolt &tmp =
    create_tmp_symbol(element, "$cmp_operand$", operand.type(), exprt());
  code_declt decl(symbol_expr(tmp));
  decl.location() = loc;
  add_instruction(decl);

  code_assignt assign(symbol_expr(tmp), operand);
  assign.location() = loc;
  code_blockt block;
  block.copy_to_operands(assign, code_expressiont(symbol_expr(tmp)));
  side_effect_exprt bound("statement_expression", operand.type());
  bound.copy_to_operands(block);
  bound.location() = loc;
  reuse = symbol_expr(tmp);
  return bound;
}

exprt python_converter::bind_operand_read_twice(
  const exprt &operand,
  const nlohmann::json &element,
  exprt &reread)
{
  reread = operand;
  if (!has_side_effect(operand))
    return operand;
  return bind_chained_comparator(operand, element, reread);
}

/// The `range(...)` call a membership test of x can evaluate arithmetically:
/// x an integer variable or constant, at most three positional arguments,
/// and no call in them (they are converted again). Null otherwise.
static const nlohmann::json *
arithmetic_range_operand(const exprt &x, const nlohmann::json &element)
{
  if (
    element.value("_type", "") != "Compare" ||
    element["comparators"].size() != 1 || !(x.is_symbol() || x.is_constant()))
    return nullptr;
  const type2tc probe = python_expr::scalar_probe_type(x.type());
  if (!is_signedbv_type(probe) && !is_unsignedbv_type(probe))
    return nullptr;
  const nlohmann::json &call = element["comparators"][0];
  if (
    call.value("_type", "") != "Call" ||
    call["func"].value("id", "") != "range" || !call["keywords"].empty() ||
    call["args"].empty() || call["args"].size() > 3 ||
    json_utils::ast_contains_call(call["args"]))
    return nullptr;
  return &call;
}

/// `x in range(...)` as arithmetic, so the range's elements need not exist
/// (#8199). Nil unless arithmetic_range_operand accepts the call and any step
/// is a non-zero integer constant.
exprt python_converter::range_membership(
  const exprt &x,
  const nlohmann::json &element)
{
  const nlohmann::json *call = arithmetic_range_operand(x, element);
  if (!call)
    return nil_exprt();

  const nlohmann::json &args = (*call)["args"];
  const typet &t = x.type();
  const std::optional<long long> step =
    args.size() == 3 ? python_frontend::literal_int_value(args[2]) : 1;
  if (!step || *step == 0)
    return nil_exprt();

  const exprt start =
    args.size() == 1 ? gen_zero(t) : typecast_exprt(get_expr(args[0]), t);
  const exprt stop =
    typecast_exprt(get_expr(args[args.size() == 1 ? 0 : 1]), t);
  exprt in_bounds = *step > 0 ? and_exprt(
                                  binary_relation_exprt(start, "<=", x),
                                  binary_relation_exprt(x, "<", stop))
                              : and_exprt(
                                  binary_relation_exprt(stop, "<", x),
                                  binary_relation_exprt(x, "<=", start));
  if (*step == 1 || *step == -1)
    return in_bounds;
  const exprt rem = python_expr::build_mod(
    python_expr::build_sub(x, start, t), from_integer(*step, t), t);
  return and_exprt(in_bounds, python_expr::build_equal(rem, gen_zero(t)));
}

exprt python_converter::list_or_range_contains(
  exprt &lhs,
  exprt &rhs,
  const nlohmann::json &element)
{
  if (type_utils::is_optional_struct(lhs.type()))
    lhs = materialize_optional(lhs, element);
  exprt in_range =
    range_membership(unwrap_optional_if_needed(lhs, element), element);
  if (in_range.is_not_nil())
    return in_range;
  if (rhs.is_function_call())
  {
    // The item is evaluated before the list.
    convert_function_call_to_side_effect(lhs);
    lhs = hoist_side_effecting_operand(lhs, element, "$in_item$");
    rhs = hold_list_call(rhs, element);
  }
  if (may_hold_none(lhs))
    return nullable_item_in_list(lhs, rhs, element);
  return python_list(*this, element).contains(lhs, rhs);
}

/// A pointer is null for None, and a parameter such as `x: int = None` keeps
/// its annotated type.
bool python_converter::may_hold_none(const exprt &value) const
{
  const typet &type = value.type();
  if (type.is_pointer())
    return !type_utils::is_none_type(type) && !value.is_address_of();
  if (type_utils::is_optional_struct(type))
    return true;
  const symbolt *symbol =
    value.is_symbol() ? symbol_table_.find_symbol(value.identifier()) : nullptr;
  return symbol && symbol->is_parameter && is_number(type);
}

/// `item in list` when item may be None: only a None element equals None, and
/// the list model compares any other value by its content.
exprt python_converter::nullable_item_in_list(
  const exprt &lhs,
  const exprt &list,
  const nlohmann::json &element)
{
  const locationt location = get_location_from_decl(element);
  const auto store = [&](const exprt &value, const char *name) {
    symbolt &symbol = create_tmp_symbol(element, name, value.type(), value);
    code_declt decl(symbol_expr(symbol));
    decl.copy_to_operands(value);
    decl.location() = location;
    add_instruction(decl);
    return symbol_expr(symbol);
  };

  const exprt none = gen_zero(none_type());
  exprt item = lhs;
  convert_function_call_to_side_effect(item);
  item = hoist_side_effecting_operand(item, element, "$in_item$");
  python_list items(*this, element);
  // __ESBMC_list_contains_opt_str tells a None from a str itself.
  if (items.compares_optional_str(item, list))
    return items.contains(item, list);
  const exprt is_none =
    store(handle_none_comparison("Is", item, none), "$is_none$");
  item = unwrap_optional_if_needed(item, element);

  // The model measures a string item, which a null pointer has not.
  const typet &type = item.type();
  if (
    type.is_pointer() &&
    (type_utils::is_string_type(type) || is_void_pointer(type)))
  {
    const exprt nul = store(gen_zero(char_type()), "$nul$");
    item = if_exprt(is_none, typecast_exprt(address_of_exprt(nul), type), item);
  }

  const exprt found = items.contains(item, list);
  // A null list holds nothing, so the search for None ends at once.
  const exprt nones = if_exprt(is_none, list, gen_zero(list.type()));
  return if_exprt(is_none, items.contains(none, nones), found);
}

/// The dict an Optional[dict] pointer refers to (NULL for None), or an empty
/// type when @p t is no such pointer.
typet python_converter::nullable_dict_pointee(const typet &t) const
{
  if (!t.is_pointer())
    return typet();
  const typet pointee =
    t.subtype().id() == "symbol" ? ns.follow(t.subtype()) : t.subtype();
  return dict_handler_->is_dict_type(pointee) ? pointee : typet();
}

bool python_converter::is_dict(const typet &t) const
{
  return dict_handler_->is_dict_type(ns.follow(t));
}

/// Whether \p symbol, which may be null, is a dict or a pointer to one.
bool python_converter::holds_dict(const symbolt *symbol) const
{
  return symbol && (is_dict(symbol->get_type()) ||
                    !nullable_dict_pointee(symbol->get_type()).id().empty());
}

/// Whether \p t is an Optional[dict]: a pointer to a dict, or an Optional
/// struct that holds one.
bool python_converter::is_optional_dict(const typet &t) const
{
  return !nullable_dict_pointee(t).id().empty() ||
         (!is_dict(t) && dict_handler_->holds_dict_lists(t));
}

bool python_converter::keeps_pointer_type_on_none(const typet &t)
{
  return is_user_class_pointer(t) || !nullable_dict_pointee(t).id().empty() ||
         type_utils::is_optional_str_pointer(t);
}

/// True when the container of membership test @p element is a variable or
/// attribute, the only list operand that can hold None.
static bool container_is_name(const nlohmann::json &element)
{
  if (element.value("_type", "") != "Compare")
    return false;
  const std::string type = element["comparators"][0].value("_type", "");
  return type == "Name" || type == "Attribute";
}

/// A list, a str, or an Optional[dict] pointer, is NULL for None: membership
/// on it raises CPython's TypeError, and otherwise tests the container itself.
void python_converter::guard_none_container(
  exprt &rhs,
  typet &rhs_type,
  const nlohmann::json &element)
{
  const typet dict_type = nullable_dict_pointee(rhs_type);
  const typet &t = rhs.type();
  const bool nullable_name =
    (type_handler::is_list_type(t) || type_utils::is_none_type(t) ||
     (t.is_pointer() && type_utils::is_string_type(t))) &&
    container_is_name(element);
  if (dict_type.id().empty() && !nullable_name)
    return;

  if (can_emit_runtime_guard())
  {
    rhs = hoist_side_effecting_operand(rhs, element, "$in_rhs$");
    emit_guarded_raise(
      python_expr::build_equal(rhs, gen_zero(rhs.type())),
      "TypeError",
      "argument of type 'NoneType' is not iterable",
      get_location_from_decl(element));
  }
  if (dict_type.id().empty())
    return;
  rhs = python_expr::build_dereference(rhs, dict_type);
  rhs_type = dict_type;
}

/// A None-typed container is folded before membership is lowered, so its
/// TypeError guard is planted here.
void python_converter::guard_none_typed_container(
  const std::string &op,
  exprt &rhs,
  const nlohmann::json &element)
{
  if ((op != "In" && op != "NotIn") || !type_utils::is_none_type(rhs.type()))
    return;
  typet rhs_type = rhs.type();
  guard_none_container(rhs, rhs_type, element);
}

exprt python_converter::handle_membership_operator(
  exprt &lhs,
  exprt &rhs,
  const nlohmann::json &element,
  bool invert)
{
  // Check if rhs is a dictionary (struct type with dict tag)
  typet rhs_resolved_type = rhs.type();
  if (rhs.is_symbol())
  {
    const symbolt *sym = symbol_table_.find_symbol(rhs.identifier());
    if (sym)
      rhs_resolved_type = sym->get_type();
  }

  if (rhs_resolved_type.id() == "symbol")
    rhs_resolved_type = ns.follow(rhs_resolved_type);

  guard_none_container(rhs, rhs_resolved_type, element);

  if (rhs_resolved_type.is_struct())
  {
    const struct_typet &struct_type = to_struct_type(rhs_resolved_type);
    const irep_idt kind = python_aggregate_kind(struct_type);

    // A function-returned aggregate arrives as a raw code_function_callt (or a
    // side-effect), not an addressable value. Both the dict and tuple handlers
    // build member accesses over it (`.keys`, `.element_i`) and migrate them to
    // IREP2, which trips the member2t struct assertion (#5893). Materialise it
    // into a temporary struct lvalue first, exactly as the unpacking/subscript
    // paths do. prepare_rhs_for_unpacking is type-agnostic — it materialises a
    // side-effect into a temp of rhs.type() — so it serves both branches.
    if ((rhs.is_function_call() || rhs.id() == "sideeffect") && current_block)
      rhs =
        tuple_handler_->prepare_rhs_for_unpacking(element, rhs, *current_block);

    // Recognise a dict by its struct tag as well as its aggregate-kind marker.
    // The kind irep can be dropped while a dict value flows through type
    // inference (e.g. a dict comprehension result), but the `__python_dict__`
    // tag is preserved — and subscript/len already key off the tag — so without
    // this `x in {…comprehension…}` wrongly hit the unsupported-operand throw.
    if (kind == "dict" || dict_handler_->is_dict_type(rhs_resolved_type))
    {
      raise_if_unhashable(element.value("left", nlohmann::json::object()));
      return dict_handler_->handle_dict_membership(lhs, rhs, invert);
    }

    if (kind == "tuple")
    {
      // `x in (a, b, c)` is element-wise equality, with string elements
      // compared by content. handle_tuple_membership builds the OR chain.
      return tuple_handler_->handle_tuple_membership(lhs, rhs, invert, element);
    }
  }

  // A user class defining __contains__: `x in obj` dispatches to
  // obj.__contains__(x). Under the object model an instance is a Class*
  // pointer, so check the pointee struct as well as a by-value struct.
  // Without this a class instance falls through to the string-membership path
  // below (a pointer) and yields a wrong result.
  if (
    is_user_class_pointer(rhs_resolved_type) ||
    is_user_class_struct_type(rhs_resolved_type))
  {
    typet struct_t = rhs_resolved_type.is_pointer()
                       ? rhs_resolved_type.subtype()
                       : rhs_resolved_type;
    // is_user_class_* accepts an as-yet-unbuilt tag-<Class> symbol (and even an
    // imported-module class), so resolve the struct non-fatally rather than via
    // the asserting ns.follow. If the struct is not registered in this TU, fall
    // through to the native list/string paths below instead of aborting.
    if (struct_t.id() == "symbol")
    {
      const symbolt *s =
        symbol_table_.find_symbol(to_symbol_type(struct_t).get_identifier());
      if (s && is_struct_type(migrate_symbol_type(*s)))
        struct_t = s->get_type();
    }
    symbolt *method =
      struct_t.is_struct()
        ? find_dunder_method(class_name_of(struct_t), "__contains__")
        : nullptr;
    if (method)
    {
      const code_typet &method_type = to_code_type(method->get_type());
      // A migrated instance is already a Class* self argument (pass it
      // through); a by-value struct operand needs its address taken.
      exprt self_arg = rhs.type().is_pointer() ? rhs : gen_address_of(rhs);
      exprt call = python_expr::build_call_expr(
        *method, method_type.return_type(), {self_arg, lhs});
      call.location() = get_location_from_decl(element);
      if (!invert)
        return call;
      return python_expr::build_not(call);
    }
  }

  // Handle set/list membership:
  // "item" in [list/set] or "item" not in [list/set]
  if (type_handler::is_list_type(rhs.type()))
  {
    exprt contains_expr = list_or_range_contains(lhs, rhs, element);
    if (!invert)
      return contains_expr;
    return python_expr::build_not(contains_expr);
  }

  // Get string type identifiers
  std::string lhs_type = type_handler_.type_to_string(lhs.type());
  std::string rhs_type = type_handler_.type_to_string(rhs.type());

  // Handle string membership testing: "substr" in "string" or "substr" not in
  // "string"
  if (
    lhs.type().is_pointer() || rhs.type().is_pointer() ||
    lhs.type().is_array() || rhs.type().is_array() || lhs_type == "str" ||
    rhs_type == "str")
  {
    exprt membership_expr =
      string_handler_.handle_string_membership(lhs, rhs, element);
    if (!invert)
      return membership_expr;
    return python_expr::build_not(membership_expr);
  }

  throw std::runtime_error(
    std::string("Unsupported expression for '") + (invert ? "not in" : "in") +
    "' operation");
}

// Python raises a *catchable* ZeroDivisionError when the divisor of /, //, or
// % is zero (for both int and float operands, unlike C/IEEE). Model it as a
// guarded exception raise -- the same mechanism list indexing uses for
// IndexError -- so that `try: x / 0 except ZeroDivisionError: ...` is treated
// as SAFE while a bare division by zero propagates and fails. The built-in
// C-level div-by-zero assertion cannot express this: it fires regardless of
// the surrounding try/except, so caught divisions were wrongly reported.
//
// The guard is a statement planted into the enclosing block, so it is emitted
// only where the division is really code-generated in its execution context:
// not during the discarded type-probe pass over an assignment RHS, and not
// inside a clause, which is a specification rather than code. A lambda body
// is converted while the enclosing block is current, so its guard goes into a
// statement expression evaluated with the division (#8889).
//
// A negative shift count raises a catchable ValueError the same way.
static bool is_shift_op(const std::string &op)
{
  return op == "LShift" || op == "RShift";
}

// A NaN divisor is not zero either: CPython returns nan rather than raising.
static bool is_nonzero_constant(const exprt &e)
{
  expr2tc value;
  migrate_expr(e, value);
  simplify(value);
  if (is_constant_int2t(value))
    return !to_constant_int2t(value).value.is_zero();
  if (is_constant_floatbv2t(value))
    return !to_constant_floatbv2t(value).value.is_zero();
  if (is_constant_bool2t(value))
    return to_constant_bool2t(value).value;
  return false;
}

bool python_converter::needs_operand_guard(
  const std::string &op,
  const exprt &rhs) const
{
  const type2tc rhs_kind = scalar_probe_type(rhs.type());
  if (is_shift_op(op))
  {
    if (!is_signedbv_type(rhs_kind))
      return false;
  }
  else if (op == "Pow")
  {
    if (!is_signedbv_type(rhs_kind) && !is_floatbv_type(rhs_kind))
      return false;
    expr2tc exponent;
    migrate_expr(rhs, exponent);
    expr2tc negative = lessthan2tc(exponent, gen_zero(exponent->type));
    simplify(negative);
    if (is_false(negative))
      return false;
  }
  else if (op != "Div" && op != "FloorDiv" && op != "Mod")
    return false;
  else if (!type_utils::is_number_type(rhs_kind))
    return false;

  return !in_rhs_type_probe_ && !in_contract_clause_;
}

/// `is` between two tagged values holds when their payloads are one object.
/// A differing payload proves nothing, since CPython may share an int or str
/// between two objects, so that path reports an unsupported property, which
/// the SV-COMP wrapper reads as unknown. The assertion is neither an assume
/// nor a False answer.
exprt python_converter::tagged_identity_by_payload(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &element)
{
  if (!can_emit_runtime_guard())
    return nil_exprt();
  // Copies of a tag share its payload, so equal payloads are one object.
  // Values that are not equal are never one object. Equal values with
  // their own payloads may or may not be, as CPython may intern them.
  const typet payload = pointer_typet(empty_typet());
  const exprt same_payload = python_expr::build_equal(
    python_expr::build_member(lhs, "value", payload),
    python_expr::build_member(rhs, "value", payload));
  // A float tag has no comparison yet, so only equal payloads decide then.
  const exprt differ =
    dynamic_type_detail::float_tags_possible()
      ? exprt(false_exprt())
      : python_expr::build_not(
          dynamic_type_handler_.handle_comparison("Eq", lhs, rhs));
  code_assertt check(python_expr::build_or(same_payload, differ));
  check.location() = get_location_from_decl(element);
  check.location().user_provided(true);
  check.location().comment(
    "Unsupported: 'is' between two dynamically-typed values that are not "
    "known to be one object");
  current_block->copy_to_operands(check);
  return op == "Is" ? same_payload : python_expr::build_not(same_payload);
}

/// `is` between a tagged value and a name whose identity the tag cannot
/// affect. A tag holds only a number or a str, so it is never a class or a def,
/// and a name is identical to itself. Between two tags it follows the payload.
exprt python_converter::fold_tagged_identity(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &left,
  const nlohmann::json &right,
  const nlohmann::json &element)
{
  const bool lhs_tagged = type_handler_.is_tagged_scalar_type(lhs.type());
  const bool both_tagged =
    lhs_tagged && type_handler_.is_tagged_scalar_type(rhs.type());
  const bool same_name = left.value("_type", "") == "Name" &&
                         right.value("_type", "") == "Name" &&
                         left["id"] == right["id"];
  if (both_tagged && !same_name)
    return tagged_identity_by_payload(op, lhs, rhs, element);

  const nlohmann::json &other = lhs_tagged ? right : left;
  if (other.value("_type", "") != "Name")
    return nil_exprt();

  bool same = false;
  if (both_tagged)
    same = true;
  else
  {
    const std::string name = other["id"].get<std::string>();
    const bool holds_object =
      class_identity_operand(other, lhs_tagged ? rhs : lhs) ||
      (!json_utils::try_find_function((*ast_json)["body"], name).empty() &&
       count_bindings(*ast_json, name) == 1);
    if (!holds_object)
      return nil_exprt();
  }
  return migrate_expr_back(
    same == (op == "Is") ? gen_true_expr() : gen_false_expr());
}

using json_utils::is_none_literal;

/// Whether operand @p node, with None flag @p flag or nil, is None.
static exprt operand_is_none(const exprt &flag, const nlohmann::json &node)
{
  if (flag.is_not_nil())
    return flag;
  return is_none_literal(node) ? exprt(true_exprt()) : exprt(false_exprt());
}

/// `is`, `is not`, `==` or `!=` on a tagged attribute that holds None through
/// its None flag (#10350): None is identical and equal to None only. Nil when
/// neither operand has a flag; arithmetic and ordering raise TypeError on the
/// flag before this.
exprt python_converter::compare_none_flagged(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &left,
  const nlohmann::json &right)
{
  const exprt lhs_flag = none_flag_of_attribute(lhs);
  const exprt rhs_flag = none_flag_of_attribute(rhs);
  if (lhs_flag.is_nil() && rhs_flag.is_nil())
    return nil_exprt();
  const bool literal_none = is_none_literal(left) || is_none_literal(right);
  const bool identity = op == "Is" || op == "IsNot";
  if (identity && !literal_none)
    throw std::runtime_error(
      "an identity test of an attribute that may hold None against a value "
      "is not yet supported");
  const exprt lhs_none = operand_is_none(lhs_flag, left);
  const exprt rhs_none = operand_is_none(rhs_flag, right);
  // Two values that are not None compare as before.
  const exprt values =
    literal_none ? exprt(false_exprt())
                 : dynamic_type_handler_.handle_comparison("Eq", lhs, rhs);
  const exprt same = or_exprt(
    and_exprt(lhs_none, rhs_none),
    and_exprt(and_exprt(not_exprt(lhs_none), not_exprt(rhs_none)), values));
  return op == "Is" || op == "Eq" ? same : exprt(not_exprt(same));
}

/// `==` or `!=` with a tagged operand.
exprt python_converter::tagged_equality(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &left,
  const nlohmann::json &right)
{
  const exprt flagged = compare_none_flagged(op, lhs, rhs, left, right);
  return flagged.is_not_nil()
           ? flagged
           : dynamic_type_handler_.handle_comparison(op, lhs, rhs);
}

/// `is` or `is not` with a tagged operand that a None flag or the operands'
/// names decide, else nil.
exprt python_converter::tagged_identity(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &left,
  const nlohmann::json &right,
  const nlohmann::json &element)
{
  const exprt flagged = compare_none_flagged(op, lhs, rhs, left, right);
  return flagged.is_not_nil()
           ? flagged
           : fold_tagged_identity(op, lhs, rhs, left, right, element);
}

/// \p operand of a comparison or `+` with a tagged value, itself tagged when it
/// is a `char *` str: the literal helpers need a constant length, the two-tag
/// ones bound their loops (#10343). Other operands and operators are unchanged.
/// So is a str in a program that may hold a NUL, where the measured length
/// would be short. Except for `==` and `!=`, a \p tagged that holds no str
/// raises TypeError.
exprt python_converter::tag_runtime_str(
  const std::string &op,
  const exprt &operand,
  const exprt &tagged,
  const nlohmann::json &element)
{
  if (
    !operand.type().is_pointer() ||
    !type_handler_.is_string_type(operand.type()) ||
    (op != "Add" && !type_utils::is_relational_op(op)) ||
    !can_emit_operand_statement() || may_hold_nul_str())
    return operand;
  const locationt location = get_location_from_decl(element);
  if (op != "Eq" && op != "NotEq")
    emit_guarded_raise(
      python_expr::build_not(type_handler_.tagged_scalar_type_matches(
        python_expr::build_member(tagged, "type_id", size_type()),
        pointer_typet(char_type()))),
      "TypeError",
      "unsupported operand type(s) for a str",
      location);
  return dynamic_type_handler_.build_tagged_value(
    operand, location, *current_block);
}

exprt python_converter::handle_tagged_scalar_binop(
  const std::string &op,
  const exprt &untagged_lhs,
  const exprt &untagged_rhs,
  const nlohmann::json &left,
  const nlohmann::json &right,
  const nlohmann::json &element)
{
  const exprt lhs = tag_runtime_str(op, untagged_lhs, untagged_rhs, element);
  const exprt rhs = tag_runtime_str(op, untagged_rhs, untagged_lhs, element);
  if (op == "Eq" || op == "NotEq")
    return tagged_equality(op, lhs, rhs, left, right);
  if (type_utils::is_ordered_comparison(op))
  {
    dynamic_type_handler_.guard_type_error(
      op, lhs, rhs, get_location_from_decl(element));
    return dynamic_type_handler_.handle_comparison(op, lhs, rhs);
  }
  if (dynamic_type_handler::is_tagged_arithmetic(op))
  {
    const locationt location = get_location_from_decl(element);
    dynamic_type_handler_.guard_type_error(op, lhs, rhs, location);
    return dynamic_type_handler_.handle_arithmetic(op, lhs, rhs, location);
  }

  // Tagging only ever stores a number or a string (get_var_assign rejects every
  // other rvalue), so a tagged operand is never None. Only a literal None
  // folds: any other operand may carry side effects that get_expr has not
  // emitted yet, and returning a constant would discard them.
  if (op == "Is" || op == "IsNot")
  {
    if (
      exprt folded = tagged_identity(op, lhs, rhs, left, right, element);
      folded.is_not_nil())
      return folded;
    const auto &other =
      type_handler_.is_tagged_scalar_type(lhs.type()) ? right : left;
    if (is_none_literal(other))
      return migrate_expr_back(
        op == "IsNot" ? gen_true_expr() : gen_false_expr());
  }

  return tagged_membership(op, lhs, rhs, right, element);
}

/// `x in c` or `x not in c` with a dynamically-typed operand (#10349): the
/// membership test of each type the tag may hold, chosen by its type_id. A
/// tagged x is read as an int or a str, a tagged c as a str. Where the tag
/// holds a type CPython rejects there, TypeError is raised.
exprt python_converter::tagged_membership(
  const std::string &op,
  exprt lhs,
  exprt rhs,
  const nlohmann::json &right,
  const nlohmann::json &element)
{
  const bool lhs_tagged = type_handler_.is_tagged_scalar_type(lhs.type());
  const bool rhs_tagged = type_handler_.is_tagged_scalar_type(rhs.type());
  if ((op != "In" && op != "NotIn") || lhs_tagged == rhs_tagged)
    throw std::runtime_error(
      "operator '" + op +
      "' on a dynamically-typed variable is not yet supported");
  const bool invert = op == "NotIn";
  const exprt &tagged = lhs_tagged ? lhs : rhs;
  const exprt type_id =
    python_expr::build_member(tagged, "type_id", size_type());
  const exprt is_str = python_expr::build_equal(
    type_id, type_handler_.tagged_scalar_type_id(pointer_typet(char_type())));
  exprt str_view = python_expr::build_typecast(
    python_expr::build_member(tagged, "value", pointer_typet(empty_typet())),
    pointer_typet(char_type()));
  const locationt location = get_location_from_decl(element);
  // A str operand: the raise diverts every other type before it is read.
  if (rhs_tagged || type_utils::is_string_type(rhs.type()))
  {
    emit_guarded_raise(
      python_expr::build_not(is_str),
      "TypeError",
      rhs_tagged ? "argument of type is not iterable"
                 : "'in <string>' requires string as left operand",
      location);
    return rhs_tagged
             ? handle_membership_operator(lhs, str_view, element, invert)
             : handle_membership_operator(str_view, rhs, element, invert);
  }
  if (std::optional<exprt> any_equal = tagged_equals_any(lhs, right))
    return invert ? python_expr::build_not(*any_equal) : *any_equal;
  return tagged_key_membership(lhs, rhs, is_str, element, invert);
}

/// `x == e` for some element e of a tuple or list display @p right of
/// constants, for a tagged x: membership in a sequence is equality with an
/// element. Nil for any other container.
std::optional<exprt> python_converter::tagged_equals_any(
  const exprt &tagged,
  const nlohmann::json &right)
{
  const std::string kind = right.value("_type", "");
  if (kind != "Tuple" && kind != "List")
    return std::nullopt;
  exprt any = false_exprt();
  for (const auto &elt : right["elts"])
  {
    if (elt.value("_type", "") != "Constant")
      return std::nullopt;
    any = python_expr::build_or(
      any,
      dynamic_type_handler_.handle_comparison("Eq", tagged, get_expr(elt)));
  }
  return any;
}

/// `x in c` for a tagged x and another container c: the membership test of x
/// read as an int or as a str, chosen by its type_id. Each view reads the
/// payload only where the tag holds that type. A float is not modelled here.
exprt python_converter::tagged_key_membership(
  const exprt &tagged,
  exprt rhs,
  const exprt &is_str,
  const nlohmann::json &element,
  bool invert)
{
  const exprt type_id =
    python_expr::build_member(tagged, "type_id", size_type());
  const exprt is_num =
    type_handler_.tagged_scalar_type_matches(type_id, long_long_int_type());
  const exprt payload =
    python_expr::build_member(tagged, "value", pointer_typet(empty_typet()));
  exprt num_view = python_expr::build_if(
    is_num,
    python_expr::build_dereference(
      python_expr::build_typecast(payload, pointer_typet(long_long_int_type())),
      long_long_int_type()),
    from_integer(0, long_long_int_type()));
  exprt str_view = python_expr::build_if(
    is_str,
    python_expr::build_typecast(payload, pointer_typet(char_type())),
    string_handler_.get_array_base_address(
      string_builder_->build_string_literal("")));
  if (!can_emit_runtime_guard())
    throw std::runtime_error(
      "operator 'In' on a dynamically-typed variable is not yet supported");
  code_assertt check(python_expr::build_or(is_num, is_str));
  check.location() = get_location_from_decl(element);
  check.location().user_provided(true);
  check.location().comment(
    "Unsupported: a membership test of a dynamically-typed float");
  add_instruction(check);
  add_instruction(code_assumet(python_expr::build_or(is_num, is_str)));
  exprt rhs_copy = rhs;
  const exprt in_num =
    handle_membership_operator(num_view, rhs_copy, element, invert);
  const exprt in_str =
    handle_membership_operator(str_view, rhs, element, invert);
  return python_expr::build_if(is_num, in_num, in_str);
}

exprt python_converter::get_percent_format_expr(
  const nlohmann::json &left,
  const std::vector<nlohmann::json> &args,
  const std::map<std::string, nlohmann::json> &mapping,
  const std::vector<typet> &arg_types)
{
  std::optional<nlohmann::json> joined =
    percent_format_as_fstring(left, args, arg_types);
  // A name runs no code, and a discarded type probe only needs the type.
  if (joined && (!may_run_code(args) || in_rhs_type_probe_))
    return get_expr(*joined);
  // An attribute or a call runs once, in order, ahead of the statement. Where
  // that is not when Python runs it (a while test, an and/or tail), refuse.
  if (joined && can_emit_runtime_guard())
    return get_fstring_in_order(*joined);
  // Re-enter conversion through a synthesised Constant node so the folded
  // string flows through the exact same path as a string literal (e.g.
  // len("ab")), which materialises it correctly when consumed inline by
  // len()/==. Building the array directly left it unaddressable inline.
  nlohmann::json folded = left;
  const std::vector<nlohmann::json> typed = with_str_constants(args, arg_types);
  folded["value"] = percent_format_or_refusal(
    left,
    percent_raises_type_error(left["value"].get<std::string>(), typed, mapping)
      ? typed
      : args,
    mapping);
  return get_expr(folded);
}

std::string python_converter::percent_format_or_refusal(
  const nlohmann::json &left,
  const std::vector<nlohmann::json> &args,
  const std::map<std::string, nlohmann::json> &mapping)
{
  try
  {
    return py_percent_format(left["value"].get<std::string>(), args, mapping);
  }
  catch (const percent_type_error &e)
  {
    if (!can_emit_operand_statement())
      throw std::runtime_error(std::string("TypeError: ") + e.what());
    code_expressiont raise(
      get_exception_handler().gen_exception_raise("TypeError", e.what()));
    raise.location() = get_location_from_decl(left);
    add_instruction(raise);
    return "";
  }
  catch (const std::runtime_error &e)
  {
    // Such as an operand whose type is known only at run time. The program
    // goes wrong only on a path that formats it, so the refusal is planted
    // there, where it runs exactly when Python would run the formatting.
    const std::string message = e.what();
    if (!has_prefix(message, "unsupported") || !can_emit_operand_statement())
      throw;
    end_path_as_unsupported(
      "U" + message.substr(1), get_location_from_decl(left));
    return "";
  }
}

exprt python_converter::get_fstring_in_order(const nlohmann::json &joined)
{
  exprt result = nil_exprt();
  for (const nlohmann::json &value : joined["values"])
  {
    exprt part =
      get_expr(value["_type"] == "Constant" ? value : value["value"]);
    if (value["_type"] != "Constant")
    {
      convert_function_call_to_side_effect(part);
      symbolt &tmp =
        create_tmp_symbol(joined, "$str_mod$", part.type(), exprt());
      add_instruction(code_declt(symbol_expr(tmp)));
      add_instruction(code_assignt(symbol_expr(tmp), part));
      part = value.value("conversion", -1) == 'r'
               ? string_handler_.build_fstring_conversion(
                   value, 'r', symbol_expr(tmp), symbol_expr(tmp).location())
               : string_handler_.apply_format_specification(
                   symbol_expr(tmp),
                   value.contains("format_spec")
                     ? string_handler_.process_format_spec(value["format_spec"])
                     : std::string());
    }
    result = result.is_nil()
               ? part
               : string_handler_.handle_string_concatenation(
                   result, part, nlohmann::json(), nlohmann::json());
  }
  return result;
}

std::vector<typet> python_converter::percent_arg_types(
  const nlohmann::json &right,
  const exprt &rhs) const
{
  // A tuple-valued operand spreads over the conversions; not rewritten.
  if (right.value("_type", "") != "Tuple")
    return tuple_handler_->is_tuple_type(rhs.type())
             ? std::vector<typet>{}
             : std::vector<typet>{rhs.type()};
  std::vector<typet> types;
  if (rhs.operands().size() == right["elts"].size())
    for (const exprt &op : rhs.operands())
      types.push_back(op.type());
  return types;
}

// A call to a function the program defines, such as an operator method.
static bool calls_python_function(const exprt &expr)
{
  const exprt *function = nullptr;
  if (expr.is_function_call())
    function = &to_code_function_call(to_code(expr)).function();
  else if (expr.id() == "sideeffect" && expr.statement() == "function_call")
    function = &expr.op0();
  if (
    function && function->is_symbol() &&
    has_prefix(function->identifier().as_string(), "py:"))
    return true;
  for (const exprt &operand : expr.operands())
    if (calls_python_function(operand))
      return true;
  return false;
}

exprt python_converter::get_right_operand_expr(
  const nlohmann::json &element,
  const nlohmann::json &right,
  const exprt &lhs)
{
  if (is_literal_percent_format(element, lhs))
    return probe_expr(right);
  return element.contains("ops") ? get_value_expr(right) : get_expr(right);
}

/// Converts \p right. An operator method of it is user code with no Call in
/// the AST (`i < a + 0`), so it shows only once the operand is converted; the
/// left operand \p lhs, not yet copied from \p left_value, is then copied ahead
/// of what that conversion planted. So is an operand that a walrus in \p right
/// assigns (#12982).
exprt python_converter::get_right_operand_after_left(
  const nlohmann::json &element,
  const nlohmann::json &left,
  const exprt &left_value,
  const nlohmann::json &right,
  exprt &lhs)
{
  const tuple_handler::before_element before =
    tuple_handler_->before_converting(right);
  exprt rhs = get_right_operand_expr(element, right, lhs);
  std::vector<exprt> operands = {lhs};
  if (before.types)
  {
    operands.front() = to_value_expr(lhs, ns);
    tuple_handler_->keep_overwritten_elements(right, operands, before);
  }
  if (!(operands.front() == left_value))
  {
    lhs = operands.front();
    return rhs;
  }
  // A display on the right plants its elements' calls. A copy of a list on the
  // left would lose its element types.
  if (
    !calls_python_function(rhs) &&
    (!current_block || lhs.type().is_pointer() ||
     std::none_of(
       current_block->operands().begin() + before.planted_from,
       current_block->operands().end(),
       calls_python_function)))
    return rhs;
  lhs = snapshot_left_operand(left, lhs, right, true);
  if (!(lhs == left_value))
  {
    exprt::operandst &stmts = current_block->operands();
    std::rotate(
      stmts.begin() + before.planted_from, stmts.end() - 2, stmts.end());
  }
  return rhs;
}

// The int constant that @p value, the conversion of @p node, holds when
// @p node names a variable bound once to it, or else @p value.
exprt python_converter::once_bound_int(
  const nlohmann::json &node,
  const exprt &value) const
{
  const symbolt *symbol =
    value.is_symbol() ? symbol_table_.find_symbol(value.identifier()) : nullptr;
  if (
    !symbol || symbol->get_value().is_nil() ||
    node.value("_type", "") != "Name" ||
    count_bindings(*ast_json, node.value("id", "")) != 1)
    return value;
  expr2tc bound;
  migrate_expr(symbol->get_value(), bound);
  simplify(bound);
  if (!is_constant_int2t(bound) || !is_signedbv_type(bound))
    return value;
  return migrate_expr_back(bound);
}

// An exponent named by a variable bound once to a small int constant is that
// constant, so `2 ** n` is an int as `2 ** 3` is (#8944). A larger one would
// overflow an int anyway, and a negative one yields a float, so both keep the
// pow() path.
exprt python_converter::once_bound_exponent(
  const nlohmann::json &right,
  const exprt &rhs) const
{
  const exprt exponent = once_bound_int(right, rhs);
  BigInt value;
  if (
    !exponent.is_constant() || to_integer(exponent, value) || value < 0 ||
    value > 64)
    return rhs;
  return exponent;
}

// The element a literal `[A, B][k]` or `(A, B)[k]` reads at a constant k, or
// nullptr.
static const nlohmann::json *
constant_subscript_element(const nlohmann::json &node)
{
  if (node.value("_type", "") != "Subscript")
    return nullptr;
  const nlohmann::json &seq = node["value"];
  if (seq["_type"] != "List" && seq["_type"] != "Tuple")
    return nullptr;
  const nlohmann::json &elts = seq["elts"];
  const nlohmann::json &slice = node["slice"];
  const bool negated =
    slice["_type"] == "UnaryOp" && slice["op"]["_type"] == "USub";
  const nlohmann::json &index = negated ? slice["operand"] : slice;
  if (index["_type"] != "Constant" || !index["value"].is_number_integer())
    return nullptr;
  long long i = index["value"].get<long long>();
  if (negated)
    i = -i;
  const long long size = elts.size();
  if (i < 0)
    i += size;
  return i >= 0 && i < size ? &elts[i] : nullptr;
}

void python_converter::fold_class_subscript(
  const std::string &cmp,
  nlohmann::json &operand)
{
  if (cmp != "Is" && cmp != "IsNot")
    return;
  const nlohmann::json *element = constant_subscript_element(operand);
  if (!element)
    return;
  for (const auto &elt : operand["value"]["elts"])
    if (elt["_type"] != "Name" || !class_identity_operand(elt, get_expr(elt)))
      return;
  const nlohmann::json chosen = *element;
  operand = chosen;
}

void python_converter::record_int_read(
  const nlohmann::json &element,
  const exprt &read)
{
  const type2tc type = scalar_probe_type(read.type());
  if (
    !is_store_target(element) && read.is_symbol() &&
    (is_bv_type(type) || is_bool_type(type)))
    ++int_reads_[read.identifier().as_string()];
}

// Whether converting `other` to a double keeps its value.
static bool is_exact_as_double(const exprt &other)
{
  const type2tc type = scalar_probe_type(other.type());
  if (is_floatbv_type(type))
    return true;
  if (!other.is_constant() || !is_bv_type(type))
    return false;
  const BigInt value(python_expr::constant_int_value(other));
  const BigInt limit = BigInt::power2(53);
  return -limit <= value && value <= limit;
}

// python_adjust builds a comparison, and the arithmetic of `n += 1` that stores
// back into `n`, from the final type of the symbols they read, so these reads
// follow a later promotion to float of an int that a double stores exactly.
void python_converter::forgive_retypable_int_read(
  const nlohmann::json &element,
  const nlohmann::json &operand,
  const exprt &read,
  const exprt &other,
  const std::string &op)
{
  static const std::set<std::string> comparisons = {
    "Eq", "NotEq", "Lt", "LtE", "Gt", "GtE"};
  static const std::set<std::string> arithmetic = {"Add", "Sub", "Mult", "Div"};
  const bool own_target = element.value("_type", "") == "AugAssign" &&
                          operand == element["target"] &&
                          arithmetic.contains(op);
  const bool compared =
    operand.value("_type", "") == "Name" && comparisons.contains(op);
  if (
    !read.is_symbol() || !(own_target || compared) ||
    !(op == "Div" || is_exact_as_double(other)))
    return;
  const auto reads = int_reads_.find(read.identifier().as_string());
  if (reads != int_reads_.end() && reads->second > 0)
    --reads->second;
}

/// Whether @p element is an `in` or `not in` comparison.
static bool is_membership_test(const nlohmann::json &element)
{
  if (!element.contains("ops"))
    return false;
  const std::string op = element["ops"][0].value("_type", "");
  return op == "In" || op == "NotIn";
}

exprt python_converter::get_binary_operator_expr(const nlohmann::json &element)
{
  if (std::optional<exprt> bound = try_lowered_compare(element))
    return *bound;

  // Extract left and right operands from AST
  auto left = element.contains("left") ? element["left"] : element["target"];

  decltype(left) right;
  if (element.contains("right"))
    right = element["right"];
  else if (element.contains("comparators"))
    right = element["comparators"][0];
  else if (element.contains("value"))
    right = element["value"];

  // Convert operands to expressions. current_lhs is cleared first so a
  // constructor call in operand position (`r = V(2) + V(3)`) allocates its own
  // self temp instead of constructing into the outer assignment target, which
  // every operand would otherwise alias (#6257).
  exprt *saved_lhs = current_lhs;
  current_lhs = nullptr;
  const auto saved_compared = type_compared_operands_;
  const auto saved_none_aware = none_aware_operands_;
  type_compared_operands_ = {};
  none_aware_operands_ = {&left, &right};
  if (element.contains("ops") && element["ops"].size() == 1)
  {
    const std::string cmp = element["ops"][0]["_type"];
    fold_class_subscript(cmp, left);
    fold_class_subscript(cmp, right);
    if (cmp == "Is" || cmp == "IsNot" || cmp == "Eq" || cmp == "NotEq")
      type_compared_operands_ = {&left, &right};
  }
  // A compared in-place list call (`xs.sort() is None`) is its None value.
  const exprt left_value =
    element.contains("ops") ? get_value_expr(left) : get_expr(left);
  exprt lhs = snapshot_left_operand(left, left_value, right);
  exprt rhs =
    get_right_operand_after_left(element, left, left_value, right, lhs);
  type_compared_operands_ = saved_compared;
  none_aware_operands_ = saved_none_aware;
  current_lhs = saved_lhs;
  if (element.value("_type", "") == "BinOp")
  {
    lhs = numpy_param_as_array(lhs);
    rhs = numpy_param_as_array(rhs);
  }
  numpy_view_operands_as_arrays(element, left, right, lhs, rhs);

  // Resolve dictionary subscript types for proper comparison
  dict_handler_->resolve_dict_subscript_types(
    left, right, lhs, rhs, is_membership_test(element));

  // Extract operator
  std::string op;
  if (element.contains("op"))
    op = element["op"]["_type"].get<std::string>();
  else if (element.contains("ops"))
    op = element["ops"][0]["_type"].get<std::string>();
  assert(!op.empty());
  guard_none_attribute_operands(op, left, right, lhs, rhs, element);

  forgive_retypable_int_read(element, left, lhs, rhs, op);
  forgive_retypable_int_read(element, right, rhs, lhs, op);

  const exprt result =
    get_binary_operator_expr(element, left, right, op, lhs, rhs);
  return keep_operand_calls(result, lhs, rhs);
}

static bool contains_call(const nlohmann::json &node)
{
  if (node.is_object() && node.value("_type", "") == "Lambda")
    return false;
  if (node.is_object() && node.value("_type", "") == "Call")
    return true;
  if (!node.is_object() && !node.is_array())
    return false;
  for (const auto &child : node)
    if (contains_call(child))
      return true;
  return false;
}

// A read of a fixed-size array at a constant index inside its bounds.
static bool is_in_bounds_constant_index(const exprt &expr)
{
  if (!expr.is_index() || !expr.op0().is_symbol() || !expr.op1().is_constant())
    return false;
  const typet &array = expr.op0().type();
  if (!array.is_array() || !to_array_type(array).size().is_constant())
    return false;
  const BigInt size = binary2integer(
    to_constant_expr(to_array_type(array).size()).value().c_str(), false);
  const BigInt index =
    binary2integer(to_constant_expr(expr.op1()).value().c_str(), true);
  return index >= 0 && index < size;
}

// A str is immutable, so its value is what the operand read; any other
// object is read through its reference.
static bool is_read_ahead_type(const typet &type)
{
  const type2tc probe = python_expr::scalar_probe_type(type);
  return is_signedbv_type(probe) || is_unsignedbv_type(probe) ||
         is_floatbv_type(probe) || is_bool_type(probe) || type.is_pointer() ||
         type_utils::is_string_type(type);
}

// A call that may run user code: anything but a builtin called by name.
bool python_converter::calls_user_code(const nlohmann::json &node) const
{
  if (node.is_object() && node.value("_type", "") == "Lambda")
    return false;
  if (node.is_object() && node.value("_type", "") == "Call")
  {
    const nlohmann::json &func = node["func"];
    const std::string name =
      func.value("_type", "") == "Name" ? func.value("id", "") : "";
    if (
      name.empty() || !names_python_builtin(name) ||
      json_utils::is_class(name, *ast_json))
      return true;
  }
  if (!node.is_object() && !node.is_array())
    return false;
  for (const auto &child : node)
    if (calls_user_code(child))
      return true;
  return false;
}

// Only a variable can be rebound, and a str or reference one only by user
// code; copying any other operand hides the object from the comparisons that
// dispatch on its type.
bool python_converter::may_rebind_left(
  const nlohmann::json &left,
  const exprt &lhs,
  const nlohmann::json &right,
  bool right_runs_user_code) const
{
  const typet &type = lhs.type();
  if (!type.is_pointer() && !type_utils::is_string_type(type))
    return right_runs_user_code || contains_call(right);
  return left.value("_type", "") == "Name" &&
         (right_runs_user_code || calls_user_code(right));
}

// Also `a + b` and `[x] * n` building a typed list (#10451).
std::optional<exprt>
python_converter::try_lowered_compare(const nlohmann::json &element)
{
  if (python_list::is_typed(element) && element["_type"] == "BinOp")
    return python_list(*this, element).typed_binop();
  std::optional<exprt> bound = try_numpy_dtype_compare(element);
  if (!bound)
    bound = try_numpy_string_membership(element);
  if (!bound)
    bound = try_bound_method_compare(element);
  return bound ? bound : try_chained_compare_with_call(element);
}

// A call inside a larger comparator: the pairs convert the term separately, and
// only a term that is itself a call is bound for both of them, unless a call in
// its arguments has the ones before it bound first.
static bool has_call_in_expression(const nlohmann::json &comparator)
{
  return std::any_of(comparator.begin(), comparator.end(), contains_call);
}

// `a < g + bump() < c` as `a < (t := g + bump()) and t < c`: each term runs
// once, in order, and only if the pairs before it held. An and/or operand
// plants the binding in its own block, which keeps that short-circuit. So is a
// walrus in a term after the first, which must not run before the terms ahead
// of it are read, nor when a pair before it is false (#13221).
std::optional<exprt>
python_converter::try_chained_compare_with_call(const nlohmann::json &element)
{
  if (
    element.value("_type", "") != "Compare" ||
    element["comparators"].size() < 2 || in_rhs_type_probe_)
    return std::nullopt;
  const nlohmann::json &terms = element["comparators"];
  const bool later_walrus =
    std::any_of(std::next(terms.begin()), terms.end(), contains_named_expr);
  if (
    !later_walrus &&
    (contains_named_expr(element) ||
     std::none_of(terms.begin(), terms.end(), has_call_in_expression)))
    return std::nullopt;
  if (!can_emit_operand_statement() || conditional_expr_depth_ != 0)
  {
    if (later_walrus)
      throw std::runtime_error(
        "Walrus operator ':=' in a later term of a chained comparison where "
        "nothing can be bound first, such as a loop condition, is not "
        "supported");
    if (
      std::none_of(
        element["comparators"].begin(),
        element["comparators"].end(),
        [](const nlohmann::json &term) {
          return term.value("_type", "") != "Call" &&
                 has_call_in_expression(term);
        }))
      return std::nullopt;
    refuse_chained_compare_call();
  }
  const nlohmann::json pairs = chained_compare_as_pairs(element);
  lowering_chained_compare_ = true;
  return get_expr(pairs);
}

nlohmann::json
python_converter::chained_compare_as_pairs(const nlohmann::json &element)
{
  const nlohmann::json &comparators = element["comparators"];
  nlohmann::json previous =
    element["left"].value("_type", "") == "Constant"
      ? element["left"]
      : bind_to_fresh_name(element["left"], "ESBMC_chained_");
  nlohmann::json pairs = nlohmann::json::array();
  for (std::size_t i = 0; i < comparators.size(); ++i)
  {
    nlohmann::json term = comparators[i];
    nlohmann::json next = term;
    if (term.value("_type", "") != "Constant")
    {
      next = {
        {"_type", "Name"},
        {"id", "ESBMC_chained_" + std::to_string(++nditer_counter_)},
        {"ctx", {{"_type", "Store"}}}};
      copy_location_fields_from_decl(comparators[i], next);
      term = {{"_type", "NamedExpr"}, {"target", next}, {"value", term}};
      copy_location_fields_from_decl(comparators[i], term);
      next["ctx"] = {{"_type", "Load"}};
    }
    nlohmann::json pair = {
      {"_type", "Compare"},
      {"left", previous},
      {"ops", nlohmann::json::array({element["ops"][i]})},
      {"comparators", nlohmann::json::array({term})}};
    copy_location_fields_from_decl(element, pair);
    pairs.push_back(pair);
    previous = next;
  }
  nlohmann::json all = {
    {"_type", "BoolOp"}, {"op", {{"_type", "And"}}}, {"values", pairs}};
  copy_location_fields_from_decl(element, all);
  return all;
}

// Python reads the left operand before it runs a call in the right one,
// which may rebind what the left operand reads (`g + bump()`).
exprt python_converter::snapshot_left_operand(
  const nlohmann::json &left,
  const exprt &lhs,
  const nlohmann::json &right,
  bool right_runs_user_code)
{
  const typet &type = lhs.type();
  // An arm of a conditional expression runs on one path only, so only a read
  // that cannot fail is taken out of it. A tuple display holds variables.
  const bool safe = lhs.is_symbol() || lhs.id() == "struct" ||
                    is_in_bounds_constant_index(lhs) ||
                    conditional_expr_depth_ == 0;
  if (
    !can_emit_operand_statement() || !safe || lhs.is_constant() ||
    !(is_read_ahead_type(type) || tuple_handler_->is_tuple_type(type)) ||
    !may_rebind_left(left, lhs, right, right_runs_user_code))
    return lhs;
  exprt value = lhs;
  if (value.is_function_call())
    convert_function_call_to_side_effect(value);
  symbolt &tmp = create_tmp_symbol(right, "$left$", type, exprt());
  code_declt decl(symbol_expr(tmp));
  decl.location() = get_location_from_decl(right);
  current_block->copy_to_operands(decl);
  code_assignt assign(symbol_expr(tmp), read_stored_str(value));
  assign.location() = decl.location();
  current_block->copy_to_operands(assign);
  // The copy holds the list's elements, so `xs + [f()]` still reads xs's
  // elements as their recorded types (#13152).
  if (lhs.is_symbol())
    element_type_registry_.assign_from(
      lhs.identifier().as_string(), tmp.id.as_string());
  return symbol_expr(tmp);
}

/// A comparison decided from its operand types alone still evaluates its
/// operands, so a call in one of them must run (#8447).
exprt python_converter::keep_operand_calls(
  const exprt &result,
  const exprt &lhs,
  const exprt &rhs)
{
  if (!result.is_constant() || !has_bool_type(result))
    return result;

  code_blockt block;
  for (const exprt *operand : {&lhs, &rhs})
  {
    if (operand->is_function_call())
      block.copy_to_operands(*operand);
    else if (has_side_effect(*operand))
      block.copy_to_operands(code_expressiont(*operand));
  }
  if (block.operands().empty())
    return result;

  block.copy_to_operands(code_expressiont(result));
  side_effect_exprt kept("statement_expression", result.type());
  kept.copy_to_operands(block);
  return kept;
}

exprt python_converter::handle_dict_bitwise(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &element)
{
  if (
    (op != "BitOr" && op != "BitAnd" && op != "BitXor") ||
    !dict_handler_->is_dict_type(lhs.type()) ||
    !dict_handler_->is_dict_type(rhs.type()))
    return nil_exprt();

  // `d |= other` updates d in place, so an alias of d sees the new entries.
  if (
    op == "BitOr" && element.value("_type", "") == "AugAssign" &&
    lhs.is_symbol())
  {
    dict_handler_->copy_dict_entries(lhs, rhs, element);
    return lhs;
  }
  if (op == "BitOr" && element.value("_type", "") != "AugAssign")
    return dict_handler_->handle_dict_union(lhs, rhs, element);

  // Not modeled. Falling through would reach build_binary_expression's bitwise
  // path, which emits a bitvector op over struct operands and SIGSEGVs in the
  // SMT backend (a struct irep is handed to bitwuzla_mk_term2 as a term).
  throw std::runtime_error("bitwise operations on dict are not supported");
}

// Only a value that can come from sources of different known kinds can be
// anything but the int an erased operand is cast to. value_kinds follows the
// calls of module-level defs only, so in a method it knows nothing of the
// arguments a name such as a parameter was given (#10625).
static bool erased_operand_may_be_non_int(
  const nlohmann::json &ast,
  const nlohmann::json &node,
  const std::string &function,
  bool in_class)
{
  if (in_class && node.value("_type", "") == "Name")
    return true;
  value_kinds kinds(ast);
  return kinds.may_be_non_int(node, kinds.scope_of(function));
}

exprt python_converter::checked_erased_int(
  exprt operand,
  const nlohmann::json &node,
  const nlohmann::json &element)
{
  if (!is_void_pointer(operand.type()) || !current_block)
    return operand;
  if (!erased_operand_may_be_non_int(
        *ast_json, node, current_func_name_, !current_class_name_.empty()))
    return operand;

  const locationt location = get_location_from_decl(element);
  if (operand.is_function_call() || has_side_effect(operand))
  {
    convert_function_call_to_side_effect(operand);
    symbolt &tmp =
      create_tmp_symbol(element, "$erased$", operand.type(), exprt());
    code_declt decl(symbol_expr(tmp));
    decl.location() = location;
    current_block->copy_to_operands(decl);
    code_assignt assign(symbol_expr(tmp), operand);
    assign.location() = location;
    current_block->copy_to_operands(assign);
    operand = symbol_expr(tmp);
  }

  // Symex answers from what the value points to, and refuses, as #8315 does,
  // when it cannot tell.
  expr2tc value2;
  migrate_expr(operand, value2);
  code_assertt check(
    migrate_expr_back(isinstance2tc(value2, gen_zero(long_long_int_type2()))));
  check.location() = location;
  check.location().user_provided(true);
  check.location().comment(
    "Unsupported: arithmetic on a value whose type was lost");
  current_block->copy_to_operands(check);
  return operand;
}

exprt python_converter::refused_erased_float(
  const exprt &operand,
  const typet &float_type,
  const nlohmann::json &element)
{
  if (!current_block)
    throw std::runtime_error(
      "arithmetic between a float and a value whose type was lost is not "
      "supported");
  code_assertt check{false_exprt()};
  check.location() = get_location_from_decl(element);
  check.location().user_provided(true);
  check.location().comment(
    "Unsupported: arithmetic on a value whose type was lost");
  current_block->copy_to_operands(check);
  return typecast_exprt(
    typecast_exprt(operand, type_handler_.get_typet("int", 0)), float_type);
}

// `x + s` with s a str and x a value whose type was lost: CPython raises
// TypeError unless x is a str, which symex decides from what x points to.
void python_converter::guard_untyped_str_concat(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &element)
{
  const bool lhs_untyped = is_void_pointer(lhs.type());
  if (
    op != "Add" || !current_block || lhs_untyped == is_void_pointer(rhs.type()))
    return;
  const exprt &value = lhs_untyped ? lhs : rhs;
  const exprt &other = lhs_untyped ? rhs : lhs;
  if (!value.is_symbol() || get_python_type_category(other.type()) != "string")
    return;
  expr2tc value2;
  migrate_expr(value, value2);
  const expr2tc str2 = gen_zero(untyped_str_type2());
  emit_guarded_raise(
    not2tc(isinstance2tc(value2, str2)),
    "TypeError",
    "can only concatenate str to str",
    get_location_from_decl(element));
}

// A None operand outside `str % None`, which is formatting, not arithmetic,
// and outside `None in xs`, which searches xs for None.
static bool
is_none_arithmetic(const std::string &op, const exprt &lhs, const exprt &rhs)
{
  if (type_utils::is_none_type(rhs.type()))
    return !(op == "Mod" && type_utils::is_string_type(lhs.type()));
  return type_utils::is_none_type(lhs.type()) && op != "In" && op != "NotIn";
}

static void reject_opaque_array_operator(
  const std::string &op,
  const typet &lhs,
  const typet &rhs);

/// Whether CPython raises TypeError for \p op on operands of the categories
/// \p lhs and \p rhs, one of them a str.
static bool rejects_str_operand(
  const std::string &op,
  const std::string &lhs,
  const std::string &rhs)
{
  const auto known = [](const std::string &c) {
    return c == "string" || c == "numeric";
  };
  if (!known(lhs) || !known(rhs) || (lhs != "string" && rhs != "string"))
    return false;
  // str + str is concatenation and str * int repetition.
  return !(op == "Add" && lhs == rhs) && !(op == "Mult" && lhs != rhs);
}

/// Whether \p value, read from \p node, is a char pointer that may hold no
/// str: one also stands in for a multi-type union with None.
bool python_converter::may_be_union(
  const exprt &value,
  const nlohmann::json &node) const
{
  if (!value.type().is_pointer() || !type_utils::is_string_type(value.type()))
    return false;
  // The library functions that return a char pointer all build a str.
  if (
    value.id() == "sideeffect" && value.statement() == "function_call" &&
    has_prefix(value.op0().identifier().as_string(), "c:@F@__python_"))
    return false;
  return type_handler_.get_operand_type(node) != "str";
}

// A 1-char str from indexing or chr() is modelled as an 8-bit int, so an
// operator CPython rejects on a str would otherwise run as int arithmetic.
// `+` and `*` are checked for every known str: they would reach pointer
// arithmetic and the repetition lowering.
exprt python_converter::char_operand_type_error(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &left,
  const nlohmann::json &right)
{
  static const std::map<std::string, std::string> symbols = {
    {"Add", "+"},
    {"Mult", "*"},
    {"Sub", "-"},
    {"Div", "/"},
    {"FloorDiv", "//"},
    {"Pow", "**"},
    {"MatMult", "@"},
    {"BitAnd", "&"},
    {"BitOr", "|"},
    {"BitXor", "^"},
    {"LShift", "<<"},
    {"RShift", ">>"}};
  const auto symbol = symbols.find(op);
  if (
    symbol == symbols.end() || !rejects_str_operand(
                                 op,
                                 get_python_type_category(lhs.type()),
                                 get_python_type_category(rhs.type())))
    return nil_exprt();
  if (
    op == "Add" || op == "Mult"
      ? may_be_union(lhs, left) || may_be_union(rhs, right)
      : !type_utils::is_char_type(lhs.type()) &&
          !type_utils::is_char_type(rhs.type()))
    return nil_exprt();

  const auto name = [this](const typet &t) {
    return type_utils::is_char_type(t) ? std::string("str")
                                       : type_handler_.get_python_type_name(t);
  };
  return get_exception_handler().gen_exception_raise(
    "TypeError",
    "unsupported operand type(s) for " + symbol->second + ": '" +
      name(lhs.type()) + "' and '" + name(rhs.type()) + "'");
}

static bool is_integer_operand(const exprt &e)
{
  return is_bv_type(scalar_probe_type(e.type()));
}

static bool is_float_operand(const exprt &e)
{
  return is_floatbv_type(scalar_probe_type(e.type()));
}

// Arithmetic (Sub, Add, Mult, ...) on an any_type (void*) operand: cast it to
// the integer operand's type, or refuse it next to a float.
void python_converter::coerce_erased_arith_operands(
  const nlohmann::json &element,
  const nlohmann::json &left,
  const nlohmann::json &right,
  exprt &lhs,
  exprt &rhs)
{
  const bool lhs_any = is_erased_operand(lhs);
  const bool rhs_any = is_erased_operand(rhs);
  if (lhs_any && rhs_any)
  {
    const typet int_type = type_handler_.get_typet("int", 0);
    lhs = typecast_exprt(checked_erased_int(lhs, left, element), int_type);
    rhs = typecast_exprt(checked_erased_int(rhs, right, element), int_type);
  }
  else if (lhs_any && is_integer_operand(rhs))
    lhs = typecast_exprt(checked_erased_int(lhs, left, element), rhs.type());
  else if (rhs_any && is_integer_operand(lhs))
    rhs = typecast_exprt(checked_erased_int(rhs, right, element), lhs.type());
  else if (
    lhs_any && !type_handler::is_list_type(lhs.type()) && is_float_operand(rhs))
    lhs = refused_erased_float(lhs, rhs.type(), element);
  else if (
    rhs_any && !type_handler::is_list_type(rhs.type()) && is_float_operand(lhs))
    rhs = refused_erased_float(rhs, lhs.type(), element);
}

static bool is_value_int_array(const typet &type)
{
  return type.is_array() &&
         type_utils::scalar_kind(type.subtype()) == long_long_int_type2();
}

/// Content equality for value arrays of long_long_int. bytes are modelled as
/// arrays of long_long_int and are value sequences, so `==`/`!=` compare
/// element-by-element like CPython, not by identity. Two such array operands
/// otherwise fall through to the generic binop path, which lowers `a == b` to
/// `&a[0] == &b[0]` (an address compare) — wrong for distinct-but-equal byte
/// sequences (e.g. a `bytes([2,3])` stored in two variables, or a bytes slice
/// vs a literal). This element-wise fold is a strict improvement over the
/// address compare for any value array of this element type; numpy integer
/// arrays that are materialised as array *values* share the representation and
/// are likewise compared by content here (their full elementwise-bool-array
/// `==` semantics is a separate, unimplemented feature — but content equality
/// is still more correct than the prior identity compare). numpy arrays held
/// as pointers are not arrays and are untouched. Only constant-length operands
/// up to a bound are folded; longer or symbolic-length operands fall through.
static expr2tc value_int_array_equality(const exprt &lhs, const exprt &rhs)
{
  // Cap the unrolled comparison so a pathologically large constant length
  // cannot build a huge equality chain; such lengths do not arise for real
  // byte literals and fall through to the existing path.
  constexpr long long kMaxUnrolledEqElems = 4096;
  if (!is_value_int_array(lhs.type()) || !is_value_int_array(rhs.type()))
    return expr2tc();
  const exprt &ls = to_array_type(lhs.type()).size();
  const exprt &rs = to_array_type(rhs.type()).size();
  if (!ls.is_constant() || !rs.is_constant())
    return expr2tc();
  const BigInt ln = binary2integer(to_constant_expr(ls).value().c_str(), false);
  const BigInt rn = binary2integer(to_constant_expr(rs).value().c_str(), false);
  if (ln != rn)
    return gen_false_expr();

  const long long n = ln.to_int64();
  if (n > kMaxUnrolledEqElems)
    return expr2tc();
  expr2tc acc = gen_true_expr();
  for (long long i = 0; i < n; ++i)
  {
    const exprt idx = from_integer(i, index_type());
    expr2tc li;
    expr2tc ri;
    migrate_expr(index_exprt(lhs, idx, long_long_int_type()), li);
    migrate_expr(index_exprt(rhs, idx, long_long_int_type()), ri);
    const expr2tc eq = equality2tc(li, ri);
    acc = i == 0 ? eq : and2tc(acc, eq);
  }
  return acc;
}

/// The `==` or `!=` of two value arrays by content; nil for another operator or
/// operands that value_int_array_equality does not compare.
static exprt compare_value_int_arrays(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs)
{
  if (op != "Eq" && op != "NotEq")
    return nil_exprt();

  const expr2tc eq = value_int_array_equality(lhs, rhs);
  if (is_nil_expr(eq))
    return nil_exprt();
  if (is_true(eq) || is_false(eq))
    return migrate_expr_back(
      is_true(eq) == (op == "Eq") ? gen_true_expr() : gen_false_expr());
  return migrate_expr_back(op == "Eq" ? eq : not2tc(eq));
}

exprt python_converter::get_binary_operator_expr(
  const nlohmann::json &element,
  const nlohmann::json &left,
  const nlohmann::json &right,
  const std::string &op,
  exprt &lhs,
  exprt &rhs)
{
  if (
    type_handler_.is_tagged_scalar_type(lhs.type()) ||
    type_handler_.is_tagged_scalar_type(rhs.type()))
  {
    // A tagged operand coming straight from a call (e.g. `f(x) + 1`) is still
    // a raw call/side-effect node here, not an addressable lvalue; the
    // dispatch below does member access on it directly, so copy it into a
    // temp first.
    if (current_block)
    {
      lhs =
        tuple_handler_->prepare_rhs_for_unpacking(element, lhs, *current_block);
      rhs =
        tuple_handler_->prepare_rhs_for_unpacking(element, rhs, *current_block);
    }

    return handle_tagged_scalar_binop(op, lhs, rhs, left, right, element);
  }

  // Handle type identity checks (e.g., y is int, x is str)
  exprt type_identity_result =
    handle_type_comparison(op, lhs, rhs, left, right);
  if (!type_identity_result.is_nil())
    return type_identity_result;

  // Handle None comparisons (don't unwrap optionals for identity checks)
  // Optionals are unwrapped here, except for an identity check against None.
  if (
    exprt optional_result = resolve_optional_operands(
      op, lhs, rhs, element, handle_none_check_setup(op, lhs, rhs));
    optional_result.is_not_nil())
    return optional_result;

  guard_none_typed_container(op, rhs, element);
  guard_untyped_str_concat(op, lhs, rhs, element);

  if (is_none_arithmetic(op, lhs, rhs))
  {
    // A direct call like `f() is None` arrives as code_function_callt — a
    // statement, not a value. Promote to side_effect_expr_function_callt so
    // it carries the return type and downstream isnone simplification can
    // type-check it as a pointer/struct rather than as empty code.
    lhs = to_value_expr(lhs, ns);
    rhs = to_value_expr(rhs, ns);

    return handle_none_operand(op, lhs, rhs);
  }

  // Handle exceptions
  if (lhs.statement() == "cpp-throw")
    return lhs;
  if (rhs.statement() == "cpp-throw")
    return rhs;

  attach_symbol_location(lhs, symbol_table());
  attach_symbol_location(rhs, symbol_table());
  type_untyped_nondet_operand(op, lhs, rhs);
  if (const auto compared = numpy_equality_result(op, element, lhs, rhs))
    return *compared;

  if (const auto result = cross_type_result(op, lhs, rhs, left, right, element))
    return *result;

  // The comparison reads each element, so a call that returns an array is made
  // first (#13867), unless the call itself may be skipped.
  if (
    (op == "Eq" || op == "NotEq") && is_value_int_array(lhs.type()) &&
    is_value_int_array(rhs.type()) && can_emit_runtime_guard() &&
    conditional_expr_depth_ == 0)
  {
    const locationt location = get_location_from_decl(element);
    lhs = store_call_result(lhs, location, "cmp_lhs");
    rhs = store_call_result(rhs, location, "cmp_rhs");
  }
  if (
    const exprt compared = compare_value_int_arrays(op, lhs, rhs);
    compared.is_not_nil())
    return compared;

  // Handle set operations (difference, intersection, union, symmetric diff)
  if (
    (type_handler::is_list_type(lhs.type()) ||
     type_handler::is_list_type(rhs.type())) &&
    (op == "Sub" || op == "BitAnd" || op == "BitOr" || op == "BitXor"))
  {
    exprt set_result =
      python_set::handle_operations(*this, op, lhs, rhs, element);
    if (!set_result.is_nil())
      return set_result;
  }

  if (
    exprt dict_result = handle_dict_bitwise(op, lhs, rhs, element);
    dict_result.is_not_nil())
    return dict_result;

  // Handle membership operators
  if (op == "In")
    return handle_membership_operator(lhs, rhs, element, false);
  if (op == "NotIn")
    return handle_membership_operator(lhs, rhs, element, true);

  // Convert function calls to side effects
  convert_function_calls_to_side_effects(lhs, rhs);
  if (lhs.statement() == "cpp-throw")
    return lhs;
  if (rhs.statement() == "cpp-throw")
    return rhs;

  // Dispatch dunder methods for user-defined struct types
  {
    exprt dunder_result =
      dispatch_dunder_operator(op, lhs, rhs, get_location_from_decl(element));
    if (!dunder_result.is_nil())
      return dunder_result;
  }

  // Intercept complex arithmetic/comparison before generic binary expression
  // building, which cannot operate directly on struct operands.
  if (is_complex_type(lhs.type()) || is_complex_type(rhs.type()))
  {
    hoist_complex_view_reads(lhs, rhs);
    return complex_handler_.handle_binary_op(op, lhs, rhs, element);
  }

  // Python ``str % args`` is string formatting, not numeric modulo. The generic
  // arithmetic path builds ``str_ptr % int``, mistypes the result, and crashes
  // the SMT backend (#5495 for a literal format, #5499 for a str variable). It
  // runs before the is_array() gate below because a ``str`` parameter is a char
  // *pointer*, not an array, so it would otherwise miss handle_array_operations
  // (whose gate requires an array operand). is_string_type covers both char
  // arrays (literals) and char pointers (str variables),
  // but not np.int8/np.uint8 arrays, whose ``% scalar`` keeps its numeric path.
  if (op == "Mod" && type_utils::is_string_type(lhs.type()))
  {
    // Only a literal format string is constant-foldable; a variable format
    // (#5499) is rejected with a clean diagnostic rather than crashing.
    if (
      left.value("_type", "") != "Constant" || !left.contains("value") ||
      !left["value"].is_string())
      throw std::runtime_error(
        "unsupported: str % formatting requires a literal format string");

    // A right-hand dict drives the %(name)s mapping form: build a constant
    // key -> value-node map. Folding requires constant string keys; a
    // non-constant key leaves the map without that entry, so %(key) below
    // surfaces a clean KeyError-style diagnostic instead of a wrong fold.
    std::map<std::string, nlohmann::json> mapping;
    std::vector<nlohmann::json> args;
    if (right.is_object() && right.value("_type", "") == "Dict")
    {
      const auto &keys = right["keys"];
      const auto &values = right["values"];
      for (size_t k = 0; k < keys.size() && k < values.size(); ++k)
        if (
          keys[k].is_object() && keys[k].value("_type", "") == "Constant" &&
          keys[k].contains("value") && keys[k]["value"].is_string())
          // Last write wins for duplicate keys, matching Python dict literals.
          mapping[keys[k]["value"].get<std::string>()] = values[k];
    }
    else if (right.is_object() && right.value("_type", "") == "Tuple")
      for (const auto &e : right["elts"])
        args.push_back(e);
    else
      args.push_back(right);

    return get_percent_format_expr(
      left, args, mapping, percent_arg_types(right, rhs));
  }

  // Handle numpy scalar and array/string operations
  const exprt array_result =
    numpy_or_array_operation(op, lhs, rhs, left, right, element);
  if (!array_result.is_nil())
    return array_result;

  // Handle dictionary comparison
  if (
    dict_handler_->is_dict_type(lhs.type()) &&
    dict_handler_->is_dict_type(rhs.type()) && (op == "Eq" || op == "NotEq"))
  {
    // Fold literal-vs-literal dict equality at conversion time. Skipping the
    // O(n^2) __ESBMC_dict_eq runtime model here is the dominant win under
    // --incremental-bmc, where each k iteration would otherwise re-symbolise
    // the comparison from scratch (issue #4623).
    if (auto folded = dict_handler_->try_constant_fold_eq(left, right))
    {
      // V.3: constant fold built in IREP2.
      const bool val = op == "NotEq" ? !*folded : *folded;
      return migrate_expr_back(val ? gen_true_expr() : gen_false_expr());
    }
    return dict_handler_->compare(lhs, rhs, op);
  }

  // Handle tuple +/* before list operations (tuple structs would otherwise
  // fall through to the generic struct-arithmetic path and silently produce
  // a struct of the original size).
  exprt tuple_result = handle_tuple_operations(op, lhs, rhs, element);
  if (!tuple_result.is_nil())
    return tuple_result;

  // Handle list operations
  exprt list_result =
    handle_list_operations(op, lhs, rhs, left, right, element);
  if (!list_result.is_nil())
    return list_result;

  // Python reference-identity for class instances: class objects are stored
  // by value (tag-X) while attribute chains reach them through pointer fields
  // (tag-X *). When one operand is a struct instance and the other is a
  // pointer to the same class, take the address of the struct so both sides
  // compare as references. Covers `a.next.next == a` / `is a` on cyclic
  // linked structures (github #4116).
  if (
    (op == "Eq" || op == "NotEq" || op == "Is" || op == "IsNot") &&
    lhs.type().is_pointer() != rhs.type().is_pointer())
  {
    exprt &struct_side = lhs.type().is_pointer() ? rhs : lhs;
    exprt &ptr_side = lhs.type().is_pointer() ? lhs : rhs;
    const irep_idt struct_name = struct_name_of(ns.follow(struct_side.type()));
    if (
      !struct_name.empty() &&
      struct_name == struct_name_of(ns.follow(ptr_side.type().subtype())))
    {
      // struct_side is a by-value instance of the same class as *ptr_side.
      // Normally take its address so both compare as references (github #4116).
      // But a constant-struct rvalue — e.g. an Enum member like `Color.RED`,
      // which has no storage — cannot be addressed: gen_address_of would emit
      // address-of-constant, which the SMT backend rejects ("Unrecognized
      // address_of operand"). Dereference the pointer instead and compare the
      // two structs by value, the correct semantics for Enum singletons
      // (github_3642).
      if (struct_side.is_constant() || struct_side.id() == "struct")
        ptr_side = dereference_exprt(ptr_side, ptr_side.type());
      else
      {
        // V.3: take the struct's address in IREP2 — exact round-trip of the
        // legacy gen_address_of (a plain address_of of the struct value).
        expr2tc ss2;
        migrate_expr(struct_side, ss2);
        struct_side = migrate_expr_back(address_of2tc(ss2->type, ss2));
      }
    }
  }

  // Python reference-identity when one operand is a by-value class instance and
  // the other is a None-able object *handle*. A bare `x = None` local — and any
  // value flowing from it, including a function's return — is modelled as a
  // pointer-width unsigned integer handle (value 0 for None; see
  // type_handler `NoneType`/`Optional`). A freshly constructed instance such as
  // `Node(0)` is stored by value (tag-Node). Comparing the two fed a struct
  // sort and a pointer-width scalar to the solver's mk_eq, whose operand-width
  // assert is elided under NDEBUG -> SIGSEGV in release builds (github #4796).
  // The tag-matched pointer case above does not fire because the handle carries
  // no class tag. Reinterpret the struct as its address cast to the handle type
  // so both sides compare as object references.
  if (op == "Eq" || op == "NotEq" || op == "Is" || op == "IsNot")
  {
    // A None-able object handle: a pointer-width unsigned integer (how
    // NoneType/Optional are modelled). Python ints are signed, so this excludes
    // ordinary integer comparisons; it does also match other pointer-width
    // unsigned values (e.g. a size_t/len() result), but those reach the
    // numeric-vs-numeric paths above before this block when compared to a
    // number, and comparing one to a class instance is nonsensical in Python.
    auto is_object_handle = [](const typet &t) {
      const type2tc kind = scalar_probe_type(t);
      return is_unsignedbv_type(kind) &&
             kind->get_width() == config.ansi_c.pointer_width();
    };
    // A by-value user-defined class instance. dict/tuple are also structs and
    // own the equality paths above; list values are pointer-typed, not structs.
    auto is_user_class_struct = [&](const typet &t) {
      typet r = (t.id() == "symbol") ? ns.follow(t) : t;
      return r.is_struct() && !dict_handler_->is_dict_type(r) &&
             !tuple_handler_->is_tuple_type(r);
    };

    // A class *reference*: a pointer to a user-defined class struct. Under the
    // object-model migration (#3067/#4773) instances are heap pointers, so the
    // non-handle side of `instance == None-handle` is `Class*`, not a by-value
    // struct.
    auto is_user_class_ptr = [&](const typet &t) {
      return t.is_pointer() && is_user_class_struct(t.subtype());
    };

    const bool lhs_handle = is_object_handle(lhs.type());
    const bool rhs_handle = is_object_handle(rhs.type());
    if (lhs_handle != rhs_handle)
    {
      exprt &struct_side = lhs_handle ? rhs : lhs;
      exprt &handle_side = lhs_handle ? lhs : rhs;
      const bool side_is_struct = is_user_class_struct(struct_side.type());
      const bool side_is_ptr = is_user_class_ptr(struct_side.type());
      if (side_is_struct || side_is_ptr)
      {
        // Compare as pointers, not integers: reinterpret the integer handle as
        // a pointer to the same class so ESBMC's object/offset pointer model
        // decides identity. Casting both to the integer handle instead would
        // lose the distinct-object guarantee and spuriously satisfy `a != b`
        // for distinct instances. A by-value instance needs its address taken;
        // a class reference is already a pointer.
        // V.3: built in IREP2 — exact round-trip of the legacy
        // gen_address_of + typecast_exprt.
        typet ptr_t = side_is_ptr
                        ? struct_side.type()
                        : gen_pointer_type(ns.follow(struct_side.type()));
        const type2tc ptr_t2 = migrate_type(ptr_t);
        if (side_is_struct)
        {
          expr2tc ss2;
          migrate_expr(struct_side, ss2);
          struct_side = migrate_expr_back(
            typecast2tc(ptr_t2, address_of2tc(ss2->type, ss2)));
        }
        expr2tc hs2;
        migrate_expr(handle_side, hs2);
        handle_side = migrate_expr_back(typecast2tc(ptr_t2, hs2));
      }
    }
  }

  // Handle identity comparisons
  if (op == "Is")
    return get_binary_operator_expr_for_is(lhs, rhs, left, right);
  if (op == "IsNot")
    return get_negated_is_expr(lhs, rhs, left, right);

  // Handle relational operation type mismatches
  if (type_utils::is_relational_op(op))
  {
    exprt result = handle_relational_type_mismatches(op, lhs, rhs, element);
    if (!result.is_nil())
      return result;
  }

  // Handle string operations
  exprt string_result =
    handle_string_binary_operations(op, lhs, rhs, left, right, element);
  if (!string_result.is_nil())
  {
    if (element.contains("comparators") && element["comparators"].size() > 1)
      return handle_chained_comparisons_logic(element, string_result);
    return string_result;
  }

  // void* vs string: emit `strcmp(a, b) op 0`
  // instead of decaying to pointer equality or returning a static False.
  // Hits when one side is an unannotated class attribute holding a string.
  if (op == "Eq" || op == "NotEq")
  {
    auto is_string_like = [](const typet &t) {
      return (t.is_array() || t.is_pointer()) &&
             type_utils::is_char_storage(t.subtype());
    };
    const bool lhs_void = is_void_pointer(lhs.type());
    const bool rhs_void = is_void_pointer(rhs.type());
    if (
      (lhs_void && is_string_like(rhs.type())) ||
      (rhs_void && is_string_like(lhs.type())))
    {
      const symbolt *strcmp_symbol = symbol_table_.find_symbol("c:@F@strcmp");
      if (strcmp_symbol)
      {
        // Normalise each side to char* in IREP2: cast void*, take base address
        // of arrays. Building the typecast as typecast2tc is byte-identical to
        // migrating the legacy typecast_exprt, and lets the strcmp call below
        // be built without a separate forward migration of each side.
        auto as_char_ptr = [&](const exprt &e) -> expr2tc {
          expr2tc e2;
          if (e.type().is_array())
            migrate_expr(string_handler_.get_array_base_address(e), e2);
          else
            migrate_expr(e, e2);
          if (is_void_pointer(e.type()))
            return typecast2tc(pointer_type2tc(char_type2()), e2);
          return e2;
        };

        // V.3: build `strcmp(a, b) op 0` (op is Eq/NotEq) in IREP2, back
        // -migrating once. Exact round-trip of the legacy side-effect strcmp
        // call compared against zero via equality/notequal.
        expr2tc lhs2 = as_char_ptr(lhs);
        expr2tc rhs2 = as_char_ptr(rhs);
        expr2tc strcmp_call2 = side_effect_function_call2tc(
          int_type2(), symbol_expr2tc(*strcmp_symbol), {lhs2, rhs2});
        expr2tc zero2 = gen_zero(int_type2());
        expr2tc cmp2 = (op == "Eq") ? equality2tc(strcmp_call2, zero2)
                                    : notequal2tc(strcmp_call2, zero2);

        exprt result = migrate_expr_back(cmp2);
        const locationt loc = get_location_from_decl(element);
        result.location() = loc;
        result.op0().location() = loc; // re-attach the strcmp call location
        return result;
      }
    }
  }

  // Handle type mismatches
  exprt type_mismatch_result = handle_string_type_mismatch(lhs, rhs, op);
  if (!type_mismatch_result.is_nil())
    return type_mismatch_result;

  // Detect any_type (void*) operands — unannotated Python parameters — and
  // list-typed operands that reach the arithmetic/comparison coercion. A list
  // value only gets here when it is actually an element of a list whose element
  // type could not be statically resolved (e.g. iterating an empty/untyped
  // list, which leaves the loop variable typed as the generic list pointer);
  // every valid list operation was already handled by handle_list_operations
  // above. Treating it like a void* (cast to the integer operand's type) keeps
  // GOTO generation from building invalid pointer arithmetic on dead code.
  auto is_any_ptr = [](const exprt &e) { return is_erased_operand(e); };
  auto is_integer = [](const exprt &e) { return is_integer_operand(e); };

  if (
    !type_utils::is_relational_op(op) && op != "Is" && op != "IsNot" &&
    op != "In" && op != "NotIn")
    coerce_erased_arith_operands(element, left, right, lhs, rhs);

  // Handle Any-typed (void*) operands in comparisons.
  if (
    type_utils::is_ordered_comparison(op) || op == "Eq" || op == "NotEq" ||
    op == "Is" || op == "IsNot" || op == "In" || op == "NotIn")
  {
    auto cast_to_void_ptr = [](exprt &e, const typet &ptr_type) {
      if (is_float_operand(e))
      {
        unsigned width = static_cast<const bv_typet &>(e.type()).get_width();
        exprt bitcast("bitcast", unsignedbv_typet(width));
        bitcast.copy_to_operands(e);
        e = std::move(bitcast);
      }
      e = typecast_exprt(e, ptr_type);
    };
    // An operand with no concrete type is an unmodelled value (e.g. the result
    // of calling a generator function, whose type stays "empty"). Coercing it —
    // in particular wrapping it in a typecast — yields a null-typed operand
    // that crashes expression simplification. Leave such a comparison untouched
    // so it lowers like any other (the assertion is simply not satisfied).
    auto has_concrete_type = [](const exprt &e) {
      return !e.type().is_nil() && !e.type().is_empty();
    };
    if (
      is_any_ptr(lhs) && !is_any_ptr(rhs) && has_concrete_type(rhs) &&
      !rhs.type().is_pointer())
    {
      if (type_utils::is_ordered_comparison(op) && is_integer(rhs))
        lhs = typecast_exprt(lhs, rhs.type()); // cast void* to integer
      else
        cast_to_void_ptr(rhs, lhs.type()); // cast integer to void*
    }
    else if (
      is_any_ptr(rhs) && !is_any_ptr(lhs) && has_concrete_type(lhs) &&
      !lhs.type().is_pointer())
    {
      if (type_utils::is_ordered_comparison(op) && is_integer(lhs))
        rhs = typecast_exprt(rhs, lhs.type()); // cast void* to integer
      else
        cast_to_void_ptr(lhs, rhs.type()); // cast integer to void*
    }

    // Optional[T] is lowered to T* (see converter_types.cpp:457) and a
    // non-None T value is round-tripped through (T*) at the call site
    // (e.g. foo(5) -> y = (int*)5). Make equality with a matching primitive
    // work by casting the primitive side to the pointer type, so the
    // resulting comparison matches the round-tripped address. Skip ordered
    // comparisons: they would silently compare addresses, not values.
    auto is_primitive = [](const typet &t) {
      const type2tc kind = scalar_probe_type(t);
      return is_bv_type(kind) || is_floatbv_type(kind);
    };
    auto is_primitive_ptr = [&](const exprt &e) {
      return e.type().is_pointer() && is_primitive(e.type().subtype());
    };
    if (op == "Eq" || op == "NotEq" || op == "Is" || op == "IsNot")
    {
      if (
        is_primitive_ptr(lhs) && is_primitive(rhs.type()) &&
        lhs.type().subtype() == rhs.type())
        cast_to_void_ptr(rhs, lhs.type());
      else if (
        is_primitive_ptr(rhs) && is_primitive(lhs.type()) &&
        rhs.type().subtype() == lhs.type())
        cast_to_void_ptr(lhs, rhs.type());
    }
  }

  // Handle special mathematical operations
  // NumPy's power gives inf for zero to a negative power instead of raising.
  if (op == "power")
    return math_handler_.handle_power(lhs, once_bound_exponent(right, rhs));
  if (op == "Pow")
    return build_power(lhs, once_bound_exponent(right, rhs), element);

  if (type_utils::is_relational_op(op))
  {
    const locationt loc = get_location_from_decl(element);

    // Sound over-approximation when the comparison cannot be lowered to a
    // typed binop: either an operand's type is unresolvable, or one side is
    // a pointer-backed value (e.g. a list/dict variable that has been
    // reassigned across incompatible types in the same scope) and the
    // other isn't. Aborting here loses an entire verification run for what
    // is often a frontend type-inference gap, not a real soundness issue;
    // returning nondet bool lets symbolic execution explore both outcomes
    // and keeps safety verification sound (we cannot conclude SAFE when
    // the real comparison would fail). See #4807.
    exprt fallback =
      relational_nondet_fallback(op, lhs, rhs, loc, symbol_table_);
    if (fallback.is_not_nil())
      return fallback;
  }

  return build_guarded_binop(op, lhs, rhs, element);
}

// Whether a double holds every power of the constant int @p base that is in
// its range: 0, 1, 2 and so on up the powers of two, of either sign.
static bool has_exact_double_powers(const exprt &base)
{
  expr2tc value;
  migrate_expr(base, value);
  simplify(value);
  if (!is_constant_int2t(value))
    return false;
  BigInt magnitude = to_constant_int2t(value).value;
  if (magnitude < 0)
    magnitude = -magnitude;
  while (magnitude > 1 && magnitude % 2 == 0)
    magnitude /= 2;
  return magnitude <= 1;
}

// `int ** n` is lowered to a double when n is not constant, as a negative n
// gives a float. From 2 ** 53 on a double may round the int Python computes,
// so such a result is refused (#12706).
exprt python_converter::refuse_rounded_int_power(
  exprt power,
  const exprt &base,
  const exprt &exponent,
  const nlohmann::json &element)
{
  auto is_int = [](const exprt &e) {
    const type2tc kind = scalar_probe_type(e.type());
    return is_bv_type(kind) || is_bool_type(kind);
  };
  if (
    !is_float_operand(power) || !is_int(base) || !is_int(exponent) ||
    in_rhs_type_probe_ || in_contract_clause_)
    return power;

  // Python computes a float for a negative exponent.
  expr2tc constant;
  migrate_expr(exponent, constant);
  simplify(constant);
  if (is_constant_int2t(constant) && to_constant_int2t(constant).value < 0)
    return power;

  const double largest = has_exact_double_powers(base)
                           ? std::numeric_limits<double>::max()
                           : std::ldexp(1.0, 53) - 1;
  // Checked in place: an operand on the left may still rebind n or raise.
  const bool saved_lazy = in_lazy_operand_;
  in_lazy_operand_ = true;
  exprt guarded = guard_operand(
    std::move(power),
    element,
    "int_pow",
    [this, largest](const expr2tc &value, const locationt &loc) {
      const expr2tc limit = from_double(largest, double_type2());
      const exprt exact =
        migrate_expr_back(lessthanequal2tc(abs2tc(value->type, value), limit));
      code_assertt check(exact);
      check.location() = loc;
      check.location().user_provided(true);
      check.location().comment(
        "Unsupported: an int raised to a power that is not a constant, whose "
        "result is too large to represent exactly");
      add_instruction(check);
      add_instruction(code_assumet(exact));
    });
  in_lazy_operand_ = saved_lazy;
  return guarded;
}

// Python raises ZeroDivisionError for zero to a negative power, for int and
// float operands alike, and OverflowError when finite operands give an
// infinite float.
exprt python_converter::build_power(
  exprt base,
  exprt exponent,
  const nlohmann::json &element)
{
  const type2tc base_kind = scalar_probe_type(base.type());
  const bool numeric = type_utils::is_number_type(base_kind);
  // An int to a negative int power is at most 1 in magnitude, so it cannot
  // overflow.
  const bool float_operand =
    is_floatbv_type(base_kind) || is_float_operand(exponent);
  const bool check_overflow =
    numeric && float_operand && can_emit_runtime_guard();
  if (check_overflow)
  {
    base = hoist_side_effecting_operand(base, element, "$pow_base$");
    exponent = hoist_side_effecting_operand(exponent, element, "$pow_exp$");
  }

  exprt result = !numeric || !needs_operand_guard("Pow", exponent)
                   ? math_handler_.handle_power(base, exponent)
                   : build_guarded_binop("Pow", base, exponent, element);
  if (!check_overflow || !is_float_operand(result))
    return refuse_rounded_int_power(std::move(result), base, exponent, element);

  return guard_operand(
    std::move(result),
    element,
    "pow",
    [this, &base, &exponent](const expr2tc &value, const locationt &loc) {
      expr2tc overflow = isinf2tc(value);
      for (const exprt *operand : {&base, &exponent})
      {
        if (!is_float_operand(*operand))
          continue;
        expr2tc operand2;
        migrate_expr(*operand, operand2);
        overflow = and2tc(overflow, not2tc(isinf2tc(operand2)));
      }
      emit_guarded_raise(
        overflow,
        "OverflowError",
        "(34, 'Numerical result out of range')",
        loc);
    });
}

// The int operand an arithmetic @p op converts to a float because the other one
// is a float, or null.
static const exprt *
promoted_int_operand(const std::string &op, const exprt &lhs, const exprt &rhs)
{
  if (type_utils::is_relational_op(op) || op == "Pow")
    return nullptr;
  const type2tc lhs_kind = scalar_probe_type(lhs.type());
  const type2tc rhs_kind = scalar_probe_type(rhs.type());
  if (is_bv_type(lhs_kind) && is_floatbv_type(rhs_kind))
    return &lhs;
  if (is_floatbv_type(lhs_kind) && is_bv_type(rhs_kind))
    return &rhs;
  return nullptr;
}

// Raises OverflowError where the quotient of two ints is too large for a float.
// Checked in place: an operand on the left may still rebind lhs or raise.
exprt python_converter::guard_int_quotient(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  exprt result,
  const nlohmann::json &element)
{
  if (
    op != "Div" || !is_integer_operand(lhs) || is_float_operand(rhs) ||
    !may_overflow_float(lhs, rhs) || !safe_to_emit_side_effecting_statement())
    return result;

  const bool saved_lazy = in_lazy_operand_;
  in_lazy_operand_ = true;
  exprt guarded = guard_operand(
    std::move(result),
    element,
    "int_div",
    [&](const expr2tc &, const locationt &loc) {
      raise_if_overflows_float(lhs, loc, rhs);
    });
  in_lazy_operand_ = saved_lazy;
  return guarded;
}

exprt python_converter::build_guarded_binop(
  const std::string &op,
  exprt lhs,
  exprt rhs,
  const nlohmann::json &element)
{
  const bool guards_rhs = needs_operand_guard(op, rhs);
  const exprt *promoted = promoted_int_operand(op, lhs, rhs);
  const bool guards_int = promoted && may_overflow_float(*promoted);
  if (!guards_rhs && !guards_int)
    return build_arithmetic_binop(op, lhs, rhs, element);

  // An and/or tail, a chained-comparison tail or a while test is evaluated
  // conditionally or repeatedly, so a guard planted ahead of the statement
  // would raise on a path Python never takes. There the hoist and the guard
  // go into a statement expression that is evaluated with the division. So does
  // the check of an int converted to a float: a call on its left, as in
  // `f() + n * 0.5`, runs first and may rebind n or raise.
  const bool lazy = in_lazy_operand_ || converting_lambda_body_ || guards_int;
  code_blockt lazy_block;
  code_blockt *const saved_block = current_block;
  if (lazy)
    current_block = &lazy_block;

  // The divisor is referenced by both the zero-check guard and the division
  // itself. If it carries a side effect (a call, or a nondet) it would be
  // evaluated twice -- `x / f()` calling f twice, and `x / nondet()` guarding
  // a different value than the one divided by. Hoist a side-effecting divisor
  // into a temporary so it is evaluated exactly once. The integer `//` and `%`
  // lowerings read the dividend more than once too, and Python evaluates it
  // before the divisor, so hoist it first.
  lhs = hoist_side_effecting_operand(lhs, element, "$div_lhs$");
  rhs = hoist_side_effecting_operand(rhs, element, "$div_rhs$");

  if (guards_int)
    raise_if_overflows_float(*promoted, get_location_from_decl(element));

  if (is_shift_op(op))
  {
    exprt is_negative("<", bool_type());
    is_negative.copy_to_operands(rhs, gen_zero(rhs.type()));
    emit_guarded_raise(
      is_negative,
      "ValueError",
      "negative shift count",
      get_location_from_decl(element));
  }
  else if (op == "Pow")
  {
    expr2tc base;
    expr2tc exponent;
    migrate_expr(lhs, base);
    migrate_expr(rhs, exponent);
    // 0.0 ** -inf is inf, not an error.
    expr2tc raises = and2tc(
      equality2tc(base, gen_zero(base->type)),
      lessthan2tc(exponent, gen_zero(exponent->type)));
    if (is_floatbv_type(exponent))
      raises = and2tc(raises, not2tc(isinf2tc(exponent)));
    emit_guarded_raise(
      raises,
      "ZeroDivisionError",
      "zero to a negative power",
      get_location_from_decl(element));
  }
  else if (guards_rhs && !is_nonzero_constant(rhs))
  {
    exprt is_zero("=", bool_type());
    is_zero.copy_to_operands(rhs, gen_zero(rhs.type()));
    emit_guarded_raise(
      is_zero,
      "ZeroDivisionError",
      "division by zero",
      get_location_from_decl(element));
  }
  current_block = saved_block;

  exprt result =
    op == "Pow"
      ? math_handler_.handle_power(lhs, rhs)
      : guard_int_quotient(
          op, lhs, rhs, build_arithmetic_binop(op, lhs, rhs, element), element);
  if (!lazy)
    return result;

  const locationt loc = get_location_from_decl(element);
  code_expressiont value(result);
  value.location() = loc;
  lazy_block.copy_to_operands(value);
  side_effect_exprt stmt_expr("statement_expression", result.type());
  stmt_expr.copy_to_operands(lazy_block);
  stmt_expr.location() = loc;
  return stmt_expr;
}

// A declared fixed-width unsigned, which wraps. Under --ir integers are
// unbounded, so it is an ordinary Python int there.
static bool is_wrapping_unsigned(const typet &type)
{
  return !config.options.get_bool_option("int-encoding") &&
         type_utils::is_fixed_width_unsigned(type);
}

// The type to wrap a //, % or >> of a declared fixed-width unsigned (uint64,
// uint256, ...) by an int or bool back to, once read_as_python_int
// has computed it exactly; empty otherwise. Left wide, the result would
// retype the variable it is stored in. With the int on the left it stays
// wide, as the int variable it is stored in would truncate it.
static typet
wrapped_result_type(const std::string &op, const exprt &lhs, const exprt &rhs)
{
  if (op != "FloorDiv" && op != "Mod" && op != "RShift")
    return typet();
  const type2tc rhs_kind = scalar_probe_type(rhs.type());
  if (
    is_wrapping_unsigned(lhs.type()) &&
    (is_signedbv_type(rhs_kind) || is_bool_type(rhs_kind)))
    return lhs.type();
  return typet();
}

static exprt wrap_to_type(const typet &type, const exprt &result)
{
  return type.id().empty() ? result : typecast_exprt(result, type);
}

exprt python_converter::build_arithmetic_binop(
  const std::string &op,
  exprt lhs,
  exprt rhs,
  const nlohmann::json &element)
{
  if (op == "Mod" && (is_float_operand(lhs) || is_float_operand(rhs)))
    return math_handler_.handle_modulo(lhs, rhs, element);

  const typet wraps_to = wrapped_result_type(op, lhs, rhs);
  auto wrap = [&wraps_to](const exprt &result) {
    return wrap_to_type(wraps_to, result);
  };

  // Build the binary expression
  exprt bin_expr = build_binary_expression(op, lhs, rhs);

  // Handle float vs char comparisons
  if (type_utils::is_float_vs_char(lhs, rhs))
    return handle_float_vs_string(bin_expr, op);

  // Handle floor division
  if (op == "FloorDiv")
    return wrap(math_handler_.handle_floor_division(lhs, rhs, bin_expr));

  // Python integer modulo `%` is floored (result takes the sign of the
  // divisor), unlike C's truncated remainder. Correct it for integer operands;
  // float `%` was already handled above.
  if (op == "Mod" && is_integer_operand(lhs) && is_integer_operand(rhs))
    return wrap(math_handler_.handle_int_modulo(lhs, rhs, bin_expr));

  // Handle chained comparisons
  if (element.contains("comparators") && element["comparators"].size() > 1)
    return handle_chained_comparisons_logic(element, bin_expr);

  return wrap(bin_expr);
}

/// Replace Optional<T> operands by their values (#8016). `==`/`!=` also compare
/// the None flags, so None equals only None. Returns the finished comparison,
/// or nil once \p lhs and \p rhs hold plain values.
exprt python_converter::resolve_optional_operands(
  const std::string &op,
  exprt &lhs,
  exprt &rhs,
  const nlohmann::json &element,
  bool is_none_check)
{
  // A list may hold None, so its membership test reads the flag itself.
  const bool in_list =
    (op == "In" || op == "NotIn") && type_handler::is_list_type(rhs.type());
  if (is_none_check || in_list || is_literal_percent_format(element, lhs))
    return nil_exprt();
  auto none_flag = [&](exprt &operand) -> exprt {
    if (!type_utils::is_optional_struct(operand.type()))
      return false_exprt();
    operand = materialize_optional(operand, element);
    exprt flag = member_exprt(operand, "is_none", bool_type());
    operand = unwrap_optional_if_needed(operand, element);
    return flag;
  };
  const bool any_optional = type_utils::is_optional_struct(lhs.type()) ||
                            type_utils::is_optional_struct(rhs.type());
  const exprt lhs_none = none_flag(lhs);
  const exprt rhs_none = none_flag(rhs);
  raise_on_optional_none(op, lhs_none, rhs_none, lhs, rhs, element);
  if (!any_optional || (op != "Eq" && op != "NotEq"))
    return nil_exprt();

  if (
    !is_number_type(scalar_probe_type(lhs.type())) ||
    !is_number_type(scalar_probe_type(rhs.type())))
    return nil_exprt();
  const exprt values_equal =
    equality_exprt(lhs, typecast_exprt(rhs, lhs.type()));
  const exprt equal = or_exprt(
    and_exprt(lhs_none, rhs_none),
    and_exprt(
      and_exprt(not_exprt(lhs_none), not_exprt(rhs_none)), values_equal));
  return op == "Eq" ? equal : exprt(not_exprt(equal));
}

bool python_converter::handle_none_check_setup(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs)
{
  bool is_none_check =
    (op == "Is" || op == "IsNot") && (type_utils::is_none_type(lhs.type()) ||
                                      type_utils::is_none_type(rhs.type()));

  if (
    (!is_none_check && (op == "Eq" || op == "NotEq")) &&
    (type_utils::is_none_type(lhs.type()) ||
     type_utils::is_none_type(rhs.type())))

    is_none_check = true;

  return is_none_check;
}

exprt python_converter::build_bytes_concat(const exprt &lhs, const exprt &rhs)
{
  const typet &lhs_type = lhs.type();
  const typet &rhs_type = rhs.type();
  if (lhs_type.subtype() != rhs_type.subtype())
    return nil_exprt();

  const exprt &lhs_size_expr = to_array_type(lhs_type).size();
  const exprt &rhs_size_expr = to_array_type(rhs_type).size();
  if (!lhs_size_expr.is_constant() || !rhs_size_expr.is_constant())
    return nil_exprt();

  const BigInt lhs_size_big =
    binary2integer(to_constant_expr(lhs_size_expr).value().c_str(), true);
  const BigInt rhs_size_big =
    binary2integer(to_constant_expr(rhs_size_expr).value().c_str(), true);
  if (lhs_size_big < 0 || rhs_size_big < 0)
    return nil_exprt();

  const long long lhs_size = lhs_size_big.to_int64();
  const long long rhs_size = rhs_size_big.to_int64();
  const typet &elem_type = lhs_type.subtype();
  typet result_type = type_handler_.build_array(elem_type, lhs_size + rhs_size);
  // Tag the result `bytes` too, so a chained concatenation (`a + b + c`) keeps
  // recognising its left operand as bytes on the second `+`.
  type_utils::set_cpp_type(result_type, "bytes");

  exprt result("array", result_type);
  for (long long i = 0; i < lhs_size; ++i)
    result.copy_to_operands(
      python_expr::build_index(lhs, from_integer(i, size_type())));
  for (long long i = 0; i < rhs_size; ++i)
    result.copy_to_operands(
      python_expr::build_index(rhs, from_integer(i, size_type())));

  return result;
}

exprt python_converter::build_bytes_repeat(
  const exprt &bytes,
  const exprt &count)
{
  const exprt &size_expr = to_array_type(bytes.type()).size();
  BigInt size;
  BigInt times;
  if (
    !size_expr.is_constant() || !count.is_constant() ||
    !is_integer_operand(count) || to_integer(size_expr, size) ||
    to_integer(count, times) || size <= 0 || times <= 0 || size * times > 1024)
    return nil_exprt();

  const long long n = size.to_int64();
  const long long k = times.to_int64();
  typet result_type = type_handler_.build_array(bytes.type().subtype(), n * k);
  type_utils::set_cpp_type(result_type, "bytes");
  exprt result("array", result_type);
  for (long long r = 0; r < k; ++r)
    for (long long i = 0; i < n; ++i)
      result.copy_to_operands(
        python_expr::build_index(bytes, from_integer(i, size_type())));
  return result;
}

exprt python_converter::bytes_operation(
  const std::string &op,
  exprt &lhs,
  exprt &rhs,
  const nlohmann::json &element)
{
  // `bytes + bytes` is concatenation (bytes.__add__).
  const bool rhs_bytes = type_utils::is_bytes_array(rhs.type());
  if (
    !type_utils::is_bytes_array(lhs.type()) ||
    op != (rhs_bytes ? "Add" : "Mult"))
    return nil_exprt();

  const auto combine = [&](const exprt &left, const exprt &right) {
    return rhs_bytes ? build_bytes_concat(left, right)
                     : build_bytes_repeat(left, right);
  };
  if (in_rhs_type_probe_ || !(has_side_effect(lhs) || has_side_effect(rhs)))
    return combine(lhs, rhs);

  // The result reads an operand once per byte, so a call in one is made first
  // (#13925): ahead of the statement or, where Python may skip the operator,
  // in the first byte of the result.
  if (conditional_expr_depth_ == 0 && can_emit_operand_statement())
  {
    lhs = hoist_side_effecting_operand(lhs, element, "$bytes$");
    rhs = hoist_side_effecting_operand(rhs, element, "$bytes$");
    return combine(lhs, rhs);
  }
  code_blockt calls;
  const auto call_first = [&](const exprt &operand) -> exprt {
    if (!has_side_effect(operand))
      return operand;
    const symbolt &tmp =
      create_tmp_symbol(element, "$bytes$", operand.type(), exprt());
    calls.copy_to_operands(code_assignt(symbol_expr(tmp), operand));
    return symbol_expr(tmp);
  };
  const exprt left = call_first(lhs);
  exprt result = combine(left, call_first(rhs));
  if (result.has_operands())
  {
    calls.copy_to_operands(code_expressiont(result.op0()));
    side_effect_exprt first("statement_expression", result.op0().type());
    first.copy_to_operands(calls);
    first.location() = get_location_from_decl(element);
    result.op0() = std::move(first);
  }
  return result;
}

// Complex arrays are stored and indexed; no arithmetic over them is modelled.
// Over complex numbers only the four operations have a NumPy rule modelled
// here.
static void reject_unmodelled_complex_operator(
  const std::string &op,
  const typet &result_leaf)
{
  if (
    is_complex_type(result_leaf) && op != "Add" && op != "Sub" &&
    op != "Mult" && op != "Div")
    throw std::runtime_error(
      "TypeError: numpy element-wise '" + op +
      "' over complex numbers is not supported");
}

static bool is_numeric_scalar_type(const typet &type)
{
  const type2tc kind = scalar_probe_type(type);
  return is_bv_type(kind) || is_floatbv_type(kind) || is_complex_type(type);
}

// Characters are 8-bit integers, as in the frontend's string arrays.
static bool is_char_element(const typet &type)
{
  if (type_utils::is_numpy_numeric_element(type))
    return false;
  const type2tc kind = scalar_probe_type(type);
  return is_bv_type(kind) && kind->get_width() == 8;
}

// The shape of a NumPy array of numbers with constant extents; nullopt for
// anything else, a string or bytes among them.
static std::optional<std::vector<long long>>
numeric_array_shape(const typet &type)
{
  BigInt length;
  if (
    !type.is_array() || type_utils::is_bytes_array(type) ||
    to_integer(to_array_type(type).size(), length) || length < 0)
    return std::nullopt;
  const typet &element = type.subtype();
  std::optional<std::vector<long long>> shape;
  if (element.is_array())
    shape = numeric_array_shape(element);
  else if (is_numeric_scalar_type(element) && !is_char_element(element))
    shape.emplace();
  if (shape)
    shape->insert(shape->begin(), length.to_int64());
  return shape;
}

static const typet &leaf_type(const typet &type)
{
  return type.is_array() ? leaf_type(type.subtype()) : type;
}

static typet shaped_type(const typet &leaf, const std::vector<long long> &shape)
{
  typet type = leaf;
  for (auto extent = shape.rbegin(); extent != shape.rend(); ++extent)
    type = array_typet(type, from_integer(*extent, size_type()));
  return type;
}

// The operation's result element, by the table numpy_promote applies; true
// division of integers gives float64.
static typet elementwise_result_type(
  const std::string &op,
  const numpy_operandt &lhs,
  const numpy_operandt &rhs)
{
  const numpy_dtypet result = numpy_promote(lhs, rhs);
  if (
    op == "Div" &&
    (result.is_integer() || result.kind == numpy_dtypet::kindt::boolean))
    return double_type();
  if (result.kind == numpy_dtypet::kindt::floating && result.bits == 64)
    return double_type();
  if (
    result.is_integer() && result.bits == 64 &&
    result.kind == numpy_dtypet::kindt::signed_integer)
    return long_long_int_type();
  return result.element_type();
}

static const std::set<std::string> &bitwise_ops()
{
  static const std::set<std::string> ops = {
    "BitAnd", "BitOr", "BitXor", "LShift", "RShift"};
  return ops;
}

static bool is_elementwise_op(const std::string &op)
{
  static const std::set<std::string> ops = {
    "Add", "Sub", "Mult", "Div", "FloorDiv", "Mod", "Pow"};
  return ops.contains(op) || bitwise_ops().contains(op);
}

// The shape of a numeric operand: its array shape, or no axes for a number;
// nullopt for anything else.
static std::optional<std::vector<long long>> operand_shape(const typet &type)
{
  if (type.is_array())
    return numeric_array_shape(type);
  if (is_numeric_scalar_type(type))
    return std::vector<long long>();
  return std::nullopt;
}

// NumPy broadcasting: the shapes aligned on their last axes, each axis equal
// or 1 in one of them.
static std::optional<std::vector<long long>>
broadcast_shapes(std::vector<long long> a, std::vector<long long> b)
{
  if (a.size() < b.size())
    std::swap(a, b);
  b.insert(b.begin(), a.size() - b.size(), 1);
  for (std::size_t i = 0; i < a.size(); ++i)
  {
    if (a[i] != b[i] && a[i] != 1 && b[i] != 1)
      return std::nullopt;
    a[i] = a[i] == 1 ? b[i] : a[i];
  }
  return a;
}

// The shapes of the operands of an element-wise operation over two numeric
// operands, at least one an array.
static std::optional<std::pair<std::vector<long long>, std::vector<long long>>>
elementwise_shapes(const std::string &op, const exprt &lhs, const exprt &rhs)
{
  const auto lhs_shape = operand_shape(lhs.type());
  const auto rhs_shape = operand_shape(rhs.type());
  const bool numpy_scalar = type_utils::is_numpy_scalar_type(lhs.type()) ||
                            type_utils::is_numpy_scalar_type(rhs.type());
  if (
    !is_elementwise_op(op) || !lhs_shape || !rhs_shape ||
    (lhs_shape->empty() && rhs_shape->empty() && !numpy_scalar))
    return std::nullopt;
  return std::make_pair(*lhs_shape, *rhs_shape);
}

static std::size_t array_rank(const typet &type)
{
  return type.is_array() ? 1 + array_rank(type.subtype()) : 0;
}

// NumPy's ufunc for a bitwise operator, named in its TypeError.
static std::string bitwise_ufunc(const std::string &op)
{
  static const std::map<std::string, std::string> names = {
    {"BitAnd", "bitwise_and"},
    {"BitOr", "bitwise_or"},
    {"BitXor", "bitwise_xor"},
    {"LShift", "left_shift"},
    {"RShift", "right_shift"}};
  return names.at(op);
}

// NumPy's npy_divmod remainder: fmod moved to the divisor's sign, a zero of
// the divisor's sign when it is exact; a zero divisor keeps fmod's NaN.
exprt python_converter::numpy_float_remainder(
  const exprt &x,
  const exprt &y,
  const typet &type)
{
  const nlohmann::json no_node;
  const exprt mod = cast_to(math_handler_.handle_fmod(x, y, no_node), type);
  const exprt zero = gen_zero(type);
  const exprt other_sign = python_expr::build_xor(
    python_expr::build_less_than(y, zero),
    python_expr::build_less_than(mod, zero));
  const exprt signed_zero =
    cast_to(math_handler_.handle_copysign(zero, y, no_node), type);
  return python_expr::build_if(
    python_expr::build_equal(mod, zero),
    signed_zero,
    python_expr::build_if(
      other_sign, python_expr::build_add(mod, y, type), mod));
}

// x rounded down to an integral value, exactly.
static exprt floor_of(const exprt &x)
{
  expr2tc x2;
  migrate_expr(x, x2);
  return migrate_expr_back(nearbyint2tc(
    x2->type,
    x2,
    constant_int2tc(
      get_int32_type(), BigInt(ieee_floatt::ROUND_TO_MINUS_INF))));
}

// NumPy's npy_divmod quotient: (x - fmod(x, y)) / y, one lower when the
// remainder moves to the divisor's sign, snapped to the nearest integer; a
// zero divisor gives x / y, and a zero quotient takes the sign of x / y.
exprt python_converter::numpy_float_floor_divide(
  const exprt &x,
  const exprt &y,
  const typet &type)
{
  const nlohmann::json no_node;
  const exprt mod = cast_to(math_handler_.handle_fmod(x, y, no_node), type);
  const exprt zero = gen_zero(type);
  const exprt one = cast_to(from_double(1.0, double_type()), type);
  const exprt half = cast_to(from_double(0.5, double_type()), type);
  const exprt quotient = numpy_element_op("Div", x, y, type);
  const exprt moved = python_expr::build_and(
    python_expr::build_notequal(mod, zero),
    python_expr::build_xor(
      python_expr::build_less_than(y, zero),
      python_expr::build_less_than(mod, zero)));
  const exprt exact =
    numpy_element_op("Div", python_expr::build_sub(x, mod, type), y, type);
  const exprt div = python_expr::build_if(
    moved, python_expr::build_sub(exact, one, type), exact);
  const exprt floor = floor_of(div);
  const exprt snapped = python_expr::build_if(
    python_expr::build_greater_than(
      python_expr::build_sub(div, floor, type), half),
    python_expr::build_add(floor, one, type),
    floor);
  const exprt signed_zero =
    cast_to(math_handler_.handle_copysign(zero, quotient, no_node), type);
  return python_expr::build_if(
    python_expr::build_equal(y, zero),
    quotient,
    python_expr::build_if(
      python_expr::build_equal(div, zero), signed_zero, snapped));
}

// `x op y` for one element pair, both already of `type`. Integer `//` and
// `%` by zero give 0, as NumPy does (with a warning, not an exception).
exprt python_converter::numpy_element_op(
  const std::string &op,
  const exprt &x,
  const exprt &y,
  const typet &type)
{
  if (op == "Pow")
    return cast_to(math_handler_.handle_power(x, y), type);
  const bool is_float = is_floatbv_type(scalar_probe_type(type));
  if (op == "Mod" && is_float)
    return numpy_float_remainder(x, y, type);
  if (op == "FloorDiv" && is_float)
    return numpy_float_floor_divide(x, y, type);
  exprt raw(python_frontend::map_operator(op, type), type);
  raw.copy_to_operands(x, y);
  if (op == "FloorDiv")
    raw = math_handler_.handle_floor_division(x, y, raw);
  else if (op == "Mod")
    raw = math_handler_.handle_int_modulo(x, y, raw);
  else
    return raw;
  return if_exprt(
    equality_exprt(y, from_integer(0, type)), from_integer(0, type), raw);
}

static exprt real_part(const exprt &value)
{
  return complex_part(value, "real");
}

static exprt imag_part(const exprt &value)
{
  return complex_part(value, "imag");
}

// NumPy's complex division (Smith's algorithm), whose zero divisor gives
// infinities and NaNs in IEEE arithmetic rather than Python's exception.
exprt python_converter::numpy_complex_quotient(
  const exprt &x,
  const exprt &y,
  const typet &dt)
{
  const nlohmann::json no_node;
  const auto op = [&](const char *name, const exprt &a, const exprt &b) {
    return numpy_element_op(name, a, b, dt);
  };
  const exprt a = cast_to(real_part(x), dt);
  const exprt b = cast_to(imag_part(x), dt);
  const exprt c = cast_to(real_part(y), dt);
  const exprt d = cast_to(imag_part(y), dt);
  const exprt abs_c = cast_to(math_handler_.handle_fabs(c, no_node), dt);
  const exprt abs_d = cast_to(math_handler_.handle_fabs(d, no_node), dt);
  // from_double keeps double precision whatever the type it is given.
  const exprt one = cast_to(from_double(1.0, double_type()), dt);
  const exprt ratio_c = op("Div", d, c);
  const exprt scale_c = op("Div", one, op("Add", c, op("Mult", d, ratio_c)));
  const exprt ratio_d = op("Div", c, d);
  const exprt scale_d = op("Div", one, op("Add", d, op("Mult", c, ratio_d)));
  const exprt c_larger = binary_relation_exprt(abs_c, ">=", abs_d);
  const exprt zero_divisor = and_exprt(
    equality_exprt(abs_c, gen_zero(dt)), equality_exprt(abs_d, gen_zero(dt)));
  const exprt real = if_exprt(
    zero_divisor,
    op("Div", a, abs_c),
    if_exprt(
      c_larger,
      op("Mult", op("Add", a, op("Mult", b, ratio_c)), scale_c),
      op("Mult", op("Add", op("Mult", a, ratio_d), b), scale_d)));
  const exprt imag = if_exprt(
    zero_divisor,
    op("Div", b, abs_c),
    if_exprt(
      c_larger,
      op("Mult", op("Sub", b, op("Mult", a, ratio_c)), scale_c),
      op("Mult", op("Sub", op("Mult", b, ratio_d), a), scale_d)));
  return make_complex(real, imag);
}

// `x op y` for one complex element pair, rounded to the result's type.
exprt python_converter::numpy_complex_element_op(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const typet &type)
{
  // complex64 computes at its component width: a double result would overflow
  // and round where NumPy's does not.
  const typet dt =
    is_complex64_type(type) ? typet(float_type()) : typet(double_type());
  const exprt x = promote_to_complex(lhs);
  const exprt y = promote_to_complex(rhs);
  const auto real_op = [&](const char *name, const exprt &a, const exprt &b) {
    return numpy_element_op(name, cast_to(a, dt), cast_to(b, dt), dt);
  };
  // Negation is by component: a product with -1 would turn an infinity to NaN.
  if (op == "USub" || op == "UAdd")
    return complex_as_element(
      real_part(complex_handler_.handle_unary_op(op, x)),
      imag_part(complex_handler_.handle_unary_op(op, x)),
      type);
  exprt result;
  if (op == "Div")
    result = numpy_complex_quotient(x, y, dt);
  else if (op == "Mult")
    result = make_complex(
      real_op(
        "Sub",
        real_op("Mult", real_part(x), real_part(y)),
        real_op("Mult", imag_part(x), imag_part(y))),
      real_op(
        "Add",
        real_op("Mult", real_part(x), imag_part(y)),
        real_op("Mult", imag_part(x), real_part(y))));
  else
    result = make_complex(
      real_op(op.c_str(), real_part(x), real_part(y)),
      real_op(op.c_str(), imag_part(x), imag_part(y)));
  return complex_as_element(real_part(result), imag_part(result), type);
}

// `lhs op rhs` into an array of `type`, row by row; a number operand is
// applied to every element.
exprt python_converter::numpy_elementwise(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const typet &type)
{
  if (is_complex_type(type))
    return numpy_complex_element_op(op, lhs, rhs, type);
  if (!type.is_array())
  {
    // Narrow integers are computed at 64 bits and wrapped by the cast back, as
    // the operators would otherwise promote them to `int` under the array.
    const type2tc kind = scalar_probe_type(type);
    const bool narrow = is_bv_type(kind) && kind->get_width() < 64;
    if (!narrow)
      return numpy_element_op(op, cast_to(lhs, type), cast_to(rhs, type), type);
    const typet wide = long_long_int_type();
    return typecast_exprt(
      numpy_element_op(
        op,
        cast_to(cast_to(lhs, type), wide),
        cast_to(cast_to(rhs, type), wide),
        wide),
      type);
  }
  BigInt length;
  to_integer(to_array_type(type).size(), length);
  const typet index_type = size_type();
  const std::size_t rank = array_rank(type);
  expr2tc result = gen_zero(migrate_type(type));
  for (long long i = 0; i < length.to_int64(); ++i)
  {
    // An operand with fewer axes, or extent 1 on this one, is broadcast.
    const auto row = [&](const exprt &operand) -> exprt {
      if (array_rank(operand.type()) < rank)
        return operand;
      BigInt extent;
      to_integer(to_array_type(operand.type()).size(), extent);
      return index_exprt(
        operand,
        from_integer(extent == 1 ? 0 : i, index_type),
        operand.type().subtype());
    };
    expr2tc value;
    migrate_expr(
      numpy_elementwise(op, row(lhs), row(rhs), type.subtype()), value);
    result = with2tc(
      result->type, result, from_integer(BigInt(i), size_type2()), value);
  }
  return migrate_expr_back(result);
}

// The elements of a numeric operand, a number being its own one element.
static std::vector<exprt> flat_elements(const exprt &operand)
{
  if (!operand.type().is_array())
    return {operand};
  std::vector<exprt> elements;
  BigInt length;
  to_integer(to_array_type(operand.type()).size(), length);
  for (long long i = 0; i < length.to_int64(); ++i)
    for (const exprt &e : flat_elements(index_exprt(
           operand, from_integer(i, size_type()), operand.type().subtype())))
      elements.push_back(e);
  return elements;
}

// An integer raised to a negative integer power is NumPy's ValueError, raised
// when the operation runs.
void python_converter::guard_negative_exponents(
  const exprt &exponents,
  const locationt &location)
{
  exprt negative = false_exprt();
  for (const exprt &e : flat_elements(exponents))
    negative =
      or_exprt(negative, binary_relation_exprt(e, "<", gen_zero(e.type())));
  if (!can_emit_runtime_guard())
    throw std::runtime_error(
      "TypeError: an integer numpy power is only supported where its "
      "exponent check can run");
  emit_guarded_raise(
    negative,
    "ValueError",
    "Integers to negative integer powers are not allowed.",
    location);
}

// Whether a 64-bit scalar @p node came out of NumPy, its value bound to a name
// at most through Python arithmetic.
bool python_converter::is_numpy_valued_node(const nlohmann::json &node) const
{
  const std::string kind = node.value("_type", "");
  if (kind == "Subscript")
  {
    const nlohmann::json *base = &node["value"];
    while (base->value("_type", "") == "Subscript")
      base = &(*base)["value"];
    return base->value("_type", "") == "Name" &&
           numpy_array_symbols_.contains(
             resolve_name_symbol_id(base->value("id", "")));
  }
  if (kind == "Call")
  {
    const nlohmann::json &func = node["func"];
    return func.value("_type", "") == "Attribute" &&
           (is_numpy_valued_node(func["value"]) ||
            (func["value"].value("_type", "") == "Name" &&
             (is_imported_numpy_module_alias(
                *ast_json, func["value"].value("id", "")) ||
              numpy_array_symbols_.contains(
                resolve_name_symbol_id(func["value"].value("id", ""))))));
  }
  if (kind == "BinOp")
    return is_numpy_valued_node(node["left"]) ||
           is_numpy_valued_node(node["right"]);
  if (kind != "Name")
    return false;
  const nlohmann::json decl = json_utils::find_var_decl(
    node.value("id", ""), current_function_name(), *ast_json);
  return decl.contains("value") && decl["value"].is_object() &&
         decl["value"].value("id", "") != node.value("id", "") &&
         is_numpy_valued_node(decl["value"]);
}

bool python_converter::is_weak_numpy_operand(
  const nlohmann::json &node,
  const typet &type) const
{
  if (type.is_array() || type_utils::is_numpy_scalar_type(type))
    return false;
  reject_rebound_numpy_scalar_name(node);
  return !is_numpy_valued_node(node);
}

// NumPy raises OverflowError for a Python integer the integer result cannot
// hold (NEP 50). Nil when the value fits or the check runs at run time.
exprt python_converter::raise_if_outside_numpy_integer(
  const exprt &value,
  const typet &element,
  const typet &result_type,
  const locationt &location)
{
  const auto dtype = numpy_dtype_of_element(element);
  if (!dtype || !dtype->is_integer() || dtype->bits == 64)
    return nil_exprt();
  const bool is_signed = dtype->kind == numpy_dtypet::kindt::signed_integer;
  const BigInt span =
    power(BigInt(2), is_signed ? dtype->bits - 1 : dtype->bits);
  const BigInt low = is_signed ? -span : BigInt(0);
  const std::string message =
    "Python integer out of bounds for " + dtype->name();
  BigInt constant;
  if (!to_integer(value, constant))
    return constant < low || constant >= span
             ? raise_in_expression("OverflowError", message, result_type)
             : exprt(nil_exprt());
  if (!can_emit_runtime_guard())
    throw std::runtime_error(
      "TypeError: a Python integer operand of a narrow numpy integer is only "
      "supported where its range check can run");
  const typet wide = long_long_int_type();
  const exprt wide_value = cast_to(value, wide);
  emit_guarded_raise(
    or_exprt(
      binary_relation_exprt(wide_value, "<", from_integer(low, wide)),
      binary_relation_exprt(wide_value, ">=", from_integer(span, wide))),
    "OverflowError",
    message,
    location);
  return nil_exprt();
}

// NumPy compares a narrow float with a Python float in the narrow type.
void python_converter::cast_weak_float_compare(
  const std::string &op,
  exprt &lhs,
  exprt &rhs,
  const nlohmann::json &left,
  const nlohmann::json &right) const
{
  static const std::set<std::string> comparisons = {
    "Eq", "NotEq", "Lt", "LtE", "Gt", "GtE"};
  if (!comparisons.contains(op))
    return;
  if (!is_float_operand(lhs) || !is_float_operand(rhs))
    return;
  if (
    type_utils::is_numpy_scalar_type(lhs.type()) &&
    is_weak_numpy_operand(right, rhs.type()))
    rhs = cast_to(rhs, lhs.type());
  else if (
    type_utils::is_numpy_scalar_type(rhs.type()) &&
    is_weak_numpy_operand(left, lhs.type()))
    lhs = cast_to(lhs, rhs.type());
}

// Element-wise arithmetic, `%`, `**` and bitwise operators between numeric
// NumPy arrays and numbers, broadcast as NumPy does. Nil for any other
// operand pair.
exprt python_converter::numpy_array_arithmetic(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &left,
  const nlohmann::json &right,
  const locationt &location)
{
  const auto shapes = elementwise_shapes(op, lhs, rhs);
  if (!shapes)
    return nil_exprt();
  const std::optional<std::vector<long long>> shape =
    broadcast_shapes(shapes->first, shapes->second);
  if (!shape)
    return raise_in_expression(
      "ValueError",
      "operands could not be broadcast together with shapes " +
        shape_text(shapes->first) + " " + shape_text(shapes->second) + " ",
      lhs.type().is_array() ? lhs.type() : rhs.type());
  const typet &lhs_leaf = leaf_type(lhs.type());
  const typet &rhs_leaf = leaf_type(rhs.type());
  const numpy_operandt lhs_operand{
    *numpy_dtype_of_element(lhs_leaf), is_weak_numpy_operand(left, lhs.type())};
  const numpy_operandt rhs_operand{
    *numpy_dtype_of_element(rhs_leaf),
    is_weak_numpy_operand(right, rhs.type())};
  const typet result_leaf =
    elementwise_result_type(op, lhs_operand, rhs_operand);
  const typet result_type = shaped_type(result_leaf, *shape);
  for (const auto *weak : {&lhs_operand, &rhs_operand})
  {
    const exprt &value = weak == &lhs_operand ? lhs : rhs;
    if (!weak->weak || !weak->dtype.is_integer())
      continue;
    const exprt raised =
      raise_if_outside_numpy_integer(value, result_leaf, result_type, location);
    if (!raised.is_nil())
      return raised;
  }
  reject_unmodelled_complex_operator(op, result_leaf);
  const bool float_result = is_floatbv_type(scalar_probe_type(result_leaf));
  if (op == "Pow" && !float_result)
    guard_negative_exponents(rhs, location);
  if (
    bitwise_ops().contains(op) &&
    (float_result || is_complex_type(result_leaf)))
    return raise_in_expression(
      "TypeError",
      "ufunc '" + bitwise_ufunc(op) + "' not supported for the input types",
      result_type);
  return numpy_elementwise(op, lhs, rhs, result_type);
}

// Raises `exception` where the expression is evaluated, then yields a zero of
// `type` that no path after the raise reads.
exprt python_converter::raise_in_expression(
  const std::string &exception,
  const std::string &message,
  const typet &type)
{
  code_blockt block;
  block.copy_to_operands(code_expressiont(
    get_exception_handler().gen_exception_raise(exception, message)));
  block.copy_to_operands(
    code_expressiont(migrate_expr_back(gen_zero(migrate_type(type)))));
  side_effect_exprt value("statement_expression", type);
  value.copy_to_operands(block);
  return value;
}

static const typet &leaf_of(const typet &type)
{
  const typet *leaf = &type;
  while (leaf->is_array() || leaf->is_pointer())
    leaf = &leaf->subtype();
  return *leaf;
}

// A string array has no arithmetic, and a comparison of two complex arrays is
// element by element, which the scalar comparison below would not read.
static void reject_opaque_array_operator(
  const std::string &op,
  const typet &lhs,
  const typet &rhs)
{
  static const std::set<std::string> comparisons = {
    "Eq", "NotEq", "Lt", "LtE", "Gt", "GtE"};
  const bool strings = type_utils::is_numpy_string_array(lhs) ||
                       type_utils::is_numpy_string_array(rhs);
  const bool complex = type_utils::is_numpy_complex_array(lhs) ||
                       type_utils::is_numpy_complex_array(rhs);
  if (strings || (complex && comparisons.contains(op)))
    throw std::runtime_error(
      "TypeError: numpy element-wise '" + op + "' over a " +
      (strings ? "string" : "complex") + " array is not supported");
}

static void reject_narrow_view_operand(const std::string &op, const typet &type)
{
  if (type.is_pointer() && type_utils::is_numpy_scalar_type(leaf_of(type)))
    throw std::runtime_error(
      "TypeError: numpy element-wise '" + op +
      "' over a view of a narrow dtype is not supported");
}

static bool is_numpy_uint64(const typet &type)
{
  const type2tc kind = scalar_probe_type(type);
  return is_unsignedbv_type(kind) &&
         type_utils::is_numpy_numeric_element(type) && kind->get_width() == 64;
}

static bool is_non_negative_constant(const exprt &value)
{
  BigInt constant;
  return !to_integer(value, constant) && constant >= 0;
}

// uint64 is stored as such but computed like int64 once it meets anything else.
static void reject_uint64_operator(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs)
{
  const bool left = is_numpy_uint64(leaf_of(lhs.type()));
  const bool right = is_numpy_uint64(leaf_of(rhs.type()));
  if (!left && !right)
    return;
  if (
    op == "LShift" || op == "RShift" ||
    (!(left && right) && !is_non_negative_constant(lhs) &&
     !is_non_negative_constant(rhs)))
    throw std::runtime_error(
      "TypeError: numpy element-wise '" + op +
      "' mixing uint64 with another type or shifting it is not supported");
}

// Operand pairs whose NumPy semantics the 64-bit lowering does not give.
static void reject_unmodelled_numeric_operator(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs)
{
  reject_narrow_view_operand(op, lhs.type());
  reject_narrow_view_operand(op, rhs.type());
  static const std::set<std::string> no_bool_form = {
    "Sub", "Mult", "Mod", "FloorDiv", "LShift", "RShift", "Pow"};
  if (
    is_bool_type(scalar_probe_type(leaf_of(lhs.type()))) &&
    is_bool_type(scalar_probe_type(leaf_of(rhs.type()))) &&
    no_bool_form.contains(op) &&
    (lhs.type().is_array() || rhs.type().is_array()))
    throw std::runtime_error(
      "TypeError: numpy element-wise '" + op +
      "' over two bool arrays is not supported");
  reject_uint64_operator(op, lhs, rhs);
}

// `a += b` keeps a's dtype and raises unless NumPy's same_kind rule allows it.
static void reject_unsafe_in_place_cast(
  const nlohmann::json &element,
  const typet &lhs,
  const typet &rhs)
{
  const auto rank = [](const typet &leaf) {
    if (is_complex_type(leaf))
      return 4;
    const type2tc kind = scalar_probe_type(leaf);
    if (is_floatbv_type(kind))
      return 3;
    if (is_signedbv_type(kind))
      return 2;
    return is_unsignedbv_type(kind) ? 1 : 0;
  };
  if (
    element.value("_type", "") == "AugAssign" && lhs.is_array() &&
    rank(leaf_of(rhs)) > rank(leaf_of(lhs)) &&
    (rhs.is_array() || is_complex_type(rhs)))
    throw std::runtime_error(
      "TypeError: an in-place numpy operation that cannot cast its result to "
      "the array's dtype is not supported");
}

// An array a method returns does not carry the receiver's element type.
void python_converter::reject_narrow_method_result_operands(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &left,
  const nlohmann::json &right)
{
  for (const nlohmann::json *operand : {&left, &right})
  {
    const exprt &value = operand == &left ? lhs : rhs;
    if (
      !value.type().is_array() || operand->value("_type", "") != "Call" ||
      (*operand)["func"].value("_type", "") != "Attribute" ||
      (*operand)["func"]["value"].value("_type", "") != "Name" ||
      !numpy_array_symbols_.contains(
        resolve_name_symbol_id((*operand)["func"]["value"].value("id", ""))))
      continue;
    const auto dtype = numpy_array_dtype((*operand)["func"]["value"]);
    if (dtype && dtype->is_integer() && dtype->bits < 64)
      throw std::runtime_error(
        "TypeError: numpy element-wise '" + op +
        "' over a method call on a narrow dtype is not supported");
  }
}

std::optional<exprt> python_converter::numpy_equality_result(
  const std::string &op,
  const nlohmann::json &element,
  const exprt &lhs,
  const exprt &rhs)
{
  if (op != "Eq" && op != "NotEq")
    return std::nullopt;
  if (element.value("numpy_array_result", false))
    if (
      const auto compared = numpy_string_elementwise_compare(element, lhs, rhs))
      return compared;
  reject_opaque_array_operator(op, lhs.type(), rhs.type());
  return std::nullopt;
}

// A read through a view stays out of the component-wise structure the complex
// handler builds, which symex would not dereference inside an assertion.
void python_converter::hoist_complex_view_reads(exprt &lhs, exprt &rhs)
{
  if (lhs.id() == "dereference")
    lhs = hoist_numpy_element(lhs);
  if (rhs.id() == "dereference")
    rhs = hoist_numpy_element(rhs);
}

exprt python_converter::numpy_or_array_operation(
  const std::string &op,
  exprt &lhs,
  exprt &rhs,
  const nlohmann::json &left,
  const nlohmann::json &right,
  const nlohmann::json &element)
{
  if (
    exprt raised = char_operand_type_error(op, lhs, rhs, left, right);
    raised.is_not_nil())
    return raised;
  cast_weak_float_compare(op, lhs, rhs, left, right);
  reject_opaque_array_operator(op, lhs.type(), rhs.type());
  reject_narrow_method_result_operands(op, lhs, rhs, left, right);
  reject_unmodelled_numeric_operator(op, lhs, rhs);
  reject_unsafe_in_place_cast(element, lhs.type(), rhs.type());
  if (
    type_utils::is_numpy_scalar_type(lhs.type()) ||
    type_utils::is_numpy_scalar_type(rhs.type()))
  {
    const exprt scalar = numpy_array_arithmetic(
      op, lhs, rhs, left, right, get_location_from_decl(element));
    if (!scalar.is_nil())
      return scalar;
  }
  if (lhs.type().is_array() || rhs.type().is_array())
    return handle_array_operations(op, lhs, rhs, left, right, element);
  // A `str` parameter is a char pointer, which the array gate above misses.
  return str_arithmetic_type_error(op, lhs, rhs);
}

static bool is_str_operand_type(const typet &t)
{
  return (t.is_array() && is_char_element(t.subtype())) ||
         type_utils::is_string_type(t);
}

static const char *str_or_bytes_name(const typet &t)
{
  if (is_str_operand_type(t))
    return "str";
  return type_utils::is_bytes_array(t) ? "bytes" : nullptr;
}

// `str` has no arithmetic beyond `+` (below) or ordering against anything
// but `str`; `*` is string repetition and is handled elsewhere. Reaching
// generic arithmetic with a char-array operand otherwise asserts
// internally or silently verifies a program CPython rejects.
exprt python_converter::str_arithmetic_type_error(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs)
{
  static const std::map<std::string, std::string> arith_symbols = {
    {"Sub", "-"},
    {"Div", "/"},
    {"FloorDiv", "//"},
    {"Pow", "**"},
    {"MatMult", "@"},
    {"BitAnd", "&"},
    {"BitOr", "|"},
    {"BitXor", "^"},
    {"LShift", "<<"},
    {"RShift", ">>"}};
  const auto arith_it = arith_symbols.find(op);
  static const std::set<std::string> ordering_ops = {"Lt", "LtE", "Gt", "GtE"};
  const bool is_ordering = ordering_ops.contains(op);
  if (arith_it == arith_symbols.end() && !is_ordering)
    return nil_exprt();

  const bool lhs_char = is_str_operand_type(lhs.type());
  const bool rhs_char = is_str_operand_type(rhs.type());
  const char *lhs_seq = str_or_bytes_name(lhs.type());
  const char *rhs_seq = str_or_bytes_name(rhs.type());
  if (lhs_seq && rhs_seq && !is_ordering)
    return get_exception_handler().gen_exception_raise(
      "TypeError",
      "unsupported operand type(s) for " + arith_it->second + ": '" + lhs_seq +
        "' and '" + rhs_seq + "'");
  if (lhs_char == rhs_char)
    return nil_exprt();

  const exprt &other = lhs_char ? rhs : lhs;
  // Float ordering is already handled by handle_float_vs_string.
  const std::string cat = get_python_type_category(other.type());
  if (
    cat == "string" || cat.empty() ||
    (is_ordering && is_floatbv_type(scalar_probe_type(other.type()))))
    return nil_exprt();

  const std::string lhs_name = type_handler_.get_python_type_name(lhs.type());
  const std::string rhs_name = type_handler_.get_python_type_name(rhs.type());
  if (!is_ordering)
    return get_exception_handler().gen_exception_raise(
      "TypeError",
      "unsupported operand type(s) for " + arith_it->second + ": '" + lhs_name +
        "' and '" + rhs_name + "'");

  std::string lower_op = op;
  std::transform(
    lower_op.begin(), lower_op.end(), lower_op.begin(), [](unsigned char c) {
      return std::tolower(c);
    });
  const auto &sym = python_frontend::operator_map().at(lower_op);
  return get_exception_handler().gen_exception_raise(
    "TypeError",
    "'" + sym + "' not supported between instances of '" + lhs_name +
      "' and '" + rhs_name + "'");
}

// An element-wise operator between a numeric array and an operand
// numpy_array_arithmetic does not model is rejected rather than lowered as
// scalar arithmetic.
void python_converter::reject_unmodelled_array_arithmetic(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &element)
{
  if (
    !is_elementwise_op(op) ||
    (!numeric_array_shape(lhs.type()) && !numeric_array_shape(rhs.type())))
    return;
  std::ostringstream msg;
  msg << "TypeError: numpy element-wise '" << op
      << "' is not supported for these operands";
  const locationt loc = get_location_from_decl(element);
  if (!loc.is_nil())
    msg << " at " << loc.get_file() << ":" << loc.get_line();
  throw std::runtime_error(msg.str());
}

exprt python_converter::handle_array_operations(
  const std::string &op,
  exprt &lhs,
  exprt &rhs,
  const nlohmann::json &left,
  const nlohmann::json &right,
  const nlohmann::json &element)
{
  if (!lhs.type().is_array() && !rhs.type().is_array())
  {
    if (
      op == "Mult" && lhs.type().is_pointer() && rhs.type().is_pointer() &&
      !type_utils::is_string_type(lhs.type()) &&
      !type_utils::is_string_type(rhs.type()))
    {
      std::ostringstream msg;
      msg << "TypeError: arithmetic on numeric arrays is not supported "
             "(numpy broadcasting is not modelled)";
      const locationt loc = get_location_from_decl(element);
      if (!loc.is_nil())
        msg << " at " << loc.get_file() << ":" << loc.get_line();
      throw std::runtime_error(msg.str());
    }
    return nil_exprt();
  }

  // Before the element-wise lowering, which would take bytes for a numeric
  // array.
  const exprt str_error = str_arithmetic_type_error(op, lhs, rhs);
  if (!str_error.is_nil())
    return str_error;

  // Route bytes here early, since bytes and a numpy array share the same
  // underlying `array of long_long_int_type` representation.
  const exprt bytes = bytes_operation(op, lhs, rhs, element);
  if (!bytes.is_nil())
    return bytes;

  // Check for zero-length array comparisons
  if (
    string_handler_.is_zero_length_array(lhs) &&
    string_handler_.is_zero_length_array(rhs) && (op == "Eq" || op == "NotEq"))
  {
    // V.3: constant fold built in IREP2.
    return migrate_expr_back(op == "Eq" ? gen_true_expr() : gen_false_expr());
  }

  auto is_numeric_type = [](const typet &t) {
    const type2tc kind = scalar_probe_type(t);
    return is_bv_type(kind) || is_floatbv_type(kind);
  };

  auto is_char_array = [](const typet &t) {
    return t.is_array() && is_char_element(t.subtype());
  };
  auto is_list_model_type = [this](const typet &t) {
    if (type_handler::is_list_type(t))
      return true;
    if (t.is_pointer() && type_handler::is_list_type(ns.follow(t.subtype())))
      return true;
    return false;
  };

  const exprt elementwise = numpy_array_arithmetic(
    op, lhs, rhs, left, right, get_location_from_decl(element));
  if (!elementwise.is_nil())
    return elementwise;

  // For direct Python binary operators over arrays, keep behaviour explicit
  // and conservative: broadcasting is not modelled in this path.
  if ((op == "Add" || op == "Mult"))
  {
    const bool lhs_numeric_array = lhs.type().is_array() &&
                                   is_numeric_type(lhs.type().subtype()) &&
                                   !is_char_array(lhs.type());
    const bool rhs_numeric_array = rhs.type().is_array() &&
                                   is_numeric_type(rhs.type().subtype()) &&
                                   !is_char_array(rhs.type());

    if (op == "Add" && rhs_numeric_array && !lhs.type().is_array())
    {
      std::ostringstream msg;
      msg << "TypeError: arithmetic on numeric arrays is not supported "
             "(numpy broadcasting is not modelled)";
      const locationt loc = get_location_from_decl(element);
      if (!loc.is_nil())
        msg << " at " << loc.get_file() << ":" << loc.get_line();
      throw std::runtime_error(msg.str());
    }
    if (op == "Mult" && rhs_numeric_array && !lhs.type().is_array())
    {
      std::ostringstream msg;
      msg << "TypeError: arithmetic on numeric arrays is not supported "
             "(numpy broadcasting is not modelled)";
      const locationt loc = get_location_from_decl(element);
      if (!loc.is_nil())
        msg << " at " << loc.get_file() << ":" << loc.get_line();
      throw std::runtime_error(msg.str());
    }

    // Keep unsupported combinations explicit and deterministic.
    if (op == "Mult" && lhs_numeric_array && rhs_numeric_array)
    {
      std::ostringstream msg;
      msg << "TypeError: arithmetic on numeric arrays is not supported "
             "(numpy broadcasting is not modelled)";
      const locationt loc = get_location_from_decl(element);
      if (!loc.is_nil())
        msg << " at " << loc.get_file() << ":" << loc.get_line();
      throw std::runtime_error(msg.str());
    }

    // Defensive guard for list-model arrays (e.g. 2D numpy lowering) to avoid
    // falling through to generic arithmetic paths that assert internally.
    if (
      op == "Mult" && is_list_model_type(lhs.type()) &&
      is_list_model_type(rhs.type()))
    {
      std::ostringstream msg;
      msg << "TypeError: arithmetic on numeric arrays is not supported "
             "(numpy broadcasting is not modelled)";
      const locationt loc = get_location_from_decl(element);
      if (!loc.is_nil())
        msg << " at " << loc.get_file() << ":" << loc.get_line();
      throw std::runtime_error(msg.str());
    }
  }

  // NumPy element-wise integer modulo. `ndarray % scalar` previously fell
  // through to generic arithmetic (pointer-modulo on the array) and crashed the
  // SMT backend (#5498). Model `numeric_array % scalar` with per-element
  // floored modulo; reject the broadcasting forms that are not modelled
  // (scalar % array, array % array, non-constant-size or float arrays) cleanly.
  if (op == "Mod")
  {
    const bool lhs_numeric_array = lhs.type().is_array() &&
                                   is_numeric_type(lhs.type().subtype()) &&
                                   !is_char_array(lhs.type());
    const bool rhs_numeric_array = rhs.type().is_array() &&
                                   is_numeric_type(rhs.type().subtype()) &&
                                   !is_char_array(rhs.type());

    if (lhs_numeric_array || rhs_numeric_array)
    {
      std::ostringstream msg;
      msg << "TypeError: NumPy array modulo broadcasting is not modelled";
      const locationt loc = get_location_from_decl(element);
      if (!loc.is_nil())
        msg << " at " << loc.get_file() << ":" << loc.get_line();
      throw std::runtime_error(msg.str());
    }
  }
  reject_unmodelled_array_arithmetic(op, lhs, rhs, element);

  // Handle string concatenation -- only valid for char-arrays. Numeric
  // arrays (e.g. ``np.array([1, 2, 3])``, modelled as ``long int [N]``)
  // reaching this path via ``a + n`` previously got force-cast to char*
  // and fed to __python_str_concat, which then crashed the bitwuzla
  // mk_store on the sort-width mismatch. Reject numeric-array arithmetic
  // explicitly: broadcasting is unsupported.
  if (op == "Add")
  {
    const bool lhs_char = is_char_array(lhs.type());
    const bool rhs_char = is_char_array(rhs.type());
    if (!lhs_char && !rhs_char)
    {
      std::ostringstream msg;
      msg << "TypeError: arithmetic on numeric arrays is not supported "
             "(numpy broadcasting is not modelled)";
      const locationt loc = get_location_from_decl(element);
      if (!loc.is_nil())
        msg << " at " << loc.get_file() << ":" << loc.get_line();
      throw std::runtime_error(msg.str());
    }
    // `str + <non-str>` (e.g. `1 + "s"`) is a Python TypeError. The
    // concatenation promotion below is only valid when the non-array operand is
    // itself a character (a 1-char string from indexing/chr(), which
    // get_python_type_category tags "string"); a genuine number is a type
    // error. Raise a catchable TypeError so it can escape main() or be caught,
    // instead of falling into string concatenation, which crashes reading the
    // numeric operand's AST value as a string (issue #5904).
    if (lhs_char != rhs_char)
    {
      const exprt &other = lhs_char ? rhs : lhs;
      const std::string cat = get_python_type_category(other.type());
      // Only raise for a *definitively* non-string operand (numeric, list,
      // bytes). An empty category is an unannotated any_type (void*) whose real
      // type is unknown here — a genuinely-str value flows through the
      // concatenation path fine, so do not misfire a TypeError on it.
      if (cat != "string" && !cat.empty())
        return get_exception_handler().gen_exception_raise(
          "TypeError",
          "unsupported operand type(s) for +: '" +
            type_handler_.get_python_type_name(lhs.type()) + "' and '" +
            type_handler_.get_python_type_name(rhs.type()) + "'");
    }
    return string_handler_.handle_string_concatenation_with_promotion(
      lhs, rhs, left, right);
  }

  return nil_exprt();
}

/// Equality of two container members, which CPython takes as `a is b or
/// a == b`. A NaN equals itself; whether two variables hold one NaN object is
/// not tracked, so the model leaves that open.
expr2tc python_converter::member_equal(const expr2tc &a, const expr2tc &b) const
{
  const expr2tc equal = equality2tc(a, b);
  if (!is_floatbv_type(a->type) || !is_floatbv_type(b->type))
    return equal;
  if (a == b && (is_symbol2t(a) || is_member2t(a)))
    return or2tc(equal, isnan2tc(a));

  const symbolt *model =
    symbol_table_.find_symbol("c:@F@__ESBMC_float_is_or_eq");
  assert(model);
  return side_effect_function_call2tc(
    get_bool_type(),
    symbol_expr2tc(*model),
    {typecast2tc(double_type2(), a), typecast2tc(double_type2(), b)});
}

/// The strict order and equality of two tuple components that are numbers (a
/// mixed int/float pair by exact value) or strs (by content). False for any
/// other pair.
bool python_converter::scalar_order(
  exprt a,
  exprt b,
  const nlohmann::json &element,
  expr2tc &lt,
  expr2tc &eq)
{
  if (has_number_kind(a.type()) && has_number_kind(b.type()))
  {
    lt = exact_int_float_relation("Lt", a, b);
    eq = exact_int_float_relation("Eq", a, b);
    if (lt)
      return true;
    if (a.type() != b.type())
    {
      const typet common = common_number_type(a.type(), b.type());
      a = typecast_exprt(a, common);
      b = typecast_exprt(b, common);
    }
    expr2tc a2;
    expr2tc b2;
    migrate_expr(a, a2);
    migrate_expr(b, b2);
    lt = lessthan2tc(a2, b2);
    eq = member_equal(a2, b2);
    return true;
  }
  if (
    !type_utils::is_string_type(a.type()) ||
    !type_utils::is_string_type(b.type()))
    return false;

  // handle_string_comparison folds the relation, or rewrites its operands to
  // strcmp(a, b) and 0 and returns nil.
  auto relation = [&](const std::string &op) -> expr2tc {
    exprt l = a;
    exprt r = b;
    exprt folded = handle_string_comparison(op, l, r, element);
    expr2tc result;
    expr2tc l2;
    expr2tc r2;
    if (!folded.is_nil())
    {
      migrate_expr(folded, result);
      return result;
    }
    migrate_expr(l, l2);
    migrate_expr(r, r2);
    if (op == "Lt")
      return lessthan2tc(l2, r2);
    return equality2tc(l2, r2);
  };
  lt = relation("Lt");
  eq = relation("Eq");
  return true;
}

/// The index of the first component pair, within the common prefix of two
/// tuples, that is neither two numbers, two strs nor two tuples; SIZE_MAX if
/// there is none. When there is one, the operands are hoisted so that the
/// TypeError guard and the comparison read them once.
size_t python_converter::unordered_tuple_component(
  exprt &lhs,
  exprt &rhs,
  const nlohmann::json &element)
{
  const struct_typet &sa = to_struct_type(lhs.type());
  const struct_typet &sb = to_struct_type(rhs.type());
  const size_t m = std::min(sa.components().size(), sb.components().size());
  for (size_t k = 0; k < m; ++k)
  {
    const typet a = tuple_handler_->get_tuple_element(lhs, sa, k).type();
    const typet b = tuple_handler_->get_tuple_element(rhs, sb, k).type();
    const bool ordered =
      (has_number_kind(a) && has_number_kind(b)) ||
      (type_utils::is_string_type(a) && type_utils::is_string_type(b)) ||
      (tuple_handler_->is_tuple_type(a) && tuple_handler_->is_tuple_type(b));
    if (ordered)
      continue;
    if (!can_emit_runtime_guard())
      throw std::runtime_error(
        "ordering tuples with a component that has no order is not "
        "supported here");
    lhs = hoist_side_effecting_operand(lhs, element, "$tuple_cmp_lhs$");
    rhs = hoist_side_effecting_operand(rhs, element, "$tuple_cmp_rhs$");
    return k;
  }
  return SIZE_MAX;
}

/// Raise CPython's TypeError when two tuples tie on every component before
/// the pair at @p unordered, which has no order.
void python_converter::raise_on_unordered_tie(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  size_t unordered,
  const expr2tc &prefix_eq,
  const nlohmann::json &element)
{
  if (unordered == SIZE_MAX)
    return;
  const std::string lhs_name = type_handler_.get_python_type_name(
    tuple_handler_
      ->get_tuple_element(lhs, to_struct_type(lhs.type()), unordered)
      .type());
  const std::string rhs_name = type_handler_.get_python_type_name(
    tuple_handler_
      ->get_tuple_element(rhs, to_struct_type(rhs.type()), unordered)
      .type());
  std::string lower_op = op;
  std::transform(lower_op.begin(), lower_op.end(), lower_op.begin(), ::tolower);
  emit_guarded_raise(
    prefix_eq,
    "TypeError",
    "'" + python_frontend::operator_map().at(lower_op) +
      "' not supported between instances of '" + lhs_name + "' and '" +
      rhs_name + "'",
    get_location_from_decl(element));
}

/// `a + b` where an operand is a tuple struct. Nil when neither is one, or the
/// other operand's type is not one Python is known to reject or concatenate.
exprt python_converter::handle_tuple_add(
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &element)
{
  const bool lhs_is_tuple = tuple_handler_->is_tuple_type(lhs.type());
  const bool rhs_is_tuple = tuple_handler_->is_tuple_type(rhs.type());
  if (!lhs_is_tuple && !rhs_is_tuple)
    return nil_exprt();

  if (lhs_is_tuple != rhs_is_tuple)
  {
    const typet &other = lhs_is_tuple ? rhs.type() : lhs.type();
    if (type_handler::is_list_type(other))
      return concat_tuple_with_list(lhs, rhs, element);
    const type2tc other_kind = scalar_probe_type(other);
    if (lhs_is_tuple && (is_bv_type(other_kind) || is_floatbv_type(other_kind)))
      return get_exception_handler().gen_exception_raise(
        "TypeError",
        "can only concatenate tuple (not \"" +
          type_handler_.get_python_type_name(other) + "\") to tuple");
    return nil_exprt();
  }

  // Concatenation: (a, b) + (c, d) == (a, b, c, d).
  const auto &lhs_components = to_struct_type(lhs.type()).components();
  const auto &rhs_components = to_struct_type(rhs.type()).components();

  std::vector<typet> element_types;
  element_types.reserve(lhs_components.size() + rhs_components.size());
  for (const auto &c : lhs_components)
    element_types.push_back(c.type());
  for (const auto &c : rhs_components)
    element_types.push_back(c.type());

  struct_typet new_type =
    tuple_handler_->create_tuple_struct_type(element_types);

  // V.3: build the concatenated tuple value in IREP2. Each component is the
  // exact round-trip of a member_exprt over the migrated operand; the struct
  // literal is assembled via constant_struct2tc and back-migrated once.
  expr2tc lhs2;
  expr2tc rhs2;
  migrate_expr(lhs, lhs2);
  migrate_expr(rhs, rhs2);
  std::vector<expr2tc> members;
  members.reserve(lhs_components.size() + rhs_components.size());
  for (const auto &c : lhs_components)
    members.push_back(member2tc(migrate_type(c.type()), lhs2, c.get_name()));
  for (const auto &c : rhs_components)
    members.push_back(member2tc(migrate_type(c.type()), rhs2, c.get_name()));

  exprt result =
    migrate_expr_back(constant_struct2tc(migrate_type(new_type), members));

  if (element.contains("lineno"))
    result.location() = get_location_from_decl(element);
  return result;
}

exprt python_converter::concat_tuple_with_list(
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &element)
{
  // The result is a list either way, which is all the type probe needs.
  if (in_rhs_type_probe_)
    return gen_zero(type_handler_.get_list_type());
  if (!current_block || !safe_to_emit_side_effecting_statement())
    throw std::runtime_error(
      "concatenating a tuple and a list is not supported here");

  // In an and/or tail or a while test the guard must run where the operand is
  // evaluated, not once ahead of the statement.
  const bool lazy = in_lazy_operand_;
  code_blockt lazy_block;
  code_blockt *const saved_block = current_block;
  if (lazy)
    current_block = &lazy_block;

  const bool list_on_left = !tuple_handler_->is_tuple_type(lhs.type());
  const exprt left = hoist_side_effecting_operand(lhs, element, "$cat$");
  const exprt right = hoist_side_effecting_operand(rhs, element, "$cat$");
  const exprt &list = list_on_left ? left : right;
  const exprt &tuple = list_on_left ? right : left;

  python_list helper(*this, element);
  emit_guarded_raise(
    not_exprt(helper.build_is_tuple_call(list)),
    "TypeError",
    list_on_left ? "can only concatenate list (not \"tuple\") to list"
                 : "can only concatenate tuple (not \"list\") to tuple",
    get_location_from_decl(element));

  const exprt tuple_list =
    python_list::build_list_from_tuple(*this, tuple, element);
  const exprt result =
    list_on_left ? helper.build_concat_list_call(list, tuple_list, element)
                 : helper.build_concat_list_call(tuple_list, list, element);
  helper.build_mark_tuple_call(result);
  current_block = saved_block;
  if (!lazy)
    return result;

  code_expressiont value(result);
  value.location() = get_location_from_decl(element);
  lazy_block.copy_to_operands(value);
  side_effect_exprt guarded("statement_expression", result.type());
  guarded.copy_to_operands(lazy_block);
  guarded.location() = value.location();
  return guarded;
}

/// The result of an operator on two values that depends on their Python types
/// alone. Empty when it does not.
std::optional<exprt> python_converter::cross_type_result(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &left,
  const nlohmann::json &right,
  const nlohmann::json &element)
{
  const exprt error = operator_type_error(op, lhs, rhs, left, right);
  if (error.is_not_nil())
    return error;
  return cross_type_comparison(op, lhs, rhs, element);
}

/// A comparison of values of two different Python types, before the
/// dict/list/tuple/SMT-encoding paths that crash on mismatched operands (e.g.
/// float vs bytes, dict vs int, list vs int — issue #4628). `==`/`!=` fold to
/// False/True without coercion, except within the numeric tower
/// (bool/int/float/complex). A list and a tuple are compared, as tuple(<list>)
/// is modelled as a list object: folding `tuple([1, 2]) != (1, 2)` to True
/// would be wrong. Empty for any other pair or operator.
std::optional<exprt> python_converter::cross_type_comparison(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &element)
{
  static const std::set<std::string> ordering = {"Lt", "LtE", "Gt", "GtE"};
  const bool equality = op == "Eq" || op == "NotEq";
  const std::string lc = get_python_type_category(lhs.type());
  const std::string rc = get_python_type_category(rhs.type());
  if (
    (!equality && !ordering.contains(op)) || lc.empty() || rc.empty() ||
    lc == rc)
    return std::nullopt;
  if ((lc == "list" && rc == "tuple") || (lc == "tuple" && rc == "list"))
    return compare_tuple_with_list(op, lhs, rhs, element);
  if (!equality)
    return std::nullopt;
  // V.3: constant fold built in IREP2.
  return migrate_expr_back(op == "NotEq" ? gen_true_expr() : gen_false_expr());
}

/// A comparison of a list and a tuple. The list may hold what tuple(...)
/// builds: they are equal when it is marked as a tuple and holds the same
/// elements, since a list never equals a tuple, and only then ordered, as
/// Python raises TypeError ordering a list against a tuple. The tuple is copied
/// to a list marked as a tuple, which the list comparison tells apart from a
/// list.
exprt python_converter::compare_tuple_with_list(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &element)
{
  const bool list_on_left = !tuple_handler_->is_tuple_type(lhs.type());
  const exprt &list = list_on_left ? lhs : rhs;
  if (in_rhs_type_probe_)
    return gen_zero(bool_type());

  python_list helper(*this, element);
  const exprt held = hoist_side_effecting_operand(list, element, "$cmp$");
  const exprt tuple_list = python_list::build_list_from_tuple(
    *this, list_on_left ? rhs : lhs, element);
  helper.build_mark_tuple_call(tuple_list);
  if (op == "Eq" || op == "NotEq")
    return helper.compare(held, tuple_list, op);

  std::string lower_op = op;
  std::transform(lower_op.begin(), lower_op.end(), lower_op.begin(), ::tolower);
  emit_guarded_raise(
    not_exprt(helper.build_is_tuple_call(held)),
    "TypeError",
    "'" + python_frontend::operator_map().at(lower_op) +
      "' not supported between instances of '" +
      (list_on_left ? "list' and 'tuple'" : "tuple' and 'list'"),
    get_location_from_decl(element));
  return list_on_left ? helper.compare(held, tuple_list, op)
                      : helper.compare(tuple_list, held, op);
}

/// Strings, lists, dicts and tuples compare by content, numbers by value. A
/// tuple holds its lists and dicts by reference, which `equality2tc` would
/// compare (#13149, #13150).
expr2tc python_converter::tuple_member_equality(
  exprt li,
  exprt ri,
  const nlohmann::json &element)
{
  expr2tc eq2;
  const bool strings = type_utils::is_string_type(li.type()) &&
                       type_utils::is_string_type(ri.type());
  if (!strings && has_number_kind(li.type()) && has_number_kind(ri.type()))
  {
    expr2tc lt2;
    scalar_order(li, ri, element, lt2, eq2);
    return eq2;
  }
  if (
    tuple_handler_->is_tuple_type(li.type()) &&
    tuple_handler_->is_tuple_type(ri.type()))
    return tuple_equality(li, ri, element);
  eq2 = value_int_array_equality(li, ri);
  if (!is_nil_expr(eq2))
    return eq2;
  if (!strings && li.type() != ri.type())
    return expr2tc();
  // A nil equality is one the string comparison left to strcmp.
  exprt equality = nil_exprt();
  if (strings)
    equality = handle_string_comparison("Eq", li, ri, element);
  else if (type_handler::is_list_type(li.type()))
    equality = python_list(*this, element).compare(li, ri, "Eq");
  else if (dict_handler_->is_dict_type(ns.follow(li.type())))
    equality = dict_handler_->compare(li, ri, "Eq");
  if (!equality.is_nil())
  {
    migrate_expr(equality, eq2);
    return eq2;
  }
  expr2tc l2;
  expr2tc r2;
  migrate_expr(li, l2);
  migrate_expr(ri, r2);
  return equality2tc(l2, r2);
}

/// Equality of two tuples, member by member. Tuples of different arity, or
/// with a pair of members of unrelated types, are unequal, as in Python.
expr2tc python_converter::tuple_equality(
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &element)
{
  const struct_typet &lt = to_struct_type(lhs.type());
  const struct_typet &rt = to_struct_type(rhs.type());
  if (lt.components().size() != rt.components().size())
    return gen_false_expr();

  expr2tc result = gen_true_expr();
  for (size_t i = 0; i < lt.components().size(); i++)
  {
    const expr2tc eq = tuple_member_equality(
      tuple_handler_->get_tuple_element(lhs, lt, i),
      tuple_handler_->get_tuple_element(rhs, rt, i),
      element);
    if (is_nil_expr(eq))
      return gen_false_expr();
    result = and2tc(result, eq);
  }
  return result;
}

void python_converter::note_stored_tuple(const typet &type)
{
  if (tuple_handler::is_tuple_type(type))
    stored_tuples_.emplace(type_handler_.element_type_name(type), type);
}

exprt python_converter::stored_tuple_equality(
  const typet &a,
  const typet &b,
  const exprt &a_ptr,
  const exprt &b_ptr)
{
  const tuple_handler::equality told_by = tuple_handler::equality_of(a, b);
  if (told_by == tuple_handler::equality::members)
  {
    auto tuple_at = [](const exprt &ptr, const typet &type) {
      return python_expr::build_dereference(
        typecast_exprt(ptr, pointer_typet(type)), type);
    };
    return typecast_exprt(
      migrate_expr_back(
        tuple_equality(tuple_at(a_ptr, a), tuple_at(b_ptr, b), *ast_json)),
      int_type());
  }
  // The model tells tuples of one type, or of two sizes, by itself.
  if (
    a == b || type_byte_size(migrate_type(a), &ns) !=
                type_byte_size(migrate_type(b), &ns))
    return nil_exprt();
  return from_integer(
    told_by == tuple_handler::equality::never ? 0 : 3, int_type());
}

void python_converter::define_tuple_equality()
{
  symbolt *const model = symbol_table_.find_symbol("c:@F@__ESBMC_tuple_equal");
  symbolt *const flag =
    symbol_table_.find_symbol("c:@__ESBMC_tuples_by_member");
  if (!model || !flag)
    return;

  // The library only declares the function, so its parameters have no symbols.
  code_typet type;
  type.return_type() = int_type();
  std::vector<exprt> params;
  const typet pointer = pointer_typet(empty_typet());
  for (const char *const name : {"a", "a_type_id", "b", "b_type_id"})
  {
    const std::string id = model->id.as_string() + "@" + name;
    symbolt symbol = create_symbol(
      "", name, id, locationt(), params.size() % 2 ? size_type() : pointer);
    symbol.lvalue = symbol.is_parameter = symbol.file_local = true;
    code_typet::argumentt param(symbol.get_type());
    param.cmt_base_name(name);
    param.cmt_identifier(id);
    param.identifier(id);
    type.arguments().push_back(param);
    symbol_table_.add(symbol);
    params.push_back(symbol_expr(symbol));
  }
  model->set_type(type);

  code_blockt body;
  code_blockt *const outer = current_block;
  auto type_is = [](const exprt &id, const std::string &name) {
    return equality_exprt(
      id, from_integer(std::hash<std::string>{}(name), size_type()));
  };
  for (const auto &[a_name, a] : stored_tuples_)
    for (const auto &[b_name, b] : stored_tuples_)
    {
      code_blockt compare;
      current_block = &compare;
      code_returnt result;
      result.return_value() = stored_tuple_equality(a, b, params[0], params[2]);
      if (result.return_value().is_nil())
        continue;
      compare.copy_to_operands(result);
      code_ifthenelset branch;
      branch.cond() =
        and_exprt(type_is(params[1], a_name), type_is(params[3], b_name));
      branch.then_case() = compare;
      body.copy_to_operands(branch);
      flag->set_value(true_exprt());
    }
  current_block = outer;
  code_returnt other;
  other.return_value() = from_integer(2, int_type());
  body.copy_to_operands(other);
  model->set_value(body);
}

exprt python_converter::handle_tuple_operations(
  const std::string &op,
  exprt &lhs,
  exprt &rhs,
  const nlohmann::json &element)
{
  const bool lhs_is_tuple = tuple_handler_->is_tuple_type(lhs.type());
  const bool rhs_is_tuple = tuple_handler_->is_tuple_type(rhs.type());

  if (op == "Add")
    return handle_tuple_add(lhs, rhs, element);

  // Repetition: (a, b) * 3 == (a, b, a, b, a, b). Requires a constant
  // non-negative repeat count, since the result type must be known.
  if (op == "Mult" && (lhs_is_tuple || rhs_is_tuple))
  {
    exprt &tuple = lhs_is_tuple ? lhs : rhs;
    exprt &count = lhs_is_tuple ? rhs : lhs;

    const type2tc count_type = migrate_type(count.type());
    if (!count.is_constant() || !is_bv_type(count_type))
      return nil_exprt();

    BigInt n_big = binary2integer(
      to_constant_expr(count).value().c_str(), is_signedbv_type(count_type));
    if (n_big < 0)
      n_big = 0;
    const size_t n = n_big.to_int64();

    const auto &components = to_struct_type(tuple.type()).components();

    std::vector<typet> element_types;
    element_types.reserve(components.size() * n);
    for (size_t i = 0; i < n; ++i)
      for (const auto &c : components)
        element_types.push_back(c.type());

    struct_typet new_type =
      tuple_handler_->create_tuple_struct_type(element_types);

    // V.3: build the repeated tuple value in IREP2 (see the concat path above).
    expr2tc tuple2;
    migrate_expr(tuple, tuple2);
    std::vector<expr2tc> members;
    members.reserve(components.size() * n);
    for (size_t i = 0; i < n; ++i)
      for (const auto &c : components)
        members.push_back(
          member2tc(migrate_type(c.type()), tuple2, c.get_name()));

    exprt result =
      migrate_expr_back(constant_struct2tc(migrate_type(new_type), members));

    if (element.contains("lineno"))
      result.location() = get_location_from_decl(element);
    return result;
  }

  // Lexicographic ordering for tuples, lowered to element-wise comparisons
  // (the SMT backend has no struct ordering -- a raw `>` on a tuple struct
  // trips an is_signedbv assertion):
  //   (a0,a1,..) < (b0,b1,..)
  //     == a0<b0 or (a0==b0 and (a1<b1 or (a1==b1 and ...)))
  // Components may be integer/bool/float scalars (a mixed int/float pair is
  // compared by exact value, as in Python) or nested tuples (compared
  // recursively). Tuples of differing arity compare on the common prefix, with
  // the shorter tuple ordered first if the prefix is equal. Gt/LtE compare the
  // swapped operands; LtE/GtE negate the strict result. A str component
  // compares by content. A top-level pair with no order (instances, or a str
  // against an int) is reached only when the prefix before it ties, and then
  // raises TypeError; a nested one makes the whole comparison fall through.
  if (
    lhs_is_tuple && rhs_is_tuple &&
    (op == "Lt" || op == "LtE" || op == "Gt" || op == "GtE"))
  {
    lhs = hoist_side_effecting_operand(lhs, element, "$tuple_cmp$");
    rhs = hoist_side_effecting_operand(rhs, element, "$tuple_cmp$");
    bool ok = true;

    // Strict lexicographic less-than over the first `limit` components of two
    // tuple-typed expressions; `all_eq` receives their pairwise equality.
    std::function<expr2tc(const exprt &, const exprt &, size_t, expr2tc &)>
      lex_lt =
        [&](const exprt &ta, const exprt &tb, size_t limit, expr2tc &all_eq)
      -> expr2tc {
      const struct_typet &sa = to_struct_type(ta.type());
      const struct_typet &sb = to_struct_type(tb.type());
      const size_t na = sa.components().size();
      const size_t nb = sb.components().size();
      const size_t m = std::min({na, nb, limit});

      // Base: a proper prefix is strictly less than the longer tuple.
      // V.3: build the lexicographic compare in IREP2.
      expr2tc result = na < nb ? gen_true_expr() : gen_false_expr();
      all_eq = gen_true_expr();
      for (size_t k = m; k-- > 0;)
      {
        exprt ai = tuple_handler_->get_tuple_element(ta, sa, k);
        exprt bi = tuple_handler_->get_tuple_element(tb, sb, k);

        expr2tc lt;
        expr2tc eq;
        const bool ai_tuple = tuple_handler_->is_tuple_type(ai.type());
        const bool bi_tuple = tuple_handler_->is_tuple_type(bi.type());
        if (ai_tuple && bi_tuple)
        {
          expr2tc nested_eq;
          lt = lex_lt(ai, bi, SIZE_MAX, nested_eq);
          eq = tuple_equality(ai, bi, element);
        }
        else if (!scalar_order(ai, bi, element, lt, eq))
        {
          ok = false; // unsupported / mismatched component kinds
          return gen_false_expr();
        }

        // result = lt || (eq && result)
        result = or2tc(lt, and2tc(eq, result));
        all_eq = and2tc(eq, all_eq);
      }
      return result;
    };

    const size_t unordered = unordered_tuple_component(lhs, rhs, element);
    const bool swap = (op == "Gt" || op == "LtE");
    const bool negate = (op == "LtE" || op == "GtE");
    exprt &a = swap ? rhs : lhs;
    exprt &b = swap ? lhs : rhs;

    expr2tc prefix_eq;
    exprt result = migrate_expr_back(lex_lt(a, b, unordered, prefix_eq));
    if (!ok)
      return nil_exprt(); // a non-orderable component: leave unchanged

    raise_on_unordered_tie(op, lhs, rhs, unordered, prefix_eq, element);

    if (negate)
    {
      exprt n("not", bool_type());
      n.copy_to_operands(result);
      result = std::move(n);
    }
    result.location() = get_location_from_decl(element);
    return result;
  }

  // Equality, lowered element-wise so string members compare by content
  // (strcmp): tuples store their strings as char* (#5571), and the native
  // struct equality the comparison would otherwise fall through to compares
  // those members by pointer identity. Members of unrelated types make the
  // pair unequal, as in Python; differing arity likewise.
  if (lhs_is_tuple && rhs_is_tuple && (op == "Eq" || op == "NotEq"))
  {
    // A call runs once, not once per member read (#13148).
    lhs = hoist_side_effecting_operand(lhs, element, "$tuple_cmp$");
    rhs = hoist_side_effecting_operand(rhs, element, "$tuple_cmp$");
    expr2tc result2 = tuple_equality(lhs, rhs, element);
    if (op == "NotEq")
      result2 = is_false(result2) ? gen_true_expr() : not2tc(result2);
    exprt result = migrate_expr_back(result2);
    result.location() = get_location_from_decl(element);
    return result;
  }

  return nil_exprt();
}

bool python_converter::is_definite_non_list_addend(
  const typet &type,
  const nlohmann::json &element) const
{
  const type2tc kind = scalar_probe_type(type);
  if (
    is_bv_type(kind) || is_floatbv_type(kind) ||
    type_utils::is_string_type(type))
    return true;
  return get_tuple_handler().is_tuple_type(ns.follow(type)) &&
         element.value("_type", "") != "AugAssign";
}

/// Whether @p call calls a function of @p ast annotated to return a set: its
/// result compares by elements, as a set display does (#13412).
static bool
call_returns_set(const nlohmann::json &call, const nlohmann::json &ast)
{
  if (
    call.value("_type", "") != "Call" || !call.contains("func") ||
    call["func"].value("_type", "") != "Name")
    return false;
  const nlohmann::json def =
    json_utils::try_find_function(ast["body"], call["func"].value("id", ""));
  return !def.is_null() && def.contains("returns") &&
         type_utils::is_set_annotation(def["returns"]);
}

exprt python_converter::handle_list_operations(
  const std::string &op,
  exprt &lhs,
  exprt &rhs,
  const nlohmann::json &left,
  const nlohmann::json &right,
  const nlohmann::json &element)
{
  typet list_type = type_handler_.get_list_type();

  // Resolve function calls that return lists to temporary variables
  auto resolve_list_call =
    [&](exprt &expr, const nlohmann::json &node) -> bool {
    // Check if this is a side effect function call
    if (expr.id().as_string() != "sideeffect")
      return false;

    if (expr.get("statement") != "function_call")
      return false;

    if (!type_handler::is_list_type(expr.type()))
      return false;

    locationt location = get_location_from_decl(element);

    // Create temporary variable for the list
    symbolt &tmp_var_symbol = create_tmp_symbol(
      element, "tmp_func_ret", list_type, gen_zero(list_type));
    tmp_var_symbol.is_set = call_returns_set(node, ast());

    // Declare the temporary
    code_declt tmp_var_decl(symbol_expr(tmp_var_symbol));
    tmp_var_decl.location() = location;
    current_block->copy_to_operands(tmp_var_decl);

    // Build function call statement from side effect expression
    side_effect_expr_function_callt &side_effect =
      to_side_effect_expr_function_call(expr);

    code_function_callt call;
    call.function() = side_effect.function();
    call.arguments() = side_effect.arguments();
    call.lhs() = symbol_expr(tmp_var_symbol);
    call.type() = list_type;
    call.location() = std::move(location);

    current_block->copy_to_operands(call);

    element_type_registry_.assign_from(
      returned_list_id(expr), tmp_var_symbol.id.as_string());
    // Replace expr with the temp variable
    expr = symbol_expr(tmp_var_symbol);
    return true;
  };

  // Resolve both sides if they are function calls
  resolve_list_call(lhs, left);
  resolve_list_call(rhs, right);

  // List comparison
  if (
    type_handler::is_list_type(lhs.type()) &&
    type_handler::is_list_type(rhs.type()) &&
    (op == "Eq" || op == "NotEq" || op == "Lt" || op == "LtE" || op == "Gt" ||
     op == "GtE"))
  {
    python_list list(*this, element);
    return list.typed_or_untyped_compare(lhs, rhs, op);
  }

  // List concatenation: also handle Any-typed (void*) right operand, which
  // occurs when iterating an untyped iterable (e.g. `for r in f()` with no
  // return annotation) and then concatenating with a typed list literal.
  if (
    type_handler::is_list_type(lhs.type()) && op == "Add" &&
    (type_handler::is_list_type(rhs.type()) || is_void_pointer(rhs.type())))
  {
    if (!type_handler::is_list_type(rhs.type()))
      rhs = typecast_exprt(rhs, list_type);
    python_list list(*this, element);
    return list.build_add_list_call(lhs, rhs, element);
  }

  // list + <definitely-non-list> is a Python TypeError ("can only concatenate
  // list ... to list") — only list + list concatenates. The concat case above
  // already consumed list and any-typed (void*) right operands, so raise a
  // catchable TypeError (uncaught -> VERIFICATION FAILED) for a definite
  // scalar/string right operand, or a tuple outside `+=` (which extends).
  // Unknown/other types are left untouched to avoid misfiring on imprecise
  // frontend typing (#6265).
  if (type_handler::is_list_type(lhs.type()) && op == "Add")
  {
    const typet &rt = rhs.type();
    if (is_definite_non_list_addend(rt, element))
      return get_exception_handler().gen_exception_raise(
        "TypeError",
        "can only concatenate list (not \"" +
          type_handler_.get_python_type_name(rt) + "\") to list");
  }

  // List repetition
  if (
    (type_handler::is_list_type(lhs.type()) ||
     type_handler::is_list_type(rhs.type())) &&
    op == "Mult")
  {
    const bool lhs_is_list = type_handler::is_list_type(lhs.type());
    const bool rhs_is_list = type_handler::is_list_type(rhs.type());
    // list * list is unsupported (Python raises TypeError); avoid routing to
    // repetition lowering, which expects an integer repeat count.
    if (lhs_is_list && rhs_is_list)
    {
      std::ostringstream msg;
      msg << "TypeError: arithmetic on numeric arrays is not supported "
             "(numpy broadcasting is not modelled)";
      const locationt loc = get_location_from_decl(element);
      if (!loc.is_nil())
        msg << " at " << loc.get_file() << ":" << loc.get_line();
      throw std::runtime_error(msg.str());
    }
    if (is_right)
      return nil_exprt();
    python_list list(*this, element);
    return list.build_repeat_list_call(left, right, lhs, rhs);
  }

  return nil_exprt();
}

exprt python_converter::handle_relational_type_mismatches(
  const std::string &op,
  exprt &lhs,
  exprt &rhs,
  const nlohmann::json &element)
{
  // Single character comparisons (including equality/inequality)
  if (type_utils::is_ordered_comparison(op) || op == "Eq" || op == "NotEq")
  {
    // Special handling. Reject cases where both operands are character arrays
    // (like chr(65) == "A") Todo: we should change the all expression to a
    // correct format in future.
    bool both_arrays = lhs.type().is_array() && rhs.type().is_array();

    // If both operands are strings (including char pointers), skip single-char
    // comparison and let the string comparison path handle it (strcmp).
    bool both_strings = type_utils::is_string_type(lhs.type()) &&
                        type_utils::is_string_type(rhs.type());

    if (!both_arrays && !both_strings)
    {
      exprt char_comp_result =
        string_handler_.handle_single_char_comparison(op, lhs, rhs);
      if (!char_comp_result.is_nil())
        return char_comp_result;
    }
  }

  // Float vs string comparisons
  bool lhs_is_float = is_float_operand(lhs);
  bool rhs_is_float = is_float_operand(rhs);
  bool lhs_is_str = type_utils::is_string_type(lhs.type());
  bool rhs_is_str = type_utils::is_string_type(rhs.type());

  if ((lhs_is_float && rhs_is_str) || (lhs_is_str && rhs_is_float))
  {
    exprt binary_expr(
      python_frontend::map_operator(op, bool_type()), bool_type());

    locationt loc = get_location_from_decl(element);
    if (loc.is_nil() || loc.get_line().empty())
    {
      if (!lhs.location().is_nil())
        loc = lhs.location();
      else if (!rhs.location().is_nil())
        loc = rhs.location();
    }
    binary_expr.location() = std::move(loc);

    return handle_float_vs_string(binary_expr, op);
  }

  return int_float_comparison(op, lhs, rhs, element);
}

/// A comparison of an int with a float, by exact value. For and/or the int is
/// promoted to the float type instead and nil is returned, as for any other
/// pair of operands.
exprt python_converter::int_float_comparison(
  const std::string &op,
  exprt &lhs,
  exprt &rhs,
  const nlohmann::json &element)
{
  // The exact relation reads each operand twice, so a call is hoisted first;
  // left alone it would be promoted by a rounding cast (`2**53 + 1 == 2.0**53`
  // holds then).
  const bool chained =
    element.contains("comparators") && element["comparators"].size() > 1;
  if (
    !chained && can_emit_operand_statement() && int_float_pair(lhs, rhs, true))
  {
    lhs = hoist_side_effecting_operand(lhs, element, "$cmp_lhs$");
    rhs = hoist_side_effecting_operand(rhs, element, "$cmp_rhs$");
  }
  if (const expr2tc exact = exact_int_float_relation(op, lhs, rhs); exact)
  {
    exprt result = migrate_expr_back(exact);
    return chained ? handle_chained_comparisons_logic(element, result) : result;
  }
  if (chained)
  {
    exprt reuse = nil_exprt();
    exprt bound = bound_int_float_relation(op, lhs, rhs, element, reuse);
    if (bound.is_not_nil())
      return handle_chained_comparisons_logic(element, bound, reuse);
  }

  if (is_float_operand(lhs) && is_integer_operand(rhs))
    rhs = typecast_exprt(rhs, lhs.type());
  else if (is_float_operand(rhs) && is_integer_operand(lhs))
    lhs = typecast_exprt(lhs, rhs.type());

  return nil_exprt();
}

exprt python_converter::handle_string_binary_operations(
  const std::string &op,
  exprt &lhs,
  exprt &rhs,
  const nlohmann::json &left,
  const nlohmann::json &right,
  const nlohmann::json &element)
{
  std::string lhs_type = type_handler_.type_to_string(lhs.type());
  std::string rhs_type = type_handler_.type_to_string(rhs.type());

  // Infer string types for equality comparisons
  if (
    (op == "Eq" || op == "NotEq") && ((lhs_type.empty() && rhs_type == "str") ||
                                      (rhs_type.empty() && lhs_type == "str")))
  {
    if (lhs_type.empty() && element.contains("left"))
    {
      const auto &lhs_expr = element["left"];
      if (
        (lhs_expr.contains("value") && lhs_expr["value"].is_string()) ||
        (lhs_expr.contains("id") && lhs_expr["id"].is_string()))
        lhs_type = "str";
    }
    else if (
      rhs_type.empty() && element.contains("comparators") &&
      element["comparators"].is_array() && !element["comparators"].empty())
    {
      const auto &rhs_expr = element["comparators"][0];
      if (
        (rhs_expr.contains("value") && rhs_expr["value"].is_string()) ||
        (rhs_expr.contains("id") && rhs_expr["id"].is_string()))
        rhs_type = "str";
    }
  }

  // Check for string literals in Add operations
  if (op == "Add")
  {
    if (
      element.contains("left") && element["left"].contains("value") &&
      element["left"]["value"].is_string())
      lhs_type = "str";

    if (
      element.contains("right") && element["right"].contains("value") &&
      element["right"]["value"].is_string())
      rhs_type = "str";

    if (!lhs_type.empty() || !rhs_type.empty())
    {
      if (lhs_type.empty())
        lhs_type = "str";
      if (rhs_type.empty())
        rhs_type = "str";
    }
  }

  // Check if both operands are strings
  bool lhs_is_string =
    (lhs_type == "str") || type_utils::is_string_type(lhs.type());
  bool rhs_is_string =
    (rhs_type == "str") || type_utils::is_string_type(rhs.type());

  if (
    (lhs_is_string && rhs_is_string) ||
    (op == "Mult" &&
     (lhs_is_string || rhs_is_string || type_utils::is_char_type(lhs.type()) ||
      type_utils::is_char_type(rhs.type()))))
  {
    return string_handler_.handle_string_operations(
      op, lhs, rhs, left, right, element);
  }

  return nil_exprt();
}

// A Python int is signed, so an unsigned operand meeting one (a len() result)
// is read as signed rather than the int read as unsigned: otherwise
// len(l) - 4 wraps (#10494). NumPy integers keep their own promotion rules.
// A declared fixed-width unsigned (uint64, ...) wraps under a ring operation,
// so the other operand converts to it whichever side it is on; a comparison,
// /, //, % or >> is computed exactly instead, so both widen one bit past it:
// uint64 n >= 2^63 is not negative and n > -1 holds. build_arithmetic_binop
// wraps a //, % or >> result back to the uint64.
static bool is_ring_op(const std::string &op)
{
  return op == "Add" || op == "Sub" || op == "Mult" || op == "LShift" ||
         op == "BitAnd" || op == "BitOr" || op == "BitXor";
}

static void read_as_signed(bool ring, exprt &unsigned_op, exprt &signed_op)
{
  const bool tagged = is_wrapping_unsigned(unsigned_op.type());
  if (tagged && ring)
  {
    signed_op = typecast_exprt(signed_op, unsigned_op.type());
    return;
  }
  const signedbv_typet wide(
    std::max(
      bv_width(unsigned_op.type()) + (tagged ? 1 : 0),
      bv_width(signed_op.type())));
  unsigned_op = typecast_exprt(unsigned_op, wide);
  if (tagged)
    signed_op = typecast_exprt(signed_op, wide);
}

static void read_as_python_int(const std::string &op, exprt &lhs, exprt &rhs)
{
  if (
    type_utils::is_numpy_numeric_element(lhs.type()) ||
    type_utils::is_numpy_numeric_element(rhs.type()))
    return;
  const bool ring = is_ring_op(op);
  const type2tc lhs_kind = scalar_probe_type(lhs.type());
  const type2tc rhs_kind = scalar_probe_type(rhs.type());
  // bool is an int subclass without arithmetic of its own: True + True is 2.
  if (
    is_bool_type(lhs_kind) && is_bool_type(rhs_kind) &&
    !type_utils::is_relational_op(op))
  {
    lhs = typecast_exprt(lhs, long_long_int_type());
    rhs = typecast_exprt(rhs, long_long_int_type());
  }
  else if (is_unsignedbv_type(lhs_kind) && is_signedbv_type(rhs_kind))
    read_as_signed(ring, lhs, rhs);
  else if (is_unsignedbv_type(rhs_kind) && is_signedbv_type(lhs_kind))
    read_as_signed(ring, rhs, lhs);
  else if (
    is_unsignedbv_type(lhs_kind) && is_unsignedbv_type(rhs_kind) &&
    !is_wrapping_unsigned(lhs.type()) && is_wrapping_unsigned(rhs.type()))
    lhs = typecast_exprt(lhs, rhs.type());
}

exprt python_converter::build_binary_expression(
  const std::string &op,
  exprt &lhs,
  exprt &rhs)
{
  const bool is_bitwise_op = op == "BitAnd" || op == "BitOr" ||
                             op == "BitXor" || op == "LShift" || op == "RShift";

  if (is_bitwise_op)
  {
    for (exprt *operand : {&lhs, &rhs})
    {
      const type2tc kind = scalar_probe_type(operand->type());
      if (is_floatbv_type(kind) || is_bool_type(kind))
        *operand = typecast_exprt(*operand, int_type());
    }
  }

  auto is_bv_or_bool = [](const type2tc &t) {
    return is_bv_type(t) || is_bool_type(t);
  };
  // bool_type2t::get_width() is the 8 bits of its storage.
  auto bit_width = [](const type2tc &t) -> unsigned {
    return is_bool_type(t) ? 1 : t->get_width();
  };

  read_as_python_int(op, lhs, rhs);

  // Reconcile the int/float and float/float-width mixes the arms below do
  // not cover, following the C usual arithmetic conversions (CPython agrees
  // for the shapes Python emits): the integer side converts to the float
  // type, the narrower float widens to the wider. Bitwise operands were
  // already coerced to int above, so no float reaches a bitwise op.
  {
    const type2tc lhs_kind = scalar_probe_type(lhs.type());
    const type2tc rhs_kind = scalar_probe_type(rhs.type());
    // Under --fixedbv a Python float is a fixedbv, not a floatbv; testing only
    // is_floatbv_type() left the int/float mix unreconciled there (#6567).
    const bool lhs_float = is_fractional_type(lhs_kind);
    const bool rhs_float = is_fractional_type(rhs_kind);
    if (lhs_float && is_bv_or_bool(rhs_kind))
      rhs = typecast_exprt(rhs, lhs.type());
    else if (rhs_float && is_bv_or_bool(lhs_kind))
      lhs = typecast_exprt(lhs, rhs.type());
    else if (lhs_float && rhs_float && lhs.type() != rhs.type())
    {
      // Distinct float types differ in width today (float16/32/64 only); an
      // equal-width different-format pair would fall through unreconciled.
      const unsigned lw = bit_width(lhs_kind);
      const unsigned rw = bit_width(rhs_kind);
      if (lw < rw)
        lhs = typecast_exprt(lhs, rhs.type());
      else if (rw < lw)
        rhs = typecast_exprt(rhs, lhs.type());
    }
  }

  const type2tc lhs_kind = scalar_probe_type(lhs.type());
  const type2tc rhs_kind = scalar_probe_type(rhs.type());

  // Adjust types for non-relational operations
  if (!type_utils::is_relational_op(op))
  {
    // Check for critical type incompatibilities
    const typet &lhs_type = lhs.type();
    const typet &rhs_type = rhs.type();

    // Check for bitvector width mismatch
    if (
      is_bv_or_bool(lhs_kind) && is_bv_or_bool(rhs_kind) &&
      (bit_width(lhs_kind) != bit_width(rhs_kind) ||
       is_signedbv_type(lhs_kind) != is_signedbv_type(rhs_kind)))
    {
      const typet &target_type =
        bit_width(lhs_kind) >= bit_width(rhs_kind) ? lhs_type : rhs_type;

      if (lhs.type() != target_type)
        lhs = typecast_exprt(lhs, target_type);
      if (rhs.type() != target_type)
        rhs = typecast_exprt(rhs, target_type);
    }
  }
  else if (
    (op == "Eq" || op == "NotEq" || op == "Lt" || op == "LtE" || op == "Gt" ||
     op == "GtE") &&
    is_bv_or_bool(lhs_kind) && is_bv_or_bool(rhs_kind) &&
    bit_width(lhs_kind) != bit_width(rhs_kind))
  {
    // Defensive normalization before SMT encoding: keep both operands with a
    // common bit-width to avoid backend assertion failures in comparisons.
    const unsigned common_width =
      std::max(bit_width(lhs_kind), bit_width(rhs_kind));
    const bool use_signed =
      is_signedbv_type(lhs_kind) || is_signedbv_type(rhs_kind);
    typet common_type;
    if (use_signed)
      common_type = signedbv_typet(common_width);
    else
      common_type = unsignedbv_typet(common_width);

    lhs = typecast_exprt(lhs, common_type);
    rhs = typecast_exprt(rhs, common_type);
  }

  // Determine result type
  typet type;
  if (type_utils::is_relational_op(op))
    type = bool_type();
  else if (op == "Div" || op == "div")
    type = double_type();
  else if (is_bitwise_op)
    type = lhs.type();
  else if (is_float_operand(lhs) || is_float_operand(rhs))
    type = is_float_operand(lhs) ? lhs.type() : rhs.type();
  else
    type = lhs.type();

  // Create expression
  exprt bin_expr(python_frontend::map_operator(op, type), type);

  // Set location
  if (lhs.is_symbol())
    bin_expr.location() = lhs.location();
  else if (rhs.is_symbol())
    bin_expr.location() = rhs.location();

  // Handle signed/unsigned promotion
  if (
    is_unsignedbv_type(scalar_probe_type(lhs.type())) &&
    is_signedbv_type(scalar_probe_type(rhs.type())))
    rhs.make_typecast(lhs.type());

  // Handle division promotion. A NumPy integer is converted to double before
  // it is divided, and with numpy imported any int here may be one.
  if (op == "Div" || op == "div")
    math_handler_.handle_float_division(
      lhs,
      rhs,
      bin_expr,
      std::ranges::none_of(module_ast_pool_, [](const auto &module) {
        return module.first.starts_with("numpy");
      }));

  // Add operands
  bin_expr.copy_to_operands(lhs, rhs);

  return python_expr::cast_to(bin_expr, type);
}
