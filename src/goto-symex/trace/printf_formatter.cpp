#include <goto-symex/trace/printf_formatter.h>
#include <map>
#include <optional>
#include <sstream>
#include <util/lang/c_types.h>
#include <util/config/config.h>
#include <irep2/irep2_utils.h>
#include <util/arith/arith_tools.h>
#include <util/arith/format_constant.h>
#include <util/arith/ieee_float.h>
#include <util/expr/type_byte_size.h>

const expr2tc
printf_formattert::make_type(const expr2tc &src, const type2tc &dest)
{
  // Callers test the result with is_constant_int2t, so fold on both paths --
  // an operand already of the target type may be constant only after folding.
  expr2tc tmp = src;
  if (src->type != dest)
    tmp = typecast2tc(dest, src);
  simplify(tmp);
  return tmp;
}

void printf_formattert::operator()(
  const std::string &_format,
  const std::list<expr2tc> &_operands)
{
  format = _format;
  operands = _operands;
}

void printf_formattert::print(std::ostream &out)
{
  format_pos = 0;
  next_operand = operands.begin();
  min_outlen = 0;
  max_outlen = 0;
  bounded = true;
  exact = true;
  percent_n.clear();

  try
  {
    while (!eol())
      process_char(out);
  }

  catch (eol_exception)
  {
  }
}

std::string printf_formattert::as_string()
{
  std::ostringstream stream;
  print(stream);
  return stream.str();
}

namespace
{
enum class length_modt
{
  NONE,
  HH,
  H,
  L,
  LL,
  J,
  Z,
  T,
  BIG_L,
};

struct conversiont
{
  bool left = false;
  bool plus = false;
  bool space = false;
  bool alt = false;
  bool zero = false;
  unsigned width = 0;
  std::optional<unsigned> precision;
};

// Pad to the field width (C11 7.21.6.1p4-6); zero padding goes after the
// sign or radix prefix.
std::string pad_field(
  const std::string &prefix,
  const std::string &body,
  const conversiont &conv,
  bool zero)
{
  const size_t len = prefix.length() + body.length();
  if (len >= conv.width)
    return prefix + body;
  const std::string fill(conv.width - len, zero && !conv.left ? '0' : ' ');
  if (conv.left)
    return prefix + body + fill;
  if (zero)
    return prefix + fill + body;
  return fill + prefix + body;
}

std::string sign_prefix(bool negative, bool is_signed, const conversiont &conv)
{
  if (negative)
    return "-";
  if (is_signed && conv.plus)
    return "+";
  if (is_signed && conv.space)
    return " ";
  return "";
}

// Render an unsigned 64-bit value in base 8 or 16.
std::string format_radix(uint64_t val, int base, bool uppercase)
{
  std::ostringstream oss;
  if (base == 16 && uppercase)
    oss << std::uppercase;
  oss << (base == 16 ? std::hex : std::oct) << val;
  return oss.str();
}

// The digits of |value|, at least as many as the precision (C11
// 7.21.6.1p8).
std::string int_digits(
  const BigInt &value,
  int base,
  bool uppercase,
  const conversiont &conv)
{
  if (conv.precision == 0u && value.is_zero())
    return "";
  std::string digits = base == 10
                         ? integer2string(value.is_negative() ? -value : value)
                         : format_radix(value.to_uint64(), base, uppercase);
  if (conv.precision && digits.length() < *conv.precision)
    digits.insert(0, *conv.precision - digits.length(), '0');
  return digits;
}

std::string format_int(
  const BigInt &value,
  int base,
  bool uppercase,
  bool is_signed,
  const conversiont &conv)
{
  const bool negative = value.is_negative() && !value.is_zero();
  std::string digits = int_digits(value, base, uppercase, conv);
  std::string prefix = sign_prefix(negative, is_signed, conv);
  if (conv.alt && base == 8 && (digits.empty() || digits[0] != '0'))
    digits.insert(0, "0");
  if (conv.alt && base == 16 && !value.is_zero())
    prefix += uppercase ? "0X" : "0x";
  return pad_field(prefix, digits, conv, conv.zero && !conv.precision);
}

// Maximum number of digits of a bits-wide integer in base 8, 10 or 16.
size_t max_digits(size_t bits, int base, bool is_signed)
{
  if (base == 16)
    return (bits + 3) / 4;
  if (base == 8)
    return (bits + 2) / 3;
  const size_t mag_bits = is_signed ? bits - 1 : bits;
  // ceil(mag_bits * log10(2)) via integer arithmetic (30103/100000 ≈ log10(2))
  return ((mag_bits * 30103) + 99999) / 100000;
}

// Bounds on the length of an integer conversion of an unknown bits-wide value.
std::pair<size_t, size_t> int_length_bounds(
  size_t bits,
  int base,
  bool is_signed,
  const conversiont &conv)
{
  const size_t mag_digits = max_digits(bits, base, is_signed);
  const bool octal_alt = conv.alt && base == 8;
  const size_t precision = conv.precision.value_or(1);
  size_t min_len = octal_alt ? std::max(precision, size_t(1)) : precision;
  size_t max_len = std::max(mag_digits, precision) + octal_alt;
  if (is_signed)
  {
    min_len += conv.plus || conv.space;
    max_len++;
  }
  if (conv.alt && base == 16)
    max_len += 2;
  return {
    std::max(min_len, size_t(conv.width)),
    std::max(max_len, size_t(conv.width))};
}

// A non-literal %s: derive a sound upper bound from the pointed-to object's
// size when possible. If the argument points into a constant-size char array
// of N bytes, a valid C string there has strlen <= N-1 (the NUL must fit), and
// that holds for any starting offset within the array. The restriction to a
// finite, 8-bit-element array keeps the byte size well-defined without a
// namespace; anything else (a bare pointer of unknown extent, an
// incomplete/VLA array, a non-char element type) has no statically-known
// bound but the precision. An array the precision does not run past needs no
// NUL (C11 7.21.6.1p8).
std::optional<size_t>
string_length_bound(const expr2tc &object, std::optional<size_t> precision)
{
  if (
    !is_array_type(object->type) ||
    array_or_vector_size_is_infinite(object->type) ||
    !is_byte_type(to_array_type(object->type).subtype))
    return precision;
  const BigInt nbytes = type_byte_size_default(object->type, BigInt(0));
  if (nbytes <= 0 || (precision && nbytes >= BigInt(*precision)))
    return precision;
  return (nbytes - 1).to_uint64();
}

// C11 7.21.6.1p8: %ls converts each wide character as if by wcrtomb. Below
// 0x80 that is the same single byte in the C and UTF-8 locales. Nullopt
// unless `arg` points to the start of a wide literal of such characters.
std::optional<std::string> wide_literal_as_ascii(const expr2tc &arg)
{
  const expr2tc base = get_base_object(arg);
  if (
    !is_literal_string_start(arg) || !is_constant_string2t(base) ||
    to_constant_string2t(base).kind != constant_string2t::kindt::WIDE)
    return std::nullopt;
  const constant_string2t &wide = to_constant_string2t(base);
  std::string str;
  for (size_t i = 0; i < wide.array_size(); i++)
  {
    const BigInt c = to_constant_int2t(wide.at(i)).value;
    if (c.is_zero())
      break;
    if (c.is_negative() || c >= 0x80)
      return std::nullopt;
    str += static_cast<char>(c.to_uint64());
  }
  return str;
}

// The text a %s argument prints when it points into a string literal, up to
// its first NUL (C11 7.21.6.1p8); `wide` for %ls.
std::optional<std::string> literal_text(const expr2tc &arg, bool wide)
{
  if (wide)
    return wide_literal_as_ascii(arg);
  const exprt literal = migrate_expr_back(get_base_object(arg));
  const std::optional<uint64_t> start = constant_string_index(arg);
  if (literal.id() != "string-constant" || !start)
    return std::nullopt;
  const std::string text = literal.value().as_string();
  // Only in a narrow literal is an element a byte of the text.
  if (
    *start > text.size() ||
    (*start != 0 &&
     !is_byte_type(to_array_type(get_base_object(arg)->type).subtype)))
    return std::nullopt;
  return text.substr(*start, text.find('\0', *start) - *start);
}

// The digits of |v| rounded half-to-even to `n` significant digits, and the
// decimal exponent of the first digit: 0 and n zeros for a zero.
std::pair<std::string, int64_t>
significant_digits(const ieee_floatt &v, unsigned n)
{
  BigInt fraction;
  BigInt exponent;
  v.extract_base10(fraction, exponent);
  if (fraction.is_zero())
    return {std::string(n, '0'), 0};
  int64_t count = integer2string(fraction).size();
  int64_t lead = exponent.to_int64() + count - 1;
  if (count > n)
  {
    const BigInt p = power(10, count - n);
    const BigInt remainder = fraction % p;
    fraction /= p;
    if (remainder * 2 > p || (remainder * 2 == p && fraction.is_odd()))
      ++fraction;
    if (integer2string(fraction).size() > n)
    {
      fraction /= 10;
      ++lead;
    }
  }
  else
    fraction *= power(10, n - count);
  return {integer2string(fraction), lead};
}

// The integer and fraction digits of `digits`, whose first digit has decimal
// exponent `lead`, in %f style (`fixed`) or %e style.
std::pair<std::string, std::string>
split_at_point(const std::string &digits, int64_t lead, bool fixed)
{
  if (!fixed)
    return {digits.substr(0, 1), digits.substr(1)};
  if (lead >= 0)
    return {digits.substr(0, lead + 1), digits.substr(lead + 1)};
  return {"0", std::string(-lead - 1, '0') + digits};
}

// The exponent of %e: at least two digits (C11 7.21.6.1p8).
std::string exponent_suffix(int64_t lead, bool upper)
{
  std::string digits = integer2string(BigInt(lead < 0 ? -lead : lead));
  if (digits.size() < 2)
    digits.insert(0, "0");
  return std::string(1, upper ? 'E' : 'e') + (lead < 0 ? '-' : '+') + digits;
}

// %e, %E, %g or %G of a finite constant (C11 7.21.6.1p8), without sign or
// padding.
std::string
format_exponent_float(const ieee_floatt &v, char spec, const conversiont &conv)
{
  const bool general = spec == 'g' || spec == 'G';
  const unsigned precision =
    std::max(conv.precision.value_or(6), unsigned(general));
  auto [digits, lead] =
    significant_digits(v, general ? precision : precision + 1);

  const bool fixed = general && lead >= -4 && lead < int64_t(precision);
  auto [integer, fraction] = split_at_point(digits, lead, fixed);
  if (general && !conv.alt)
    fraction.erase(fraction.find_last_not_of('0') + 1);

  std::string out = integer;
  if (!fraction.empty() || conv.alt)
    out += '.' + fraction;
  return fixed ? out : out + exponent_suffix(lead, isupper(spec));
}

// The text of a constant float conversion, nothing when its length is not
// known.
std::optional<std::string> float_text(
  const expr2tc &farg,
  char spec,
  const conversiont &conv,
  format_constantt &format_constant)
{
  // A literal precision may have wrapped around in parse_precision.
  if (conv.precision.value_or(0) > 4096)
    return std::nullopt;
  const bool decimal = format_constant.style == format_spect::stylet::DECIMAL;
  if (is_constant_floatbv2t(farg))
  {
    const ieee_floatt &v = to_constant_floatbv2t(farg).value;
    const std::string sign = v.get_sign() ? "-" : "";
    if (v.is_NaN())
      return sign + (isupper(spec) ? "NAN" : "nan");
    if (v.is_infinity())
      return sign + (isupper(spec) ? "INF" : "inf");
    if (!decimal)
      return sign + format_exponent_float(v, spec, conv);
  }
  // Only a floatbv is rendered for %e and %g.
  else if (
    !decimal || (!is_constant_fixedbv2t(farg) && !is_constant_int2t(farg)))
    return std::nullopt;
  return format_constant(farg);
}

// Pick the integer cast target for a given signedness and length modifier.
type2tc pick_int_type(bool is_signed, length_modt mod)
{
  if (is_signed)
  {
    switch (mod)
    {
    case length_modt::HH:
      return get_int8_type();
    case length_modt::H:
      return get_int16_type();
    case length_modt::L:
      return long_int_type2();
    case length_modt::Z:
    case length_modt::T:
      return signed_size_type2();
    case length_modt::J:
    case length_modt::LL:
      return long_long_int_type2();
    default:
      return int_type2();
    }
  }
  switch (mod)
  {
  case length_modt::HH:
    return get_uint8_type();
  case length_modt::H:
    return get_uint16_type();
  case length_modt::L:
    return long_uint_type2();
  case length_modt::Z:
    return size_type2();
  case length_modt::T:
    return signed_size_type2();
  case length_modt::J:
  case length_modt::LL:
    return long_long_uint_type2();
  default:
    return uint_type2();
  }
}
} // namespace

type2tc printf_int_type(bool is_signed, const std::string &mod)
{
  static const std::map<std::string, length_modt> mods = {
    {"", length_modt::NONE},
    {"hh", length_modt::HH},
    {"h", length_modt::H},
    {"l", length_modt::L},
    {"ll", length_modt::LL},
    {"j", length_modt::J},
    {"z", length_modt::Z},
    {"t", length_modt::T}};
  const auto it = mods.find(mod);
  return it == mods.end() ? type2tc() : pick_int_type(is_signed, it->second);
}

// A '*' width or precision is read from the next int argument (C11
// 7.21.6.1p5). A non-constant one leaves the output length unknown, and so
// does a large one, rather than rendering a field of up to 2^31 characters.
std::optional<int64_t> printf_formattert::star_operand()
{
  if (next_operand == operands.end())
  {
    bounded = false;
    return std::nullopt;
  }
  const expr2tc arg = make_type(*(next_operand++), int_type2());
  if (!is_constant_int2t(arg))
  {
    bounded = false;
    return std::nullopt;
  }
  const int64_t value = to_constant_int2t(arg).value.to_int64();
  if (value > 4096 || value < -4096)
  {
    bounded = false;
    return std::nullopt;
  }
  return value;
}

char printf_formattert::parse_width(char ch, unsigned &width, bool &left)
{
  if (ch != '*')
  {
    while (isdigit(ch))
    {
      width = (width * 10) + (ch - '0');
      ch = next();
    }
    return ch;
  }
  // A negative width is a '-' flag followed by a positive width.
  if (const auto w = star_operand())
  {
    left |= *w < 0;
    width = *w < 0 ? -*w : *w;
  }
  return next();
}

char printf_formattert::parse_precision(
  char ch,
  std::optional<unsigned> &precision)
{
  precision = 0;
  if (ch != '*')
  {
    while (isdigit(ch))
    {
      *precision = (*precision * 10) + (ch - '0');
      ch = next();
    }
    return ch;
  }
  // A negative precision is taken as if it were omitted.
  const auto p = star_operand();
  if (p && *p >= 0)
    precision = *p;
  else
    precision.reset();
  return next();
}

// %n prints nothing; its pointer receives the length so far.
void printf_formattert::record_percent_n()
{
  if (next_operand == operands.end())
  {
    bounded = false;
    return;
  }
  percent_n.push_back({*(next_operand++), min_outlen, max_outlen, bounded});
}

void printf_formattert::process_format(std::ostream &out)
{
  conversiont conv;
  char ch = next();

  while (ch == '0' || ch == '-' || ch == '+' || ch == ' ' || ch == '#')
  {
    conv.zero |= ch == '0';
    conv.left |= ch == '-';
    conv.plus |= ch == '+';
    conv.space |= ch == ' ';
    conv.alt |= ch == '#';
    ch = next();
  }

  ch = parse_width(ch, conv.width, conv.left);
  if (ch == '.') // precision
    ch = parse_precision(next(), conv.precision);

  format_constantt format_constant;
  format_constant.precision = conv.precision.value_or(6);

  // Parse length modifier: hh, h, ll, l, L, z, j, t
  length_modt length_mod = length_modt::NONE;
  if (ch == 'h')
  {
    ch = next();
    if (ch == 'h')
    {
      length_mod = length_modt::HH;
      ch = next();
    }
    else
      length_mod = length_modt::H;
  }
  else if (ch == 'l')
  {
    ch = next();
    if (ch == 'l')
    {
      length_mod = length_modt::LL;
      ch = next();
    }
    else
      length_mod = length_modt::L;
  }
  else if (ch == 'L')
  {
    length_mod = length_modt::BIG_L;
    ch = next();
  }
  else if (ch == 'z')
  {
    length_mod = length_modt::Z;
    ch = next();
  }
  else if (ch == 'j')
  {
    length_mod = length_modt::J;
    ch = next();
  }
  else if (ch == 't')
  {
    length_mod = length_modt::T;
    ch = next();
  }

  // Emit a string of known length and update both output-length bounds.
  auto emit = [&](const std::string &s) {
    out << s;
    min_outlen += s.length();
    max_outlen += s.length();
  };

  // Emit an integer in the given base and update output-length bounds.
  // For constant args the exact formatted length is known. For non-constant
  // args we emit a max-width zero placeholder for the counterexample and
  // record the bounds from int_length_bounds.
  auto emit_int = [&](bool is_signed, int base, bool uppercase) {
    if (next_operand == operands.end())
    {
      // Expected an integer argument but none is available: cannot bound.
      bounded = false;
      return;
    }
    const type2tc target = pick_int_type(is_signed, length_mod);
    const expr2tc casted = make_type(*(next_operand++), target);
    if (is_constant_int2t(casted))
    {
      emit(format_int(
        to_constant_int2t(casted).value, base, uppercase, is_signed, conv));
      return;
    }
    const auto [min_chars, max_chars] =
      int_length_bounds(target->get_width(), base, is_signed, conv);
    out << std::string(max_chars, '0');
    min_outlen += min_chars;
    max_outlen += max_chars;
  };

  // Emit a floating-point conversion (%e/%f/%g). Only a constant argument has
  // a statically-known rendering; a non-constant double can format to an
  // arbitrarily long string (e.g. %f of 1e308), so we cannot bound the output
  // and mark the whole result unbounded. The operand is still consumed to keep
  // subsequent arguments aligned.
  auto emit_float = [&](format_spect::stylet style) {
    format_constant.style = style;
    if (next_operand == operands.end())
    {
      bounded = false;
      return;
    }
    const std::optional<std::string> s = float_text(
      make_type(*(next_operand++), double_type2()), ch, conv, format_constant);
    if (!s)
    {
      bounded = false;
      return;
    }
    const bool negative = (*s)[0] == '-';
    const std::string body = negative ? s->substr(1) : *s;
    emit(pad_field(
      sign_prefix(negative, true, conv),
      body,
      conv,
      conv.zero && isdigit(body[0])));
  };

  switch (ch)
  {
  case '%':
    emit(std::string(1, ch));
    break;

  case 'e':
  case 'E':
    emit_float(format_spect::stylet::SCIENTIFIC);
    break;

  case 'f':
  case 'F':
    emit_float(format_spect::stylet::DECIMAL);
    break;

  case 'g':
  case 'G':
    emit_float(format_spect::stylet::AUTOMATIC);
    break;

  case 's':
  {
    if (next_operand == operands.end())
    {
      // A %s with no argument to inspect: length is unknown, so the output
      // has no sound upper bound.
      bounded = false;
      break;
    }
    const expr2tc &arg = *(next_operand++);
    const expr2tc symbol2 = get_base_object(arg);
    const std::optional<std::string> text =
      literal_text(arg, length_mod == length_modt::L);
    if (text)
    {
      emit(pad_field(
        "",
        text->substr(0, conv.precision.value_or(text->size())),
        conv,
        false));
      break;
    }
    std::optional<size_t> max_len = conv.precision;
    if (args_reliable)
      max_len = string_length_bound(symbol2, max_len);
    if (!max_len)
    {
      bounded = false;
      break;
    }
    min_outlen += conv.width;
    max_outlen += std::max(*max_len, size_t(conv.width));
  }
  break;

  case 'i':
  case 'd':
    emit_int(true, 10, false);
    break;

  case 'D':
    // Legacy BSD: %D is %ld
    if (length_mod == length_modt::NONE)
      length_mod = length_modt::L;
    emit_int(true, 10, false);
    break;

  case 'u':
    emit_int(false, 10, false);
    break;

  case 'U':
    // Legacy BSD: %U is %lu
    if (length_mod == length_modt::NONE)
      length_mod = length_modt::L;
    emit_int(false, 10, false);
    break;

  case 'c':
  {
    if (next_operand == operands.end())
    {
      bounded = false;
      break;
    }
    const expr2tc carg = make_type(*(next_operand++), char_type2());
    // %c writes exactly one character regardless of its value, so a
    // non-constant one stays bounded.
    const char c =
      is_constant_int2t(carg)
        ? static_cast<char>(to_constant_int2t(carg).value.to_int64())
        : ' ';
    emit(pad_field("", std::string(1, c), conv, false));
    break;
  }

  case 'x':
    emit_int(false, 16, false);
    break;

  case 'X':
    emit_int(false, 16, true);
    break;

  case 'o':
    emit_int(false, 8, false);
    break;

  case 'p':
  {
    // Consume the pointer argument and emit a placeholder sized to the
    // target's pointer width (e.g. "0x" + 16 hex digits on 64-bit). Using a
    // plausible length keeps printf's modelled return value close to the
    // runtime output. %p ignores the '0' flag; pad with spaces only.
    if (next_operand != operands.end())
      ++next_operand;
    exact = false;
    const unsigned hex_chars = (config.ansi_c.pointer_width() + 3) / 4;
    emit(pad_field("", "0x" + std::string(hex_chars, '0'), conv, false));
    break;
  }

  case 'n':
    record_percent_n();
    break;

  default:
    exact = false;
    emit(std::string(1, '%') + ch);
  }

  // '#' is defined only for o, x, X and the floating conversions, and is
  // modelled only for the first three.
  if (conv.alt && ch != 'o' && ch != 'x' && ch != 'X')
    exact = false;
}

void printf_formattert::process_char(std::ostream &out)
{
  char ch = next();

  if (ch == '%')
    process_format(out);
  else
  {
    out << ch;
    min_outlen++;
    max_outlen++;
  }
}

std::optional<uint64_t> constant_string_index(const expr2tc &ptr)
{
  if (is_typecast2t(ptr))
    return constant_string_index(to_typecast2t(ptr).from);
  expr2tc obj = is_address_of2t(ptr) ? to_address_of2t(ptr).ptr_obj : ptr;
  uint64_t start = 0;
  if (is_index2t(obj))
  {
    const expr2tc &index = to_index2t(obj).index;
    if (
      !is_constant_int2t(index) || to_constant_int2t(index).value.is_negative())
      return std::nullopt;
    start = to_constant_int2t(index).value.to_uint64();
    obj = to_index2t(obj).source_value;
  }
  if (!is_symbol2t(obj) && !is_constant_string2t(obj))
    return std::nullopt;
  return start;
}

bool is_literal_string_start(const expr2tc &e)
{
  if (is_typecast2t(e))
    return is_literal_string_start(to_typecast2t(e).from);
  if (!is_address_of2t(e))
    return false;
  const expr2tc &obj = to_address_of2t(e).ptr_obj;
  if (is_constant_string2t(obj))
    return true;
  return is_index2t(obj) &&
         is_constant_string2t(to_index2t(obj).source_value) &&
         is_constant_int2t(to_index2t(obj).index) &&
         to_constant_int2t(to_index2t(obj).index).value.is_zero();
}
