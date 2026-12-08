#include <cassert>
#include <cctype>
#include <climits>
#include <goto-symex/engine/goto_symex.h>
#include <goto-symex/trace/printf_formatter.h>
#include <string>
#include <util/arith/arith_tools.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <irep2/irep2.h>
#include <util/message/message.h>
#include <util/irep/migrate.h>
#include <util/irep/std_types.h>
#include <vector>
#include <optional>
#include <algorithm>
#include <functional>
#include <util/expr/array2string.h>
#include <util/expr/type_byte_size.h>

static bool takes_va_list(printf_kindt kind)
{
  // Exhaustive over printf_kindt (no default) so a future va_list kind must
  // be classified here rather than silently inheriting the direct-call default.
  switch (kind)
  {
  case printf_kindt::VPRINTF:
  case printf_kindt::VFPRINTF:
  case printf_kindt::VSPRINTF:
  case printf_kindt::VSNPRINTF:
  case printf_kindt::VASPRINTF:
    return true;
  case printf_kindt::PRINTF:
  case printf_kindt::FPRINTF:
  case printf_kindt::DPRINTF:
  case printf_kindt::SPRINTF:
  case printf_kindt::SNPRINTF:
  case printf_kindt::ASPRINTF:
    return false;
  }
  return false;
}

// The variable an access to a va_list goes through: x86_64 passes `ap` as
// &ap[0] and copies one as *q = *ap or q[0] = ap[0].
static expr2tc va_list_object(expr2tc ap)
{
  while (true)
  {
    if (is_typecast2t(ap))
      ap = to_typecast2t(ap).from;
    else if (is_address_of2t(ap))
      ap = to_address_of2t(ap).ptr_obj;
    else if (is_index2t(ap))
      ap = to_index2t(ap).source_value;
    else if (is_member2t(ap))
      ap = to_member2t(ap).source_value;
    else if (is_dereference2t(ap))
      ap = to_dereference2t(ap).value;
    else
      return ap;
  }
}

static bool names_symbol(const expr2tc &e, const irep_idt &id)
{
  return is_symbol2t(e) && to_symbol2t(e).thename == id;
}

bool goto_symext::recover_va_list_args(
  const code_printf2t &call,
  size_t fmt_idx,
  std::list<expr2tc> &out)
{
  assert(takes_va_list(call.kind));

  // Every v* signature takes the va_list as its last operand, right after
  // the format string.
  if (call.operands.size() != fmt_idx + 2)
    return false;

  // The frontends model a va_list as an opaque token: under the clang
  // frontend va_start assigns nothing, and va_arg reads the frame-materialised
  // `<fn>::va_arg<N>` symbols through the frame cursor. The only state that
  // identifies which arguments a va_list denotes is therefore the frame
  // itself, so recovery is restricted to the case where that identification
  // is exact:
  //   1. the v* call sits in the variadic function's own frame (its va_args
  //      were materialised at this activation's call site);
  //   2. no va_arg has been consumed yet (once the cursor moved, a va_start
  //      rewind -- invisible to symex -- is indistinguishable from further
  //      consumption, so the specifier-to-argument alignment is unknown);
  //   3. the va_list operand is one of this function's own locals, not a
  //      formal parameter (a parameter could carry a va_list from a *further*
  //      variadic ancestor, whose arguments these are not).
  // Anything else declines; the caller keeps the sound unbounded fallback.
  const goto_symex_statet::framet &frame = cur_state->top();
  if (frame.va_index == UINT_MAX || frame.va_cursor != frame.va_index)
    return false;

  const expr2tc ap = va_list_object(call.operands[fmt_idx + 1]);
  if (!is_symbol2t(ap))
    return false;
  const irep_idt &ap_id = to_symbol2t(ap).thename;

  // Owning-function check: a local of function F is mangled
  // `<file>@<offset>@F@<F>@<name>` while F itself is `<prefix>@F@<F>`. Only
  // F's own locals/parameters (and globals, which carry no `@F@`) can appear
  // syntactically as an operand in F's body, so containing `@F@<F>@` pins the
  // symbol to this frame's function.
  const std::string fid = id2string(frame.function_identifier);
  const size_t at = fid.rfind("@F@");
  if (at == std::string::npos)
    return false;
  if (id2string(ap_id).find(fid.substr(at) + "@") == std::string::npos)
    return false;

  // Exclude formal parameters (condition 3).
  const symbolt *fsym = ns.lookup(frame.function_identifier);
  if (fsym == nullptr)
    return false;
  const type2tc fn_type = migrate_symbol_type(*fsym);
  if (!is_code_type(fn_type))
    return false;
  for (const irep_idt &param : to_code_type(fn_type).argument_names)
    if (param == ap_id)
      return false;

  // Freshness scan (condition 3 continued): being a non-parameter local is
  // not enough -- a foreign va_list can be laundered into one (va_copy from
  // a parameter or a global, plain assignment on pointer-va_list targets, or
  // memcpy), after which it denotes some OTHER activation's arguments. All
  // such channels are visible in the function body: va_copy leaves a marker
  // call on every target (builtin_functions.cpp). Decline unless the
  // operand's only assignment is its declaration-time nondet, nothing copies
  // into it, and its address is never taken.
  auto fn_it = goto_functions.function_map.find(frame.function_identifier);
  if (
    fn_it == goto_functions.function_map.end() || !fn_it->second.body_available)
    return false;
  for (const auto &insn : fn_it->second.body.instructions)
  {
    if (is_nil_expr(insn.code))
      continue;
    // The va_start and va_copy markers take &ap by construction: only a copy
    // into ap launders it.
    if (is_code_function_call2t(insn.code))
    {
      const code_function_call2t &fc = to_code_function_call2t(insn.code);
      if (is_symbol2t(fc.function))
      {
        const irep_idt &fn_name = to_symbol2t(fc.function).thename;
        if (fn_name == "c:@F@__builtin_va_start")
          continue;
        if (fn_name == "c:@F@__builtin_va_copy")
        {
          if (names_symbol(va_list_object(fc.operands[0]), ap_id))
            return false;
          continue;
        }
      }
    }
    if (is_code_assign2t(insn.code))
    {
      const code_assign2t &assign = to_code_assign2t(insn.code);
      if (
        names_symbol(va_list_object(assign.target), ap_id) &&
        !(is_sideeffect2t(assign.source) &&
          to_sideeffect2t(assign.source).kind ==
            sideeffect2t::allockind::nondet))
        return false;
    }
    // Address taken anywhere (e.g. memcpy(&ap, ...)): treat as laundered.
    bool addr_taken = false;
    std::function<void(const expr2tc &)> scan = [&](const expr2tc &e) {
      if (is_nil_expr(e) || addr_taken)
        return;
      // A v* call reads its va_list operand, which x86_64 passes as &ap[0].
      if (is_code_printf2t(e) && takes_va_list(to_code_printf2t(e).kind))
      {
        const std::vector<expr2tc> &ops = to_code_printf2t(e).operands;
        std::for_each(ops.begin(), ops.end() - 1, scan);
        return;
      }
      if (is_address_of2t(e))
      {
        if (names_symbol(va_list_object(e), ap_id))
        {
          addr_taken = true;
          return;
        }
      }
      e->foreach_operand(scan);
    };
    scan(insn.code);
    if (addr_taken)
      return false;
  }

  // This activation's va_arg symbols, unrenamed like a direct call's operands.
  const std::string va_prefix = fid + "::va_arg";
  for (unsigned k = frame.va_index; k < frame.va_limit; k++)
  {
    const symbolt *s = new_context.find_symbol(va_prefix + std::to_string(k));
    assert(s != nullptr);
    out.push_back(symbol2tc(migrate_symbol_type(*s), s->id));
  }
  return true;
}

std::vector<expr2tc>
goto_symext::printf_args(const code_printf2t &call, size_t fmt_idx)
{
  // A v* call's arguments sit behind its va_list, its last operand. When they
  // cannot be recovered, a conversion that needs one is unbounded.
  if (
    call.kind == printf_kindt::VSPRINTF || call.kind == printf_kindt::VSNPRINTF)
  {
    std::list<expr2tc> recovered;
    recover_va_list_args(call, fmt_idx, recovered);
    return {recovered.begin(), recovered.end()};
  }
  return {call.operands.begin() + fmt_idx + 1, call.operands.end()};
}

// The characters of a char array value from `start` to the first NUL, when
// they are all constant.
static std::optional<std::string>
constant_c_string(const expr2tc &value, uint64_t start)
{
  if (is_constant_string2t(value))
  {
    const std::string s = to_constant_string2t(value).value.as_string();
    return start < s.size() ? s.substr(start, s.find('\0', start) - start)
                            : std::string();
  }
  if (is_constant_array_of2t(value))
  {
    const expr2tc &init = to_constant_array_of2t(value).initializer;
    if (is_constant_int2t(init) && to_constant_int2t(init).value.is_zero())
      return std::string();
    return std::nullopt;
  }
  if (!is_constant_array2t(value))
    return std::nullopt;
  const std::vector<expr2tc> &members =
    to_constant_array2t(value).datatype_members;
  std::string chars;
  for (uint64_t i = start; i < members.size(); i++)
  {
    if (!is_constant_int2t(members[i]))
      return std::nullopt;
    if (to_constant_int2t(members[i]).value.is_zero())
      return chars;
    chars.push_back((char)to_constant_int2t(members[i]).value.to_int64());
  }
  return std::nullopt;
}

expr2tc goto_symext::format_string(const expr2tc &fmt)
{
  const expr2tc &base = get_base_object(fmt);
  expr2tc ptr = fmt;
  while (is_typecast2t(ptr))
    ptr = to_typecast2t(ptr).from;
  if (
    !is_address_of2t(ptr) || !is_symbol2t(base) || !is_array_type(base) ||
    !is_byte_type(to_array_type(base->type).subtype))
    return base;
  const expr2tc &pointee = to_address_of2t(ptr).ptr_obj;
  expr2tc start = pointee == base ? gen_ulong(0) : expr2tc();
  if (is_index2t(pointee) && to_index2t(pointee).source_value == base)
    start = to_index2t(pointee).index;
  if (is_nil_expr(start) || !is_constant_int2t(start))
    return base;

  expr2tc value = base;
  cur_state->rename(value);
  const std::optional<std::string> chars =
    constant_c_string(value, to_constant_int2t(start).value.to_uint64());
  return chars ? constant_string2tc(
                   base->type, irep_idt(*chars), constant_string_kindt::DEFAULT)
               : base;
}

bool goto_symext::format_printf_output(
  const code_printf2t &call,
  size_t fmt_idx,
  printf_formattert &formatter,
  bool &constant_args)
{
  expr2tc fmt = call.operands[fmt_idx];
  cur_state->rename(fmt);
  const expr2tc fmt_str = format_string(fmt);
  if (!is_constant_string2t(fmt_str))
    return false;

  constant_args = true;
  std::list<expr2tc> args;
  for (expr2tc arg : printf_args(call, fmt_idx))
  {
    cur_state->rename(arg);
    do_simplify(arg);
    constant_args &= is_constant_int2t(arg) || is_literal_string_start(arg);
    args.push_back(arg);
  }

  formatter(to_constant_string2t(fmt_str).value.as_string(), args);
  return true;
}

// The most output characters a sprintf call stores one by one.
static const size_t max_stored_output = 1024;

// The characters an integer conversion prints in `base` for `v`, already
// converted to the conversion's type: C11 7.21.6.1p8 gives no leading zeros
// and a '-' only for a negative value.
static expr2tc digits_length(expr2tc v, unsigned base, size_t &max_len)
{
  if (v->type->get_width() < int_type2()->get_width())
    v = typecast2tc(int_type2(), v);
  const unsigned width = v->type->get_width();
  const bool is_signed = is_signedbv_type(v);
  const BigInt top = power(2, is_signed ? width - 1 : width) - 1;

  const type2tc len_type = int_type2();
  const expr2tc one = gen_one(len_type);
  const expr2tc zero = gen_zero(len_type);
  expr2tc len = one;
  max_len += is_signed ? 2 : 1;
  if (is_signed)
    len = add2tc(
      len_type,
      len,
      if2tc(len_type, lessthan2tc(v, gen_zero(v->type)), one, zero));
  for (BigInt p = base; p <= top; p *= base)
  {
    expr2tc wide = greaterthanequal2tc(v, constant_int2tc(v->type, p));
    if (is_signed)
      wide = or2tc(wide, lessthanequal2tc(v, constant_int2tc(v->type, -p)));
    len = add2tc(len_type, len, if2tc(len_type, wide, one, zero));
    max_len++;
  }
  return len;
}

// The characters the %d, %i, %u, %o, %x or %X conversion `conv` with length
// modifier `mod` prints for the renamed argument `v`, nil when it cannot be
// measured. The formatter prints `v` converted to the conversion's type,
// whatever type was passed (C11 7.21.6.1p9), so that is the value measured.
static expr2tc integer_length(
  const expr2tc &v,
  char conv,
  const std::string &mod,
  size_t &max_len)
{
  const bool is_signed = conv == 'd' || conv == 'i';
  const unsigned base = conv == 'o'                    ? 8
                        : (conv == 'x' || conv == 'X') ? 16
                                                       : 10;
  const type2tc target = printf_int_type(is_signed, mod);
  if (
    is_nil_type(target) || is_signedbv_type(target) != is_signed ||
    !is_bv_type(v))
    return expr2tc();
  return digits_length(typecast2tc(target, v), base, max_len);
}

// Read the '-' and '0' flags and the field width of the conversion at `i`,
// false when the width is past what a sprintf call stores. The flags only
// choose the padding (C11 7.21.6.1p4).
static bool parse_field_width(
  const std::string &f,
  size_t &i,
  size_t &width,
  bool &left,
  bool &zero)
{
  left = zero = false;
  while (i < f.size() && (f[i] == '-' || f[i] == '0'))
    (f[i++] == '-' ? left : zero) = true;
  width = 0;
  while (i < f.size() && std::isdigit((unsigned char)f[i]))
    if ((width = width * 10 + (f[i++] - '0')) > max_stored_output)
      return false;
  return true;
}

// A field width is the least number of characters a conversion prints
// (C11 7.21.6.1p4); `max_before` is the bound before the conversion was
// measured into `max_len`.
static expr2tc pad_to_width(
  const expr2tc &len,
  size_t width,
  size_t max_before,
  size_t &max_len)
{
  if (width == 0)
    return len;
  max_len = std::max(max_len, max_before + width);
  const expr2tc min_len = constant_int2tc(len->type, BigInt(width));
  return if2tc(len->type, lessthan2tc(len, min_len), min_len, len);
}

// The character an output field prints at a position below its length, as
// an int; empty when only the field's length is known.
using printf_charst = std::function<expr2tc(const expr2tc &)>;

static expr2tc select_char(
  const expr2tc &pos,
  const std::vector<expr2tc> &by_pos,
  const expr2tc &otherwise)
{
  expr2tc out = otherwise;
  for (size_t k = by_pos.size(); k-- > 0;)
    out = if2tc(
      out->type,
      equality2tc(pos, constant_int2tc(pos->type, BigInt(k))),
      by_pos[k],
      out);
  return out;
}

static printf_charst text_chars(const std::string &text)
{
  std::vector<expr2tc> by_pos;
  for (const char c : text)
    by_pos.push_back(constant_int2tc(int_type2(), BigInt((unsigned char)c)));
  return [by_pos](const expr2tc &pos) {
    return select_char(pos, by_pos, gen_zero(int_type2()));
  };
}

// The digit characters of the unsigned `mag` in `base`, least significant
// first, `count` of them.
static std::vector<expr2tc>
digit_chars(const expr2tc &mag, unsigned base, char conv, size_t count)
{
  const type2tc pos_type = int_type2();
  const type2tc &utype = mag->type;
  const unsigned shift = base == 8 ? 3 : base == 16 ? 4 : 0;
  std::vector<expr2tc> digits;
  BigInt place = 1;
  for (size_t k = 0; k < count; k++, place *= base)
  {
    expr2tc d = shift
                  ? bitand2tc(
                      utype,
                      lshr2tc(utype, mag, constant_int2tc(utype, k * shift)),
                      constant_int2tc(utype, BigInt(base - 1)))
                  : modulus2tc(
                      utype,
                      div2tc(utype, mag, constant_int2tc(utype, place)),
                      constant_int2tc(utype, BigInt(base)));
    d = typecast2tc(pos_type, d);
    expr2tc c = add2tc(pos_type, d, constant_int2tc(pos_type, BigInt('0')));
    if (base == 16)
      c = if2tc(
        pos_type,
        lessthan2tc(d, constant_int2tc(pos_type, BigInt(10))),
        c,
        add2tc(
          pos_type,
          d,
          constant_int2tc(pos_type, BigInt((conv == 'X' ? 'A' : 'a') - 10))));
    digits.push_back(c);
  }
  return digits;
}

// What an integer conversion prints for `v`, already converted to the
// conversion's type, padded to `width` with spaces on the left, zeros after
// the sign (`zero`) or spaces on the right (`left`) (C11 7.21.6.1p6, p8).
static printf_charst
integer_chars(expr2tc v, char conv, bool left, bool zero, size_t width)
{
  if (v->type->get_width() < int_type2()->get_width())
    v = typecast2tc(int_type2(), v);
  const type2tc pos_type = int_type2();
  const type2tc utype = get_uint_type(v->type->get_width());
  const unsigned base = conv == 'o' ? 8 : conv == 'x' || conv == 'X' ? 16 : 10;
  const expr2tc neg =
    is_signedbv_type(v) ? lessthan2tc(v, gen_zero(v->type)) : gen_false_expr();
  const expr2tc as_unsigned = typecast2tc(utype, v);
  const expr2tc mag =
    if2tc(utype, neg, neg2tc(utype, as_unsigned), as_unsigned);
  size_t max_digits = 0;
  const expr2tc digits_len = digits_length(mag, base, max_digits);
  const std::vector<expr2tc> digits = digit_chars(mag, base, conv, max_digits);

  const expr2tc one = gen_one(pos_type), nought = gen_zero(pos_type);
  const expr2tc sign = if2tc(pos_type, neg, one, nought);
  const expr2tc core = add2tc(pos_type, sign, digits_len);
  const expr2tc w = constant_int2tc(pos_type, BigInt(width));
  const expr2tc pad =
    if2tc(pos_type, lessthan2tc(core, w), sub2tc(pos_type, w, core), nought);
  const bool zeros = zero && !left;
  const expr2tc sign_at = left || zeros ? nought : pad;
  const expr2tc first = left ? sign : add2tc(pos_type, pad, sign);
  const expr2tc filler = constant_int2tc(pos_type, BigInt(zeros ? '0' : ' '));
  return [=](const expr2tc &pos) {
    const expr2tc after_first = sub2tc(pos_type, pos, first);
    const expr2tc place_of =
      sub2tc(pos_type, sub2tc(pos_type, digits_len, one), after_first);
    const expr2tc in_digits = and2tc(
      greaterthanequal2tc(after_first, nought),
      lessthan2tc(after_first, digits_len));
    return if2tc(
      pos_type,
      and2tc(neg, equality2tc(pos, sign_at)),
      constant_int2tc(pos_type, BigInt('-')),
      if2tc(
        pos_type, in_digits, select_char(place_of, digits, filler), filler));
  };
}

// The most output characters stored as exact values rather than unknown
// nonzero ones; each costs a selection over every field.
static const size_t max_exact_output = 64;

// The `max_len` characters of `char_type` the fields print one after another,
// or none unless each field's characters are known.
static std::vector<expr2tc> output_chars(
  const std::vector<std::pair<expr2tc, printf_charst>> &fields,
  size_t max_len,
  const type2tc &char_type)
{
  std::vector<expr2tc> chars;
  if (
    max_len > max_exact_output ||
    !std::all_of(fields.begin(), fields.end(), [](const auto &field) {
      return bool(field.second);
    }))
    return chars;
  const type2tc pos_type = int_type2();
  for (size_t i = 0; i < max_len; i++)
  {
    const expr2tc pos = constant_int2tc(pos_type, BigInt(i));
    std::vector<std::pair<expr2tc, expr2tc>> cases;
    expr2tc start = gen_zero(pos_type);
    for (const auto &[field_len, field_chars] : fields)
    {
      const expr2tc rel = sub2tc(pos_type, pos, start);
      cases.emplace_back(
        and2tc(
          greaterthanequal2tc(rel, gen_zero(pos_type)),
          lessthan2tc(rel, field_len)),
        field_chars(rel));
      start = add2tc(pos_type, start, field_len);
    }
    expr2tc c = gen_zero(pos_type);
    for (size_t k = cases.size(); k-- > 0;)
      c = if2tc(pos_type, cases[k].first, cases[k].second, c);
    chars.push_back(typecast2tc(char_type, c));
  }
  return chars;
}

expr2tc goto_symext::string_length(
  const expr2tc &ptr,
  size_t &max_len,
  std::function<expr2tc(const expr2tc &)> *chars)
{
  expr2tc object;
  uint64_t offset, avail;
  if (
    !memcmp_resolve_operand(ptr, 0, object, offset, avail) || avail == 0 ||
    max_len + avail > max_stored_output || !is_array_type(object) ||
    !is_byte_type(to_array_type(object->type).subtype))
    return expr2tc();
  // The resolver drops NULL and invalid targets; this guard is false on them.
  expr2tc points_here = internal_deref_items.front().guard;
  cur_state->rename(points_here);
  do_simplify(points_here);

  // Off the object, or with no NUL in it (C11 7.24.1p1), the length is only
  // bounded the way the formatter bounds it.
  const type2tc len_type = int_type2();
  expr2tc unknown = gen_nondet(len_type);
  replace_nondet(unknown);
  assume(and2tc(
    greaterthanequal2tc(unknown, gen_zero(len_type)),
    lessthan2tc(unknown, constant_int2tc(len_type, BigInt(avail)))));

  const type2tc &elem = to_array_type(object->type).subtype;
  expr2tc len = unknown;
  for (uint64_t k = avail; k-- > 0;)
    len = if2tc(
      len_type,
      equality2tc(
        index2tc(elem, object, gen_ulong(offset + k)), gen_zero(elem)),
      constant_int2tc(len_type, BigInt(k)),
      len);
  max_len += avail - 1;
  if (chars && is_true(points_here))
    *chars = [object, offset, elem](const expr2tc &pos) {
      return typecast2tc(
        int_type2(),
        index2tc(
          elem,
          object,
          add2tc(
            size_type2(), gen_ulong(offset), typecast2tc(size_type2(), pos))));
    };
  return is_true(points_here) ? len
                              : if2tc(len_type, points_here, len, unknown);
}

void goto_symext::claim_nul_terminated(const expr2tc &ptr)
{
  expr2tc object;
  uint64_t offset, avail;
  if (
    !memcmp_resolve_operand(ptr, 0, object, offset, avail) ||
    avail > max_stored_output || !is_array_type(object) ||
    !is_byte_type(to_array_type(object->type).subtype))
    return;
  expr2tc points_here = internal_deref_items.front().guard;
  cur_state->rename(points_here);

  const type2tc &elem = to_array_type(object->type).subtype;
  expr2tc terminated = gen_false_expr();
  for (uint64_t k = 0; k < avail; k++)
    terminated = or2tc(
      terminated,
      equality2tc(
        index2tc(elem, object, gen_ulong(offset + k)), gen_zero(elem)));
  claim(
    implies2tc(points_here, terminated),
    "printf %s argument is not NUL-terminated within its object");
}

void goto_symext::check_printf_pointer_arg(
  char spec,
  bool reads_to_nul,
  const expr2tc &arg)
{
  if (spec != 's' && spec != 'p')
    return;
  const bool printf_check = options.get_bool_option("printf-check");
  if (!is_pointer_type(arg->type))
  {
    if (printf_check)
      claim(
        gen_false_expr(),
        spec == 's' ? "printf format specifier %s requires pointer argument"
                    : "printf format specifier %p requires pointer argument");
    return;
  }
  if (spec != 's' || !reads_to_nul)
    return;
  if (printf_check)
    claim_nul_terminated(arg);
  else
  {
    // %s reads the array its argument points to (C11 7.21.6.1p8), so check
    // that read like any other. --printf-check dereferences every pointer
    // argument further down instead.
    expr2tc first_char = dereference2tc(get_uint8_type(), arg);
    dereference(first_char, dereferencet::READ);
  }
}

void goto_symext::check_printf_format(const expr2tc &fmt)
{
  if (!is_pointer_type(fmt->type))
    return;
  expr2tc first_char = dereference2tc(get_uint8_type(), fmt);
  dereference(first_char, dereferencet::READ);
}

expr2tc goto_symext::printf_field_length(
  const std::string &f,
  size_t &i,
  const std::vector<expr2tc> &args,
  size_t &arg,
  size_t &max_len,
  std::function<expr2tc(const expr2tc &)> &chars)
{
  const size_t spec = i;
  size_t width;
  bool left, zero;
  if (!parse_field_width(f, i, width, left, zero))
    return expr2tc();
  const size_t conv = i;
  while (i < f.size() && std::string("jlzt").find(f[i]) != std::string::npos)
    i++;
  if (i == f.size() || arg == args.size())
    return expr2tc();
  expr2tc v = args[arg++];
  expr2tc len;
  const size_t max_before = max_len;
  // A length modifier on %s makes it a wide string.
  if (f[i] == 's' && i == spec)
    len = string_length(v, max_len, &chars);
  else if (std::string("diuoxX").find(f[i]) != std::string::npos)
  {
    cur_state->rename(v);
    const std::string mod = f.substr(conv, i - conv);
    len = integer_length(v, f[i], mod, max_len);
    if (!is_nil_expr(len))
      chars = integer_chars(
        typecast2tc(printf_int_type(f[i] == 'd' || f[i] == 'i', mod), v),
        f[i],
        left,
        zero,
        width);
  }
  if (is_nil_expr(len))
    return expr2tc();
  return pad_to_width(len, width, max_before, max_len);
}

expr2tc goto_symext::printf_output_length(
  const code_printf2t &call,
  size_t fmt_idx,
  size_t &max_len,
  const type2tc &char_type,
  std::vector<expr2tc> *chars)
{
  expr2tc fmt = call.operands[fmt_idx];
  cur_state->rename(fmt);
  const expr2tc fmt_str = format_string(fmt);
  if (!is_constant_string2t(fmt_str))
    return expr2tc();
  const std::string f = to_constant_string2t(fmt_str).value.as_string();

  // Each field's length, and the characters it prints when known.
  std::vector<std::pair<expr2tc, printf_charst>> fields;
  std::string text;
  size_t text_len = 0;
  const auto end_text = [&]() {
    if (!text.empty())
      fields.emplace_back(
        constant_int2tc(int_type2(), BigInt(text.size())), text_chars(text));
    text.clear();
  };
  max_len = 0;
  const std::vector<expr2tc> args = printf_args(call, fmt_idx);
  size_t arg = 0;
  for (size_t i = 0; i < f.size(); i++)
  {
    if (f[i] != '%' || (++i < f.size() && f[i] == '%'))
    {
      text += f[i];
      text_len++;
      continue;
    }
    end_text();
    printf_charst conv_chars;
    const expr2tc conv_len =
      printf_field_length(f, i, args, arg, max_len, conv_chars);
    if (is_nil_expr(conv_len))
      return expr2tc();
    fields.emplace_back(conv_len, conv_chars);
  }
  end_text();
  max_len += text_len;

  expr2tc len = gen_zero(int_type2());
  for (const auto &field : fields)
    len = add2tc(len->type, len, field.first);
  do_simplify(len);
  if (chars)
    for (expr2tc &c : *chars = output_chars(fields, max_len, char_type))
      do_simplify(c);
  return len;
}

expr2tc goto_symext::sprintf_output(
  const code_printf2t &call,
  size_t fmt_idx,
  const type2tc &char_type,
  std::vector<expr2tc> &chars)
{
  printf_formattert formatter;
  bool constant_args = false;
  if (!format_printf_output(call, fmt_idx, formatter, constant_args))
    return expr2tc();
  const std::string out = formatter.as_string();
  const bool sound = formatter.exact && formatter.bounded;
  if (constant_args && sound && formatter.min_outlen == formatter.max_outlen)
  {
    for (const char c : out)
      chars.push_back(constant_int2tc(
        char_type,
        is_signedbv_type(char_type) ? BigInt((signed char)c)
                                    : BigInt((unsigned char)c)));
    return constant_int2tc(int_type2(), BigInt(out.size()));
  }

  // Text, %s and integer conversions print no NUL, so a character not known
  // exactly is known to be nonzero.
  size_t max_len;
  expr2tc len = printf_output_length(call, fmt_idx, max_len, char_type, &chars);
  if (!is_nil_expr(len) && !chars.empty())
    return len;
  if (!is_nil_expr(len))
  {
    for (size_t i = 0; i < max_len; i++)
    {
      expr2tc c = gen_nondet(char_type);
      replace_nondet(c);
      assume(notequal2tc(c, gen_zero(char_type)));
      chars.push_back(c);
    }
    return len;
  }

  // Any other output the formatter bounds, up to max_stored_output: its length
  // is within those bounds and its characters may include a NUL (%c of 0).
  if (!sound || formatter.max_outlen > max_stored_output)
    return expr2tc();
  for (size_t i = 0; i < formatter.max_outlen; i++)
  {
    expr2tc c = gen_nondet(char_type);
    replace_nondet(c);
    chars.push_back(c);
  }
  len = gen_nondet(int_type2());
  replace_nondet(len);
  assume(and2tc(
    greaterthanequal2tc(
      len, gen_long(int_type2(), BigInt(formatter.min_outlen))),
    lessthanequal2tc(
      len, gen_long(int_type2(), BigInt(formatter.max_outlen)))));
  return len;
}

expr2tc goto_symext::symex_sprintf_store(const code_printf2t &call)
{
  const bool bounded_size =
    call.kind == printf_kindt::SNPRINTF || call.kind == printf_kindt::VSNPRINTF;
  if (
    !bounded_size && call.kind != printf_kindt::SPRINTF &&
    call.kind != printf_kindt::VSPRINTF)
    return expr2tc();

  const expr2tc &dst = call.operands[0];
  if (!is_pointer_type(dst) || !is_bv_type(to_pointer_type(dst->type).subtype))
    return expr2tc();
  const type2tc char_type = to_pointer_type(dst->type).subtype;
  std::vector<expr2tc> chars;
  const expr2tc len =
    sprintf_output(call, bounded_size ? 2 : 1, char_type, chars);

  expr2tc n = bounded_size ? call.operands[1] : expr2tc();
  if (bounded_size)
    cur_state->rename(n);
  if (is_nil_expr(len))
  {
    // An output whose length is not soundly bounded may write anything from
    // dst on (#11698).
    havoc_sprintf_output(dst, n);
    return len;
  }
  // Each write's guard joins the state guard, so the dereference checks are
  // scoped as well. C11 7.21.6.5p2: snprintf writes at most n - 1
  // characters, then a NUL.
  const guard2tc saved_guard = cur_state->guard;
  for (size_t i = 0; i <= chars.size(); i++)
  {
    const expr2tc pos = constant_int2tc(size_type2(), BigInt(i));
    const expr2tc at = constant_int2tc(len->type, BigInt(i));
    expr2tc written = lessthanequal2tc(at, len);
    expr2tc is_char =
      i < chars.size() ? lessthan2tc(at, len) : gen_false_expr();
    if (bounded_size)
    {
      written =
        and2tc(written, lessthan2tc(constant_int2tc(n->type, BigInt(i)), n));
      is_char = and2tc(
        is_char, lessthan2tc(constant_int2tc(n->type, BigInt(i + 1)), n));
    }
    do_simplify(written);
    do_simplify(is_char);
    guard2tc write_guard;
    write_guard.add(written);
    cur_state->guard = saved_guard;
    cur_state->guard.add(written);
    expr2tc value = if2tc(
      char_type,
      is_char,
      i < chars.size() ? chars[i] : gen_zero(char_type),
      gen_zero(char_type));
    do_simplify(value);
    const expr2tc elem = dereference2tc(char_type, add2tc(dst->type, dst, pos));
    symex_assign(code_assign2tc(elem, value), false, write_guard);
  }
  cur_state->guard = saved_guard;
  return len;
}

expr2tc goto_symext::printf_return_length(
  const expr2tc &lhs,
  const code_printf2t &call,
  size_t fmt_idx)
{
  const expr2tc stored = symex_sprintf_store(call);
  if (!is_nil_expr(stored) || is_nil_expr(lhs))
    return stored;
  // asprintf returns -1 when allocation fails, and a v* call's arguments are
  // behind its va_list, so only the direct stream forms return the length.
  switch (call.kind)
  {
  case printf_kindt::PRINTF:
  case printf_kindt::FPRINTF:
  case printf_kindt::DPRINTF:
    break;
  case printf_kindt::SPRINTF:
  case printf_kindt::SNPRINTF:
  case printf_kindt::ASPRINTF:
  case printf_kindt::VPRINTF:
  case printf_kindt::VFPRINTF:
  case printf_kindt::VSPRINTF:
  case printf_kindt::VSNPRINTF:
  case printf_kindt::VASPRINTF:
    return expr2tc();
  }
  size_t max_len;
  return printf_output_length(call, fmt_idx, max_len);
}

void goto_symext::assume_printf_length(
  const expr2tc &retval,
  const expr2tc &len)
{
  if (!is_nil_expr(retval) && !is_nil_expr(len))
    assume(equality2tc(retval, len));
}

void goto_symext::assume_printf_range(
  const expr2tc &retval,
  const BigInt &lo,
  const BigInt &hi,
  bool may_fail)
{
  expr2tc in_range = and2tc(
    greaterthanequal2tc(retval, constant_int2tc(retval->type, lo)),
    lessthanequal2tc(retval, constant_int2tc(retval->type, hi)));
  // asprintf still returns -1 when its allocation fails.
  if (may_fail)
    in_range =
      or2tc(in_range, equality2tc(retval, constant_int2tc(retval->type, -1)));
  assume(in_range);
}

void goto_symext::symex_asprintf_buffer(
  const expr2tc &strp,
  const expr2tc &retval)
{
  // Only the success path allocates. POSIX leaves *strp undefined when the
  // call fails, so the caller owns nothing and correctly returns without
  // freeing; allocating unconditionally orphans the buffer on that path and
  // trips --memory-leak-check (GitHub #6966). The guard reaches the object's
  // allocation guard via symex_mem, so the leak check is scoped too.
  guard2tc alloc_guard;
  expr2tc alloc_size = constant_int2tc(size_type2(), BigInt(1));
  if (!is_nil_expr(retval))
  {
    alloc_guard.add(greaterthanequal2tc(retval, gen_zero(retval->type)));
    alloc_size =
      add2tc(size_type2(), typecast2tc(size_type2(), retval), alloc_size);
  }

  // Derive char * from strp's declared type (char **) so the dereference
  // width matches what the value-set analysis and SMT encoding expect.
  type2tc char_ptr_type = to_pointer_type(strp->type).subtype;
  expr2tc deref_strp = dereference2tc(char_ptr_type, strp);
  expr2tc malloc_se = sideeffect2tc(
    char_ptr_type,
    expr2tc(),
    alloc_size,
    std::vector<expr2tc>(),
    char_type2(),
    sideeffect2t::allockind::malloc);
  symex_assign(code_assign2tc(deref_strp, malloc_se), false, alloc_guard);

  if (is_nil_expr(retval))
    return;

  // A non-negative return means the allocation succeeded, so the buffer
  // cannot be the NULL that malloc may hand back.
  expr2tc buf = dereference2tc(char_ptr_type, strp);
  dereference(buf, dereferencet::READ);
  assume(or2tc(
    lessthan2tc(retval, gen_zero(retval->type)),
    notequal2tc(buf, symbol2tc(char_ptr_type, "NULL"))));
}

// The formatter computes the return value, and also the %n counts, which are
// written even when the result is discarded.
static bool printf_needs_formatter(
  const expr2tc &lhs,
  bool format_is_constant,
  const irep_idt &fmt)
{
  return !is_nil_expr(lhs) ||
         (format_is_constant && fmt.as_string().find('n') != std::string::npos);
}

void goto_symext::fold_printf_char_arrays(std::list<expr2tc> &args)
{
  for (auto &arg : args)
  {
    const expr2tc &base_expr = get_base_object(arg);
    if (!is_constant_string2t(base_expr) && is_array_type(base_expr))
    {
      if (!is_symbol2t(base_expr))
      {
        log_debug(
          "printf",
          "symex_printf: array base is not a symbol (id={}), skipping "
          "array->string conversion",
          get_expr_id(base_expr));
        continue;
      }
      const symbolt &s = *ns.lookup(to_symbol2t(base_expr).thename);
      // Only fold to a string constant when the array has compile-time
      // content. A nondet / runtime-filled array has no static initializer;
      // leaving it as an array lets the formatter apply a sound object-size
      // length bound (strlen <= size-1) instead of under-approximating the
      // %s contribution to "" (length 0).
      expr2tc dest;
      if (array2string(s, dest))
        continue;
      arg = dest;
    }
  }
}

void goto_symext::assign_printf_percent_n(const printf_formattert &formatter)
{
  // Behind an unrecovered va_list the operand is not the %n pointer.
  if (!formatter.args_reliable)
    return;
  for (const printf_formattert::percent_nt &pn : formatter.percent_n)
  {
    if (!is_pointer_type(pn.target->type))
      continue;
    const type2tc &count_type = to_pointer_type(pn.target->type).subtype;
    if (!is_bv_type(count_type))
      continue;
    expr2tc count;
    if (pn.bounded && pn.min_outlen == pn.max_outlen)
      count = constant_int2tc(count_type, BigInt(pn.min_outlen));
    else
    {
      expr2tc nondet = sideeffect2tc(
        int_type2(),
        expr2tc(),
        expr2tc(),
        std::vector<expr2tc>(),
        type2tc(),
        sideeffect2t::allockind::nondet);
      replace_nondet(nondet);
      if (pn.bounded)
        assume_printf_range(nondet, pn.min_outlen, pn.max_outlen, false);
      else
        assume(greaterthanequal2tc(nondet, gen_zero(int_type2())));
      count = typecast2tc(count_type, nondet);
    }
    symex_assign(code_assign2tc(dereference2tc(count_type, pn.target), count));
  }
}

void goto_symext::symex_printf(const expr2tc &lhs, expr2tc &rhs)
{
  assert(is_code_printf2t(rhs));

  expr2tc renamed_rhs = rhs;
  cur_state->rename(renamed_rhs);

  code_printf2t &new_rhs = to_code_printf2t(renamed_rhs);

  // Position of the format-string argument in `operands`, indexed by
  // printf_kindt: printf takes it as arg 0, fprintf/dprintf/sprintf/
  // vfprintf as arg 1, snprintf as arg 2.  Default-init to silence
  // GCC's -Wmaybe-uninitialized (it can't see that the switch is total
  // over the enum class).
  size_t fmt_idx = 0;
  switch (new_rhs.kind)
  {
  case printf_kindt::PRINTF:
  case printf_kindt::VPRINTF:
    fmt_idx = 0;
    break;
  case printf_kindt::FPRINTF:
  case printf_kindt::DPRINTF:
  case printf_kindt::SPRINTF:
  case printf_kindt::VFPRINTF:
  case printf_kindt::VSPRINTF:
  case printf_kindt::ASPRINTF:
  case printf_kindt::VASPRINTF:
    fmt_idx = 1;
    break;
  case printf_kindt::SNPRINTF:
  case printf_kindt::VSNPRINTF:
    fmt_idx = 2;
    break;
  }
  assert(new_rhs.operands.size() > fmt_idx && "Wrong printf-family signature");

  irep_idt fmt;
  size_t idx;
  const expr2tc &base_expr = get_base_object(new_rhs.operands[fmt_idx]);
  const bool format_is_constant = is_constant_string2t(base_expr);
  if (format_is_constant)
  {
    fmt = to_constant_string2t(base_expr).value;
    idx = fmt_idx + 1;
  }
  else
  {
    // e.g.   int x = 1; printf(x); // output ""
    // The format string is not known at compile time, so the output length
    // cannot be bounded; the return value is handled as unbounded below.
    fmt = "";
    idx = fmt_idx;
    check_printf_format(to_code_printf2t(rhs).operands[fmt_idx]);
  }

  // A v* call's only operand after the format is its va_list, which is
  // neither a printf argument nor a pointer printf dereferences. Its
  // arguments are checked and formatted only when they can be recovered
  // (GitHub #5012, #10973).
  const bool args_behind_va_list = takes_va_list(new_rhs.kind);
  std::list<expr2tc> recovered_args;
  const bool va_recovered =
    args_behind_va_list &&
    recover_va_list_args(to_code_printf2t(rhs), fmt_idx, recovered_args);
  const bool args_known = !args_behind_va_list || va_recovered;
  const bool printf_check =
    options.get_bool_option("printf-check") && args_known;

  // The unrenamed operands the conversions take, in order, and their values
  // before any store below.
  const std::vector<expr2tc> &operands = to_code_printf2t(rhs).operands;
  const std::vector<expr2tc> call_args =
    va_recovered
      ? std::vector<expr2tc>(recovered_args.begin(), recovered_args.end())
      : std::vector<expr2tc>(operands.begin() + idx, operands.end());
  std::vector<expr2tc> renamed_args = call_args;
  for (expr2tc &arg : renamed_args)
    if (arg)
      cur_state->rename(arg);

  if (args_known)
  {
    std::string format_str = fmt.as_string();
    size_t arg_idx = 0;

    for (size_t i = 0; i < format_str.length(); i++)
    {
      if (format_str[i] == '%')
      {
        if (i + 1 < format_str.length() && format_str[i + 1] == '%')
        {
          i++; // Skip %%
          continue;
        }

        // Skip flags, width, precision
        i++;
        while (i < format_str.length() &&
               (format_str[i] == '-' || format_str[i] == '+' ||
                format_str[i] == ' ' || format_str[i] == '#' ||
                format_str[i] == '0'))
          i++;
        // A '*' width or precision takes an int argument of its own.
        if (i < format_str.length() && format_str[i] == '*')
        {
          arg_idx++;
          i++;
        }
        while (i < format_str.length() && isdigit(format_str[i]))
          i++;
        // A precision bounds what %s reads, and a length modifier makes it
        // a wide string (C11 7.21.6.1p8).
        bool reads_to_nul = true;
        if (i < format_str.length() && format_str[i] == '.')
        {
          reads_to_nul = false;
          i++;
          if (i < format_str.length() && format_str[i] == '*')
          {
            arg_idx++;
            i++;
          }
          while (i < format_str.length() && isdigit(format_str[i]))
            i++;
        }

        // Skip length modifiers
        while (i < format_str.length() &&
               (format_str[i] == 'h' || format_str[i] == 'l' ||
                format_str[i] == 'L' || format_str[i] == 'z' ||
                format_str[i] == 'j' || format_str[i] == 't'))
        {
          reads_to_nul = false;
          i++;
        }

        // Past a conversion we do not know (e.g. %m, or a positional %1$s),
        // the argument each later conversion takes is unknown.
        if (
          i == format_str.length() ||
          std::string("diouxXfFeEgGaAcspn").find(format_str[i]) ==
            std::string::npos)
          break;

        const char spec = format_str[i];
        if (arg_idx >= call_args.size())
        {
          if (printf_check)
            claim(
              gen_false_expr(),
              "printf has more format specifiers than arguments");
        }
        else if (const expr2tc &arg = call_args[arg_idx])
          check_printf_pointer_arg(spec, reads_to_nul, arg);
        arg_idx++;
      }
    }
  }

  // Only perform dereference checks if printf-check is enabled
  if (printf_check)
  {
    // Dereference check all pointer arguments after the format string
    for (const expr2tc &arg : renamed_args)
    {
      if (!arg)
        continue;

      if (!is_pointer_type(arg->type))
        continue;

      if (cur_state->guard.is_false())
        continue;

      // Check the entire expression tree for L2 symbols, not just top-level
      bool has_l2_symbols = false;
      arg->foreach_operand([&has_l2_symbols](const expr2tc &e) {
        if (is_symbol2t(e))
        {
          const symbol2t &sym = to_symbol2t(e);
          if (
            sym.rlevel == symbol2t::renaming_level::level2 ||
            sym.rlevel == symbol2t::renaming_level::level2_global)
          {
            has_l2_symbols = true;
          }
        }
      });

      if (has_l2_symbols)
        continue;

      type2tc subtype = to_pointer_type(arg->type).subtype;

      if (is_empty_type(subtype) || is_nil_type(subtype))
        continue;

      expr2tc deref_expr = dereference2tc(subtype, arg);
      dereference(deref_expr, dereferencet::READ);
    }
  }

  // For asprintf/vasprintf, save the char **strp argument (operand[0])
  // before erasing the leading arguments so we can later model the side-effect
  // on *strp. Without this, *strp keeps its uninitialized nondet value, causing
  // value-set aliasing and spurious memsafety false alarms (GitHub #5139,
  // #5140, #5141).
  const bool is_allocating = new_rhs.kind == printf_kindt::ASPRINTF ||
                             new_rhs.kind == printf_kindt::VASPRINTF;
  expr2tc strp;
  if (is_allocating && !new_rhs.operands.empty())
    strp = new_rhs.operands[0];

  const expr2tc output_len =
    printf_return_length(lhs, to_code_printf2t(rhs), fmt_idx);

  std::list<expr2tc> args;
  for (expr2tc arg : renamed_args)
  {
    do_simplify(arg);
    args.push_back(arg);
  }

  // The value assigned to the return lvalue, nil when the result is discarded.
  // Needed below to keep the asprintf/vasprintf *strp allocation off the
  // failure path.
  expr2tc retval;

  if (printf_needs_formatter(lhs, format_is_constant, fmt))
  {
    // get the return value from code_printf2tc
    // 1. covert code_printf2tc back to sideeffect2tc
    if (!is_nil_expr(lhs))
    {
      exprt rhs_expr = migrate_expr_back(rhs);
      exprt printf_code("sideeffect", migrate_type_back(lhs->type));

      printf_code.statement("printf2");
      printf_code.operands() = rhs_expr.operands();
      printf_code.location() = rhs_expr.location();

      migrate_expr(printf_code, rhs);
    }

    // 2 printf_formatter does not handle char arrays: fold them to strings.
    fold_printf_char_arrays(args);

    // 3 get the number of characters output (return value)
    printf_formattert printf_formatter;
    // Behind an unrecovered va_list the operand at a %s position is the
    // va_list itself: deriving an object-size bound from it is unsound.
    printf_formatter.args_reliable = args_known;
    printf_formatter(fmt.as_string(), args);
    printf_formatter.as_string(); // populate min_outlen / max_outlen

    // 4. do assign. The return value is the number of characters that would be
    //    written. We can pin it to an exact constant only when the format
    //    string is a compile-time constant AND every conversion was soundly
    //    bounded; we can bound it to [min,max] when those hold but some
    //    argument is nondet; otherwise there is no sound upper bound.
    //
    //    For asprintf/vasprintf specifically, the return value is -1 on
    //    allocation failure and the output length on success. When the format
    //    is not soundly bounded (e.g. a %s with a non-literal argument), we
    //    cap the return at INT_MAX/2 (host int is 32-bit on all supported
    //    targets). This prevents spurious signed-overflow alarms on subsequent
    //    arithmetic such as `applet_len + used` in busybox (GitHub #5144)
    //    while still catching real overflows: any genuine overflow in such
    //    arithmetic requires used to exceed INT_MAX/2, which in turn demands a
    //    >1 GB formatted string — infeasible in practice. Tightening further
    //    would risk masking real overflows; see also GitHub #4976-#4979.
    assign_printf_percent_n(printf_formatter);

    if (!is_nil_expr(lhs))
    {
      const bool sound_bound = format_is_constant && printf_formatter.bounded;
      if (
        sound_bound && !is_allocating &&
        printf_formatter.min_outlen == printf_formatter.max_outlen)
      {
        retval =
          constant_int2tc(int_type2(), BigInt(printf_formatter.max_outlen));
        symex_assign(code_assign2tc(lhs, retval));
      }
      else
      {
        expr2tc nondet = sideeffect2tc(
          int_type2(),
          expr2tc(),
          expr2tc(),
          std::vector<expr2tc>(),
          type2tc(),
          sideeffect2t::allockind::nondet);
        replace_nondet(nondet);
        retval = nondet;
        if (sound_bound)
          assume_printf_range(
            nondet,
            printf_formatter.min_outlen,
            printf_formatter.max_outlen,
            is_allocating);
        else if (is_allocating)
          // -1 on allocation failure; cap success side at INT_MAX/2.
          assume_printf_range(nondet, -1, INT_MAX / 2, false);
        else
          assume(greaterthanequal2tc(
            nondet, constant_int2tc(int_type2(), BigInt(0))));
        symex_assign(code_assign2tc(lhs, nondet));
      }
    }
  }

  assume_printf_length(retval, output_len);

  if (is_allocating && !is_nil_expr(strp) && is_pointer_type(strp->type))
    symex_asprintf_buffer(strp, retval);

  target->output(
    cur_state->guard.as_expr(), cur_state->source, fmt.as_string(), args);
}

// A format that is not a literal says nothing about what an argument receives.
static constexpr uint64_t unknown_store_bytes = UINT64_MAX;

struct scanf_conversion
{
  // False for %n, which the return value does not count.
  bool assigns;
  // Bytes stored (C11 7.21.6.2); 0 for %s and %[, which write from the target
  // to the end of its object.
  uint64_t bytes;
};

static uint64_t scanf_store_bytes(
  char conversion,
  const std::string &length,
  uint64_t field_width)
{
  const auto &ansi = config.ansi_c;
  unsigned bits = ansi.int_width;
  if (conversion == 'c')
    bits = (length == "l" ? ansi.wchar_t_width : ansi.char_width) *
           std::max<uint64_t>(field_width, 1);
  else if (conversion == 'p')
    bits = ansi.address_width;
  else if (std::string("fFeEgGaA").find(conversion) != std::string::npos)
    bits = length == "L"   ? ansi.long_double_width
           : length == "l" ? ansi.double_width
                           : ansi.single_width;
  else if (length == "hh")
    bits = ansi.char_width;
  else if (length == "h")
    bits = ansi.short_int_width;
  else if (length == "l")
    bits = ansi.long_int_width;
  else if (length == "ll" || length == "j")
    bits = ansi.long_long_int_width;
  else if (length == "z" || length == "t")
    bits = ansi.address_width;
  return bits / 8;
}

// One entry per conversion that takes an argument.
static std::vector<scanf_conversion> scanf_conversions(const std::string &fmt)
{
  std::vector<scanf_conversion> conversions;
  for (size_t i = 0; i + 1 < fmt.length(); ++i)
  {
    if (fmt[i] != '%')
      continue;
    if (fmt[++i] == '%')
      continue;

    // Field width and length modifiers. '*' is left out: a suppressed
    // conversion takes no argument.
    uint64_t field_width = 0;
    std::string length;
    while (i < fmt.length() &&
           std::string("-+ #0123456789.hlLzjt").find(fmt[i]) !=
             std::string::npos)
    {
      if (isdigit(fmt[i]))
        field_width =
          std::min<uint64_t>(field_width * 10 + (fmt[i] - '0'), 1 << 20);
      else if (std::string("hlLzjt").find(fmt[i]) != std::string::npos)
        length += fmt[i];
      ++i;
    }

    if (
      i < fmt.length() &&
      std::string("diouxXfFeEgGaAcsp[n").find(fmt[i]) != std::string::npos)
    {
      const bool open_ended = fmt[i] == 's' || fmt[i] == '[';
      conversions.push_back(
        {fmt[i] != 'n',
         open_ended ? 0 : scanf_store_bytes(fmt[i], length, field_width)});
    }
  }
  return conversions;
}

// Largest tail a %s / %[ store havocs byte by byte; beyond it the whole object
// is havocked, which over-approximates.
static constexpr uint64_t max_unrolled_tail = 256;

static bool object_byte_size(const type2tc &type, uint64_t &size)
{
  try
  {
    size = type_byte_size(type).to_uint64();
    return true;
  }
  catch (const array_type2t::array_size_excp &)
  {
    return false;
  }
}

// Byte positions a store writes; nullopt means the whole object.
using byte_positions = std::optional<std::vector<expr2tc>>;

static byte_positions
scanf_tail_positions(const type2tc &object_type, const expr2tc &offset)
{
  uint64_t size = 0;
  if (!is_constant_int2t(offset) || !object_byte_size(object_type, size))
    return std::nullopt;

  const uint64_t start = to_constant_int2t(offset).as_ulong();
  if (start >= size || size - start > max_unrolled_tail)
    return std::nullopt;

  std::vector<expr2tc> positions;
  for (uint64_t pos = start; pos < size; ++pos)
    positions.push_back(gen_ulong(pos));
  return positions;
}

// The static pointee type may be wider than the conversion (e.g. %hhd through
// an int *); the wider of the two is stored.
static uint64_t widen_to_pointee(uint64_t store_bytes, const expr2tc &operand)
{
  if (!is_pointer_type(operand))
    return store_bytes;
  const type2tc &pointee = to_pointer_type(operand->type).subtype;
  if (!is_number_type(pointee) && !is_pointer_type(pointee))
    return store_bytes;
  return std::max<uint64_t>(store_bytes, (pointee->get_width() + 7) / 8);
}

static byte_positions scanf_scalar_positions(
  const type2tc &object_type,
  const expr2tc &offset,
  uint64_t store_bytes)
{
  uint64_t size = 0;
  if (is_constant_int2t(offset) && object_byte_size(object_type, size))
  {
    const uint64_t start = to_constant_int2t(offset).as_ulong();
    if (start + store_bytes > size || (start == 0 && store_bytes == size))
      return std::nullopt;
  }

  std::vector<expr2tc> positions;
  for (uint64_t k = 0; k < store_bytes; ++k)
    positions.push_back(
      add2tc(offset->type, offset, gen_long(offset->type, k)));
  return positions;
}

// The byte array of `object` holding byte `offset`, with `offset` made
// relative to it; nil when there is none or `offset` is symbolic outside it.
// A write through a pointer into a member array stays in that member.
static expr2tc
byte_array_at(expr2tc object, expr2tc &offset, const namespacet &ns)
{
  while (!is_array_type(object) ||
         !is_byte_type(to_array_type(object->type).subtype) ||
         to_array_type(object->type).size_is_infinite)
  {
    if (!is_constant_int2t(offset))
      return expr2tc();
    const BigInt off = to_constant_int2t(offset).value;
    expr2tc inner;
    BigInt start;
    if (is_array_type(object))
    {
      const type2tc &elem = to_array_type(object->type).subtype;
      const BigInt size = type_byte_size(elem, &ns);
      if (size > 0)
      {
        inner =
          index2tc(elem, object, constant_int2tc(size_type2(), off / size));
        start = off - off % size;
      }
    }
    else if (is_struct_type(object))
    {
      const struct_type2t &st = to_struct_type(object->type);
      for (size_t i = 0; i < st.members.size() && is_nil_expr(inner); i++)
      {
        start = member_offset(object->type, st.member_names[i], &ns);
        if (start <= off && off < start + type_byte_size(st.members[i], &ns))
          inner = member2tc(st.members[i], object, st.member_names[i]);
      }
    }
    if (is_nil_expr(inner))
      return expr2tc();
    object = inner;
    offset = constant_int2tc(offset->type, off - start);
  }
  return object;
}

void goto_symext::havoc_sprintf_output(const expr2tc &ptr, const expr2tc &n)
{
  internal_deref_items.clear();
  expr2tc deref = dereference2tc(get_empty_type(), ptr);
  dereference(deref, dereferencet::INTERNAL);
  const std::list<dereference_callbackt::internal_item> items =
    internal_deref_items;
  for (dereference_callbackt::internal_item item : items)
  {
    cur_state->rename(item.guard);
    cur_state->rename(item.offset);
    simplify(item.offset);
    // C11 7.21.6.5p2: snprintf writes at most n bytes, none when n == 0.
    guard2tc guard;
    if (!is_nil_expr(n))
      guard.add(greaterthan2tc(n, gen_zero(n->type)));
    guard.add(item.guard);
    check_read_only_write(item.object, guard.as_expr());
    if (is_constant_string2t(item.object))
      continue;
    assert(is_symbol2t(item.object) && "This only works for variables");

    expr2tc offset = item.offset;
    const expr2tc array = byte_array_at(item.object, offset, ns);
    if (is_nil_expr(array))
    {
      symex_havoc_store(item, ptr, 0, guard);
      continue;
    }

    // One assignment for the whole tail, as memset_dynamic; the item's guard
    // goes inside the lambda so later reads reduce.
    static unsigned lambdas = 0;
    const type2tc idx_t = size_type2();
    const expr2tc k =
      symbol2tc(idx_t, fmt::format("__ESBMC_sprintf_index${}", lambdas++));
    const expr2tc off = typecast2tc(idx_t, offset);
    expr2tc within = and2tc(item.guard, lessthanequal2tc(off, k));
    if (!is_nil_expr(n))
      within = and2tc(
        within, lessthan2tc(sub2tc(idx_t, k, off), typecast2tc(idx_t, n)));
    expr2tc fresh = gen_nondet(array->type);
    replace_nondet(fresh);
    const type2tc &elem = to_array_type(array->type).subtype;
    symex_assign(
      code_assign2tc(
        array,
        array_lambda2tc(
          array->type,
          k,
          if2tc(
            elem, within, index2tc(elem, fresh, k), index2tc(elem, array, k)))),
      false,
      cur_state->guard);
  }
}

void goto_symext::symex_havoc_store(
  const dereference_callbackt::internal_item &item,
  const expr2tc &operand,
  uint64_t store_bytes,
  const guard2tc &stored)
{
  expr2tc offset = item.offset;
  simplify(offset);

  byte_positions positions;
  if (store_bytes == 0)
    positions = scanf_tail_positions(item.object->type, offset);
  else if (store_bytes != unknown_store_bytes)
    positions = scanf_scalar_positions(
      item.object->type, offset, widen_to_pointee(store_bytes, operand));

  if (!positions)
  {
    symex_assign(
      code_assign2tc(item.object, gen_nondet(item.object->type)),
      false,
      stored);
    return;
  }

  const bool big_endian =
    config.ansi_c.endianess == configt::ansi_ct::IS_BIG_ENDIAN;
  for (const expr2tc &pos : *positions)
    symex_assign(
      code_assign2tc(
        byte_extract2tc(get_uint8_type(), item.object, pos, big_endian),
        gen_nondet(get_uint8_type())),
      false,
      stored);
}

void goto_symext::symex_input(const code_function_call2t &func_call)
{
  assert(is_symbol2t(func_call.function));

  unsigned fmt_idx;
  const irep_idt func_name = to_symbol2t(func_call.function).thename;

  if (func_name == "c:@F@scanf")
  {
    assert(func_call.operands.size() >= 2 && "Wrong scanf signature");
    fmt_idx = 0;
  }
  else if (func_name == "c:@F@fscanf" || func_name == "c:@F@sscanf")
  {
    assert(func_call.operands.size() >= 3 && "Wrong fscanf/sscanf signature");
    fmt_idx = 1;
  }
  else
    abort();

  cur_state->source.pc--;

  expr2tc fmt_operand = func_call.operands[fmt_idx];
  cur_state->rename(fmt_operand);

  const size_t available_args = func_call.operands.size() - (fmt_idx + 1);
  std::vector<scanf_conversion> conversions(
    available_args, {true, unknown_store_bytes});
  const expr2tc &base_expr = get_base_object(fmt_operand);
  if (is_constant_string2t(base_expr))
    conversions =
      scanf_conversions(to_constant_string2t(base_expr).value.as_string());
  conversions.resize(std::min(conversions.size(), available_args));

  // C11 7.21.6.2p16: EOF if input fails before the first conversion, else the
  // number of items assigned, which a matching failure can leave below the
  // number of conversions.
  const long items = std::count_if(
    conversions.begin(), conversions.end(), [](const scanf_conversion &c) {
      return c.assigns;
    });
  expr2tc count = gen_nondet(int_type2());
  replace_nondet(count);
  assume(and2tc(
    greaterthanequal2tc(count, gen_long(int_type2(), -1)),
    lessthanequal2tc(count, gen_long(int_type2(), items))));
  if (func_call.ret)
    symex_assign(code_assign2tc(func_call.ret, count));

  // TODO: fill / cut off the inputs stream based on the length limits.

  // C11 6.5.2.2p10: every argument is evaluated before the call, so resolve
  // each target before a store can change a pointer a later argument reads.
  struct scanf_targett
  {
    dereference_callbackt::internal_item item;
    expr2tc operand;
    uint64_t bytes;
    guard2tc guard;
  };
  std::vector<scanf_targett> targets;
  long assigned = 0;
  for (size_t i = 0; i < conversions.size(); i++)
  {
    // Item k is stored only when the k conversions before it matched too,
    // and a %n target only when every item before it was assigned.
    guard2tc stored;
    if (conversions[i].assigns)
      stored.add(greaterthan2tc(count, gen_long(int_type2(), assigned++)));
    else if (assigned > 0)
      stored.add(greaterthanequal2tc(count, gen_long(int_type2(), assigned)));

    expr2tc operand = func_call.operands[fmt_idx + 1 + i];
    internal_deref_items.clear();
    expr2tc deref = dereference2tc(get_empty_type(), operand);
    dereference(deref, dereferencet::INTERNAL);

    for (const auto &item : internal_deref_items)
    {
      expr2tc guard_expr = item.guard;
      cur_state->rename(guard_expr);
      guard2tc guard = stored;
      guard.add(guard_expr);
      scanf_targett target{item, operand, conversions[i].bytes, guard};
      cur_state->rename(target.item.offset);
      targets.push_back(target);
    }
  }
  for (const scanf_targett &target : targets)
  {
    check_read_only_write(target.item.object, target.guard.as_expr());
    if (is_constant_string2t(target.item.object))
      continue;
    assert(is_symbol2t(target.item.object) && "This only works for variables");
    symex_havoc_store(target.item, target.operand, target.bytes, target.guard);
  }

  cur_state->source.pc++;
}
