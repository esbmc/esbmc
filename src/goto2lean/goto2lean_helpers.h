#ifndef ESBMC_GOTO2LEAN_HELPERS_H
#define ESBMC_GOTO2LEAN_HELPERS_H

#include <irep2/irep2_utils.h>
#include <util/irep/location.h>

#include <algorithm>
#include <string>

inline std::string shorthand(const std::string &id)
{
  std::string::size_type pos = id.rfind('@');
  return pos == std::string::npos ? id : id.substr(pos + 1);
}

inline bool is_bitvector(const type2tc &t)
{
  return is_unsignedbv_type(t) || is_signedbv_type(t);
}

inline const expr2tc &operand(const expr2tc &e, unsigned k)
{
  return *e->get_sub_expr(k);
}

// `a < b`, `a <= b`, `a > b` or `a >= b`, read as `l < r` or `l ≤ r`.
struct comparisont
{
  const expr2tc &l, &r;
  bool strict;
};

inline comparisont ordered(const expr2tc &e)
{
  const expr2tc &a = operand(e, 0);
  const expr2tc &b = operand(e, 1);
  bool swap = is_greaterthan2t(e) || is_greaterthanequal2t(e);
  return {swap ? b : a, swap ? a : b, is_lessthan2t(e) || is_greaterthan2t(e)};
}

// ESBMC encodes an operator as signed unless both operands are unsigned.
inline bool both_unsigned(const expr2tc &e)
{
  return is_unsignedbv_type(operand(e, 0)->type) &&
         is_unsignedbv_type(operand(e, 1)->type);
}

/// Whether an operand of `e` is not as wide as `e` itself. The front end types
/// a promoted `_BitInt` operator this way, and Lean would infer the operand's
/// width where ESBMC uses that of `e`.
inline bool mixes_widths(const expr2tc &e)
{
  unsigned first = 0;
  unsigned last = 2;
  switch (e->expr_id)
  {
  case expr2t::neg_id:
  case expr2t::bitnot_id:
  case expr2t::shl_id:
  case expr2t::lshr_id:
  case expr2t::ashr_id:
    last = 1;
    break;
  case expr2t::if_id:
    first = 1, last = 3;
    break;
  case expr2t::add_id:
  case expr2t::sub_id:
  case expr2t::mul_id:
  case expr2t::div_id:
  case expr2t::modulus_id:
  case expr2t::bitand_id:
  case expr2t::bitor_id:
  case expr2t::bitxor_id:
    break;
  default:
    return false;
  }
  for (unsigned k = first; k < last; ++k)
  {
    const type2tc &t = operand(e, k)->type;
    if (
      is_bitvector(e->type) && is_bitvector(t) &&
      t->get_width() != e->type->get_width())
      return true;
  }
  return false;
}

inline bool is_nondet(const expr2tc &e)
{
  return is_sideeffect2t(e) &&
         to_sideeffect2t(e).kind == sideeffect_allockind::nondet;
}

/// The property text of `loc` for a Lean `--` comment. It can hold a newline
/// from the source, which would end the comment.
inline std::string comment_text(const locationt &loc)
{
  std::string text = loc.comment().as_string();
  std::replace_if(
    text.begin(), text.end(), [](unsigned char c) { return c < ' '; }, ' ');
  return text;
}

#endif
