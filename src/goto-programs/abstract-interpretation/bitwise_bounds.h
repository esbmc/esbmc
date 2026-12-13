#ifndef BITWISE_BOUNDS_H_INCLUDED
#define BITWISE_BOUNDS_H_INCLUDED

#define UINT_X unsigned /// replace this with appropriate unsigned integer type
#define INT_X int       /// replace this with appropriate signed integer type

/**
 * Adaptation of the algorithm in Henry S. Warren Jr., "Hacker's Delight", 2003
 * for unsigned integers of any width, by scanning from the least significant
 * bit.
 * @author Edoardo Manino.
 * @brief Maximum value of x | y given x in [a,b] and y in [c,d]
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
UINT_X unsigned_max_or(UINT_X a, UINT_X b, UINT_X c, UINT_X d)
{
  UINT_X extra_bits = 0;

  // scan all the bits that are active in both upper bounds
  UINT_X cand_bits = b & d;
  while (cand_bits != 0)
  {
    // isolate the least significant candidate bit
    // e.g. cand_bits = 0b01101010 yields least_bit = 0b00000010
    UINT_X least_bit = cand_bits & (-cand_bits);

    // reduce b and d by removing least_bit and activating all the less
    // significant ones e.g. b = 0b00101100 and least_bit = 0b00001000 yields
    // alternate_b = 0b00100111
    UINT_X alternate_b = (b - least_bit) | (least_bit - 1);
    UINT_X alternate_d = (d - least_bit) | (least_bit - 1);

    // stop only if both alternate values are outside of the valid interval
    if (alternate_b < a && alternate_d < c)
      break;

    // collect the extra activated bits
    // e.g. least_bit = 0b00001000 yields extra_bits |= 0b00000111
    extra_bits |= (least_bit - 1);

    // remove the least significant bit from the candidates until none is left
    cand_bits &= (cand_bits - 1);
  }

  // the maximum value is the disjunction of both upper bounds and the extra
  // bits
  return b | d | extra_bits;
}

/**
 * Adaptation of the algorithm in Henry S. Warren Jr., "Hacker's Delight", 2003
 * for unsigned integers of any width, by scanning from the least significant
 * bit.
 * @author Edoardo Manino.
 * @brief Minimum value of x | y given x in [a,b] and y in [c,d]
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
UINT_X unsigned_min_or(UINT_X a, UINT_X b, UINT_X c, UINT_X d)
{
  UINT_X best_a = a;
  UINT_X best_c = c;

  // scan all the bits that are already active in the other lower bound
  UINT_X cand_bits = ~a & c;
  while (cand_bits != 0)
  {
    // isolate the least significant candidate bit
    // e.g. cand_bits = 0b01101010 yields least_bit = 0b00000010
    UINT_X least_bit = cand_bits & (-cand_bits);

    // increase a by adding least_bit and de-activating all the less significant
    // ones e.g. a = 0b00101100 and least_bit = 0b00010000 yields alternate_a =
    // 0b00110000
    UINT_X alternate_a = (a | least_bit) & (-least_bit);

    // stop if the alternate value is outside of the valid interval
    if (alternate_a > b)
      break;

    // keep track of the best value of a found so far
    best_a = alternate_a;

    // remove the least significant bit from the candidates until none is left
    cand_bits &= (cand_bits - 1);
  }

  // repeat the same procedure for the interval y in [c,d]
  cand_bits = a & ~c;
  while (cand_bits != 0)
  {
    UINT_X least_bit = cand_bits & (-cand_bits);
    UINT_X alternate_c = (c | least_bit) & (-least_bit);
    if (alternate_c > d)
      break;
    best_c = alternate_c;
    cand_bits &= (cand_bits - 1);
  }

  // compute two separate bounds with the modified a and c
  // note: since best_a >= a and best_c >= c,
  // using best_a | best_c could give unsound results
  UINT_X min_1 = best_a | c;
  UINT_X min_2 = a | best_c;

  // return the lowest bound
  return (min_1 < min_2) ? min_1 : min_2;
}

/**
 * Implementation of the algorithm in Henry S. Warren Jr., "Hacker's Delight",
 * 2003
 * @author Edoardo Manino.
 * @brief Maximum value of x & y given x in [a,b] and y in [c,d]
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
UINT_X unsigned_max_and(UINT_X a, UINT_X b, UINT_X c, UINT_X d)
{
  return ~unsigned_min_or(~b, ~a, ~d, ~c);
}

/**
 * Implementation of the algorithm in Henry S. Warren Jr., "Hacker's Delight",
 * 2003
 * @author Edoardo Manino.
 * @brief Minimum value of x & y given x in [a,b] and y in [c,d]
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
UINT_X unsigned_min_and(UINT_X a, UINT_X b, UINT_X c, UINT_X d)
{
  return ~unsigned_max_or(~b, ~a, ~d, ~c);
}

/**
 * Implementation of the algorithm in Henry S. Warren Jr., "Hacker's Delight",
 * 2003
 * @author Edoardo Manino.
 * @brief Maximum value of x ^ y given x in [a,b] and y in [c,d]
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
UINT_X unsigned_max_xor(UINT_X a, UINT_X b, UINT_X c, UINT_X d)
{
  return unsigned_max_or(
    0, unsigned_max_and(a, b, ~d, ~c), 0, unsigned_max_and(~b, ~a, c, d));
}

/**
 * Implementation of the algorithm in Henry S. Warren Jr., "Hacker's Delight",
 * 2003
 * @author Edoardo Manino.
 * @brief Minimum value of x ^ y given x in [a,b] and y in [c,d]
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
UINT_X unsigned_min_xor(UINT_X a, UINT_X b, UINT_X c, UINT_X d)
{
  return unsigned_min_and(a, b, ~d, ~c) | unsigned_min_and(~b, ~a, c, d);
}

/**
 * Upper bound on interval left shift
 * @author Edoardo Manino.
 * @brief Maximum value of x << y given x in [a,b] and y in [c,d]
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
UINT_X unsigned_max_left_shift(UINT_X, UINT_X b, UINT_X, UINT_X d)
{
  return b << d;
}

/**
 * Lower bound on interval left shift
 * @author Edoardo Manino.
 * @brief Minimum value of x << y given x in [a,b] and y in [c,d]
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
UINT_X unsigned_min_left_shift(UINT_X a, UINT_X, UINT_X c, UINT_X)
{
  return a << c;
}

/**
 * Upper bound on interval right shift
 * @author Edoardo Manino.
 * @brief Maximum value of x >> y given x in [a,b] and y in [c,d]
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
UINT_X unsigned_max_right_shift(UINT_X, UINT_X b, UINT_X c, UINT_X)
{
  return b >> c;
}

/**
 * Lower bound on interval right shift
 * @author Edoardo Manino.
 * @brief Minimum value of x >> y given x in [a,b] and y in [c,d]
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
UINT_X unsigned_min_right_shift(UINT_X a, UINT_X, UINT_X, UINT_X d)
{
  return a >> d;
}

/**
 * Implementation of the algorithm in Henry S. Warren Jr., "Hacker's Delight",
 * 2003
 * @author Edoardo Manino.
 * @brief Maximum value of x | y given x in [a,b] and y in [c,d], potentially
 * negative
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
INT_X signed_max_or(INT_X a, INT_X b, INT_X c, INT_X d)
{
  if (a < 0)
  {
    if (b < 0)
    {
      if (c < 0)
      {
        if (d < 0)
        {
          return unsigned_max_or(a, b, c, d); // a < 0, b < 0, c < 0, d < 0
        }
        else
        {
          return -1; // a < 0, b < 0, c < 0, d >= 0
        }
      }
      else
      {
        return unsigned_max_or(a, b, c, d); // a < 0, b < 0, c >= 0, d >= 0
      }
    }
    else
    {
      if (c < 0)
      {
        if (d < 0)
        {
          return -1; // a < 0, b >= 0, c < 0, d < 0
        }
        else
        {
          return unsigned_max_or(0, b, 0, d); // a < 0, b >= 0, c < 0, d >= 0
        }
      }
      else
      {
        return unsigned_max_or(0, b, c, d); // a < 0, b >= 0, c >= 0, d >= 0
      }
    }
  }
  else
  {
    if (c < 0)
    {
      if (d < 0)
      {
        return unsigned_max_or(a, b, c, d); // a >= 0, b >= 0, c < 0, d < 0
      }
      else
      {
        return unsigned_max_or(a, b, 0, d); // a >= 0, b >= 0, c < 0, d >= 0
      }
    }
    else
    {
      return unsigned_max_or(a, b, c, d); // a >= 0, b >= 0, c >= 0, d >= 0
    }
  }
}

/**
 * Implementation of the algorithm in Henry S. Warren Jr., "Hacker's Delight",
 * 2003
 * @author Edoardo Manino.
 * @brief Minimum value of x | y given x in [a,b] and y in [c,d], potentially
 * negative
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
INT_X signed_min_or(INT_X a, INT_X b, INT_X c, INT_X d)
{
  if (a < 0)
  {
    if (b < 0)
    {
      if (c < 0)
      {
        if (d < 0)
        {
          return unsigned_min_or(a, b, c, d); // a < 0, b < 0, c < 0, d < 0
        }
        else
        {
          return a; // a < 0, b < 0, c < 0, d >= 0
        }
      }
      else
      {
        return unsigned_min_or(a, b, c, d); // a < 0, b < 0, c >= 0, d >= 0
      }
    }
    else
    {
      if (c < 0)
      {
        if (d < 0)
        {
          return c; // a < 0, b >= 0, c < 0, d < 0
        }
        else
        {
          return (a < c) ? a : c; // a < 0, b >= 0, c < 0, d >= 0
        }
      }
      else
      {
        return unsigned_min_or(a, -1, c, d); // a < 0, b >= 0, c >= 0, d >= 0
      }
    }
  }
  else
  {
    if (c < 0)
    {
      if (d < 0)
      {
        return unsigned_min_or(a, b, c, d); // a >= 0, b >= 0, c < 0, d < 0
      }
      else
      {
        return unsigned_min_or(a, b, c, -1); // a >= 0, b >= 0, c < 0, d >= 0
      }
    }
    else
    {
      return unsigned_min_or(a, b, c, d); // a >= 0, b >= 0, c >= 0, d >= 0
    }
  }
}

/**
 * Implementation of the algorithm in Henry S. Warren Jr., "Hacker's Delight",
 * 2003
 * @author Edoardo Manino.
 * @brief Maximum value of x & y given x in [a,b] and y in [c,d], potentially
 * negative
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
INT_X signed_max_and(INT_X a, INT_X b, INT_X c, INT_X d)
{
  return ~signed_min_or(~b, ~a, ~d, ~c);
}

/**
 * Implementation of the algorithm in Henry S. Warren Jr., "Hacker's Delight",
 * 2003
 * @author Edoardo Manino.
 * @brief Minimum value of x & y given x in [a,b] and y in [c,d], potentially
 * negative
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
INT_X signed_min_and(INT_X a, INT_X b, INT_X c, INT_X d)
{
  return ~signed_max_or(~b, ~a, ~d, ~c);
}

/**
 * Original upper bound on signed interval XOR, inspired by the case-based
 * algorithm for signed interval OR in Henry S. Warren Jr., "Hacker's Delight",
 * 2003
 * @author Edoardo Manino.
 * @brief Maximum value of x ^ y given x in [a,b] and y in [c,d], potentially
 * negative
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
INT_X signed_max_xor(INT_X a, INT_X b, INT_X c, INT_X d)
{
  if (a < 0)
  {
    if (b < 0)
    {
      if (c < 0)
      {
        if (d < 0)
        {
          return unsigned_max_xor(a, b, c, d); // a < 0, b < 0, c < 0, d < 0
        }
        else
        {
          return unsigned_max_xor(a, b, c, -1); // a < 0, b < 0, c < 0, d >= 0
        }
      }
      else
      {
        return unsigned_max_xor(a, b, c, d); // a < 0, b < 0, c >= 0, d >= 0
      }
    }
    else
    {
      if (c < 0)
      {
        if (d < 0)
        {
          return unsigned_max_xor(a, -1, c, d); // a < 0, b >= 0, c < 0, d < 0
        }
        else
        {
          INT_X e = unsigned_max_xor(a, -1, c, -1);
          INT_X f = unsigned_max_xor(0, b, 0, d);
          return (e > f) ? e : f; // a < 0, b >= 0, c < 0, d >= 0
        }
      }
      else
      {
        return unsigned_max_xor(0, b, c, d); // a < 0, b >= 0, c >= 0, d >= 0
      }
    }
  }
  else
  {
    if (c < 0)
    {
      if (d < 0)
      {
        return unsigned_max_xor(a, b, c, d); // a >= 0, b >= 0, c < 0, d < 0
      }
      else
      {
        return unsigned_max_xor(a, b, 0, d); // a >= 0, b >= 0, c < 0, d >= 0
      }
    }
    else
    {
      return unsigned_max_xor(a, b, c, d); // a >= 0, b >= 0, c >= 0, d >= 0
    }
  }
}

/**
 * Original lower bound on signed interval XOR, inspired by the case-based
 * algorithm for signed interval OR in Henry S. Warren Jr., "Hacker's Delight",
 * 2003
 * @author Edoardo Manino.
 * @brief Minimum value of x ^ y given x in [a,b] and y in [c,d], potentially
 * negative
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
INT_X signed_min_xor(INT_X a, INT_X b, INT_X c, INT_X d)
{
  if (a < 0)
  {
    if (b < 0)
    {
      if (c < 0)
      {
        if (d < 0)
        {
          return unsigned_min_xor(a, b, c, d); // a < 0, b < 0, c < 0, d < 0
        }
        else
        {
          return unsigned_min_xor(a, b, 0, d); // a < 0, b < 0, c < 0, d >= 0
        }
      }
      else
      {
        return unsigned_min_xor(a, b, c, d); // a < 0, b < 0, c >= 0, d >= 0
      }
    }
    else
    {
      if (c < 0)
      {
        if (d < 0)
        {
          return unsigned_min_xor(0, b, c, d); // a < 0, b >= 0, c < 0, d < 0
        }
        else
        {
          INT_X e = unsigned_min_xor(a, -1, 0, d);
          INT_X f = unsigned_min_xor(0, b, c, -1);
          return (e < f) ? e : f; // a < 0, b >= 0, c < 0, d >= 0
        }
      }
      else
      {
        return unsigned_min_xor(a, -1, c, d); // a < 0, b >= 0, c >= 0, d >= 0
      }
    }
  }
  else
  {
    if (c < 0)
    {
      if (d < 0)
      {
        return unsigned_min_xor(a, b, c, d); // a >= 0, b >= 0, c < 0, d < 0
      }
      else
      {
        return unsigned_min_xor(a, b, c, -1); // a >= 0, b >= 0, c < 0, d >= 0
      }
    }
    else
    {
      return unsigned_min_xor(a, b, c, d); // a >= 0, b >= 0, c >= 0, d >= 0
    }
  }
}

/**
 * Upper bound on interval left shift
 * @author Edoardo Manino.
 * @brief Maximum value of x << y given x in [a,b] and y in [c,d], potentially
 * negative
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
INT_X signed_max_left_shift(INT_X, INT_X b, UINT_X c, UINT_X d)
{
  if (b >= 0)
    return b << d;
  else
    return b << c;
}

/**
 * Lower bound on interval left shift
 * @author Edoardo Manino.
 * @brief Minimum value of x << y given x in [a,b] and y in [c,d], potentially
 * negative
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
INT_X signed_min_left_shift(INT_X a, INT_X, UINT_X c, UINT_X d)
{
  if (a >= 0)
    return a << c;
  else
    return a << d;
}

/**
 * Upper bound on interval right shift
 * @author Edoardo Manino.
 * @brief Maximum value of x >> y given x in [a,b] and y in [c,d], potentially
 * negative
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
INT_X signed_max_right_shift(INT_X, INT_X b, UINT_X c, UINT_X d)
{
  if (b >= 0)
    return b >> c;
  else
    return b >> d;
}

/**
 * Lower bound on interval right shift
 * @author Edoardo Manino.
 * @brief Minimum value of x >> y given x in [a,b] and y in [c,d], potentially
 * negative
 * @param a Min value of variable x
 * @param b Max value of variable x
 * @param c Min value of variable y
 * @param d Max value of variable y
 */
INT_X signed_min_right_shift(INT_X a, INT_X, UINT_X c, UINT_X d)
{
  if (a >= 0)
    return a >> d;
  else
    return a >> c;
}

#define UINT_FUNC(FUNC, LHS, RHS)                                              \
  FUNC(                                                                        \
    LHS.get_lower().to_uint64(),                                               \
    LHS.get_upper().to_uint64(),                                               \
    RHS.get_lower().to_uint64(),                                               \
    RHS.get_upper().to_uint64())

#define INT_FUNC(FUNC, LHS, RHS)                                               \
  FUNC(                                                                        \
    LHS.get_lower().to_int64(),                                                \
    LHS.get_upper().to_int64(),                                                \
    RHS.get_lower().to_int64(),                                                \
    RHS.get_upper().to_int64())

#define GET_BIT_INTERVALS(NAME, MIN_UFUNC, MAX_UFUNC, MIN_FUNC, MAX_FUNC)      \
  template <>                                                                  \
  interval_templatet<BigInt> interval_templatet<BigInt>::NAME(                 \
    const interval_templatet<BigInt> &lhs,                                     \
    const interval_templatet<BigInt> &rhs) const                               \
  {                                                                            \
    interval_templatet<BigInt> result;                                         \
    if (!lhs.lower || !lhs.upper || !rhs.lower || !rhs.upper)                  \
      return result;                                                           \
    if (is_unsignedbv_type(lhs.type) && is_unsignedbv_type(rhs.type))          \
    {                                                                          \
      result.set_lower(UINT_FUNC(MIN_UFUNC, lhs, rhs));                        \
      result.set_upper(UINT_FUNC(MAX_UFUNC, lhs, rhs));                        \
    }                                                                          \
    else if (is_signedbv_type(lhs.type) && is_signedbv_type(rhs.type))         \
    {                                                                          \
      result.set_lower(INT_FUNC(MIN_FUNC, lhs, rhs));                          \
      result.set_upper(INT_FUNC(MAX_FUNC, lhs, rhs));                          \
    }                                                                          \
    return result;                                                             \
  }

#include <big-int/bigint.hh>

GET_BIT_INTERVALS(
  interval_bitand,
  unsigned_min_and,
  unsigned_max_and,
  signed_min_and,
  signed_max_and)

GET_BIT_INTERVALS(
  interval_bitor,
  unsigned_min_or,
  unsigned_max_or,
  signed_min_or,
  signed_max_or)

GET_BIT_INTERVALS(
  interval_bitxor,
  unsigned_min_xor,
  unsigned_max_xor,
  signed_min_xor,
  signed_max_xor)

GET_BIT_INTERVALS(
  interval_logical_right_shift,
  unsigned_min_right_shift,
  unsigned_max_right_shift,
  signed_min_right_shift,
  signed_max_right_shift)

template <>
interval_templatet<BigInt>
interval_templatet<BigInt>::interval_arithmetic_right_shift(
  const interval_templatet<BigInt> &lhs,
  const interval_templatet<BigInt> &rhs) const
{
  interval_templatet<BigInt> result;
  if (!lhs.lower || !lhs.upper || !rhs.lower || !rhs.upper)
    return result;
  if (!is_signedbv_type(lhs.type) || !is_signedbv_type(rhs.type))
    return result;

  if (rhs.get_lower() < 0 || rhs.get_upper() >= BigInt(lhs.type->get_width()))
    return result;
  result.set_lower(INT_FUNC(signed_min_right_shift, lhs, rhs));
  result.set_upper(INT_FUNC(signed_max_right_shift, lhs, rhs));
  return result;
}

GET_BIT_INTERVALS(
  interval_left_shift,
  unsigned_min_left_shift,
  unsigned_max_left_shift,
  signed_min_left_shift,
  signed_max_left_shift)

#undef UINT_FUNC
#undef INT_FUNC
#undef GET_BIT_INTERVALS

#endif // BITWISE_BOUNDS_H_INCLUDED
