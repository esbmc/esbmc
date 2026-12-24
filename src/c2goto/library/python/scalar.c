#include <stdint.h>
#include <string.h>
#include "python_types.h"

// Byte-compare with fast paths for the sizes short scalar strings actually
// use; falls back to memcmp otherwise.
static inline int
__python_scalar_bytes_equal(const void *a, const void *b, size_t size)
{
__ESBMC_HIDE:;
  if (size == 1)
    return *(const uint8_t *)a == *(const uint8_t *)b;
  if (size == 2)
    return *(const uint16_t *)a == *(const uint16_t *)b;
  if (size == 4)
    return *(const uint32_t *)a == *(const uint32_t *)b;
  if (size == 8)
    return *(const uint64_t *)a == *(const uint64_t *)b;
  return memcmp(a, b, size) == 0;
}

// Copy with fast paths for the sizes short scalar strings/values actually use.
static inline void
__python_scalar_bytes_copy(void *dst, const void *src, size_t size)
{
__ESBMC_HIDE:;
  if (size == 1)
    *(uint8_t *)dst = *(const uint8_t *)src;
  else if (size == 2)
    *(uint16_t *)dst = *(const uint16_t *)src;
  else if (size == 4)
    *(uint32_t *)dst = *(const uint32_t *)src;
  else if (size == 8)
    *(uint64_t *)dst = *(const uint64_t *)src;
  else
    memcpy(dst, src, size);
}

// Copies `size` bytes from `value` into non-expiring storage, so a
// PyObject's `.value` pointer stays valid after the assigning branch's
// locals go DEAD at the join.
void *__python_scalar_tag_copy(const void *value, size_t size)
{
__ESBMC_HIDE:;
  void *copied = __ESBMC_alloca(size);
  __python_scalar_bytes_copy(copied, value, size);
  return copied;
}

// Copies an int into storage of its own type, so the store and every read
// of `.value` stay whole-word rather than byte-level (which wraps at 64 bits
// under --ir).
void *__python_scalar_int_copy(long long value)
{
__ESBMC_HIDE:;
  long long *copied = __ESBMC_alloca(sizeof(long long));
  *copied = value;
  return copied;
}

// Copies a float into storage of its own type: a byte-level copy reads the
// double as an integer, which --ir cannot undo (the float comes back unknown).
void *__python_scalar_double_copy(double value)
{
__ESBMC_HIDE:;
  double *copied = __ESBMC_alloca(sizeof(double));
  *copied = value;
  return copied;
}

// Three-way compares (-1/0/1) of numbers, giving 2 when a NaN leaves them
// unordered. An int, a bool and a float all compare by value, as in CPython.
static inline int __python_scalar_cmp_float_float(double a, double b)
{
__ESBMC_HIDE:;
  if (a < b)
    return -1;
  if (a > b)
    return 1;
  return a == b ? 0 : 2;
}

// Exact, as in CPython: widening n alone ties 2^53 + 1 with 2^53. A strict
// order between f and (double)n carries over to n, since rounding is
// monotonic. A tie makes f integral, so it converts back exactly unless n
// rounded up to 2^63.
static inline int __python_scalar_cmp_float_int(double f, long long n)
{
__ESBMC_HIDE:;
  double widened = (double)n;
  if (f != widened)
    return __python_scalar_cmp_float_float(f, widened);
  if (f >= 0x1p63)
    return 1;
  // f == widened here, so converting widened, which depends on n only,
  // gives the same value without a symbolic float-to-int conversion.
  long long whole = (long long)widened;
  return (whole > n) - (whole < n);
}

static inline int __python_scalar_cmp_flip(int cmp)
{
__ESBMC_HIDE:;
  return cmp == 2 ? 2 : -cmp;
}

// `tagged` holds an int, a bool (widened to long long) or a float.
static inline int __python_scalar_cmp_tagged_int(
  const PyObject *tagged,
  size_t float_type_id,
  long long value)
{
__ESBMC_HIDE:;
  if (tagged->type_id == float_type_id)
    return __python_scalar_cmp_float_int(*(const double *)tagged->value, value);
  long long tagged_val = *(const long long *)tagged->value;
  return (tagged_val > value) - (tagged_val < value);
}

static inline int __python_scalar_cmp_tagged_float(
  const PyObject *tagged,
  size_t float_type_id,
  double value)
{
__ESBMC_HIDE:;
  if (tagged->type_id == float_type_id)
    return __python_scalar_cmp_float_float(
      *(const double *)tagged->value, value);
  return __python_scalar_cmp_flip(
    __python_scalar_cmp_float_int(value, *(const long long *)tagged->value));
}

static inline int __python_scalar_cmp_tagged_num(
  const PyObject *a,
  const PyObject *b,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  return __python_scalar_cmp_flip(
    a->type_id == float_type_id
      ? __python_scalar_cmp_tagged_float(
          b, float_type_id, *(const double *)a->value)
      : __python_scalar_cmp_tagged_int(
          b, float_type_id, *(const long long *)a->value));
}

// The arithmetic helpers return a long long, but a float operand makes the
// result a float.
static inline void __python_scalar_refuse_float(int is_float)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    !is_float,
    "Unsupported: arithmetic on a dynamically-typed value holding a float");
  __ESBMC_assume(!is_float);
}

static inline double
__python_scalar_as_double(const PyObject *tagged, size_t float_type_id)
{
__ESBMC_HIDE:;
  if (tagged->type_id == float_type_id)
    return *(const double *)tagged->value;
  return (double)*(const long long *)tagged->value;
}

static inline void __python_scalar_refuse_float_operand(
  const PyObject *lhs,
  const PyObject *rhs,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  __python_scalar_refuse_float(
    lhs->type_id == float_type_id || rhs->type_id == float_type_id);
}

// `is_number` says `tagged` holds an int, a bool or a float.
int __python_scalar_eq_num(
  const PyObject *tagged,
  int is_number,
  long long value,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  if (!tagged || !is_number)
    return 0;
  return __python_scalar_cmp_tagged_int(tagged, float_type_id, value) == 0;
}

int __python_scalar_eq_float(
  const PyObject *tagged,
  int is_number,
  double value,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  if (!tagged || !is_number)
    return 0;
  return __python_scalar_cmp_tagged_float(tagged, float_type_id, value) == 0;
}

int __python_scalar_eq_str(
  const PyObject *tagged,
  size_t type_id,
  const char *value,
  size_t size)
{
__ESBMC_HIDE:;
  // False on a type_id or size mismatch.
  if (!tagged || tagged->type_id != type_id || tagged->size != size)
    return 0;
  return __python_scalar_bytes_equal(tagged->value, value, size);
}

// Three-way compare against a numeric literal (-1/0/1, or 2 if unordered).
// Shared by Lt/LtE/Gt/GtE -- the frontend composes the boolean from this.
int __python_scalar_cmp_num(
  const PyObject *tagged,
  int is_number,
  long long value,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    tagged && is_number,
    "TypeError: comparison not supported between these types");
  if (!tagged || !is_number)
    return 0;
  return __python_scalar_cmp_tagged_int(tagged, float_type_id, value);
}

int __python_scalar_cmp_float(
  const PyObject *tagged,
  int is_number,
  double value,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    tagged && is_number,
    "TypeError: comparison not supported between these types");
  if (!tagged || !is_number)
    return 0;
  return __python_scalar_cmp_tagged_float(tagged, float_type_id, value);
}

// Lexicographic three-way compare against a literal str (-1/0/1). The loop
// bound (`value_size`) is the literal's own compile-time length, not a
// symbolic memcmp-style n. `.size`/`value_size` include the trailing '\0',
// so the `i >= tagged->size` guard (stopping the read there) already gives
// the correct prefix ordering ("ab" < "abc") for free.
int __python_scalar_cmp_str(
  const PyObject *tagged,
  size_t type_id,
  const char *value,
  size_t value_size)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    tagged && tagged->type_id == type_id,
    "TypeError: comparison not supported between these types");
  if (!tagged || tagged->type_id != type_id)
    return 0;

  for (size_t i = 0; i < value_size; ++i)
  {
    if (i >= tagged->size)
      return -1;
    unsigned char a = ((const unsigned char *)tagged->value)[i];
    unsigned char b = (unsigned char)value[i];
    if (a != b)
      return a < b ? -1 : 1;
  }
  return tagged->size > value_size ? 1 : 0;
}

// Tagged-vs-tagged equality. `bool` and `int` compare equal in real
// Python (`True == 1`), so both count as numeric here.
int __python_scalar_eq_obj(
  const PyObject *a,
  const PyObject *b,
  size_t num_type_id,
  size_t bool_type_id,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  int a_num = a->type_id == num_type_id || a->type_id == bool_type_id ||
              a->type_id == float_type_id;
  int b_num = b->type_id == num_type_id || b->type_id == bool_type_id ||
              b->type_id == float_type_id;
  if (a_num || b_num)
    return a_num && b_num &&
           __python_scalar_cmp_tagged_num(a, b, float_type_id) == 0;
  // Python compares across types as unequal rather than coercing.
  if (a->type_id != b->type_id || a->size != b->size)
    return 0;
  __ESBMC_assert(
    a->size <= ESBMC_PY_STRNLEN_BOUND, "tagged str exceeds the modelled bound");
  for (size_t i = 0; i < ESBMC_PY_STRNLEN_BOUND; ++i)
  {
    if (i >= a->size)
      break;
    if (((const uint8_t *)a->value)[i] != ((const uint8_t *)b->value)[i])
      return 0;
  }
  return 1;
}

// Three-way compare (-1/0/1, or 2 if unordered) between two tagged scalars, for
// Lt/LtE/Gt/GtE. A type mismatch here is a genuine TypeError, unlike equality.
int __python_scalar_cmp_obj(
  const PyObject *a,
  const PyObject *b,
  size_t num_type_id,
  size_t bool_type_id,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  int a_num = a->type_id == num_type_id || a->type_id == bool_type_id ||
              a->type_id == float_type_id;
  int b_num = b->type_id == num_type_id || b->type_id == bool_type_id ||
              b->type_id == float_type_id;
  __ESBMC_assert(
    a_num == b_num && (a_num || a->type_id == b->type_id),
    "TypeError: comparison not supported between these types");
  if (!(a_num == b_num && (a_num || a->type_id == b->type_id)))
    return 0;
  if (a_num)
    return __python_scalar_cmp_tagged_num(a, b, float_type_id);
  __ESBMC_assert(
    a->size <= ESBMC_PY_STRNLEN_BOUND && b->size <= ESBMC_PY_STRNLEN_BOUND,
    "tagged str exceeds the modelled bound");
  for (size_t i = 0; i < ESBMC_PY_STRNLEN_BOUND; ++i)
  {
    if (i >= a->size || i >= b->size)
      break;
    unsigned char av = ((const unsigned char *)a->value)[i];
    unsigned char bv = ((const unsigned char *)b->value)[i];
    if (av != bv)
      return av < bv ? -1 : 1;
  }
  return (a->size > b->size) - (a->size < b->size);
}

// Python truthiness of a tagged scalar: a str is falsy iff empty, a float iff
// 0.0, an int or bool iff 0.
int __python_scalar_truthy(
  const PyObject *tagged,
  size_t str_type_id,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  if (tagged->type_id == str_type_id)
    return *(const char *)tagged->value != '\0';
  if (tagged->type_id == float_type_id)
    return *(const double *)tagged->value != 0.0;
  return *(const long long *)tagged->value != 0;
}

// Bounded strlen for a runtime string pointer -- a plain strlen never
// finishes unwinding over a symbolic buffer.
size_t __python_scalar_strlen_bounded(const char *s)
{
__ESBMC_HIDE:;
  for (size_t i = 0; i < ESBMC_PY_STRNLEN_BOUND; ++i)
  {
    if (s[i] == '\0')
      return i;
  }
  __ESBMC_assert(0, "tagged str exceeds the modelled bound");
  return ESBMC_PY_STRNLEN_BOUND;
}

// Models a runtime type mismatch (e.g. `x + 1` where `x` holds a str) as a
// Python TypeError, the same way IndexError/KeyError are modeled elsewhere
// in this library: an assert on the path that would have raised.
long long __python_scalar_add_num(
  const PyObject *tagged,
  int is_number,
  long long value,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    tagged && is_number, "TypeError: unsupported operand type(s) for +");
  if (!tagged || !is_number)
    return 0;
  __python_scalar_refuse_float(tagged->type_id == float_type_id);
  return *(const long long *)tagged->value + value;
}

// Concatenation order matters, so `tagged_is_left` says which side of `+`
// `tagged` was on. `size` and `value_size` include each operand's trailing
// '\0' -- stripped here so the result ends up with exactly one, at the end.
char *__python_scalar_add_str(
  const PyObject *tagged,
  size_t type_id,
  const char *value,
  size_t value_size,
  int tagged_is_left)
{
__ESBMC_HIDE:;
  int type_matches = tagged && tagged->type_id == type_id;
  __ESBMC_assert(
    type_matches,
    "TypeError: can only concatenate str (not other types) to str");

  size_t tagged_len = tagged->size - 1;
  size_t value_len = value_size - 1;
  char *buffer = __ESBMC_alloca(tagged_len + value_len + 1);
  char *tagged_dst = tagged_is_left ? buffer : buffer + value_len;
  char *value_dst = tagged_is_left ? buffer + tagged_len : buffer;

  // `tagged_len` can be symbolic after a branch join, so use a bounded
  // loop instead of memcpy/memset, which never finish unwinding over it.
  __ESBMC_assert(
    tagged_len <= ESBMC_PY_STRNLEN_BOUND,
    "tagged str exceeds the modelled bound");
  for (size_t i = 0; i < ESBMC_PY_STRNLEN_BOUND; ++i)
  {
    if (i >= tagged_len)
      break;
    // Zero-fill on a mismatch so the buffer keeps the same shape either way.
    tagged_dst[i] = type_matches ? ((const char *)tagged->value)[i] : 0;
  }
  __python_scalar_bytes_copy(value_dst, value, value_len);

  buffer[tagged_len + value_len] = '\0';
  return buffer;
}

// `tagged_is_left` records which side of `-` `tagged` was on, since
// subtraction order matters.
long long __python_scalar_sub_num(
  const PyObject *tagged,
  int is_number,
  long long value,
  int tagged_is_left,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    tagged && is_number, "TypeError: unsupported operand type(s) for -");
  if (!tagged || !is_number)
    return 0;
  __python_scalar_refuse_float(tagged->type_id == float_type_id);
  long long tagged_val = *(const long long *)tagged->value;
  return tagged_is_left ? tagged_val - value : value - tagged_val;
}

// Python's / is always true division, even for two ints.
double __python_scalar_div_num(
  const PyObject *tagged,
  int is_number,
  long long value,
  int tagged_is_left,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    tagged && is_number, "TypeError: unsupported operand type(s) for /");
  if (!tagged || !is_number)
    return 0.0;
  double tagged_val = __python_scalar_as_double(tagged, float_type_id);
  return tagged_is_left ? tagged_val / (double)value
                        : (double)value / tagged_val;
}

// Python's a // b on ints: the quotient rounded towards negative infinity.
// The caller has raised ZeroDivisionError for b == 0.
static long long __python_floordiv_ll(long long a, long long b)
{
  long long q = a / b;
  if (a % b != 0 && (a < 0) != (b < 0))
    q--;
  return q;
}

// Python's a % b on ints: the remainder takes the sign of b. The caller has
// raised ZeroDivisionError for b == 0.
static long long __python_mod_ll(long long a, long long b)
{
  long long r = a % b;
  if (r != 0 && (r < 0) != (b < 0))
    r += b;
  return r;
}

long long __python_scalar_mul_num(
  const PyObject *tagged,
  int type_matches,
  long long value,
  int tagged_is_left,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    tagged && type_matches, "TypeError: unsupported operand type(s) for *");
  if (!tagged || !type_matches)
    return 0;
  __python_scalar_refuse_float(tagged->type_id == float_type_id);
  return *(const long long *)tagged->value * value;
}

long long __python_scalar_mod_num(
  const PyObject *tagged,
  int type_matches,
  long long value,
  int tagged_is_left,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    tagged && type_matches, "TypeError: unsupported operand type(s) for %");
  if (!tagged || !type_matches)
    return 0;
  __python_scalar_refuse_float(tagged->type_id == float_type_id);
  long long tagged_val = *(const long long *)tagged->value;
  return tagged_is_left ? __python_mod_ll(tagged_val, value)
                        : __python_mod_ll(value, tagged_val);
}

long long __python_scalar_floordiv_num(
  const PyObject *tagged,
  int type_matches,
  long long value,
  int tagged_is_left,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    tagged && type_matches, "TypeError: unsupported operand type(s) for //");
  if (!tagged || !type_matches)
    return 0;
  __python_scalar_refuse_float(tagged->type_id == float_type_id);
  long long tagged_val = *(const long long *)tagged->value;
  return tagged_is_left ? __python_floordiv_ll(tagged_val, value)
                        : __python_floordiv_ll(value, tagged_val);
}

// Both operands tagged, so lhs/rhs already match the AST order.
long long __python_scalar_sub_num_dyn(
  const PyObject *lhs,
  int lhs_is_num,
  const PyObject *rhs,
  int rhs_is_num,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    lhs && rhs && lhs_is_num && rhs_is_num,
    "TypeError: unsupported operand type(s) for -");
  if (!lhs || !rhs || !lhs_is_num || !rhs_is_num)
    return 0;
  __python_scalar_refuse_float_operand(lhs, rhs, float_type_id);
  return *(const long long *)lhs->value - *(const long long *)rhs->value;
}

double __python_scalar_div_num_dyn(
  const PyObject *lhs,
  int lhs_is_num,
  const PyObject *rhs,
  int rhs_is_num,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    lhs && rhs && lhs_is_num && rhs_is_num,
    "TypeError: unsupported operand type(s) for /");
  if (!lhs || !rhs || !lhs_is_num || !rhs_is_num)
    return 0.0;
  return __python_scalar_as_double(lhs, float_type_id) /
         __python_scalar_as_double(rhs, float_type_id);
}

long long __python_scalar_mul_num_dyn(
  const PyObject *lhs,
  int lhs_is_num,
  const PyObject *rhs,
  int rhs_is_num,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    lhs && rhs && lhs_is_num && rhs_is_num,
    "TypeError: unsupported operand type(s) for *");
  if (!lhs || !rhs || !lhs_is_num || !rhs_is_num)
    return 0;
  __python_scalar_refuse_float_operand(lhs, rhs, float_type_id);
  return *(const long long *)lhs->value * *(const long long *)rhs->value;
}

long long __python_scalar_mod_num_dyn(
  const PyObject *lhs,
  int lhs_is_num,
  const PyObject *rhs,
  int rhs_is_num,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    lhs && rhs && lhs_is_num && rhs_is_num,
    "TypeError: unsupported operand type(s) for %");
  if (!lhs || !rhs || !lhs_is_num || !rhs_is_num)
    return 0;
  __python_scalar_refuse_float_operand(lhs, rhs, float_type_id);
  return __python_mod_ll(
    *(const long long *)lhs->value, *(const long long *)rhs->value);
}

long long __python_scalar_floordiv_num_dyn(
  const PyObject *lhs,
  int lhs_is_num,
  const PyObject *rhs,
  int rhs_is_num,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    lhs && rhs && lhs_is_num && rhs_is_num,
    "TypeError: unsupported operand type(s) for //");
  if (!lhs || !rhs || !lhs_is_num || !rhs_is_num)
    return 0;
  __python_scalar_refuse_float_operand(lhs, rhs, float_type_id);
  return __python_floordiv_ll(
    *(const long long *)lhs->value, *(const long long *)rhs->value);
}

// One payload object of one fixed size whatever the type, so the result's
// `.value` and `.size` stay concrete when only `.type_id` is symbolic.
static inline PyObject __python_scalar_num_result(
  int is_float,
  long long int_value,
  double float_value,
  size_t num_type_id,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  PyObject result;
  result.float_idx = 0;
  void *payload = __ESBMC_alloca(sizeof(long long));
  if (is_float)
    *(double *)payload = float_value;
  else
    *(long long *)payload = int_value;
  result.value = payload;
  result.type_id = is_float ? float_type_id : num_type_id;
  result.size = sizeof(long long);
  return result;
}

// Both operands tagged, so the result's own type is only known at runtime --
// it comes back as a tagged object, not a raw scalar. The str buffer's
// __ESBMC_alloca storage survives past this call, like
// __python_scalar_tag_copy. A float operand makes the result a float.
static inline PyObject __python_scalar_addsub_nums(
  const PyObject *lhs,
  const PyObject *rhs,
  int is_sub,
  size_t num_type_id,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  const int is_float =
    lhs->type_id == float_type_id || rhs->type_id == float_type_id;
  const double lf = __python_scalar_as_double(lhs, float_type_id);
  const double rf = __python_scalar_as_double(rhs, float_type_id);
  const long long li = *(const long long *)lhs->value;
  const long long ri = *(const long long *)rhs->value;
  return __python_scalar_num_result(
    is_float,
    is_sub ? li - ri : li + ri,
    is_sub ? lf - rf : lf + rf,
    num_type_id,
    float_type_id);
}

static inline PyObject __python_scalar_add_strs(
  const PyObject *lhs,
  const PyObject *rhs,
  int both_str,
  size_t str_type_id)
{
__ESBMC_HIDE:;
  PyObject result;
  result.float_idx = 0;

  // both_str. `.size` includes the trailing '\0' on each side, stripped so
  // the result ends up with exactly one, at the end. Lengths are only known
  // at runtime, so the copy loops below use a compile-time bound instead of
  // memcpy, whose loop bound would be symbolic and never unwind fully.
  size_t lhs_len = both_str ? lhs->size - 1 : 0;
  size_t rhs_len = both_str ? rhs->size - 1 : 0;
  __ESBMC_assert(
    lhs_len <= ESBMC_PY_STRNLEN_BOUND && rhs_len <= ESBMC_PY_STRNLEN_BOUND,
    "tagged str exceeds the modelled bound");

  char *buffer = __ESBMC_alloca(lhs_len + rhs_len + 1);
  for (size_t i = 0; i < ESBMC_PY_STRNLEN_BOUND; ++i)
  {
    if (i >= lhs_len)
      break;
    buffer[i] = ((const char *)lhs->value)[i];
  }
  for (size_t i = 0; i < ESBMC_PY_STRNLEN_BOUND; ++i)
  {
    if (i >= rhs_len)
      break;
    buffer[lhs_len + i] = ((const char *)rhs->value)[i];
  }
  buffer[lhs_len + rhs_len] = '\0';

  result.value = buffer;
  result.type_id = str_type_id;
  result.size = lhs_len + rhs_len + 1;
  return result;
}

PyObject __python_scalar_add_obj_dyn(
  const PyObject *lhs,
  int lhs_is_num,
  int lhs_is_str,
  const PyObject *rhs,
  int rhs_is_num,
  int rhs_is_str,
  size_t num_type_id,
  size_t str_type_id,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  int both_num = lhs && rhs && lhs_is_num && rhs_is_num;
  int both_str = lhs && rhs && lhs_is_str && rhs_is_str;
  __ESBMC_assert(
    both_num || both_str, "TypeError: unsupported operand type(s) for +");
  if (both_num)
    return __python_scalar_addsub_nums(lhs, rhs, 0, num_type_id, float_type_id);
  return __python_scalar_add_strs(lhs, rhs, both_str, str_type_id);
}

PyObject __python_scalar_sub_obj_dyn(
  const PyObject *lhs,
  int lhs_is_num,
  const PyObject *rhs,
  int rhs_is_num,
  size_t num_type_id,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  __ESBMC_assert(
    lhs && rhs && lhs_is_num && rhs_is_num,
    "TypeError: unsupported operand type(s) for -");
  if (!lhs || !rhs || !lhs_is_num || !rhs_is_num)
    return __python_scalar_num_result(0, 0, 0.0, num_type_id, float_type_id);
  return __python_scalar_addsub_nums(lhs, rhs, 1, num_type_id, float_type_id);
}

// `tagged` +/- a number that is an int (`int_value`) or, when `lit_is_float`,
// a float (`float_value`). `tagged_is_left` says which side of the operator
// `tagged` was on.
PyObject __python_scalar_addsub_num_obj(
  const PyObject *tagged,
  int is_number,
  long long int_value,
  double float_value,
  int lit_is_float,
  int tagged_is_left,
  int is_sub,
  size_t num_type_id,
  size_t float_type_id)
{
__ESBMC_HIDE:;
  if (is_sub)
    __ESBMC_assert(
      tagged && is_number, "TypeError: unsupported operand type(s) for -");
  else
    __ESBMC_assert(
      tagged && is_number, "TypeError: unsupported operand type(s) for +");
  if (!tagged || !is_number)
    return __python_scalar_num_result(0, 0, 0.0, num_type_id, float_type_id);
  const int is_float = lit_is_float || tagged->type_id == float_type_id;
  const double tf = __python_scalar_as_double(tagged, float_type_id);
  const double lf = lit_is_float ? float_value : (double)int_value;
  const long long ti = *(const long long *)tagged->value;
  const double lhs_f = tagged_is_left ? tf : lf;
  const double rhs_f = tagged_is_left ? lf : tf;
  const long long lhs_i = tagged_is_left ? ti : int_value;
  const long long rhs_i = tagged_is_left ? int_value : ti;
  return __python_scalar_num_result(
    is_float,
    is_sub ? lhs_i - rhs_i : lhs_i + rhs_i,
    is_sub ? lhs_f - rhs_f : lhs_f + rhs_f,
    num_type_id,
    float_type_id);
}
