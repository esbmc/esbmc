// #13427: _addcarry and _subborrow store their result and return the carry.
#include <assert.h>
#include <immintrin.h>
#include <limits.h>

unsigned char nondet_uchar(void);
unsigned int nondet_uint(void);
unsigned long long nondet_ulonglong(void);

int main(void)
{
  unsigned char c = nondet_uchar(), out;
  unsigned int a = nondet_uint(), b = nondet_uint(), r;
  unsigned long long x = nondet_ulonglong(), y = nondet_ulonglong(), s;

  out = _addcarry_u32(c, a, b, &r);
  assert((((unsigned long long)out << 32) | r) == 0ULL + a + b + !!c);
  out = _subborrow_u32(c, a, b, &r);
  assert(r == a - b - !!c);
  assert(out == (c ? a <= b : a < b));

  out = _addcarry_u64(c, x, y, &s);
  assert(s == x + y + !!c);
  assert(out == (c ? s <= x : s < x));
  out = _subborrow_u64(c, x, y, &s);
  assert(s == x - y - !!c);
  assert(out == (c ? x <= y : x < y));

  assert(_addcarry_u64(1, ULLONG_MAX, 0, &s) == 1 && s == 0);
  assert(_subborrow_u32(2, 0, 0, &r) == 1 && r == UINT_MAX);
  return 0;
}
