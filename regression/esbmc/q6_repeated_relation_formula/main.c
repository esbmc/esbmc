#include <stdint.h>
int g[16];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int m = __VERIFIER_nondet_int();
  int n = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  if (n <= m && m <= 16 && i >= 0 && (i < m || i < n))
    *(int *)(base + 4 * i) = 1;
  unsigned q = __VERIFIER_nondet_uint();
  unsigned r = __VERIFIER_nondet_uint();
  unsigned o = __VERIFIER_nondet_uint();
  unsigned k = __VERIFIER_nondet_uint();
  if (o <= r && r <= q && q <= 16 && (k < r || k < o))
    *(int *)(base + 4 * k) = 2;
  unsigned a = __VERIFIER_nondet_uint();
  unsigned b = __VERIFIER_nondet_uint();
  unsigned c = __VERIFIER_nondet_uint();
  unsigned j = __VERIFIER_nondet_uint();
  if ((c <= a && a <= 16 && j < c) || (c <= b && b <= 9 && j < c))
    *(int *)(base + 4 * j) = 3;
  int t = __VERIFIER_nondet_int();
  int l = __VERIFIER_nondet_int();
  if (a <= 16 && (unsigned)t < a && l >= t && l < 16)
    *(int *)(base + 4 * l) = 4;
  unsigned e = __VERIFIER_nondet_uint();
  unsigned f = __VERIFIER_nondet_uint();
  unsigned h = __VERIFIER_nondet_uint();
  unsigned u = __VERIFIER_nondet_uint();
  unsigned v = __VERIFIER_nondet_uint();
  unsigned w = __VERIFIER_nondet_uint();
  unsigned x = __VERIFIER_nondet_uint();
  if (
    x <= e && x <= f && x <= h && x <= u && e <= f && e <= h && e <= u &&
    f <= h && f <= u && h <= u && x < v && v <= w && w <= 16)
    *(int *)(base + 4 * x) = 5;
  __ESBMC_assert(g[0] <= 5, "last store");
  return 0;
}
