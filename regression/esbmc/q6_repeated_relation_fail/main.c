#include <stdint.h>
int g[4], h[4];
int main(void)
{
  for (int k = 0; k < 4; k++)
  {
    g[k] = k + 1;
    h[k] = 100;
  }
  uintptr_t base = (uintptr_t)g;
  int m = __VERIFIER_nondet_int();
  int n = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  int s = 0;
  if (n <= m && m <= 4 && i >= 0 && (i < m || i < n))
    s = *(int *)(base + 4 * i);
  __ESBMC_assert(s >= 0 && s <= 3, "a value of g or the initial zero");
  unsigned a = __VERIFIER_nondet_uint();
  unsigned b = __VERIFIER_nondet_uint();
  unsigned c = __VERIFIER_nondet_uint();
  unsigned j = __VERIFIER_nondet_uint();
  __ESBMC_assume((c <= a && a <= 4 && j < c) || (c <= b && b <= 2 && j < c));
  *(int *)(base + 4 * j) = 7;
  __ESBMC_assert(h[0] == 100 && g[j] == 7, "h untouched");
  return 0;
}
