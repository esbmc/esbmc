#include <stdint.h>
int g[16];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int c = __VERIFIER_nondet_int();
  unsigned i = __VERIFIER_nondet_uint();
  int in = c ? i < 4 : i < 9;
  if (in == 1)
    *(int *)(base + 4 * i) = 1;
  unsigned j = __VERIFIER_nondet_uint();
  int out = c ? j >= 4 : j >= 9;
  if (1 != out)
    *(int *)(base + 4 * j) = 2;
  unsigned k = __VERIFIER_nondet_uint();
  int code = k < 9 ? 5 : -1;
  if (code == 5)
    *(int *)(base + 4 * k) = 3;
  unsigned m = __VERIFIER_nondet_uint();
  if (0 != (c ? m < 4 : m < 9))
    *(int *)(base + 4 * m) = 4;
  unsigned n = __VERIFIER_nondet_uint();
  int d = __VERIFIER_nondet_int();
  int t = c ? d : 3;
  int v = (n < 4 && t == 5) ? 7 : 0;
  if (v)
    *(int *)(base + 4 * n) = 4;
  __ESBMC_assert(g[0] <= 4, "last store");
  return 0;
}
