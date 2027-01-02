#include <stdint.h>
int g[16];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int c = __VERIFIER_nondet_int();
  unsigned i = __VERIFIER_nondet_uint();
  int greater = i < 9 ? 5 : -1;
  if (greater > 0)
    *(int *)(base + 4 * i) = 1;
  unsigned j = __VERIFIER_nondet_uint();
  int less = j < 9 ? -3 : 0;
  if (less < 0)
    *(int *)(base + 4 * j) = 2;
  unsigned k = __VERIFIER_nondet_uint();
  int failed = k < 9 ? 0 : c ? -1 : -2;
  if (!(failed < 0))
    *(int *)(base + 4 * k) = 3;
  unsigned m = __VERIFIER_nondet_uint();
  int in = m < 9;
  if (in > 0)
    *(int *)(base + 4 * m) = 4;
  unsigned n = __VERIFIER_nondet_uint();
  long merged;
  if (n < 9)
    merged = 5;
  else
    merged = -1;
  if (0 <= merged)
    *(int *)(base + 4 * n) = 5;
  unsigned o = __VERIFIER_nondet_uint();
  int status = o < 9 ? 2 : c ? 7 : 9;
  if (status >= 0 && status <= 3)
    *(int *)(base + 4 * o) = 6;
  unsigned p = __VERIFIER_nondet_uint();
  int held = p < 9 ? 5 : -1;
  _Bool ok = held > 0;
  if (ok)
    *(int *)(base + 4 * p) = 7;
  int idx = c ? 5 : -1;
  if (idx >= 0 && idx < 16)
    *(int *)(base + 4 * (uintptr_t)idx) = 8;
  __ESBMC_assert(g[0] <= 8, "last store");
  return 0;
}
