#include <stdint.h>
int g[16];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int c = __VERIFIER_nondet_int();
  unsigned i = __VERIFIER_nondet_uint();
  int range = i < 9 ? 2 : c ? 7 : -1;
  if (range >= 0 && range <= 3)
    *(int *)(base + 4 * i) = 1;
  unsigned j = __VERIFIER_nondet_uint();
  int excluded = j < 9 ? 0 : c ? 3 : 4;
  if (excluded != 3 && excluded != 4)
    *(int *)(base + 4 * j) = 2;
  unsigned k = __VERIFIER_nondet_uint();
  int nested = k < 9 ? 2 : c ? 7 : -1;
  if (nested >= 0)
    if (nested <= 3)
      *(int *)(base + 4 * k) = 3;
  unsigned m = __VERIFIER_nondet_uint();
  long merged;
  if (m < 9)
    merged = 2;
  else if (c)
    merged = 7;
  else
    merged = -1;
  if (!(merged < 0 || merged > 3))
    *(int *)(base + 4 * m) = 4;
  unsigned n = __VERIFIER_nondet_uint();
  int held = n < 9 ? 2 : c ? 7 : -1;
  _Bool low = held >= 0;
  if (low && held != 7)
    *(int *)(base + 4 * n) = 5;
  unsigned p = __VERIFIER_nondet_uint();
  int checked = p < 9 ? 2 : c ? 7 : -1;
  _Bool bad = checked < 0 || checked > 3;
  if (!bad)
    *(int *)(base + 4 * p) = 6;
  unsigned o = __VERIFIER_nondet_uint();
  int early = o < 9 ? 0 : c ? -1 : -2;
  if (early == -1)
    return 1;
  if (early == -2)
    return 2;
  *(int *)(base + 4 * o) = 7;
  __ESBMC_assert(g[0] <= 7, "last store");
  return 0;
}
