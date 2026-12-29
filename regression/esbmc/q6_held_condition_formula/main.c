#include <stdint.h>
int g[16];
static int inside(int i, int n)
{
  return i >= 0 && i < n;
}
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int n = __VERIFIER_nondet_int();
  int k = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  _Bool chosen = k ? i < 4 : i < 9;
  if (i >= 0 && chosen)
    *(int *)(base + 4 * i) = 1;
  int low = i >= 0 && i < 16;
  if (low)
    *(int *)(base + 4 * i) = 2;
  int out = i < 0 || i > 15;
  if (!out)
    *(int *)(base + 4 * i) = 3;
  if (n <= 16 && inside(i, n))
    *(int *)(base + 4 * i) = 4;
  int j = low ? i : 0;
  *(int *)(base + 4 * j) = 5;
  _Bool nested = low ? k < 4 : 0;
  if (nested)
    *(int *)(base + 4 * i) = 6;
  __ESBMC_assume(low);
  *(int *)(base + 4 * i) = 7;
  __ESBMC_assert(g[0] <= 7, "last store");
  return 0;
}
