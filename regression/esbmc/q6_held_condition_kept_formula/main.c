#include <stdint.h>
int g[16];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int c = __VERIFIER_nondet_int();
  int d = __VERIFIER_nondet_int();
  int x = __VERIFIER_nondet_int();
  int y = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  int m = __VERIFIER_nondet_int();
  // b in full at each use makes the definition of j too large to keep.
  _Bool b = (c > 0 && d > 0) || (c < 5 && d < 7) || (c == 9 && d != 3);
  int j = (x & 3) + b + 2 * b + 4 * b;
  *(int *)(base + 4 * j) = 1;
  // n has an upper bound only.
  int n = b ? x : y;
  if (m >= 0 && n <= 16 && i >= m && i < n)
    *(int *)(base + 4 * i) = 2;
  __ESBMC_assert(g[0] <= 2, "last store");
  return 0;
}
