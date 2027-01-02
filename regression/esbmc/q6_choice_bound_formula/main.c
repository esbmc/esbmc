#include <stdint.h>
int g[16];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int n = __VERIFIER_nondet_int();
  int k = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  if (i >= 0 && (n <= 16 ? i < n : i == 3))
    *(int *)(base + 4 * i) = 1;
  if (i >= 0 && !(k ? i >= n || n > 8 : i > 5))
    *(int *)(base + 4 * i) = 2;
  if (i >= 0 && (k ? i < 4 : 0))
    *(int *)(base + 4 * i) = 3;
  if (i >= 0 && (k ? i < 4 : k == 0 && n <= 16 ? i < n : 0))
    *(int *)(base + 4 * i) = 4;
  if (i >= 0 && (i > 15 ? 0 : n))
    *(int *)(base + 4 * i) = 5;
  __ESBMC_assert(g[0] <= 5, "last store");
  return 0;
}
