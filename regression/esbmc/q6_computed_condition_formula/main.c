#include <stdint.h>
int g[16];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  unsigned int i = __VERIFIER_nondet_uint();
  unsigned int m = __VERIFIER_nondet_uint();
  unsigned int twice = i * 2;
  unsigned int next = twice + 1;
  unsigned int offset = twice << 2;
  if (twice < 15)
  {
    *(int *)(base + 4 * next) = 1;
    *(int *)(base + offset) = 2;
  }
  unsigned int n = m * 2;
  if (n <= 16 && i < n)
    *(int *)(base + 4 * i) = 3;
  __ESBMC_assert(g[0] <= 3, "stores");
  return 0;
}
