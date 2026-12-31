#include <stdint.h>
int g[8];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  unsigned int i = __VERIFIER_nondet_uint();
  unsigned int n = __VERIFIER_nondet_uint();
  unsigned int rem = i % 8;
  *(int *)(base + 4 * rem) = 1;
  if (i < 4)
  {
    unsigned int twice = i * 2;
    uintptr_t offset = 4 * i;
    *(int *)(base + 4 * twice) = 2;
    *(int *)(base + offset) = 3;
  }
  if (i < 16)
  {
    unsigned int half = i / 2;
    *(int *)(base + 4 * half) = 4;
  }
  if (n > 0 && n <= 8)
  {
    unsigned int slot = i % n;
    *(int *)(base + 4 * slot) = 5;
  }
  __ESBMC_assert(g[0] <= 5, "stores");
  return 0;
}
