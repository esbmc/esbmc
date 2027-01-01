/* On x86-64 a _BitInt(65) is 8-aligned, although it takes 16 bytes. */
#include <stdint.h>

static _BitInt(65) wide;

int main(void)
{
  __ESBMC_assert((uintptr_t)&wide % 8 == 0, "8-aligned");
  __ESBMC_assert((uintptr_t)&wide % 16 == 0, "16-aligned");
  return 0;
}
