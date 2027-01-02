#include <stdint.h>
int g[16];
int main(void)
{
  unsigned i = __VERIFIER_nondet_uint();
  int code = i < 9 ? 5 : -1;
  if (code > 0)
  {
    *(int *)((uintptr_t)g + 4 * i) = 7;
    __ESBMC_assert(i != 8, "the element at i");
  }
  return 0;
}
