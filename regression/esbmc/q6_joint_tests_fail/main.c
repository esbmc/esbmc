#include <stdint.h>
int g[16];
int main(void)
{
  unsigned i = __VERIFIER_nondet_uint();
  int status = i < 9 ? 2 : __VERIFIER_nondet_int() ? 7 : -1;
  if (status >= 0 && status <= 3)
  {
    *(int *)((uintptr_t)g + 4 * i) = 7;
    __ESBMC_assert(g[8] != 7, "i can be 8");
  }
  return 0;
}
