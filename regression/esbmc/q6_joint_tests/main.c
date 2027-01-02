#include <stdint.h>
int g[16];
int main(void)
{
  unsigned i = __VERIFIER_nondet_uint();
  int status = i < 9 ? 2 : __VERIFIER_nondet_int() ? 7 : -1;
  if (status >= 0 && status <= 3)
  {
    *(int *)((uintptr_t)g + 4 * i) = 7;
    __ESBMC_assert(i < 9 && g[i] == 7, "the element at i");
  }
  return 0;
}
