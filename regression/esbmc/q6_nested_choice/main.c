#include <stdint.h>
int g[16];
int main(void)
{
  unsigned i = __VERIFIER_nondet_uint();
  int c = __VERIFIER_nondet_int();
  int code = i < 9 ? 5 : c ? 2 : -1;
  if (code == 5)
  {
    *(int *)((uintptr_t)g + 4 * i) = 7;
    __ESBMC_assert(g[i] == 7, "the element at i");
  }
  return 0;
}
