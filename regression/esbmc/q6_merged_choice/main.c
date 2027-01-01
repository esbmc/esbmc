#include <stdint.h>
int g[16];
int main(void)
{
  unsigned i = __VERIFIER_nondet_uint();
  int code;
  if (i < 9)
    code = 5;
  else
    code = -1;
  if (code == 5)
  {
    *(int *)((uintptr_t)g + 4 * i) = 7;
    __ESBMC_assert(g[i] == 7, "the element at i");
  }
  return 0;
}
