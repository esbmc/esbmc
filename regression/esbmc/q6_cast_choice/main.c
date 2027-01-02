#include <stdint.h>
int g[16];
int main(void)
{
  unsigned i = __VERIFIER_nondet_uint();
  int a = i < 9 ? 5 : -1;
  long code = a + 1L;
  if (code == 6)
  {
    *(int *)((uintptr_t)g + 4 * i) = 7;
    __ESBMC_assert(i < 9 && g[i] == 7, "the element at i");
  }
  return 0;
}
