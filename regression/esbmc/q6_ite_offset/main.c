#include <assert.h>
#include <stdint.h>

int g[8] = {0, 1, 2, 3, 4, 5, 6, 7};

int main(void)
{
  unsigned i = __VERIFIER_nondet_uint();
  __ESBMC_assume(i < 3);
  int v = *(int *)((uintptr_t)g + 8 * i + (i < 2 ? 4 : 0));
  assert(v == (i < 2 ? 2 * i + 1 : 4));
  return 0;
}
