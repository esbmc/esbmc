#include <assert.h>
#include <stdint.h>

int g[8] = {0, 1, 2, 3, 4, 5, 6, 7};

int main(void)
{
  uintptr_t k = __VERIFIER_nondet_ulong();
  _Bool c = __VERIFIER_nondet_bool();
  __ESBMC_assume(k < 32 && k % 4 == 0);
  int v = *(int *)((uintptr_t)g + (c ? 4 : k));
  assert(v == (c ? 1 : k / 4));
  return 0;
}
