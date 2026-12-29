#include <stdint.h>
int g[16];
int main(void)
{
  int k = __VERIFIER_nondet_int();
  unsigned int i = __VERIFIER_nondet_uint();
  _Bool chosen = k ? i < 4 : i < 9;
  int inside = i < 16;
  if (inside && chosen)
    *(int *)((uintptr_t)g + 4 * i) = 1;
  if (inside)
    __ESBMC_assert(!chosen || g[i] == 1, "stored where the condition held");
  return 0;
}
