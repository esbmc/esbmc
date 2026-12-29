#include <stdlib.h>
int main()
{
  int *p = malloc(4 * sizeof(int));
  for (int j = 0; j < 4; j++)
    p[j] = 257 * j;
  unsigned i = __VERIFIER_nondet_uint() % 4;
  __ESBMC_assert(p[i] == 257 * i, "every byte comes from its own store");
  return 0;
}
