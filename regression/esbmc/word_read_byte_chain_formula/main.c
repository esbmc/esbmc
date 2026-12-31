#include <stdlib.h>
int main()
{
  int *p = malloc(4 * sizeof(int));
  for (int j = 0; j < 4; j++)
    p[j] = 257 * j;
  unsigned i = __VERIFIER_nondet_uint() % 4;
  int v = p[i];
  __ESBMC_assert(v != 77, "v");
  return 0;
}
