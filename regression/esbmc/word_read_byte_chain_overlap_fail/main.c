#include <stdlib.h>
int main()
{
  int *p = malloc(4 * sizeof(int));
  for (int j = 0; j < 4; j++)
    p[j] = j;
  unsigned i = __VERIFIER_nondet_uint() % 4;
  unsigned k = __VERIFIER_nondet_uint() % 4;
  // Lands in byte 1 of p[k], through an index of another shape than p[i]'s.
  ((unsigned char *)p)[6 * k + 1 - 2 * k] = 1;
  __ESBMC_assert(p[i] < 256, "the byte store reaches the word read");
  return 0;
}
