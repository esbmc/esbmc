#include <stdint.h>
#include <stdlib.h>
static int read_word(int *p, unsigned i)
{
  return *(int *)((uintptr_t)p + 4 * i);
}
int main()
{
  int *p = malloc(4 * sizeof(int));
  for (int j = 0; j < 4; j++)
    p[j] = 257 * j;
  unsigned i = __VERIFIER_nondet_uint() % 3;
  int v = read_word(p, i);
  __ESBMC_assert(v != 77, "v");
  return 0;
}
