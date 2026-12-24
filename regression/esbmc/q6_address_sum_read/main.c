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
  __ESBMC_assert(read_word(p, i) == 257 * i, "from the start");
  __ESBMC_assert(read_word(p + 1, i) == 257 * (i + 1), "from an element");
  return 0;
}
