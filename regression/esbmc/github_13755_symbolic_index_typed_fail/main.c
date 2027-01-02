#include <stdlib.h>

extern unsigned __VERIFIER_nondet_uint(void);

void **table;

int main(void)
{
  unsigned n = __VERIFIER_nondet_uint();
  if (n < 2 || n > 1000)
    return 0;

  table = malloc(n * sizeof(*table));
  if (!table)
    return 0;

  table[n - 1] = malloc(8);
  table[n - 2] = malloc(4);
  table[n - 2] = 0; /* loses the second block, the first is still held */
  return 0;
}
