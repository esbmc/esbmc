#include <stdlib.h>

extern unsigned __VERIFIER_nondet_uint(void);

void **table;

int main(void)
{
  unsigned n = __VERIFIER_nondet_uint();
  if (n < 2 || n > 1000)
    return 0;

  table = malloc((n + 1) * sizeof(*table));
  if (!table)
    return 0;

  table[n] = malloc(8);
  table[n - 1] = malloc(4);
  table[n - 1] = 0; /* loses the second block, the first is still held */
  return 0;
}
