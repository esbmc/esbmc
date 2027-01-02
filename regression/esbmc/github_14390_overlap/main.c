// #14390: the source may be one of the destinations.
#include <stdlib.h>
#include <string.h>
size_t nondet_size_t(void);
_Bool nondet_bool(void);

int main(void)
{
  size_t n = nondet_size_t(), i = nondet_size_t();
  __ESBMC_assume(n >= 2 && n <= 1 << 20 && i < n - 1);
  char *a = malloc(n), *b = malloc(n);
  __ESBMC_assume(a && b);
  a[i] = 1;
  a[i + 1] = 2;
  _Bool same = nondet_bool();
  memmove((same ? a : b) + 1, a, n - 1);
  __ESBMC_assert((same ? a : b)[i + 1] == 1, "moved");
  __ESBMC_assert(same || a[i + 1] == 2, "source unchanged");
  return 0;
}
