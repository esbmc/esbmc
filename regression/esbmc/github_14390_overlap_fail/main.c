// #14390: an overlapping move changes its source.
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
  __ESBMC_assert(a[i + 1] == 2, "source unchanged");
  return 0;
}
