// #14390: one of the destinations is a byte too short.
#include <stdlib.h>
#include <string.h>
size_t nondet_size_t(void);
_Bool nondet_bool(void);

int main(void)
{
  size_t n = nondet_size_t();
  __ESBMC_assume(n >= 1 && n <= 1 << 20);
  char *large = malloc(n), *small = malloc(n - 1), *other = malloc(n);
  __ESBMC_assume(large && small && other);
  char *p = nondet_bool() ? large : small;
  memcpy(p, other, n);
  return 0;
}
