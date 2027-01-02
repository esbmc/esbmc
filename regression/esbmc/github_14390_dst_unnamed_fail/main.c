// #14390: the destination may be an array that the value set does not name.
#include <stdlib.h>
#include <string.h>
size_t nondet_size_t(void);
_Bool nondet_bool(void);

int main(void)
{
  unsigned char a[4] = {1, 1, 1, 1}, b[4] = {2, 2, 2, 2}, c[4] = {9, 9, 9, 9};
  unsigned char d[4] = {0};
  size_t n = nondet_size_t(), address = nondet_size_t();
  __ESBMC_assume(n >= 1 && n <= 4 && address == (size_t)c);
  unsigned char *p = nondet_bool() ? a : nondet_bool() ? b : (void *)address;
  memcpy(p, d, n);
  __ESBMC_assert(c[0] == 9, "unchanged");
  return 0;
}
