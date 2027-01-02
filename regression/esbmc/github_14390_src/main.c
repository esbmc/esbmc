// #14390: the source is one of two arrays, at different offsets.
#include <stdlib.h>
#include <string.h>
size_t nondet_size_t(void);
_Bool nondet_bool(void);

int main(void)
{
  size_t n = nondet_size_t(), i = nondet_size_t();
  __ESBMC_assume(n <= 4 && i < 4);
  unsigned char s1[8] = {1, 2, 3, 4, 5, 6, 7, 8}, s2[4] = {9, 9, 9, 9};
  unsigned char dst[4] = {0};
  _Bool first = nondet_bool();
  memcpy(dst, first ? s1 + 4 : s2, n);
  __ESBMC_assert(dst[i] == (i < n ? (first ? i + 5 : 9) : 0), "copied");
  return 0;
}
