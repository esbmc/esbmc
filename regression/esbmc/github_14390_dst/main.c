// #14390: the destination is one of two arrays.
#include <stdlib.h>
#include <string.h>
size_t nondet_size_t(void);
_Bool nondet_bool(void);

int main(void)
{
  size_t n = nondet_size_t(), i = nondet_size_t();
  __ESBMC_assume(n <= 8 && i < 8);
  unsigned char src[8] = {1, 2, 3, 4, 5, 6, 7, 8}, b1[8] = {0}, b2[8] = {0};
  _Bool first = nondet_bool();
  memcpy(first ? b1 : b2, src, n);
  __ESBMC_assert((first ? b1 : b2)[i] == (i < n ? src[i] : 0), "copied");
  __ESBMC_assert((first ? b2 : b1)[i] == 0, "other array unchanged");
  return 0;
}
