// #14370: the copy leaves out the last byte.
#include <stdlib.h>
#include <string.h>
size_t nondet_size_t(void);
char empty[0];

int main(void)
{
  size_t n = nondet_size_t(), i = nondet_size_t();
  __ESBMC_assume(n <= 1 << 20);
  char *src = n ? malloc(n) : empty;
  char *dst = n ? malloc(n) : empty;
  __ESBMC_assume(src && dst);
  if (i < n)
  {
    src[i] = 7;
    dst[i] = 0;
  }
  memcpy(dst, src, n ? n - 1 : 0);
  if (i < n)
    __ESBMC_assert(dst[i] == 7, "copied");
  return 0;
}
