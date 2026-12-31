// #14370: at n == 1 the source refers to a zero-length object.
#include <stdlib.h>
#include <string.h>
size_t nondet_size_t(void);
char empty[0];

int main(void)
{
  size_t n = nondet_size_t();
  __ESBMC_assume(n >= 1 && n <= 1 << 20);
  char *src = n > 1 ? malloc(n) : empty;
  char *dst = malloc(n);
  __ESBMC_assume(src && dst);
  memcpy(dst, src, n);
  return 0;
}
