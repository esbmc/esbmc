/* Only the models the program reaches are linked, not every function these
 * headers declare: strlen through a pointer, and __memcpy_impl, which symex
 * calls by name for a symbolic size. */
#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <wchar.h>

int main(void)
{
  size_t (*length)(const char *) = strlen;
  __ESBMC_assert(length("abc") == 3, "strlen model is linked");

  char src[4] = "abc", dst[4] = {0};
  unsigned n;
  __ESBMC_assume(n >= 1 && n <= 4);
  __ESBMC_memcpy(dst, src, n);
  __ESBMC_assert(dst[0] == 'a', "memcpy fallback is linked");
  return 0;
}
