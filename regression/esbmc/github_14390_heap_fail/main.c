// #14390: the copy reads the source that the pointer refers to.
#include <stdlib.h>
#include <string.h>
size_t nondet_size_t(void);
_Bool nondet_bool(void);

int main(void)
{
  size_t n = nondet_size_t(), i = nondet_size_t();
  __ESBMC_assume(n <= 1 << 20 && i < n);
  char *s1 = malloc(n), *s2 = malloc(n), *d1 = malloc(n), *d2 = malloc(n + 1);
  __ESBMC_assume(s1 && s2 && d1 && d2);
  s1[i] = 1;
  s2[i] = 2;
  d1[i] = d2[i + 1] = 3;
  _Bool s = nondet_bool(), d = nondet_bool();
  memcpy(d ? d1 : d2 + 1, s ? s1 : s2, n);
  __ESBMC_assert((d ? d1[i] : d2[i + 1]) == 1, "copied");
  return 0;
}
