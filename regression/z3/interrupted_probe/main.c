#include <stdlib.h>
int nondet_int(void);
int main(void)
{
  int n = nondet_int(), i;
  __ESBMC_assume(n >= 0 && n <= 3);
  for (i = 0; i < n; i++)
  {
    int *p = malloc(sizeof(int));
    *p = i;
    __ESBMC_assert(*p != 3, "*p is not 3");
    free(p);
  }
  return 0;
}
