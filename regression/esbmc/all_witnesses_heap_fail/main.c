/* What malloc returns is uninitialised, so it is an input of the run. */
#include <stdlib.h>
int nondet_int();
int main(void)
{
  int n = nondet_int();
  __ESBMC_assume(n > 4000 && n <= 4002);
  char *a = malloc(n);
  __ESBMC_assert(a[4000] < 5 || a[4000] > 6, "far");
  return 0;
}
