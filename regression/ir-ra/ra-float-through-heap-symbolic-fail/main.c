#include <stdlib.h>

extern double __VERIFIER_nondet_double(void);

int main(void)
{
  double x = __VERIFIER_nondet_double();
  __ESBMC_assume(x > 1.0 && x < 2.0);
  double *h = malloc(2 * sizeof(double));
  if (!h)
    return 0;
  h[1] = x;
  __ESBMC_assert(h[1] != x, "heap element");
  free(h);
  return 0;
}
