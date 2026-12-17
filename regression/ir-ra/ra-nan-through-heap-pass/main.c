#include <float.h>
#include <math.h>
#include <stdlib.h>

extern double __VERIFIER_nondet_double(void);

int main(void)
{
  double x = __VERIFIER_nondet_double();
  __ESBMC_assume(x > DBL_MAX);
  double *h = malloc(2 * sizeof(double));
  if (!h)
    return 0;
  h[1] = x - x;
  __ESBMC_assert(isnan(h[1]), "heap element");
  free(h);
  return 0;
}
