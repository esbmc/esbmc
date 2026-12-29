#include <float.h>
#include <stdlib.h>

extern double __VERIFIER_nondet_double(void);

int main(void)
{
  double x = __VERIFIER_nondet_double();
  __ESBMC_assume(x > DBL_MAX);
  double *h = malloc(2 * sizeof(double));
  if (!h)
    return 0;
  /* The store is lowered to bytes, which drop the NaN status (#11955). */
  h[1] = x - x;
  __ESBMC_assert(h[1] == h[1], "heap element");
  free(h);
  return 0;
}
