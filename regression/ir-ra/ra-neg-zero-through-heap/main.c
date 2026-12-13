#include <math.h>
#include <stdlib.h>

extern double __VERIFIER_nondet_double(void);

int main(void)
{
  double x = __VERIFIER_nondet_double();
  __ESBMC_assume(x == 0.0 && signbit(x));
  double *h = malloc(2 * sizeof(double));
  if (!h)
    return 0;
  /* The store is lowered to bytes, which drop the sign (#11959). */
  h[1] = x;
  __ESBMC_assert(!signbit(h[1]), "heap element");
  free(h);
  return 0;
}
