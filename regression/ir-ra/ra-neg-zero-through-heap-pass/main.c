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
  h[1] = x;
  __ESBMC_assert(signbit(h[1]) && h[1] == 0.0, "heap element");
  free(h);
  return 0;
}
