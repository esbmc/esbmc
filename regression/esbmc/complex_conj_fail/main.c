#include <assert.h>
#include <complex.h>

int main(void)
{
  double complex z = 3.0 - 4.0 * I;
  assert(creal(conj(z)) == 3.0);
  assert(cimag(conj(z)) == -4.0);
  return 0;
}
