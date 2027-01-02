#include <assert.h>
#include <complex.h>
#include <math.h>

int main(void)
{
  double complex z = 3.0 - 4.0 * I;
  assert(conj(z) == 3.0 + 4.0 * I);
  assert(creal(z * conj(z)) == 25.0);
  assert(cproj(z) == z);
  double complex inf = NAN;
  __imag__ inf = -INFINITY;
  assert(creal(cproj(inf)) == INFINITY);
  assert(cimag(cproj(inf)) == 0 && signbit(cimag(cproj(inf))));
  float complex f = z;
  assert(crealf(f) == 3.0f && cimagf(conjf(f)) == 4.0f && cabsf(f) == 5.0f);
  assert(cargf(2.0f) == 0.0f && cprojf(f) == f);
  long double complex l = z;
  assert(creall(conjl(l)) == 3.0L && cimagl(l) == -4.0L);
  assert(cprojl(l) == l);
  return 0;
}
