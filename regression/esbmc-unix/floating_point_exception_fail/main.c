#include <assert.h>
#include <fenv.h>
double nondet_double(void);
int main(void)
{
  double x = nondet_double();
  feclearexcept(FE_ALL_EXCEPT);
  volatile double y = 1.0 / x;
  // x may be zero
  assert(!fetestexcept(FE_DIVBYZERO));
}
