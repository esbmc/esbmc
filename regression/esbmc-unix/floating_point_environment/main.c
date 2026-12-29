#include <assert.h>
#include <fenv.h>
double nondet_double(void);
int main(void)
{
  fenv_t env;
  double x = nondet_double();

  assert(fegetenv(&env) == 0);
  assert(fesetround(FE_UPWARD) == 0);
  double up = 1.0 / x;
  assert(fesetenv(&env) == 0);
  assert(fegetround() == FE_TONEAREST);

  fesetround(FE_DOWNWARD);
  fesetenv(FE_DFL_ENV);
  assert(fegetround() == FE_TONEAREST);

  fesetround(FE_TOWARDZERO);
  feholdexcept(&env);
  assert(fegetround() == FE_TOWARDZERO);
  fesetround(FE_UPWARD);

  assert(feclearexcept(FE_ALL_EXCEPT) == 0);
  assert((fetestexcept(FE_INEXACT) & ~FE_INEXACT) == 0);
  assert(feraiseexcept(FE_OVERFLOW) == 0);
  assert(fetestexcept(FE_OVERFLOW));
  feupdateenv(&env);
  assert(fegetround() == FE_TOWARDZERO);
  assert(fetestexcept(FE_OVERFLOW));
}
