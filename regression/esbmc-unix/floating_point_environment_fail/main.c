#include <assert.h>
#include <fenv.h>
int main(void)
{
  fesetround(FE_UPWARD);
  fesetenv(FE_DFL_ENV);
  // the default environment rounds to nearest
  assert(fegetround() == FE_UPWARD);
}
