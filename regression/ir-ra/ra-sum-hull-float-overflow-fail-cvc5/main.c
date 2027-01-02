#include <fenv.h>
#include <float.h>
extern float __VERIFIER_nondet_float(void);

int main(void)
{
  float x = __VERIFIER_nondet_float();
  float y = __VERIFIER_nondet_float();
  fesetround(FE_DOWNWARD);
  __ESBMC_assume(3.0e38f < x && x < 3.3e38f);
  __ESBMC_assume(3.0e38f < y && y < 3.3e38f);
  float s = x + y;
  __ESBMC_assert(s > FLT_MAX, "a sum past FLT_MAX rounds down to it");
  return 0;
}
