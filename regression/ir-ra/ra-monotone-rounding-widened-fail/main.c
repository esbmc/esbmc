/* 1.0f + 2^-30f rounds to 1.0f. The double c is no float, so the exact sum
 * reaching c says nothing about the rounded sum. */
#include <assert.h>

extern float __VERIFIER_nondet_float(void);

int main(void)
{
  float a = __VERIFIER_nondet_float();
  float b = __VERIFIER_nondet_float();
  __ESBMC_assume(a == 1.0f && b == 0x1p-30f);
  float s = a + b;
  double c = 1.0 + 0x1p-30;
  assert((double)s >= c);
  return 0;
}
