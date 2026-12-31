#include <assert.h>
#include <math.h>
#include <string.h>

float nondet_float();

int main()
{
  float zero = nondet_float();
  __ESBMC_assume(zero == 0.0f);
  // x86 makes the second NaN negative.
  float nans[2] = {NAN, zero / zero};
  unsigned bits[2];
  memcpy(bits, nans, sizeof bits);
  assert(bits[0] == bits[1]);
}
