// A NaN lane passed to vmaxq_f32/vminq_f32 comes back as NaN without the model
// computing on it, so --nan-check reports nothing inside neon.c.
#include <arm_neon.h>
#include <assert.h>
#include <math.h>

float nondet_float(void);

int main(void)
{
  float x = nondet_float(), y = nondet_float();
  __ESBMC_assume(isnan(x) || isnan(y));
  float32x4_t a = {x, y, x, y}, b = {y, x, 1.0f, 1.0f};
  float32x4_t mx = vmaxq_f32(a, b), mn = vminq_f32(a, b);
  assert(isnan(mx[0]) && isnan(mn[0]) && isnan(mx[1]) && isnan(mn[1]));
  return 0;
}
