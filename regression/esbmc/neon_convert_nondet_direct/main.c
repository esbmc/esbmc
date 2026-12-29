// #11170: on a nondet float lane of magnitude below 10^6, where every integer
// is exact as a float, vcvtmq_s32 is the floor.
#include <assert.h>
#include <stdint.h>
typedef signed char Q __attribute__((vector_size(16)));
Q __ESBMC_neon_vcvtmq_s32_v(Q, int);
typedef float f32x4 __attribute__((vector_size(16)));
typedef int32_t s32x4 __attribute__((vector_size(16)));
float nondet_float(void);
#define BC(T, v) __builtin_bit_cast(T, v)

int main(void)
{
  float x = nondet_float();
  __ESBMC_assume(x > -1e6f && x < 1e6f);
  f32x4 v = {x, 0, 0, 0};
  s32x4 m = BC(s32x4, __ESBMC_neon_vcvtmq_s32_v(BC(Q, v), 34));
  assert((float)m[0] <= x && x < (float)(m[0] + 1));
  return 0;
}
