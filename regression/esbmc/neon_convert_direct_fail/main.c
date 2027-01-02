// #11170: vcvtnq rounds ties to even, so 2.5 converts to 2; vcvtaq, ties away
// from zero, gives 3.
#include <assert.h>
#include <stdint.h>
typedef signed char Q __attribute__((vector_size(16)));
Q __ESBMC_neon_vcvtnq_s32_v(Q, int);
typedef float f32x4 __attribute__((vector_size(16)));
typedef int32_t s32x4 __attribute__((vector_size(16)));

int main(void)
{
  f32x4 v = {2.5f, 0, 0, 0};
  s32x4 n = __builtin_bit_cast(
    s32x4, __ESBMC_neon_vcvtnq_s32_v(__builtin_bit_cast(Q, v), 34));
  assert(n[0] == 3);
  return 0;
}
