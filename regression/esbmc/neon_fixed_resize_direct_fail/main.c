// #11170: vcvtq_n_f32 divides by 2 to the fraction bits, so 7 with two
// fraction bits is 1.75, not 7.
#include <assert.h>
#include <stdint.h>
typedef signed char Q __attribute__((vector_size(16)));
Q __ESBMC_neon_vcvtq_n_f32_v(Q, int, int);
typedef float f32x4 __attribute__((vector_size(16)));
typedef int32_t s32x4 __attribute__((vector_size(16)));
#define BC(T, v) __builtin_bit_cast(T, v)
int main(void)
{
  s32x4 i = {7, 0, 0, 0};
  f32x4 f = BC(f32x4, __ESBMC_neon_vcvtq_n_f32_v(BC(Q, i), 2, 34));
  assert(f[0] == 7.0f);
  return 0;
}
