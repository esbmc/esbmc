// #11170: vqrdmulh rounds the high half to the nearest, so lane 1 is 2, not
// the truncated 1 that vqdmulh gives.
#include <assert.h>
#include <stdint.h>
typedef signed char Q __attribute__((vector_size(16)));
Q __ESBMC_neon_vqrdmulhq_v(Q, Q, int);
typedef int32_t s32x4 __attribute__((vector_size(16)));
#define BC(T, v) __builtin_bit_cast(T, v)
int main(void)
{
  s32x4 a = {0, 1 << 30, 0, 0}, b = {0, 3, 0, 0};
  s32x4 r = BC(s32x4, __ESBMC_neon_vqrdmulhq_v(BC(Q, a), BC(Q, b), 34));
  assert(r[1] == 1);
  return 0;
}
