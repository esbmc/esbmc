// #11170: vaddvq_f32 adds pairwise, (v0 + v1) + (v2 + v3), so a left-to-right
// sum is not what it computes: here that sum is 1 and vaddvq_f32 gives 0.
#include <assert.h>
typedef float f32x4 __attribute__((vector_size(16)));
float __ESBMC_neon_vaddvq_f32(f32x4);

int main(void)
{
  f32x4 p = {1e8f, 1.0f, -1e8f, 1.0f};
  assert(__ESBMC_neon_vaddvq_f32(p) == ((p[0] + p[1]) + p[2]) + p[3]);
  return 0;
}
