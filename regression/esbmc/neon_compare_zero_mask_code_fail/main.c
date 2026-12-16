// As neon_compare_zero_mask_code: -0.0f compares equal to zero, so lane 0 of
// the mask is all ones, not 0.
#include <arm_neon.h>
#include <assert.h>

int main(void)
{
  float32x4_t f = {-0.0f, 1.0f, 1.0f, 1.0f};
  uint32x4_t m = (uint32x4_t)__builtin_neon_vceqzq_v((int8x16_t)f, 50);
  assert(m[0] == 0);
  return 0;
}
