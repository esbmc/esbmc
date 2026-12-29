// clang 20's arm_neon.h calls the compares against zero with the code of the
// unsigned mask they return, whatever the lane type, as below; the lanes are
// those of the vector the operand is cast from, here float and double.
#include <arm_neon.h>
#include <assert.h>

int main(void)
{
  float32x4_t f = {-0.0f, 0.0f, -2.5f, 3.0f};
  uint32x4_t m = (uint32x4_t)__builtin_neon_vceqzq_v((int8x16_t)f, 50);
  assert(m[0] == 0xffffffffu && m[1] == 0xffffffffu && m[2] == 0 && m[3] == 0);
  float64x1_t d = {-0.0};
  uint64x1_t n = (uint64x1_t)__builtin_neon_vceqz_v((int8x8_t)d, 19);
  assert(n[0] == 0xffffffffffffffffull);
  return 0;
}
