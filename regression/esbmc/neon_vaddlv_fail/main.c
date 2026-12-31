// #11170: vaddlvq_u8 does not wrap the sum to 8 bits as vaddvq_u8 does, so
// asserting the wrapped sum fails.
#include <arm_neon.h>
#include <assert.h>

int main(void)
{
  uint8x16_t a = vdupq_n_u8(200);
  assert(vaddvq_u8(a) == 128);
  assert(vaddlvq_u8(a) == 3200);
  assert(vaddlvq_u8(a) == 128);
  return 0;
}
