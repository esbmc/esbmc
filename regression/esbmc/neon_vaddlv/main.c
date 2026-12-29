// #11170: vaddlv(q) sums the lanes into a scalar twice the lane width, so the
// sum never wraps as the vaddv(q) one does.
#include <arm_neon.h>
#include <assert.h>

int main(void)
{
  uint8x16_t a = vdupq_n_u8(200);
  assert(vaddvq_u8(a) == 128);
  assert(vaddlvq_u8(a) == 3200);
  assert(vaddlv_u8(vdup_n_u8(255)) == 2040);
  assert(vaddlvq_s8(vdupq_n_s8(-128)) == -2048);
  int8x8_t b = {127, 127, 127, -128, 1, 2, 3, -4};
  assert(vaddlv_s8(b) == 255);
  assert(vaddlvq_u16(vdupq_n_u16(65535)) == 8u * 65535u);
  assert(vaddlv_u16(vdup_n_u16(65535)) == 4u * 65535u);
  int16x8_t c = {32767, 32767, 32767, 32767, 32767, 32767, 32767, -1};
  assert(vaddlvq_s16(c) == 7 * 32767 - 1);
  int16x4_t d = {-32768, -32768, 32767, -1};
  assert(vaddlv_s16(d) == -32770);
  assert(vaddlvq_u32(vdupq_n_u32(4294967295u)) == 4ull * 4294967295ull);
  assert(vaddlv_u32(vdup_n_u32(4294967295u)) == 2ull * 4294967295ull);
  assert(vaddlvq_s32(vdupq_n_s32(-2147483647 - 1)) == -4ll * 2147483648ll);
  int32x2_t e = {2147483647, 2147483647};
  assert(vaddlv_s32(e) == 4294967294ll);
  return 0;
}
