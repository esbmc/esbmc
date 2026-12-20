// #11170: vld1_dup reads one lane into every lane, vzip interleaves two
// vectors, vuzp separates even and odd lanes and vtrn transposes 2x2 blocks.
#include <arm_neon.h>
#include <assert.h>

int main(void)
{
  float f = 1.5f;
  float32x4_t d = vld1q_dup_f32(&f);
  assert(vgetq_lane_f32(d, 0) == 1.5f && vgetq_lane_f32(d, 3) == 1.5f);

  int16x4_t a = {0, 1, 2, 3}, b = {10, 11, 12, 13};
  int16x4x2_t z = vzip_s16(a, b), u = vuzp_s16(a, b), t = vtrn_s16(a, b);
  assert(vget_lane_s16(z.val[0], 1) == 10 && vget_lane_s16(z.val[1], 0) == 2);
  assert(vget_lane_s16(u.val[0], 2) == 10 && vget_lane_s16(u.val[1], 1) == 3);
  assert(vget_lane_s16(t.val[0], 2) == 2 && vget_lane_s16(t.val[1], 1) == 11);

  uint8x16_t p = vdupq_n_u8(7), q = vdupq_n_u8(9);
  uint8x16x2_t pz = vzipq_u8(p, q);
  assert(vgetq_lane_u8(pz.val[1], 14) == 7 && vgetq_lane_u8(pz.val[1], 15) == 9);
  return 0;
}
