// #11170: vcvt_n converts to and from fixed point with n fraction bits, and
// vcvt_f16_f32, vcvt_f32_f16, vcvt_f32_f64 and vcvt_f64_f32 change the float
// lane width.
#include <arm_neon.h>
#include <assert.h>

int main(void)
{
  float32x4_t f = vcvtq_n_f32_s32(vdupq_n_s32(7), 2);
  assert(vgetq_lane_f32(f, 0) == 1.75f);
  int32x4_t i = vcvtq_n_s32_f32(vdupq_n_f32(-1.75f), 2);
  assert(vgetq_lane_s32(i, 3) == -7);
  uint64x2_t u = vcvtq_n_u64_f64(vdupq_n_f64(0.5), 3);
  assert(vgetq_lane_u64(u, 1) == 4);

  float32x2_t n = vcvt_f32_f64(vdupq_n_f64(2.5));
  assert(vget_lane_f32(n, 1) == 2.5f);
  float64x2_t w = vcvt_f64_f32(vdup_n_f32(0.1f));
  assert(vgetq_lane_f64(w, 0) == (double)0.1f);
  float32x4_t r = vcvt_f32_f16(vcvt_f16_f32(vdupq_n_f32(2049.0f)));
  assert(vgetq_lane_f32(r, 2) == 2048.0f);
  return 0;
}
