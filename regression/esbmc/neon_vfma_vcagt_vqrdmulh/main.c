// #11170: vfma rounds a + b * c once, vcagt and vcale compare magnitudes,
// and vqdmulh and vqrdmulh give the saturated high half of the doubled
// product, truncated or rounded.
#include <arm_neon.h>
#include <assert.h>
#include <math.h>

int main(void)
{
  float32x2_t r = vfma_f32(vdup_n_f32(-1.0f), vdup_n_f32(1.0f + 0x1p-12f),
                           vdup_n_f32(1.0f - 0x1p-12f));
  assert(vget_lane_f32(r, 0) == -0x1p-24f);
  float64x2_t d = vfmaq_f64(vdupq_n_f64(1.0), vdupq_n_f64(2.0),
                            vdupq_n_f64(3.0));
  assert(vgetq_lane_f64(d, 1) == 7.0);

  float32x4_t a = {-2.0f, 1.0f, NAN, 3.0f}, b = {1.0f, -1.0f, 0.0f, -4.0f};
  uint32x4_t gt = vcagtq_f32(a, b), le = vcaleq_f32(a, b);
  assert(vgetq_lane_u32(gt, 0) == 0xffffffffu && vgetq_lane_u32(gt, 1) == 0);
  assert(vgetq_lane_u32(gt, 2) == 0 && vgetq_lane_u32(le, 2) == 0);
  assert(vgetq_lane_u32(le, 1) == 0xffffffffu && vgetq_lane_u32(le, 0) == 0);

  int16x4_t x = {-32768, 16384, -32768, 3}, y = {-32768, 16384, 32767, -5};
  int16x4_t h = vqdmulh_s16(x, y), rh = vqrdmulh_s16(x, y);
  assert(vget_lane_s16(h, 0) == 32767 && vget_lane_s16(h, 3) == -1);
  assert(vget_lane_s16(rh, 2) == -32767 && vget_lane_s16(rh, 3) == 0);
  int32x4_t w = vqrdmulhq_s32(vdupq_n_s32(1 << 30), vdupq_n_s32(3));
  assert(vgetq_lane_s32(w, 0) == 2);
  return 0;
}
