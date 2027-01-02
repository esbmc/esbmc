// #11170: vaddv(q) wraps an integer sum to the lane width and adds float lanes
// pairwise; vmaxv(q) and vminv(q) follow vmax and vmin, NaN and signed zero
// included.
#include <arm_neon.h>
#include <assert.h>
#include <math.h>

int main(void)
{
  int8x8_t a = {100, 100, 100, -128, 1, 2, 3, 4};
  assert(vaddv_s8(a) == -74);
  assert(vmaxv_s8(a) == 100 && vminv_s8(a) == -128);
  uint8x16_t b = vdupq_n_u8(200);
  assert(vaddvq_u8(b) == 128);
  b = vsetq_lane_u8(255, b, 9);
  b = vsetq_lane_u8(3, b, 15);
  assert(vmaxvq_u8(b) == 255 && vminvq_u8(b) == 3);
  uint16x4_t c = {65535, 65535, 2, 3};
  assert(vaddv_u16(c) == 3);
  int16x8_t d = {-5, -32768, 7, 32767, 0, 1, 2, 3};
  assert(vmaxvq_s16(d) == 32767);
  int32x2_t e = {-2147483647 - 1, 5};
  assert(vminv_s32(e) == -2147483647 - 1);
  uint32x4_t g = {1, 4294967295u, 3, 0};
  assert(vmaxvq_u32(g) == 4294967295u);
  int64x2_t h = {9223372036854775807ll, 5};
  assert(vaddvq_s64(h) == -9223372036854775807ll + 3);

  float32x4_t p = {1e8f, 1.0f, -1e8f, 1.0f};
  assert(vaddvq_f32(p) == 0.0f);
  float64x2_t q = {0.5, 0.25};
  assert(vaddvq_f64(q) == 0.75);
  assert(vmaxvq_f32(p) == 1e8f && vminvq_f32(p) == -1e8f);
  float32x4_t n = {1.0f, NAN, -3.0f, 2.0f};
  assert(isnan(vmaxvq_f32(n)) && isnan(vminvq_f32(n)));
  float32x2_t z = {-0.0f, 0.0f};
  assert(!signbit(vmaxv_f32(z)) && signbit(vminv_f32(z)));
  float64x2_t r = {-1.5, -2.5};
  assert(vmaxvq_f64(r) == -1.5);
  return 0;
}
