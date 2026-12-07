// #11170: vabs wraps the most negative lane and vqabs saturates it; vabd is
// the exact distance modulo the lane width; vqadd and vqsub saturate; the
// compares against zero and vtst give lanes of all ones or all zeros.
#include <arm_neon.h>
#include <assert.h>
#include <math.h>

int main(void)
{
  int8x8_t a = {-128, -1, 127, 5, 0, -6, 100, -100};
  int8x8_t b = {1, 1, 1, -6, 0, 6, 100, 100};
  int8x8_t r = vabs_s8(a);
  assert(r[0] == -128 && r[1] == 1 && r[5] == 6 && r[7] == 100);
  r = vqabs_s8(a);
  assert(r[0] == 127 && r[1] == 1 && r[7] == 100);
  r = vabd_s8(a, b);
  assert(r[0] == -127 && r[2] == 126 && r[3] == 11 && r[5] == 12 && r[7] == -56);
  r = vqadd_s8(a, b);
  assert(r[0] == -127 && r[2] == 127 && r[3] == -1 && r[6] == 127 && r[7] == 0);
  r = vqsub_s8(a, b);
  assert(r[0] == -128 && r[2] == 126 && r[3] == 11 && r[5] == -12);
  assert(r[7] == -128);

  uint8x8_t u = {250, 3, 0, 128, 0, 0, 0, 0}, v = {10, 5, 0, 128, 0, 0, 0, 0};
  uint8x8_t ur = vqadd_u8(u, v);
  assert(ur[0] == 255 && ur[1] == 8 && ur[3] == 255);
  ur = vqsub_u8(u, v);
  assert(ur[0] == 240 && ur[1] == 0 && ur[3] == 0);
  ur = vabd_u8(u, v);
  assert(ur[0] == 240 && ur[1] == 2 && ur[3] == 0);
  ur = vtst_u8(u, v);
  assert(ur[0] == 255 && ur[1] == 255 && ur[2] == 0 && ur[3] == 255);

  int64x2_t p = {-9223372036854775807ll - 1, 9223372036854775807ll};
  int64x2_t q = {-1, 1};
  int64x2_t pr = vqaddq_s64(p, q);
  assert(pr[0] == -9223372036854775807ll - 1 && pr[1] == 9223372036854775807ll);
  pr = vqsubq_s64(p, q);
  assert(pr[0] == -9223372036854775807ll && pr[1] == 9223372036854775806ll);

  float32x4_t f = {-0.0f, -2.5f, NAN, 3.0f}, g = {1.0f, 1.0f, 1.0f, 5.0f};
  float32x4_t fa = vabsq_f32(f);
  assert(!signbit(fa[0]) && fa[1] == 2.5f && isnan(fa[2]));
  fa = vabdq_f32(f, g);
  assert(fa[0] == 1.0f && fa[1] == 3.5f && fa[3] == 2.0f);
  uint32x4_t m = vceqzq_f32(f);
  assert(m[0] == 0xffffffffu && m[1] == 0 && m[2] == 0 && m[3] == 0);
  m = vcgtzq_f32(f);
  assert(m[0] == 0 && m[1] == 0 && m[2] == 0 && m[3] == 0xffffffffu);
  m = vcltzq_f32(f);
  assert(m[0] == 0 && m[1] == 0xffffffffu && m[2] == 0 && m[3] == 0);

  int32x4_t i = {0, -1, 1, -2147483647 - 1};
  m = vcltzq_s32(i);
  assert(m[0] == 0 && m[1] == 0xffffffffu && m[2] == 0 && m[3] == 0xffffffffu);
  m = vceqzq_s32(i);
  assert(m[0] == 0xffffffffu && m[1] == 0);
  float64x1_t z = {0.0};
  assert(vceqz_f64(z)[0] == 0xffffffffffffffffull);
  return 0;
}
