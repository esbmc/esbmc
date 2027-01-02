// #11170: vcvt(q) to integers rounds in its mode (toward zero, a: ties away,
// m: down, n: ties to even, p: up), saturates and gives 0 for a NaN; vcvt(q)
// to floats converts; vrnd(q) rounds to integral floats in the same modes.
#include <arm_neon.h>
#include <assert.h>
#include <math.h>

#define EQ4(r, a, b, c, d) (r[0] == a && r[1] == b && r[2] == c && r[3] == d)

int main(void)
{
  float32x4_t t = {2.5f, -2.5f, 3.5f, -0.5f};
  int32x4_t s = vcvtq_s32_f32(t);
  assert(EQ4(s, 2, -2, 3, 0));
  s = vcvtaq_s32_f32(t);
  assert(EQ4(s, 3, -3, 4, -1));
  s = vcvtmq_s32_f32(t);
  assert(EQ4(s, 2, -3, 3, -1));
  s = vcvtnq_s32_f32(t);
  assert(EQ4(s, 2, -2, 4, 0));
  s = vcvtpq_s32_f32(t);
  assert(EQ4(s, 3, -2, 4, 0));
  uint32x4_t u = vcvtmq_u32_f32(t);
  assert(EQ4(u, 2, 0, 3, 0));

  float32x4_t big = {1e10f, -1e10f, NAN, 2147483648.0f};
  s = vcvtq_s32_f32(big);
  assert(EQ4(s, 2147483647, -2147483647 - 1, 0, 2147483647));
  u = vcvtq_u32_f32(big);
  assert(EQ4(u, 4294967295u, 0, 0, 2147483648u));

  float32x4_t r = vrndq_f32(t);
  assert(EQ4(r, 2.0f, -2.0f, 3.0f, 0.0f) && signbit(r[3]));
  r = vrndaq_f32(t);
  assert(EQ4(r, 3.0f, -3.0f, 4.0f, -1.0f));
  r = vrndmq_f32(t);
  assert(EQ4(r, 2.0f, -3.0f, 3.0f, -1.0f));
  r = vrndnq_f32(t);
  assert(EQ4(r, 2.0f, -2.0f, 4.0f, 0.0f) && signbit(r[3]));
  r = vrndpq_f32(t);
  assert(EQ4(r, 3.0f, -2.0f, 4.0f, 0.0f) && signbit(r[3]));
  r = vrndiq_f32(t);
  assert(EQ4(r, 2.0f, -2.0f, 4.0f, 0.0f));

  int32x4_t i = {16777217, -3, 0, 2147483647};
  float32x4_t fi = vcvtq_f32_s32(i);
  assert(EQ4(fi, 16777216.0f, -3.0f, 0.0f, 2147483648.0f));
  uint32x4_t ui = {4294967295u, 1, 0, 0};
  fi = vcvtq_f32_u32(ui);
  assert(fi[0] == 4294967296.0f && fi[1] == 1.0f);

  float64x2_t d = {9.3e18, -0.7};
  int64x2_t sd = vcvtaq_s64_f64(d);
  assert(sd[0] == 9223372036854775807ll && sd[1] == -1);
  int64x1_t m1 = {-1};
  assert(vcvt_f64_s64(m1)[0] == -1.0);
  assert(vcvt_f64_u64(vreinterpret_u64_s64(m1))[0] == 18446744073709551616.0);
  float64x1_t neg = {-5.5};
  assert(vcvt_u64_f64(neg)[0] == 0);
  return 0;
}
