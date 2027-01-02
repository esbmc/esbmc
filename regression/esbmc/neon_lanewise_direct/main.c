// #11170: the lane-wise NEON models (vabs, vqabs, vabd, vqadd, vqsub, the
// compares against zero and vtst), called directly so the test also runs on
// hosts whose clang has no <arm_neon.h>. A NaN keeps no sign in the solver,
// so only that vabs of one is a NaN is checked.
#include <assert.h>
#include <math.h>
#include <stdint.h>
typedef signed char D __attribute__((vector_size(8)));
typedef signed char Q __attribute__((vector_size(16)));
D __ESBMC_neon_vabs_v(D, int);
D __ESBMC_neon_vqabs_v(D, int);
D __ESBMC_neon_vabd_v(D, D, int);
D __ESBMC_neon_vqadd_v(D, D, int);
D __ESBMC_neon_vqsub_v(D, D, int);
Q __ESBMC_neon_vqaddq_v(Q, Q, int);
Q __ESBMC_neon_vqsubq_v(Q, Q, int);
Q __ESBMC_neon_vabsq_v(Q, int);
Q __ESBMC_neon_vabdq_v(Q, Q, int);
Q __ESBMC_neon_vceqzq_v(Q, int);
Q __ESBMC_neon_vcgtzq_v(Q, int);
Q __ESBMC_neon_vcltzq_v(Q, int);
D __ESBMC_neon_vtst_v(D, D, int);
D __ESBMC_neon_vceqz_v(D, int);
typedef int8_t s8x8 __attribute__((vector_size(8)));
typedef uint8_t u8x8 __attribute__((vector_size(8)));
typedef uint16_t u16x4 __attribute__((vector_size(8)));
typedef int64_t s64x2 __attribute__((vector_size(16)));
typedef float f32x4 __attribute__((vector_size(16)));
typedef uint32_t u32x4 __attribute__((vector_size(16)));
typedef int32_t s32x4 __attribute__((vector_size(16)));
typedef double f64x1 __attribute__((vector_size(8)));
typedef uint64_t u64x1 __attribute__((vector_size(8)));
#define BC(T, v) __builtin_bit_cast(T, v)
int main(void)
{
  s8x8 a = {-128, -1, 127, 5, 0, -6, 100, -100};
  s8x8 b = {1, 1, 1, -6, 0, 6, 100, 100};
  s8x8 r = BC(s8x8, __ESBMC_neon_vabs_v(BC(D, a), 0));
  assert(r[0] == -128 && r[1] == 1 && r[5] == 6 && r[7] == 100);
  r = BC(s8x8, __ESBMC_neon_vqabs_v(BC(D, a), 0));
  assert(r[0] == 127 && r[1] == 1 && r[7] == 100);
  r = BC(s8x8, __ESBMC_neon_vabd_v(BC(D, a), BC(D, b), 0));
  assert(r[0] == -127 && r[2] == 126 && r[3] == 11 && r[5] == 12 && r[7] == -56);
  r = BC(s8x8, __ESBMC_neon_vqadd_v(BC(D, a), BC(D, b), 0));
  assert(r[0] == -127 && r[2] == 127 && r[3] == -1 && r[6] == 127 && r[7] == 0);
  r = BC(s8x8, __ESBMC_neon_vqsub_v(BC(D, a), BC(D, b), 0));
  assert(r[0] == -128 && r[2] == 126 && r[3] == 11 && r[5] == -12 && r[7] == -128);

  u8x8 u = {250, 3, 0, 128, 0, 0, 0, 0}, v = {10, 5, 0, 128, 0, 0, 0, 0};
  u8x8 ur = BC(u8x8, __ESBMC_neon_vqadd_v(BC(D, u), BC(D, v), 16));
  assert(ur[0] == 255 && ur[1] == 8 && ur[3] == 255);
  ur = BC(u8x8, __ESBMC_neon_vqsub_v(BC(D, u), BC(D, v), 16));
  assert(ur[0] == 240 && ur[1] == 0 && ur[3] == 0);
  ur = BC(u8x8, __ESBMC_neon_vabd_v(BC(D, u), BC(D, v), 16));
  assert(ur[0] == 240 && ur[1] == 2 && ur[3] == 0);
  ur = BC(u8x8, __ESBMC_neon_vtst_v(BC(D, u), BC(D, v), 16));
  assert(ur[0] == 255 && ur[1] == 255 && ur[2] == 0 && ur[3] == 255);

  s64x2 p = {-9223372036854775807ll - 1, 9223372036854775807ll};
  s64x2 q = {-1, 1};
  s64x2 pr = BC(s64x2, __ESBMC_neon_vqaddq_v(BC(Q, p), BC(Q, q), 35));
  assert(pr[0] == -9223372036854775807ll - 1 && pr[1] == 9223372036854775807ll);
  pr = BC(s64x2, __ESBMC_neon_vqsubq_v(BC(Q, p), BC(Q, q), 35));
  assert(pr[0] == -9223372036854775807ll && pr[1] == 9223372036854775806ll);

  f32x4 f = {-0.0f, -2.5f, NAN, 3.0f}, g = {1.0f, 1.0f, 1.0f, 5.0f};
  f32x4 fa = BC(f32x4, __ESBMC_neon_vabsq_v(BC(Q, f), 41));
  assert(!signbit(fa[0]) && fa[1] == 2.5f && isnan(fa[2]));
  fa = BC(f32x4, __ESBMC_neon_vabdq_v(BC(Q, f), BC(Q, g), 41));
  assert(fa[0] == 1.0f && fa[1] == 3.5f && fa[3] == 2.0f);
  u32x4 m = BC(u32x4, __ESBMC_neon_vceqzq_v(BC(Q, f), 41));
  assert(m[0] == 0xffffffffu && m[1] == 0 && m[2] == 0 && m[3] == 0);
  m = BC(u32x4, __ESBMC_neon_vcgtzq_v(BC(Q, f), 41));
  assert(m[0] == 0 && m[1] == 0 && m[2] == 0 && m[3] == 0xffffffffu);
  m = BC(u32x4, __ESBMC_neon_vcltzq_v(BC(Q, f), 41));
  assert(m[0] == 0 && m[1] == 0xffffffffu && m[2] == 0 && m[3] == 0);

  s32x4 i = {0, -1, 1, -2147483647 - 1};
  m = BC(u32x4, __ESBMC_neon_vcltzq_v(BC(Q, i), 34));
  assert(m[0] == 0 && m[1] == 0xffffffffu && m[2] == 0 && m[3] == 0xffffffffu);
  m = BC(u32x4, __ESBMC_neon_vceqzq_v(BC(Q, i), 34));
  assert(m[0] == 0xffffffffu && m[1] == 0);
  f64x1 z = {0.0};
  u64x1 zm = BC(u64x1, __ESBMC_neon_vceqz_v(BC(D, z), 10));
  assert(zm[0] == 0xffffffffffffffffull);
  return 0;
}
