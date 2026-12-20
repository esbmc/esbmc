// #11170: the NEON models of vfma, the absolute compares and vqdmulh and
// vqrdmulh, called directly so the test also runs on hosts whose clang has
// no <arm_neon.h>.
#include <assert.h>
#include <math.h>
#include <stdint.h>
typedef signed char D __attribute__((vector_size(8)));
typedef signed char Q __attribute__((vector_size(16)));
D __ESBMC_neon_vfma_v(D, D, D, int);
Q __ESBMC_neon_vfmaq_v(Q, Q, Q, int);
Q __ESBMC_neon_vcagtq_v(Q, Q, int);
Q __ESBMC_neon_vcageq_v(Q, Q, int);
Q __ESBMC_neon_vcaltq_v(Q, Q, int);
Q __ESBMC_neon_vcaleq_v(Q, Q, int);
D __ESBMC_neon_vcagt_v(D, D, int);
D __ESBMC_neon_vcage_v(D, D, int);
D __ESBMC_neon_vqdmulh_v(D, D, int);
D __ESBMC_neon_vqrdmulh_v(D, D, int);
Q __ESBMC_neon_vqdmulhq_v(Q, Q, int);
Q __ESBMC_neon_vqrdmulhq_v(Q, Q, int);
typedef float f32x2 __attribute__((vector_size(8)));
typedef float f32x4 __attribute__((vector_size(16)));
typedef double f64x1 __attribute__((vector_size(8)));
typedef double f64x2 __attribute__((vector_size(16)));
typedef uint32_t u32x4 __attribute__((vector_size(16)));
typedef uint64_t u64x1 __attribute__((vector_size(8)));
typedef int16_t s16x4 __attribute__((vector_size(8)));
typedef int32_t s32x4 __attribute__((vector_size(16)));
#define BC(T, v) __builtin_bit_cast(T, v)
int main(void)
{
  f32x2 fa = {-1.0f, 3.0f}, fb = {1.0f + 0x1p-12f, 0.5f};
  f32x2 fc = {1.0f - 0x1p-12f, 4.0f};
  f32x2 fr = BC(f32x2, __ESBMC_neon_vfma_v(BC(D, fa), BC(D, fb), BC(D, fc), 9));
  assert(fr[0] == -0x1p-24f && fr[1] == 5.0f);
  f64x2 da = {-1.0, 1.0}, db = {1.0 + 0x1p-30, 2.0}, dc = {1.0 - 0x1p-30, 3.0};
  f64x2 dr =
    BC(f64x2, __ESBMC_neon_vfmaq_v(BC(Q, da), BC(Q, db), BC(Q, dc), 42));
  assert(dr[0] == -0x1p-60 && dr[1] == 7.0);

  f32x4 ca = {-2.0f, 1.0f, NAN, 3.0f}, cb = {1.0f, -1.0f, 0.0f, -4.0f};
  u32x4 m = BC(u32x4, __ESBMC_neon_vcagtq_v(BC(Q, ca), BC(Q, cb), 50));
  assert(m[0] == 0xffffffffu && m[1] == 0 && m[2] == 0 && m[3] == 0);
  m = BC(u32x4, __ESBMC_neon_vcageq_v(BC(Q, ca), BC(Q, cb), 50));
  assert(m[0] == 0xffffffffu && m[1] == 0xffffffffu && m[2] == 0 && m[3] == 0);
  m = BC(u32x4, __ESBMC_neon_vcaltq_v(BC(Q, ca), BC(Q, cb), 50));
  assert(m[0] == 0 && m[1] == 0 && m[2] == 0 && m[3] == 0xffffffffu);
  m = BC(u32x4, __ESBMC_neon_vcaleq_v(BC(Q, ca), BC(Q, cb), 50));
  assert(m[0] == 0 && m[1] == 0xffffffffu && m[2] == 0 && m[3] == 0xffffffffu);
  f64x1 za = {-0.0}, zb = {0.0};
  assert(BC(u64x1, __ESBMC_neon_vcagt_v(BC(D, za), BC(D, zb), 19))[0] == 0);
  assert(BC(u64x1, __ESBMC_neon_vcage_v(BC(D, za), BC(D, zb), 19))[0] == ~0ull);

  s16x4 ha = {-32768, 16384, -32768, 3}, hb = {-32768, 16384, 32767, -5};
  s16x4 hr = BC(s16x4, __ESBMC_neon_vqdmulh_v(BC(D, ha), BC(D, hb), 1));
  assert(hr[0] == 32767 && hr[1] == 8192 && hr[2] == -32767 && hr[3] == -1);
  hr = BC(s16x4, __ESBMC_neon_vqrdmulh_v(BC(D, ha), BC(D, hb), 1));
  assert(hr[0] == 32767 && hr[1] == 8192 && hr[2] == -32767 && hr[3] == 0);
  s32x4 wa = {INT32_MIN, 1 << 30, -3, -(1 << 20)};
  s32x4 wb = {INT32_MIN, 3, 7, (1 << 11) + 1};
  s32x4 wr = BC(s32x4, __ESBMC_neon_vqdmulhq_v(BC(Q, wa), BC(Q, wb), 34));
  assert(wr[0] == INT32_MAX && wr[1] == 1 && wr[2] == -1 && wr[3] == -2);
  wr = BC(s32x4, __ESBMC_neon_vqrdmulhq_v(BC(Q, wa), BC(Q, wb), 34));
  assert(wr[0] == INT32_MAX && wr[1] == 2 && wr[2] == 0 && wr[3] == -1);
  return 0;
}
