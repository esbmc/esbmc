// #11170: the NEON models of the fixed-point vcvt_n conversions and of the
// f16/f32/f64 width conversions, called directly so the test also runs on
// hosts whose clang has no <arm_neon.h>.
#include <assert.h>
#include <math.h>
#include <stdint.h>
typedef signed char D __attribute__((vector_size(8)));
typedef signed char Q __attribute__((vector_size(16)));
D __ESBMC_neon_vcvt_n_s32_v(D, int, int);
Q __ESBMC_neon_vcvtq_n_f32_v(Q, int, int);
Q __ESBMC_neon_vcvtq_n_u32_v(Q, int, int);
Q __ESBMC_neon_vcvtq_n_f64_v(Q, int, int);
D __ESBMC_neon_vcvt_n_s64_v(D, int, int);
D __ESBMC_neon_vcvt_f32_f64(Q, int);
Q __ESBMC_neon_vcvt_f64_f32(D, int);
D __ESBMC_neon_vcvt_f16_f32(Q, int);
Q __ESBMC_neon_vcvt_f32_f16(D, int);
typedef float f32x2 __attribute__((vector_size(8)));
typedef float f32x4 __attribute__((vector_size(16)));
typedef double f64x1 __attribute__((vector_size(8)));
typedef double f64x2 __attribute__((vector_size(16)));
typedef int32_t s32x2 __attribute__((vector_size(8)));
typedef int32_t s32x4 __attribute__((vector_size(16)));
typedef uint32_t u32x4 __attribute__((vector_size(16)));
typedef uint64_t u64x2 __attribute__((vector_size(16)));
typedef int64_t s64x1 __attribute__((vector_size(8)));
typedef uint16_t u16x4 __attribute__((vector_size(8)));
#define BC(T, v) __builtin_bit_cast(T, v)
int main(void)
{
  f32x2 f = {1.75f, -1.75f};
  s32x2 s = BC(s32x2, __ESBMC_neon_vcvt_n_s32_v(BC(D, f), 2, 2));
  assert(s[0] == 7 && s[1] == -7);
  s = BC(s32x2, __ESBMC_neon_vcvt_n_s32_v(BC(D, f), 31, 2));
  assert(s[0] == INT32_MAX && s[1] == INT32_MIN);

  s32x4 i = {7, -7, 1, 0};
  f32x4 fr = BC(f32x4, __ESBMC_neon_vcvtq_n_f32_v(BC(Q, i), 2, 34));
  assert(fr[0] == 1.75f && fr[1] == -1.75f && fr[2] == 0.25f && fr[3] == 0);
  f32x4 g = {-1.0f, 0.3f, 4096.0f, 0};
  u32x4 u = BC(u32x4, __ESBMC_neon_vcvtq_n_u32_v(BC(Q, g), 4, 50));
  assert(u[0] == 0 && u[1] == 4 && u[2] == 65536);
  u64x2 w = {1, UINT64_MAX};
  f64x2 dr = BC(f64x2, __ESBMC_neon_vcvtq_n_f64_v(BC(Q, w), 64, 51));
  assert(dr[0] == 0x1p-64 && dr[1] == 1.0);
  f64x1 h = {-0.5};
  assert(BC(s64x1, __ESBMC_neon_vcvt_n_s64_v(BC(D, h), 1, 3))[0] == -1);

  f64x2 d = {1.0 + 0x1p-30, 0.1};
  f32x2 n = BC(f32x2, __ESBMC_neon_vcvt_f32_f64(BC(Q, d), 9));
  assert(n[0] == 1.0f && n[1] == 0.1f);
  f32x2 m = {0.1f, -2.5f};
  f64x2 wd = BC(f64x2, __ESBMC_neon_vcvt_f64_f32(BC(D, m), 42));
  assert(wd[0] == (double)0.1f && wd[1] == -2.5);
  f32x4 e = {1.0f, 65520.0f, 0.5f, 2049.0f};
  u16x4 hb = BC(u16x4, __ESBMC_neon_vcvt_f16_f32(BC(Q, e), 41));
  assert(hb[0] == 0x3C00 && hb[1] == 0x7C00 && hb[2] == 0x3800);
  assert(hb[3] == 0x6800);
  u16x4 hv = {0x3C00, 0xC000, 0x0001, 0x7C00};
  f32x4 fw = BC(f32x4, __ESBMC_neon_vcvt_f32_f16(BC(D, hv), 8));
  assert(fw[0] == 1.0f && fw[1] == -2.0f && fw[2] == 0x1p-24f && isinf(fw[3]));
  return 0;
}
