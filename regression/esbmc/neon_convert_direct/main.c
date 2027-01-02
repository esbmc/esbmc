// #11170: the NEON conversions between float and integer lanes in each
// rounding mode, and vrnd, called directly so the test also runs on hosts
// whose clang has no <arm_neon.h>. Conversions to integers saturate and give
// 0 for a NaN.
#include <assert.h>
#include <math.h>
#include <stdint.h>
typedef signed char D __attribute__((vector_size(8)));
typedef signed char Q __attribute__((vector_size(16)));
#define DECL(m)                                                                \
  Q __ESBMC_neon_vcvt##m##q_s32_v(Q, int);                                     \
  Q __ESBMC_neon_vcvt##m##q_u32_v(Q, int);                                     \
  Q __ESBMC_neon_vrnd##m##q_v(Q, int);
DECL()
DECL(a)
DECL(m)
DECL(n)
DECL(p)
Q __ESBMC_neon_vrndiq_v(Q, int);
Q __ESBMC_neon_vcvtq_f32_v(Q, int);
Q __ESBMC_neon_vcvtaq_s64_v(Q, int);
D __ESBMC_neon_vcvt_f64_v(D, int);
D __ESBMC_neon_vcvt_u64_v(D, int);
typedef float f32x4 __attribute__((vector_size(16)));
typedef int32_t s32x4 __attribute__((vector_size(16)));
typedef uint32_t u32x4 __attribute__((vector_size(16)));
typedef double f64x2 __attribute__((vector_size(16)));
typedef int64_t s64x2 __attribute__((vector_size(16)));
typedef double f64x1 __attribute__((vector_size(8)));
typedef int64_t s64x1 __attribute__((vector_size(8)));
typedef uint64_t u64x1 __attribute__((vector_size(8)));
#define BC(T, v) __builtin_bit_cast(T, v)
#define S32(m, v) BC(s32x4, __ESBMC_neon_vcvt##m##q_s32_v(BC(Q, v), 34))
#define U32(m, v) BC(u32x4, __ESBMC_neon_vcvt##m##q_u32_v(BC(Q, v), 50))
#define RND(m, v) BC(f32x4, __ESBMC_neon_vrnd##m##q_v(BC(Q, v), 41))
#define EQ4(r, a, b, c, d) (r[0] == a && r[1] == b && r[2] == c && r[3] == d)
int main(void)
{
  f32x4 t = {2.5f, -2.5f, 3.5f, -0.5f};
  s32x4 s = S32(, t);
  assert(EQ4(s, 2, -2, 3, 0));
  s = S32(a, t);
  assert(EQ4(s, 3, -3, 4, -1));
  s = S32(m, t);
  assert(EQ4(s, 2, -3, 3, -1));
  s = S32(n, t);
  assert(EQ4(s, 2, -2, 4, 0));
  s = S32(p, t);
  assert(EQ4(s, 3, -2, 4, 0));
  u32x4 u = U32(m, t);
  assert(EQ4(u, 2, 0, 3, 0));
  u = U32(a, t);
  assert(EQ4(u, 3, 0, 4, 0));

  f32x4 big = {1e10f, -1e10f, NAN, 2147483648.0f};
  s = S32(, big);
  assert(EQ4(s, 2147483647, -2147483647 - 1, 0, 2147483647));
  u = U32(, big);
  assert(EQ4(u, 4294967295u, 0, 0, 2147483648u));

  f32x4 r = RND(, t);
  assert(EQ4(r, 2.0f, -2.0f, 3.0f, 0.0f) && signbit(r[3]));
  r = RND(a, t);
  assert(EQ4(r, 3.0f, -3.0f, 4.0f, -1.0f));
  r = RND(m, t);
  assert(EQ4(r, 2.0f, -3.0f, 3.0f, -1.0f));
  r = RND(n, t);
  assert(EQ4(r, 2.0f, -2.0f, 4.0f, 0.0f) && signbit(r[3]));
  r = RND(p, t);
  assert(EQ4(r, 3.0f, -2.0f, 4.0f, 0.0f) && signbit(r[3]));
  r = BC(f32x4, __ESBMC_neon_vrndiq_v(BC(Q, t), 41));
  assert(EQ4(r, 2.0f, -2.0f, 4.0f, 0.0f));

  s32x4 i = {16777217, -3, 0, 2147483647};
  f32x4 fi = BC(f32x4, __ESBMC_neon_vcvtq_f32_v(BC(Q, i), 34));
  assert(EQ4(fi, 16777216.0f, -3.0f, 0.0f, 2147483648.0f));
  u32x4 ui = {4294967295u, 1, 0, 0};
  fi = BC(f32x4, __ESBMC_neon_vcvtq_f32_v(BC(Q, ui), 50));
  assert(fi[0] == 4294967296.0f && fi[1] == 1.0f);

  f64x2 d = {9.3e18, -0.7};
  s64x2 sd = BC(s64x2, __ESBMC_neon_vcvtaq_s64_v(BC(Q, d), 35));
  assert(sd[0] == 9223372036854775807ll && sd[1] == -1);
  s64x1 m1 = {-1};
  f64x1 fd = BC(f64x1, __ESBMC_neon_vcvt_f64_v(BC(D, m1), 3));
  assert(fd[0] == -1.0);
  fd = BC(f64x1, __ESBMC_neon_vcvt_f64_v(BC(D, m1), 19));
  assert(fd[0] == 18446744073709551616.0);
  f64x1 neg = {-5.5};
  u64x1 un = BC(u64x1, __ESBMC_neon_vcvt_u64_v(BC(D, neg), 19));
  assert(un[0] == 0);
  return 0;
}
