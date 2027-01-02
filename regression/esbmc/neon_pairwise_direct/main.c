// #11170: the pairwise NEON sums (vpadd, vpaddl, vpadal, vpaddd), called
// directly so the test also runs on hosts whose clang has no <arm_neon.h>.
#include <assert.h>
#include <stdint.h>
typedef signed char D __attribute__((vector_size(8)));
typedef signed char Q __attribute__((vector_size(16)));
D __ESBMC_neon_vpadd_v(D, D, int);
Q __ESBMC_neon_vpaddq_v(Q, Q, int);
D __ESBMC_neon_vpaddl_v(D, int);
Q __ESBMC_neon_vpaddlq_v(Q, int);
D __ESBMC_neon_vpadal_v(D, D, int);
typedef int8_t s8x8 __attribute__((vector_size(8)));
typedef uint8_t u8x8 __attribute__((vector_size(8)));
typedef int16_t s16x4 __attribute__((vector_size(8)));
typedef uint16_t u16x4 __attribute__((vector_size(8)));
typedef int32_t s32x4 __attribute__((vector_size(16)));
typedef int64_t s64x2 __attribute__((vector_size(16)));
typedef uint64_t u64x2 __attribute__((vector_size(16)));
typedef float f32x2 __attribute__((vector_size(8)));
typedef double f64x2 __attribute__((vector_size(16)));
int64_t __ESBMC_neon_vpaddd_s64(s64x2);
uint64_t __ESBMC_neon_vpaddd_u64(u64x2);
double __ESBMC_neon_vpaddd_f64(f64x2);
#define BC(T, v) __builtin_bit_cast(T, v)
int main(void)
{
  s8x8 a = {100, 100, -128, -1, 5, 6, 7, 8};
  s8x8 b = {1, 2, 3, 4, -100, -100, 127, 127};
  s8x8 p = BC(s8x8, __ESBMC_neon_vpadd_v(BC(D, a), BC(D, b), 0));
  assert(p[0] == -56 && p[1] == 127 && p[2] == 11 && p[3] == 15);
  assert(p[4] == 3 && p[5] == 7 && p[6] == 56 && p[7] == -2);
  s16x4 l = BC(s16x4, __ESBMC_neon_vpaddl_v(BC(D, a), 1));
  assert(l[0] == 200 && l[1] == -129 && l[2] == 11 && l[3] == 15);
  u8x8 u = {255, 255, 1, 2, 0, 0, 128, 128};
  u16x4 ul = BC(u16x4, __ESBMC_neon_vpaddl_v(BC(D, u), 17));
  assert(ul[0] == 510 && ul[1] == 3 && ul[2] == 0 && ul[3] == 256);
  u16x4 acc = {65535, 10, 0, 1};
  u16x4 ua = BC(u16x4, __ESBMC_neon_vpadal_v(BC(D, acc), BC(D, u), 17));
  assert(ua[0] == 509 && ua[1] == 13 && ua[2] == 0 && ua[3] == 257);
  s32x4 s = {2147483647, 2147483647, -2147483647 - 1, -2147483647 - 1};
  s64x2 sl = BC(s64x2, __ESBMC_neon_vpaddlq_v(BC(Q, s), 35));
  assert(sl[0] == 4294967294ll && sl[1] == -4294967296ll);
  s32x4 sp = BC(s32x4, __ESBMC_neon_vpaddq_v(BC(Q, s), BC(Q, s), 34));
  assert(sp[0] == -2 && sp[1] == 0 && sp[2] == -2 && sp[3] == 0);
  f32x2 f = {1.5f, 2.25f}, g = {-1.0f, 0.5f};
  f32x2 fp = BC(f32x2, __ESBMC_neon_vpadd_v(BC(D, f), BC(D, g), 9));
  assert(fp[0] == 3.75f && fp[1] == -0.5f);
  s64x2 d = {9223372036854775807ll, 1};
  assert(__ESBMC_neon_vpaddd_s64(d) == -9223372036854775807ll - 1);
  u64x2 e = {18446744073709551615ull, 2};
  assert(__ESBMC_neon_vpaddd_u64(e) == 1);
  f64x2 h = {0.5, 0.25};
  assert(__ESBMC_neon_vpaddd_f64(h) == 0.75);
  return 0;
}
