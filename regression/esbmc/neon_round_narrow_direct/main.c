// #11170: the rounding and saturating narrowing shifts, called directly so
// the test also runs on hosts whose clang has no <arm_neon.h>. Rounding is
// exact even where adding the half would overflow the wide lane.
#include <assert.h>
#include <stdint.h>
typedef signed char D __attribute__((vector_size(8)));
typedef signed char Q __attribute__((vector_size(16)));
D __ESBMC_neon_vrshrn_n_v(Q, int, int);
D __ESBMC_neon_vqshrn_n_v(Q, int, int);
D __ESBMC_neon_vqrshrn_n_v(Q, int, int);
D __ESBMC_neon_vqshrun_n_v(Q, int, int);
D __ESBMC_neon_vqrshrun_n_v(Q, int, int);
typedef int16_t s16x8 __attribute__((vector_size(16)));
typedef uint16_t u16x8 __attribute__((vector_size(16)));
typedef int8_t s8x8 __attribute__((vector_size(8)));
typedef uint8_t u8x8 __attribute__((vector_size(8)));
typedef int64_t s64x2 __attribute__((vector_size(16)));
typedef uint64_t u64x2 __attribute__((vector_size(16)));
typedef int32_t s32x2 __attribute__((vector_size(8)));
typedef uint32_t u32x2 __attribute__((vector_size(8)));
#define BC(T, v) __builtin_bit_cast(T, v)
int main(void)
{
  s16x8 a = {-3, 1, 32767, -32768, 300, -300, 255, -1};
  s8x8 r = BC(s8x8, __ESBMC_neon_vrshrn_n_v(BC(Q, a), 8, 0));
  assert(r[0] == 0 && r[2] == -128 && r[3] == -128 && r[4] == 1 && r[5] == -1);
  assert(r[6] == 1 && r[7] == 0);
  r = BC(s8x8, __ESBMC_neon_vqshrn_n_v(BC(Q, a), 4, 0));
  assert(r[0] == -1 && r[2] == 127 && r[3] == -128 && r[4] == 18 && r[5] == -19);
  assert(r[6] == 15 && r[7] == -1);
  r = BC(s8x8, __ESBMC_neon_vqrshrn_n_v(BC(Q, a), 4, 0));
  assert(r[0] == 0 && r[2] == 127 && r[3] == -128 && r[4] == 19 && r[5] == -19);
  assert(r[6] == 16 && r[7] == 0);
  u8x8 u = BC(u8x8, __ESBMC_neon_vqshrun_n_v(BC(Q, a), 2, 16));
  assert(u[0] == 0 && u[2] == 255 && u[3] == 0 && u[4] == 75 && u[6] == 63);
  u = BC(u8x8, __ESBMC_neon_vqrshrun_n_v(BC(Q, a), 2, 16));
  assert(u[0] == 0 && u[2] == 255 && u[4] == 75 && u[6] == 64);

  u16x8 b = {65535, 256, 383, 384, 0, 1, 2, 3};
  u = BC(u8x8, __ESBMC_neon_vqrshrn_n_v(BC(Q, b), 8, 16));
  assert(u[0] == 255 && u[1] == 1 && u[2] == 1 && u[3] == 2 && u[5] == 0);

  s64x2 w = {9223372036854775807ll, -9223372036854775807ll - 1};
  s32x2 wn = BC(s32x2, __ESBMC_neon_vrshrn_n_v(BC(Q, w), 32, 2));
  assert(wn[0] == -2147483647 - 1 && wn[1] == -2147483647 - 1);
  wn = BC(s32x2, __ESBMC_neon_vqrshrn_n_v(BC(Q, w), 32, 2));
  assert(wn[0] == 2147483647 && wn[1] == -2147483647 - 1);
  u64x2 uw = {18446744073709551615ull, 10737418240ull};
  u32x2 un = BC(u32x2, __ESBMC_neon_vrshrn_n_v(BC(Q, uw), 32, 18));
  assert(un[0] == 0 && un[1] == 3);
  return 0;
}
