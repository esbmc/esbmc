// #11170: the shift-by-immediate and narrowing NEON models, called directly
// so the test also runs on hosts whose clang has no <arm_neon.h>. The last
// argument is the NeonTypeFlags code arm_neon.h passes: the result type.
#include <assert.h>
#include <stdint.h>
typedef signed char D __attribute__((vector_size(8)));
typedef signed char Q __attribute__((vector_size(16)));
D __ESBMC_neon_vshl_n_v(D, int, int);
Q __ESBMC_neon_vshlq_n_v(Q, int, int);
D __ESBMC_neon_vshr_n_v(D, int, int);
Q __ESBMC_neon_vshrq_n_v(Q, int, int);
D __ESBMC_neon_vmovn_v(Q, int);
D __ESBMC_neon_vshrn_n_v(Q, int, int);
D __ESBMC_neon_vqmovn_v(Q, int);
D __ESBMC_neon_vqmovun_v(Q, int);
typedef int16_t s16x8 __attribute__((vector_size(16)));
typedef uint16_t u16x8 __attribute__((vector_size(16)));
typedef int8_t s8x8 __attribute__((vector_size(8)));
typedef uint8_t u8x8 __attribute__((vector_size(8)));
typedef int32_t s32x4 __attribute__((vector_size(16)));
typedef int64_t s64x1 __attribute__((vector_size(8)));
typedef uint64_t u64x2 __attribute__((vector_size(16)));
typedef uint32_t u32x2 __attribute__((vector_size(8)));
typedef int16_t s16x4 __attribute__((vector_size(8)));
#define BC(T, v) __builtin_bit_cast(T, v)
int main(void)
{
  s16x8 a = {-3, 1, 32767, -32768, 300, -300, 255, -1};
  s16x8 l = BC(s16x8, __ESBMC_neon_vshlq_n_v(BC(Q, a), 3, 33));
  assert(l[0] == -24 && l[2] == -8 && l[3] == 0 && l[4] == 2400);
  s16x8 r = BC(s16x8, __ESBMC_neon_vshrq_n_v(BC(Q, a), 16, 33));
  assert(r[0] == -1 && r[1] == 0 && r[2] == 0 && r[3] == -1);
  r = BC(s16x8, __ESBMC_neon_vshrq_n_v(BC(Q, a), 2, 33));
  assert(r[0] == -1 && r[3] == -8192 && r[5] == -75);
  u16x8 u = BC(u16x8, __ESBMC_neon_vshrq_n_v(BC(Q, a), 16, 49));
  assert(u[0] == 0 && u[7] == 0);
  u = BC(u16x8, __ESBMC_neon_vshrq_n_v(BC(Q, a), 15, 49));
  assert(u[0] == 1 && u[1] == 0 && u[3] == 1);
  u8x8 b = {255, 1, 128, 7, 0, 0, 0, 0};
  u8x8 bl = BC(u8x8, __ESBMC_neon_vshl_n_v(BC(D, b), 7, 16));
  assert(bl[0] == 128 && bl[1] == 128 && bl[2] == 0 && bl[3] == 128);
  s64x1 c = {-9};
  s64x1 cr = BC(s64x1, __ESBMC_neon_vshr_n_v(BC(D, c), 64, 3));
  assert(cr[0] == -1);
  cr = BC(s64x1, __ESBMC_neon_vshl_n_v(BC(D, c), 63, 3));
  assert(cr[0] == (-9223372036854775807ll - 1));

  s8x8 n = BC(s8x8, __ESBMC_neon_vmovn_v(BC(Q, a), 0));
  assert(n[0] == -3 && n[2] == -1 && n[3] == 0 && n[4] == 44 && n[6] == -1);
  s8x8 qn = BC(s8x8, __ESBMC_neon_vqmovn_v(BC(Q, a), 0));
  assert(qn[0] == -3 && qn[2] == 127 && qn[3] == -128 && qn[6] == 127 && qn[7] == -1);
  u8x8 qu = BC(u8x8, __ESBMC_neon_vqmovun_v(BC(Q, a), 16));
  assert(qu[0] == 0 && qu[1] == 1 && qu[2] == 255 && qu[3] == 0 && qu[6] == 255);
  s8x8 sn = BC(s8x8, __ESBMC_neon_vshrn_n_v(BC(Q, a), 8, 0));
  assert(sn[0] == -1 && sn[2] == 127 && sn[3] == -128 && sn[4] == 1 && sn[5] == -2);
  u16x8 ua = {65535, 256, 255, 0, 1, 2, 3, 4};
  u8x8 uq = BC(u8x8, __ESBMC_neon_vqmovn_v(BC(Q, ua), 16));
  assert(uq[0] == 255 && uq[1] == 255 && uq[2] == 255 && uq[3] == 0 && uq[7] == 4);
  u64x2 w = {0x1234567890ull, 0xffffffffffffffffull};
  u32x2 wn = BC(u32x2, __ESBMC_neon_vqmovn_v(BC(Q, w), 18));
  assert(wn[0] == 0xffffffffu && wn[1] == 0xffffffffu);
  wn = BC(u32x2, __ESBMC_neon_vmovn_v(BC(Q, w), 18));
  assert(wn[0] == 0x34567890u && wn[1] == 0xffffffffu);
  s32x4 x = {-70000, 70000, 5, -5};
  s16x4 xn = BC(s16x4, __ESBMC_neon_vqmovn_v(BC(Q, x), 1));
  assert(xn[0] == -32768 && xn[1] == 32767 && xn[2] == 5 && xn[3] == -5);
  xn = BC(s16x4, __ESBMC_neon_vshrn_n_v(BC(Q, x), 16, 1));
  assert(xn[0] == -2 && xn[1] == 1 && xn[3] == -1);
  return 0;
}
