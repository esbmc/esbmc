// #11170: the shift-by-immediate and narrowing NEON models on a nondet lane
// agree with the scalar shift, truncation and saturation.
#include <assert.h>
#include <stdint.h>
typedef signed char D __attribute__((vector_size(8)));
typedef signed char Q __attribute__((vector_size(16)));
Q __ESBMC_neon_vshlq_n_v(Q, int, int);
Q __ESBMC_neon_vshrq_n_v(Q, int, int);
D __ESBMC_neon_vqmovn_v(Q, int);
D __ESBMC_neon_vqmovun_v(Q, int);
D __ESBMC_neon_vshrn_n_v(Q, int, int);
typedef int16_t s16x8 __attribute__((vector_size(16)));
typedef uint16_t u16x8 __attribute__((vector_size(16)));
typedef int8_t s8x8 __attribute__((vector_size(8)));
typedef uint8_t u8x8 __attribute__((vector_size(8)));
int16_t nondet_s16(void);
#define BC(T, v) __builtin_bit_cast(T, v)
int main(void)
{
  int16_t v = nondet_s16();
  s16x8 a = {v, v, v, v, v, v, v, v};
  s16x8 r = BC(s16x8, __ESBMC_neon_vshrq_n_v(BC(Q, a), 3, 33));
  assert(r[5] == v >> 3);
  u16x8 l = BC(u16x8, __ESBMC_neon_vshlq_n_v(BC(Q, a), 5, 49));
  assert(l[2] == (uint16_t)((uint16_t)v << 5));
  s8x8 n = BC(s8x8, __ESBMC_neon_vqmovn_v(BC(Q, a), 0));
  assert(n[7] == (v < -128 ? -128 : v > 127 ? 127 : v));
  u8x8 u = BC(u8x8, __ESBMC_neon_vqmovun_v(BC(Q, a), 16));
  assert(u[3] == (v < 0 ? 0 : v > 255 ? 255 : v));
  s8x8 s = BC(s8x8, __ESBMC_neon_vshrn_n_v(BC(Q, a), 4, 0));
  assert(s[1] == (int8_t)(uint8_t)(v >> 4));
  return 0;
}
