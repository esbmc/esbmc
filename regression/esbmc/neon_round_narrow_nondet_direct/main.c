// #11170: on a nondet lane, vrshrn_n, vqrshrn_n and vqrshrun_n are the lane
// rounded after the shift, then truncated or saturated.
#include <assert.h>
#include <stdint.h>
typedef signed char D __attribute__((vector_size(8)));
typedef signed char Q __attribute__((vector_size(16)));
D __ESBMC_neon_vrshrn_n_v(Q, int, int);
D __ESBMC_neon_vqrshrn_n_v(Q, int, int);
D __ESBMC_neon_vqrshrun_n_v(Q, int, int);
typedef int16_t s16x8 __attribute__((vector_size(16)));
typedef int8_t s8x8 __attribute__((vector_size(8)));
typedef uint8_t u8x8 __attribute__((vector_size(8)));
int16_t nondet_s16(void);
#define BC(T, v) __builtin_bit_cast(T, v)

int main(void)
{
  int16_t x = nondet_s16();
  s16x8 a = {x, x, x, x, x, x, x, x};
  int rounded = (x + 4) >> 3;
  s8x8 r = BC(s8x8, __ESBMC_neon_vrshrn_n_v(BC(Q, a), 3, 0));
  assert(r[0] == (int8_t)(uint8_t)rounded);
  r = BC(s8x8, __ESBMC_neon_vqrshrn_n_v(BC(Q, a), 3, 0));
  assert(r[1] == (rounded < -128 ? -128 : rounded > 127 ? 127 : rounded));
  u8x8 u = BC(u8x8, __ESBMC_neon_vqrshrun_n_v(BC(Q, a), 3, 16));
  assert(u[2] == (rounded < 0 ? 0 : rounded > 255 ? 255 : rounded));
  return 0;
}
