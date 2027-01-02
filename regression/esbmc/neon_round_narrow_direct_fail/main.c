// #11170: vrshrn_n rounds, so 255 >> 8 narrows to 1, not to the truncated 0.
#include <assert.h>
#include <stdint.h>
typedef signed char D __attribute__((vector_size(8)));
typedef signed char Q __attribute__((vector_size(16)));
D __ESBMC_neon_vrshrn_n_v(Q, int, int);
typedef int16_t s16x8 __attribute__((vector_size(16)));
typedef int8_t s8x8 __attribute__((vector_size(8)));

int main(void)
{
  s16x8 a = {255, 0, 0, 0, 0, 0, 0, 0};
  s8x8 r = __builtin_bit_cast(
    s8x8, __ESBMC_neon_vrshrn_n_v(__builtin_bit_cast(Q, a), 8, 0));
  assert(r[0] == (int8_t)(a[0] >> 8));
  return 0;
}
