// #11170: vpaddl widens, so the sum of two uint8 lanes of 255 is 510, not the
// wrapped 254.
#include <assert.h>
#include <stdint.h>
typedef signed char D __attribute__((vector_size(8)));
D __ESBMC_neon_vpaddl_v(D, int);
typedef uint8_t u8x8 __attribute__((vector_size(8)));
typedef uint16_t u16x4 __attribute__((vector_size(8)));

int main(void)
{
  u8x8 u = {255, 255, 0, 0, 0, 0, 0, 0};
  u16x4 l = __builtin_bit_cast(u16x4, __ESBMC_neon_vpaddl_v((D)u, 17));
  assert(l[0] == (uint8_t)(u[0] + u[1]));
  return 0;
}
