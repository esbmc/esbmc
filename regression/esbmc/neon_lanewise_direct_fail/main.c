// #11170: vqadd saturates, so the sum of two int8 lanes of 100 is 127, not the
// wrapped -56.
#include <assert.h>
#include <stdint.h>
typedef signed char D __attribute__((vector_size(8)));
D __ESBMC_neon_vqadd_v(D, D, int);
typedef int8_t s8x8 __attribute__((vector_size(8)));

int main(void)
{
  s8x8 a = {100, 0, 0, 0, 0, 0, 0, 0};
  s8x8 r = __builtin_bit_cast(s8x8, __ESBMC_neon_vqadd_v(a, a, 0));
  assert(r[0] == (int8_t)(a[0] + a[0]));
  return 0;
}
