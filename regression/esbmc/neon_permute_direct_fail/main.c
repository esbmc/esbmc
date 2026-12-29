// #11170: vuzp puts the even lanes of a then b in its first vector, so lane
// 2 of it is b[0], not a[1] as vzip would give.
#include <assert.h>
#include <stdint.h>
typedef signed char D __attribute__((vector_size(8)));
void __ESBMC_neon_vuzp_v(void *, D, D, int);
typedef int16_t s16x4 __attribute__((vector_size(8)));
#define BC(T, v) __builtin_bit_cast(T, v)
int main(void)
{
  s16x4 a = {0, 1, 2, 3}, b = {10, 11, 12, 13}, r[2];
  __ESBMC_neon_vuzp_v(r, BC(D, a), BC(D, b), 1);
  assert(r[0][2] == 1);
  return 0;
}
