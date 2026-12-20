// #11170: vqdmulh and vqrdmulh on any 16-bit lanes give the saturated high
// half of the doubled product, and two absolute compares in opposite
// directions are never both true.
#include <assert.h>
#include <stdint.h>
typedef signed char D __attribute__((vector_size(8)));
D __ESBMC_neon_vqdmulh_v(D, D, int);
D __ESBMC_neon_vqrdmulh_v(D, D, int);
D __ESBMC_neon_vcagt_v(D, D, int);
D __ESBMC_neon_vcage_v(D, D, int);
typedef int16_t s16x4 __attribute__((vector_size(8)));
typedef float f32x2 __attribute__((vector_size(8)));
typedef uint32_t u32x2 __attribute__((vector_size(8)));
#define BC(T, v) __builtin_bit_cast(T, v)
int16_t nondet_short(void);
float nondet_float(void);
int main(void)
{
  int16_t x = nondet_short(), y = nondet_short();
  s16x4 a = {x, 0, 0, 0}, b = {y, 0, 0, 0};
  int32_t p = 2 * (int32_t)x * y;
  int16_t h = BC(s16x4, __ESBMC_neon_vqdmulh_v(BC(D, a), BC(D, b), 1))[0];
  int16_t rh = BC(s16x4, __ESBMC_neon_vqrdmulh_v(BC(D, a), BC(D, b), 1))[0];
  if (x == INT16_MIN && y == INT16_MIN)
    assert(h == INT16_MAX && rh == INT16_MAX);
  else
  {
    assert(h == p >> 16);
    assert(rh == (int16_t)(((int64_t)p + 0x8000) >> 16));
  }

  f32x2 f = {nondet_float(), 0}, g = {nondet_float(), 0};
  u32x2 gt = BC(u32x2, __ESBMC_neon_vcagt_v(BC(D, f), BC(D, g), 18));
  u32x2 lt = BC(u32x2, __ESBMC_neon_vcagt_v(BC(D, g), BC(D, f), 18));
  u32x2 ge = BC(u32x2, __ESBMC_neon_vcage_v(BC(D, f), BC(D, g), 18));
  assert((gt[0] & lt[0]) == 0);
  assert(!gt[0] || ge[0] == 0xffffffffu);
  assert(gt[1] == 0 && ge[1] == 0xffffffffu);
  return 0;
}
