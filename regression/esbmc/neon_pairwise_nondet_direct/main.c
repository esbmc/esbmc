// #11170: on nondet lanes, vpaddl sums each pair in the wide type, vpadal adds
// those sums to the accumulator, and vpadd sums pairs of a then of b,
// wrapping to the lane width.
#include <assert.h>
#include <stdint.h>
typedef signed char D __attribute__((vector_size(8)));
D __ESBMC_neon_vpadd_v(D, D, int);
D __ESBMC_neon_vpaddl_v(D, int);
D __ESBMC_neon_vpadal_v(D, D, int);
typedef int16_t s16x4 __attribute__((vector_size(8)));
typedef int32_t s32x2 __attribute__((vector_size(8)));
int16_t nondet_s16(void);
int32_t nondet_s32(void);
#define BC(T, v) __builtin_bit_cast(T, v)

int main(void)
{
  s16x4 a = {nondet_s16(), nondet_s16(), nondet_s16(), nondet_s16()};
  s16x4 b = {nondet_s16(), nondet_s16(), 0, 0};
  s32x2 l = BC(s32x2, __ESBMC_neon_vpaddl_v(BC(D, a), 2));
  assert(l[0] == a[0] + a[1] && l[1] == a[2] + a[3]);
  int32_t c0 = nondet_s32();
  s32x2 acc = {c0, 0};
  s32x2 p = BC(s32x2, __ESBMC_neon_vpadal_v(BC(D, acc), BC(D, a), 2));
  assert(p[0] == (int32_t)((uint32_t)c0 + (uint32_t)(a[0] + a[1])));
  s16x4 s = BC(s16x4, __ESBMC_neon_vpadd_v(BC(D, a), BC(D, b), 1));
  assert(
    s[1] == (int16_t)(uint16_t)(a[2] + a[3]) &&
    s[2] == (int16_t)(uint16_t)(b[0] + b[1]));
  return 0;
}
