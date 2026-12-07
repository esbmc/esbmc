// #11170: on nondet lanes, vqadd and vqsub are the exact sum and difference
// clamped to the lane type, vabd is the exact distance, and vceqz is all ones
// exactly when the lane is 0.
#include <assert.h>
#include <stdint.h>
typedef signed char D __attribute__((vector_size(8)));
D __ESBMC_neon_vqadd_v(D, D, int);
D __ESBMC_neon_vqsub_v(D, D, int);
D __ESBMC_neon_vabd_v(D, D, int);
D __ESBMC_neon_vceqz_v(D, int);
typedef int16_t s16x4 __attribute__((vector_size(8)));
typedef uint16_t u16x4 __attribute__((vector_size(8)));
int16_t nondet_s16(void);
#define BC(T, v) __builtin_bit_cast(T, v)

static int clamp16(int v)
{
  return v < -32768 ? -32768 : v > 32767 ? 32767 : v;
}

int main(void)
{
  int16_t x = nondet_s16(), y = nondet_s16();
  s16x4 a = {x, 0, 0, 0}, b = {y, 0, 0, 0};
  s16x4 s = BC(s16x4, __ESBMC_neon_vqadd_v(BC(D, a), BC(D, b), 1));
  assert(s[0] == clamp16(x + y));
  s = BC(s16x4, __ESBMC_neon_vqsub_v(BC(D, a), BC(D, b), 1));
  assert(s[0] == clamp16(x - y));
  u16x4 ua = BC(u16x4, a), ub = BC(u16x4, b);
  u16x4 d = BC(u16x4, __ESBMC_neon_vabd_v(BC(D, ua), BC(D, ub), 17));
  assert(d[0] == (ua[0] > ub[0] ? ua[0] - ub[0] : ub[0] - ua[0]));
  u16x4 m = BC(u16x4, __ESBMC_neon_vceqz_v(BC(D, a), 1));
  assert(m[0] == (x == 0 ? 0xffff : 0) && m[1] == 0xffff);
  return 0;
}
