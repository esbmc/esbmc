// #11170: on nondet lanes, vaddv is the sum wrapped to the lane width and
// vmaxv/vminv bound every lane and equal one of them.
#include <assert.h>
#include <stdint.h>
typedef uint8_t u8x8 __attribute__((vector_size(8)));
typedef int16_t s16x4 __attribute__((vector_size(8)));
uint8_t __ESBMC_neon_vaddv_u8(u8x8);
int16_t __ESBMC_neon_vmaxv_s16(s16x4);
int16_t __ESBMC_neon_vminv_s16(s16x4);
uint8_t nondet_u8(void);
int16_t nondet_s16(void);

int main(void)
{
  u8x8 a;
  unsigned sum = 0;
  for (int i = 0; i < 8; ++i)
  {
    a[i] = nondet_u8();
    sum += a[i];
  }
  assert(__ESBMC_neon_vaddv_u8(a) == (uint8_t)sum);

  s16x4 b = {nondet_s16(), nondet_s16(), nondet_s16(), nondet_s16()};
  int16_t mx = __ESBMC_neon_vmaxv_s16(b), mn = __ESBMC_neon_vminv_s16(b);
  for (int i = 0; i < 4; ++i)
    assert(mn <= b[i] && b[i] <= mx);
  assert(mx == b[0] || mx == b[1] || mx == b[2] || mx == b[3]);
  assert(mn == b[0] || mn == b[1] || mn == b[2] || mn == b[3]);
  return 0;
}
