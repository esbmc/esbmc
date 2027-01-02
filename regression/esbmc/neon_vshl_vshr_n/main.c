// #11170: vshl(q)_n shifts each lane left modulo its width; vshr(q)_n shifts
// right, arithmetically for a signed lane and logically for an unsigned one,
// by up to the whole width.
#include <arm_neon.h>
#include <assert.h>

int main(void)
{
  int16x8_t a = {-3, 1, 32767, -32768, 300, -300, 255, -1};
  int16x8_t l = vshlq_n_s16(a, 3);
  assert(l[0] == -24 && l[2] == -8 && l[3] == 0 && l[4] == 2400);
  int16x8_t r = vshrq_n_s16(a, 16);
  assert(r[0] == -1 && r[1] == 0 && r[2] == 0 && r[3] == -1);
  r = vshrq_n_s16(a, 2);
  assert(r[0] == -1 && r[3] == -8192 && r[5] == -75);
  uint16x8_t u = vshrq_n_u16(vreinterpretq_u16_s16(a), 16);
  assert(u[0] == 0 && u[7] == 0);
  u = vshrq_n_u16(vreinterpretq_u16_s16(a), 15);
  assert(u[0] == 1 && u[1] == 0 && u[3] == 1);

  uint8x8_t b = {255, 1, 128, 7, 0, 0, 0, 0};
  uint8x8_t bl = vshl_n_u8(b, 7);
  assert(bl[0] == 128 && bl[1] == 128 && bl[2] == 0 && bl[3] == 128);

  int64x1_t c = {-9};
  assert(vshr_n_s64(c, 64)[0] == -1);
  assert(vshl_n_s64(c, 63)[0] == (-9223372036854775807ll - 1));
  uint64x2_t d = {1, 0x8000000000000000ull};
  uint64x2_t dr = vshrq_n_u64(d, 63);
  assert(dr[0] == 0 && dr[1] == 1);
  return 0;
}
