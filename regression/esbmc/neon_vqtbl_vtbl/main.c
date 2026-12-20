// #11170: vqtbl1-4(q) and vtbl1-4 read the bytes of their tables laid end to
// end, with 0 for an index past them; vqtbx1-4(q) keeps the destination byte
// there. The last check is the issue's second reproducer: an index clamped by
// vminq_u16 never reads past a 16-byte table.
#include <arm_neon.h>
#include <assert.h>
#include <stdint.h>

uint16_t nondet_u16(void);

int main(void)
{
  uint8x16_t t[4];
  for (int k = 0; k < 64; ++k)
    t[k / 16][k % 16] = (uint8_t)(3 * k);
  uint8x16_t iq = {0, 15, 16, 31, 47, 63, 64, 255, 1, 2, 3, 4, 5, 6, 7, 8};
  uint8x16_t r = vqtbl1q_u8(t[0], iq);
  assert(r[0] == 0 && r[1] == 45 && r[2] == 0 && r[7] == 0 && r[8] == 3);
  uint8x16x4_t t4 = {{t[0], t[1], t[2], t[3]}};
  r = vqtbl4q_u8(t4, iq);
  assert(r[2] == 48 && r[3] == 93 && r[4] == 141 && r[5] == 189);
  assert(r[6] == 0 && r[7] == 0);
  uint8x8_t id = {0, 15, 16, 31, 32, 200, 9, 30};
  uint8x16x2_t t2 = {{t[0], t[1]}};
  uint8x8_t d = vqtbl2_u8(t2, id);
  assert(d[1] == 45 && d[2] == 48 && d[3] == 93 && d[4] == 0 && d[5] == 0);
  uint8x16x3_t t3 = {{t[0], t[1], t[2]}};
  d = vqtbx3_u8(vdup_n_u8(7), t3, id);
  assert(d[4] == 96 && d[5] == 7 && d[6] == 27);
  r = vqtbx1q_u8(vdupq_n_u8(9), t[0], iq);
  assert(r[1] == 45 && r[2] == 9 && r[7] == 9 && r[8] == 3);

  uint8x8_t s0 = {10, 11, 12, 13, 14, 15, 16, 17};
  uint8x8_t s1 = {20, 21, 22, 23, 24, 25, 26, 27};
  uint8x8_t s2 = {30, 31, 32, 33, 34, 35, 36, 37};
  uint8x8_t ix = {0, 7, 8, 15, 16, 23, 24, 255};
  d = vtbl1_u8(s0, ix);
  assert(d[0] == 10 && d[1] == 17 && d[2] == 0 && d[7] == 0);
  uint8x8x3_t s3 = {{s0, s1, s2}};
  d = vtbl3_u8(s3, ix);
  assert(d[2] == 20 && d[3] == 27 && d[4] == 30 && d[5] == 37 && d[6] == 0);

  uint8_t table[16] = {0};
  uint16x8_t idx = vminq_u16(vdupq_n_u16(nondet_u16()), vdupq_n_u16(15));
  return table[vgetq_lane_u16(idx, 0)];
}
