// #11170: the r forms of the narrowing shifts round to nearest with halves
// up, the q forms saturate, and the un forms saturate a signed lane to the
// unsigned type.
#include <arm_neon.h>
#include <assert.h>

int main(void)
{
  int16x8_t a = {-3, 1, 32767, -32768, 300, -300, 255, -1};
  int8x8_t r = vrshrn_n_s16(a, 8);
  assert(r[0] == 0 && r[2] == -128 && r[3] == -128 && r[4] == 1 && r[5] == -1);
  assert(r[6] == 1 && r[7] == 0);
  r = vqshrn_n_s16(a, 4);
  assert(r[0] == -1 && r[2] == 127 && r[3] == -128 && r[4] == 18 && r[5] == -19);
  assert(r[6] == 15 && r[7] == -1);
  r = vqrshrn_n_s16(a, 4);
  assert(r[0] == 0 && r[2] == 127 && r[3] == -128 && r[4] == 19 && r[5] == -19);
  assert(r[6] == 16 && r[7] == 0);
  uint8x8_t u = vqshrun_n_s16(a, 2);
  assert(u[0] == 0 && u[2] == 255 && u[3] == 0 && u[4] == 75 && u[6] == 63);
  u = vqrshrun_n_s16(a, 2);
  assert(u[0] == 0 && u[2] == 255 && u[4] == 75 && u[6] == 64);

  uint16x8_t b = {65535, 256, 383, 384, 0, 1, 2, 3};
  u = vqrshrn_n_u16(b, 8);
  assert(u[0] == 255 && u[1] == 1 && u[2] == 1 && u[3] == 2 && u[5] == 0);

  int64x2_t w = {9223372036854775807ll, -9223372036854775807ll - 1};
  int32x2_t wn = vrshrn_n_s64(w, 32);
  assert(wn[0] == -2147483647 - 1 && wn[1] == -2147483647 - 1);
  wn = vqrshrn_n_s64(w, 32);
  assert(wn[0] == 2147483647 && wn[1] == -2147483647 - 1);
  uint64x2_t uw = {18446744073709551615ull, 10737418240ull};
  uint32x2_t un = vrshrn_n_u64(uw, 32);
  assert(un[0] == 0 && un[1] == 3);
  return 0;
}
