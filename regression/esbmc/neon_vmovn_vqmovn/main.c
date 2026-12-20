// #11170: vmovn and vshrn_n keep the low half of each lane; vqmovn saturates
// to the narrow type and vqmovun saturates a signed lane to the unsigned one.
#include <arm_neon.h>
#include <assert.h>

int main(void)
{
  int16x8_t a = {-3, 1, 32767, -32768, 300, -300, 255, -1};
  int8x8_t n = vmovn_s16(a);
  assert(n[0] == -3 && n[2] == -1 && n[3] == 0 && n[4] == 44 && n[6] == -1);
  int8x8_t qn = vqmovn_s16(a);
  assert(qn[0] == -3 && qn[2] == 127 && qn[3] == -128 && qn[6] == 127);
  assert(qn[7] == -1);
  uint8x8_t qu = vqmovun_s16(a);
  assert(qu[0] == 0 && qu[1] == 1 && qu[2] == 255 && qu[3] == 0);
  assert(qu[6] == 255);
  int8x8_t sn = vshrn_n_s16(a, 8);
  assert(sn[0] == -1 && sn[2] == 127 && sn[3] == -128 && sn[4] == 1);
  assert(sn[5] == -2);

  uint16x8_t ua = {65535, 256, 255, 0, 1, 2, 3, 4};
  uint8x8_t uq = vqmovn_u16(ua);
  assert(uq[0] == 255 && uq[1] == 255 && uq[2] == 255 && uq[3] == 0);
  assert(uq[7] == 4);

  uint64x2_t w = {0x1234567890ull, 0xffffffffffffffffull};
  uint32x2_t wn = vqmovn_u64(w);
  assert(wn[0] == 0xffffffffu && wn[1] == 0xffffffffu);
  wn = vmovn_u64(w);
  assert(wn[0] == 0x34567890u && wn[1] == 0xffffffffu);

  int32x4_t x = {-70000, 70000, 5, -5};
  int16x4_t xn = vqmovn_s32(x);
  assert(xn[0] == -32768 && xn[1] == 32767 && xn[2] == 5 && xn[3] == -5);
  xn = vshrn_n_s32(x, 16);
  assert(xn[0] == -2 && xn[1] == 1 && xn[3] == -1);
  return 0;
}
