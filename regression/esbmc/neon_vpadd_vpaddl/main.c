// #11170: vpadd sums neighbouring lanes of a then of b, wrapping; vpaddl sums
// each pair in the type twice as wide and vpadal adds those sums to an
// accumulator; vpaddd sums the two lanes of a Q vector.
#include <arm_neon.h>
#include <assert.h>

int main(void)
{
  int8x8_t a = {100, 100, -128, -1, 5, 6, 7, 8};
  int8x8_t b = {1, 2, 3, 4, -100, -100, 127, 127};
  int8x8_t p = vpadd_s8(a, b);
  assert(p[0] == -56 && p[1] == 127 && p[2] == 11 && p[3] == 15);
  assert(p[4] == 3 && p[5] == 7 && p[6] == 56 && p[7] == -2);
  int16x4_t l = vpaddl_s8(a);
  assert(l[0] == 200 && l[1] == -129 && l[2] == 11 && l[3] == 15);
  uint8x8_t u = {255, 255, 1, 2, 0, 0, 128, 128};
  uint16x4_t ul = vpaddl_u8(u);
  assert(ul[0] == 510 && ul[1] == 3 && ul[2] == 0 && ul[3] == 256);
  uint16x4_t acc = {65535, 10, 0, 1};
  uint16x4_t ua = vpadal_u8(acc, u);
  assert(ua[0] == 509 && ua[1] == 13 && ua[2] == 0 && ua[3] == 257);
  int32x4_t s = {2147483647, 2147483647, -2147483647 - 1, -2147483647 - 1};
  int64x2_t sl = vpaddlq_s32(s);
  assert(sl[0] == 4294967294ll && sl[1] == -4294967296ll);
  int32x4_t sp = vpaddq_s32(s, s);
  assert(sp[0] == -2 && sp[1] == 0 && sp[2] == -2 && sp[3] == 0);
  float32x2_t f = {1.5f, 2.25f}, g = {-1.0f, 0.5f};
  float32x2_t fp = vpadd_f32(f, g);
  assert(fp[0] == 3.75f && fp[1] == -0.5f);
  int64x2_t d = {9223372036854775807ll, 1};
  assert(vpaddd_s64(d) == -9223372036854775807ll - 1);
  uint64x2_t e = {18446744073709551615ull, 2};
  assert(vpaddd_u64(e) == 1);
  float64x2_t h = {0.5, 0.25};
  assert(vpaddd_f64(h) == 0.75);
  return 0;
}
