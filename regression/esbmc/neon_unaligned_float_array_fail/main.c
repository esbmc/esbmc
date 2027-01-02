// A 16-byte load from byte 8 of a 20-byte float array reads past its end.
#include <arm_neon.h>
#include <stdint.h>

int main(void)
{
  float g[5] = {0};
  float32x4_t v = vld1q_f32((const float *)((uint8_t *)g + 8));
  return 0;
}
