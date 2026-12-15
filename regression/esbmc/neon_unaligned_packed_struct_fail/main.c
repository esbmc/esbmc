// A 16-byte load from data + 2 in a packed struct reads past the struct's end.
#include <arm_neon.h>
#include <stdint.h>

struct __attribute__((packed)) S1
{
  uint8_t tag;
  uint8_t data[16];
};

int main(void)
{
  struct S1 s1 = {0};
  uint32x4_t b = vld1q_u32((const uint32_t *)(s1.data + 2));
  return b[0];
}
