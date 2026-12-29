// The bit patterns of a float NaN and of a double NaN both have every
// exponent bit set (C17 F.2, IEC 60559 3.4).
#include <assert.h>
#include <string.h>

int main(void)
{
  float f = __builtin_nanf("");
  double d = __builtin_nan("");
  unsigned a;
  unsigned long long b;
  memcpy(&a, &f, sizeof(a));
  memcpy(&b, &d, sizeof(b));
  assert((a & 0x7f800000u) == 0x7f800000u);
  assert((b >> 52 & 0x7ff) == 0x7ff);
  return 0;
}
