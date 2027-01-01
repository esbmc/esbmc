#include <assert.h>
#include <string.h>

double nondet_double(void);

int main(void)
{
  double high = 1.5, low = nondet_double();
  double joined = low;
  memcpy((char *)&joined + 4, (char *)&high + 4, 4);
  assert(joined >= 1.5 && joined < 1.5 + 0x1p-20);

  float f = 1.5f, g = 0.0f;
  memcpy((char *)&g + 2, (char *)&f + 2, 2);
  assert(g == 1.5f);

  /* Different offsets: the top half of `a` becomes the bottom half of `b`. */
  double a = 1.5, b = 1.0;
  memcpy(&b, (char *)&a + 4, 4);
  assert(b == 1.0 + 0x3ff80000p-52);
}
