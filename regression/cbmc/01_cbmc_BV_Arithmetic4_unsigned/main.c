#include <assert.h>

/* Copy new sign bit to the left, shifting unsigned values only, so no shift
   overflows the way 01_cbmc_BV_Arithmetic4's signed mask does. */
int test_extend2(int x, unsigned width)
{
  unsigned mask = 1u << (width - 1);
  unsigned bit = ((unsigned)x & mask) << 1;
  unsigned ux = (unsigned)x;
  mask <<= 1;
  while (mask) {
    ux = bit | (~mask & ux);
    mask <<= 1;
    bit <<= 1;
  }
  return (int)ux;
}

int main()
{
  int r;

  r = test_extend2(4, 3);
  assert(r == -4);
}
