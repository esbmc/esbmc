/* #12428: the union literal kept the converter's unpadded type, so the early
   encoding of `b = {}` equated a 5-bit literal with the 8-bit variable. */
#include <assert.h>

union bits
{
  int : 5;
};

int main(void)
{
  union bits b = {};
  (void)b;
  assert(1);
  return 0;
}
