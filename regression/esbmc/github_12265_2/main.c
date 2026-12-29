#include <assert.h>
/* github #12265: literal wider than 64 bits keeps its high bits */
int main(void)
{
  assert(0x10000000000000000uwb != 0);
  assert(0x10000000000000000uwb >> 64 == 1);
  assert(18446744073709551617uwb - 0x10000000000000000uwb == 1);
}
