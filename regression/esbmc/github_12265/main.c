#include <assert.h>
/* github #12265: 2^64 as a bit-precise literal was truncated to 0 */
int main(void)
{
  assert(0x10000000000000000uwb == 0);
}
