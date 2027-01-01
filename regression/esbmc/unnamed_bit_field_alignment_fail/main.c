/* An unnamed bit-field does not raise its record's alignment on x86. */
#include <stdint.h>

struct bits
{
  int : 20;
};

int main(void)
{
  struct bits b;
  __ESBMC_assert((uintptr_t)&b % 4 == 0, "aligned as int");
  return 0;
}
