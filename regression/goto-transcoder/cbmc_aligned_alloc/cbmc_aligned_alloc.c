#include <stdint.h>
#include <stdlib.h>

int main(void)
{
  void *m = aligned_alloc(64, 128);
  if (m)
    __CPROVER_assert(((uintptr_t)m & 63) == 0, "64-aligned");
  return 0;
}
