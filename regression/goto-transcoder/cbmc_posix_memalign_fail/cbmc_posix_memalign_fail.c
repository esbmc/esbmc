#include <stdint.h>
#include <stdlib.h>

size_t nondet_size(void);

int main(void)
{
  size_t n = nondet_size();
  __CPROVER_assume(n > 0 && n <= 64);
  void *m;
  // The goto-binary carries CBMC's library body (goto-instrument --add-library).
  if (posix_memalign(&m, 32, n) == 0)
    __CPROVER_assert(((uintptr_t)m & 63) == 0, "64-aligned");
  return 0;
}
