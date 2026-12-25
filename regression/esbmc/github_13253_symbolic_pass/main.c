#include <stddef.h>

unsigned nondet_uint(void);

int main()
{
  int a[4];
  unsigned i = nondet_uint();
  __ESBMC_assume(i < 3);
  int *p = &a[i];
  // One element: the step is 2^64 + 4 bytes.
  __ESBMC_assert((p + (((size_t)1 << 62) + 1)) - p == 1, "one element on");
}
