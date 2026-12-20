#include <stdlib.h>

size_t nondet_size(void);

int main(void)
{
  size_t len = nondet_size();
  __CPROVER_assume(len > 0 && len <= 4);
  unsigned char *p = malloc(len);
  __CPROVER_assume(p != 0);
  p[len - 1] = 7;
  // CBMC lowers this to a VLA of `len` bytes copied into p (#11426).
  __CPROVER_havoc_slice(p, len);
  return 0;
}
