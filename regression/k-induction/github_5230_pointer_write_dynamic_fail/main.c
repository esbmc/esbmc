// Issue #5230: an unsafe twin of github_5230_pointer_write_dynamic. The
// inductive step havocs the heap object dest points to, so the violation the
// base case reaches is reported.
#include <stdlib.h>
extern unsigned char nondet_uchar(void);

int main(void)
{
  unsigned char (*dest)[8] = malloc(8);
  __ESBMC_assume(dest != 0);

  for (int i = 0; i < 8; i++)
    (*dest)[i] = nondet_uchar();

  __ESBMC_assert((*dest)[7] != 0x2A, "(*dest)[7] is nondet, so 0x2A is reachable");
  return 0;
}
