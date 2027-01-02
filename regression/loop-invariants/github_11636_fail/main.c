/* The callee writes p[1], past the element the call passes, so the havoc must
 * cover the whole object: buf[1] is not known to be 0 after the loop. */
#include <stdlib.h>
unsigned long nondet_ulong(void);

static void put(char *p)
{
  p[1] = 1;
}

int main(void)
{
  unsigned long n = nondet_ulong();
  __ESBMC_assume(n >= 2);
  char *buf = calloc(n, 1);
  __ESBMC_assume(buf != NULL);
  unsigned long i = 0;
  __ESBMC_loop_invariant(i <= n - 1);
  while (i < n - 1)
  {
    put(buf + i);
    ++i;
  }
  __ESBMC_assert(buf[1] == 0, "buf[1] is never written");
  return 0;
}
