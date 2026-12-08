/* The callee writes p[0], not *p: the write is still through its parameter, so
 * havocking what the call's argument points to covers it. */
#include <stdlib.h>
unsigned long nondet_ulong(void);

static void put(char *p)
{
  p[0] = 1;
}

int main(void)
{
  unsigned long n = nondet_ulong();
  char *buf = calloc(n, 1);
  __ESBMC_assume(buf != NULL);
  unsigned long i = 0;
  __ESBMC_loop_invariant(i <= n);
  while (i < n)
  {
    put(buf + i);
    ++i;
  }
  __ESBMC_assert(i == n, "loop ran to n");
  return 0;
}
