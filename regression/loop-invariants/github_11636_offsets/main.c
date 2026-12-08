/* The callees write at an offset written with the integer first, `1 + p`, and
 * below the pointer, `p - 1`: both stay in the object the call passes. */
#include <stdlib.h>
unsigned long nondet_ulong(void);

static void after(char *p)
{
  *(1 + p) = 1;
}

static void before(char *p)
{
  *(p - 1) = 1;
}

int main(void)
{
  unsigned long n = nondet_ulong();
  __ESBMC_assume(n >= 2);
  char *buf = calloc(n, 1);
  __ESBMC_assume(buf != NULL);
  unsigned long i = 1;
  __ESBMC_loop_invariant(i >= 1 && i <= n - 1);
  while (i < n - 1)
  {
    after(buf + i);
    before(buf + i);
    ++i;
  }
  __ESBMC_assert(i == n - 1, "loop ran to n - 1");
  return 0;
}
