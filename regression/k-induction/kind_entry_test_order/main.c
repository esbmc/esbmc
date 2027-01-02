#include <assert.h>
#include <stdlib.h>

unsigned nondet_uint(void);

// The entry condition joins the tests in program order, so i >= n protects the
// read of p[i] in it too.
int main(void)
{
  unsigned n = nondet_uint(), i = nondet_uint();
  __ESBMC_assume(n >= 1 && n <= 1000);
  char *p = malloc(n);
  __ESBMC_assume(p != 0);
  while (1)
  {
    if (p[0] == 7)
      break;
    if (i >= n)
      break;
    if (p[i] == 1)
      break;
    i++;
  }
  assert(p[0] == 7 || i >= n || p[i] == 1);
}
