#include <stdlib.h>

int nondet_int();

int a[2], b[2];

int main()
{
  int **block = malloc(24);
  __ESBMC_assume(block != NULL);

  int *p = nondet_int() ? &a[1] : &b[0];
  block[0] = block[1] = NULL;
  /* The same pointer is split into bytes under two different guards. */
  int first = nondet_int();
  if (first)
    block[0] = p;
  else
    block[1] = p;
  int *q = first ? block[0] : block[1];
  *q = 5;
  __ESBMC_assert(a[1] == 5 || b[0] == 5, "written through p");
  __ESBMC_assert(q == p, "p read back");
}
