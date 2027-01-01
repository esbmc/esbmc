#include <stdlib.h>
#include <string.h>

int nondet_int();

int a[2], b[2];

int main()
{
  int **block = malloc(24);
  unsigned char *raw = (unsigned char *)block;
  __ESBMC_assume(block != NULL);
  block[0] = &a[0];
  if (nondet_int())
    block[0] = &a[1];
  __ESBMC_assert(block[0] == &a[0], "written in one branch");
}
