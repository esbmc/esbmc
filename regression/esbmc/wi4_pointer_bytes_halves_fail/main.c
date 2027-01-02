#include <stdlib.h>

int a[2];

int main()
{
  int **block = malloc(24);
  __ESBMC_assume(block != NULL);
  unsigned char *raw = (unsigned char *)block;

  block[0] = &a[1];
  block[1] = &a[1];
  /* Reads bytes 4 to 11: the upper half of one copy, the lower of the next. */
  int *q = *(int **)(raw + 4);
  __ESBMC_assert(q == &a[1], "two halves");
}
