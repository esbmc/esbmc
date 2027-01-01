#include <stdlib.h>
#include <string.h>

int a[2], b[2];

int main()
{
  int **block = malloc(24);
  unsigned char *raw = (unsigned char *)block;
  __ESBMC_assume(block != NULL);
  block[0] = &a[0];
  block[1] = &a[1];
  /* Seven bytes of &a[0] under the lowest byte of &a[1]. */
  raw[0] = raw[8];
  __ESBMC_assert(block[0] == &a[0], "one byte replaced");
}
