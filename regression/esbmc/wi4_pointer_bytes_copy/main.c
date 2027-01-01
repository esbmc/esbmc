#include <stdlib.h>
#include <string.h>

int a[2], b[2];

int main()
{
  int **block = malloc(24);
  unsigned char *raw = (unsigned char *)block;
  __ESBMC_assume(block != NULL);
  block[0] = &a[1];
  block[1] = &b[0];
  memcpy(raw + 16, raw, sizeof(int *));
  block[0] = &b[1];
  *block[2] = 1;
  *block[0] = 2;
  __ESBMC_assert(a[1] == 1 && b[1] == 2 && a[0] == 0, "copied and overwritten");
}
