#include <stdio.h>
#include <stdlib.h>

int main(void)
{
  int y = 7, *p = malloc(sizeof(int)), *q = &y;
  if (!p)
    return 0;
  for (int i = 0; i < 5; i++)
  {
    int *t = p;
    p = q;
    q = t;
  }
  sscanf("9", "%d", p);
  __ESBMC_assert(y == 7, "p points to y after an odd number of swaps");
  return 0;
}
