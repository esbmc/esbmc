#include <assert.h>
#include <stdlib.h>
int main(void)
{
  int *p = malloc(sizeof(int)), i = 0;
  if (!p)
    return 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 5);
  while (i < 5)
  {
    if (i >= 2)
      free(p);
    i++;
  }
  assert(i == 5);
  return 0;
}
