#include <stdlib.h>
int main()
{
  int *p = malloc(sizeof(int));
  if (!p)
    return 0;
  unsigned i = 0;
  __ESBMC_loop_invariant(i <= 2);
  while (i < 2)
  {
    free(p);
    i++;
  }
  return 0;
}
