#include <stdlib.h>
int main()
{
  int *p = malloc(sizeof(int));
  if (!p)
    return 0;
  *p = 4;
  unsigned i = 0;
  __ESBMC_loop_invariant(i <= 1);
  while (i < 1)
  {
    free(p);
    i++;
  }
  return *p;
}
