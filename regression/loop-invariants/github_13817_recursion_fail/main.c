#include <stdlib.h>
int *p;
void f(int d)
{
  if (d == 0)
  {
    free(p);
    return;
  }
  unsigned i = 0;
  __ESBMC_loop_invariant(i <= 1);
  while (i < 1)
  {
    f(0);
    i++;
  }
}
int main()
{
  p = malloc(sizeof(int));
  if (!p)
    return 0;
  *p = 4;
  f(1);
  return *p;
}
