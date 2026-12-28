#include <stdlib.h>
unsigned nondet_uint();
int main()
{
  unsigned i = 0;
  __ESBMC_loop_invariant(i <= 3);
  while (i < 3)
  {
    int *p = malloc(sizeof(int));
    i++;
  }
  return 0;
}
