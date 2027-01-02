// The object written is allocated in the iteration, so there is nothing to havoc
// at the loop head.
#include <stdlib.h>
int main(void)
{
  int i = 0, s = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 3);
  while (i < 3)
  {
    int *p = malloc(sizeof(int));
    if (!p)
      return 0;
    *p = i;
    s += *p;
    i++;
  }
  __ESBMC_assert(s == 4, "sum");
}
