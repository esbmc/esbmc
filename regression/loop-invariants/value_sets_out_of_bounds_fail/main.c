#include <assert.h>
int a[3];
int main(void)
{
  int *p = a;
  int i = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 5 && __ESBMC_same_object(p, a));
  while (i < 5)
  {
    *p = 1; // out of bounds at i == 3
    p++;
    i++;
  }
  return 0;
}
