#include <assert.h>
int main()
{
  int a[4] = {0}, i = 0, k;
  __ESBMC_loop_invariant(i >= 0 && i <= 3);
  while (i < 3)
  {
    k = i;
    int *p = &a[k];
    *p = 1;
    i++;
  }
  assert(i == 3);
}
