#include <assert.h>
int a[10];
int main(void)
{
  int *p = a;
  int i = 0;
  __ESBMC_loop_invariant(
    i >= 0 && i <= 5 && __ESBMC_same_object(p, a) && p <= a + 1);
  while (i < 5)
  {
    p++;
    i++;
  }
  assert(p <= a + 1); // p == a + 5
  return 0;
}
