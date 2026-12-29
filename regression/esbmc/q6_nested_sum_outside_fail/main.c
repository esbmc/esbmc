#include <stdint.h>
int g[4], h[4];
int main(void)
{
  for (int k = 0; k < 4; k++)
  {
    g[k] = k + 1;
    h[k] = 100;
  }
  unsigned int i = __VERIFIER_nondet_uint();
  __ESBMC_assume(i < 4);
  /* each term alone stays inside g; their sum may land in h */
  int s = *(int *)((uintptr_t)g + 4 * i + 12);
  __ESBMC_assert(s != 100, "h can be picked");
  return 0;
}
