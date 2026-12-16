/* GitHub #12166: the loop writes p[3], so past the invariant it is havocked
 * and the claim that it still holds 0 is not proved. */
#include <stdlib.h>

int main(void)
{
  int *p = calloc(4, sizeof(int));
  if (!p)
    return 0;
  unsigned i = 0;
  __ESBMC_loop_invariant(i <= 4);
  while (i < 4)
  {
    p[i] = 1;
    i++;
  }
  __ESBMC_assert(p[3] == 0, "p[3] still 0");
  free(p);
  return 0;
}
