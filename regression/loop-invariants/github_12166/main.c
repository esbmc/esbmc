/* GitHub #12166: an invariant that records the loop's writes proves what it
 * stored in the heap object. */
#include <stdlib.h>

int main(void)
{
  int *p = calloc(4, sizeof(int));
  if (!p)
    return 0;
  unsigned i = 0, j;
  __ESBMC_loop_invariant(i <= 4 && __ESBMC_forall(&j, !(j < i) || p[j] == 1));
  while (i < 4)
  {
    p[i] = 1;
    i++;
  }
  __ESBMC_assert(p[3] == 1, "p[3] is 1");
  free(p);
  return 0;
}
