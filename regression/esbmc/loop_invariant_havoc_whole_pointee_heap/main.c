/* The loop overwrites b[3] on the heap, so the claim must not pass: the cut
 * havocs the whole object the store reaches, not one element. */
#include <stdlib.h>
void fill(char *buf)
{
  unsigned i = 0;
  __ESBMC_loop_invariant(i <= 4);
  while (i < 4)
  {
    buf[i] = 1;
    ++i;
  }
}
int main(void)
{
  char *b = malloc(4);
  if (!b)
    return 0;
  b[3] = 0;
  fill(b);
  __ESBMC_assert(b[3] == 0, "heap element overwritten by the loop");
  return 0;
}
