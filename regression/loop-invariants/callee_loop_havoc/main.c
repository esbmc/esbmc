// add() sorts before main(), so its loop is converted first (esbmc#13860).
#include <assert.h>
void add(unsigned *t)
{
  int j = 0;
  __ESBMC_loop_invariant(j >= 0 && j <= 2 && *t <= 9);
  while (j < 2)
  {
    if (*t < 9)
      *t += 1;
    j++;
  }
}
int main()
{
  unsigned t = 0;
  int i = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 3 && t <= 9);
  while (i < 3)
  {
    add(&t);
    i++;
  }
  assert(t <= 9);
}
