// show prints into its own buffer, so the loop leaves x alone.
#include <assert.h>
#include <stdio.h>

static void show(const int *v)
{
  char text[4];
  sprintf(text, "%d", 7);
}

int main(void)
{
  int x = 0, i = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 5);
  while (i < 5)
  {
    show(&x);
    i++;
  }
  assert(x == 0);
  return 0;
}
