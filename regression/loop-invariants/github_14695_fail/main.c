// The second iteration reads the '7' that sprintf stored in b.
#include <assert.h>
#include <stdio.h>

int main(void)
{
  char b[4] = "0";
  int i = 0, bad = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 5 && bad == 0);
  while (i < 5)
  {
    if (b[0] != '0')
      bad = 1;
    sprintf(b, "%d", 7);
    i++;
  }
  assert(bad == 0);
  return 0;
}
