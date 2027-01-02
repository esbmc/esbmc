// snprintf writes inside b only, so x keeps its value.
#include <stdio.h>

int main(void)
{
  char b[4] = "0";
  int x = 0;
  unsigned i = 0;
  while (1)
  {
    if (i == 10)
      snprintf(b, sizeof b, "%d", 7);
    if (i == 20)
      __ESBMC_assert(x == 0, "x is unchanged");
    i++;
  }
  return 0;
}
