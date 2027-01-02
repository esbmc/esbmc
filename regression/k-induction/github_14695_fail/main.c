// sprintf stores '7' in b, which the inductive step must havoc.
#include <stdio.h>

int main(void)
{
  char b[4] = "0";
  unsigned i = 0;
  while (1)
  {
    if (i == 10)
      sprintf(b, "%d", 7);
    if (i == 20)
      __ESBMC_assert(b[0] == '0', "b is unchanged");
    i++;
  }
  return 0;
}
