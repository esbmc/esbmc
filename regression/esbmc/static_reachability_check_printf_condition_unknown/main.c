#include <stdio.h>

void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}

int main(void)
{
  int x = 0;
  if (printf("abc%n", &x) < 0)
    return 0;
  if (x)
    reach_error();
  return 0;
}
