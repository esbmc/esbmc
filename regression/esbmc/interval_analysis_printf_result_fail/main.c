#include <stdio.h>

void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}

int main(void)
{
  int x = 0;
  int n = printf("abc%n", &x);
  if (x)
    reach_error();
  return 0;
}
