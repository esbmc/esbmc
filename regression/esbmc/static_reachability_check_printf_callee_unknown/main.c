#include <stdio.h>

void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}

static int print(int *p)
{
  return printf("abc%n", p);
}

int main(void)
{
  int x = 0;
  print(&x);
  if (x)
    reach_error();
  return 0;
}
