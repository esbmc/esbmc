#include <stdio.h>

void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
int nondet_int(void);

int main(void)
{
  int x = 0;
  int (*read)(const char *, ...) = scanf;
  read("%d", &x);
  if (x)
    reach_error();
  return 0;
}
