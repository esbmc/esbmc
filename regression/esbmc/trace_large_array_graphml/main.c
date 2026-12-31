#include <string.h>
int zero[1UL << 38];
char ones[1UL << 40];
int nondet_int(void);

int main(void)
{
  memset(ones, 1, sizeof ones);
  int x = nondet_int();
  zero[1] = x;
  __ESBMC_assert(zero[1] == x && ones[5] == 1, "stored values");
  return 0;
}
