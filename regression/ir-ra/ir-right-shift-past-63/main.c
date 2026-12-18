#include <assert.h>

int nondet_int(void);

int main(void)
{
  __int128 x = nondet_int();
  __ESBMC_assume(x >= 0 && x < 1000);
  assert(((x << 70) >> 70) == x);
  assert(((x * ((__int128)1 << 80) + 5) >> 70) == x * 1024);
  return 0;
}
