#include <assert.h>
#include <math.h>

unsigned __int128 nondet_u128(void);

int main(void)
{
  unsigned __int128 x = nondet_u128();
  __ESBMC_assume(x == (unsigned __int128)0xFFFFFFFFFFFFFFFFull << 64);
  float f = (float)x;
  assert(f < INFINITY);
  return 0;
}
