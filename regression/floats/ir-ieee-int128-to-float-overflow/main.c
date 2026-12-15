/* 2^128 - 2^64 exceeds FLT_MAX + ulp/2: it rounds to infinity to nearest and
 * to FLT_MAX toward zero (IEEE 754-2019 7.4). */
#include <assert.h>
#include <fenv.h>
#include <float.h>
#include <math.h>

unsigned __int128 nondet_u128(void);

int main(void)
{
  unsigned __int128 x = nondet_u128();
  __ESBMC_assume(x == (unsigned __int128)0xFFFFFFFFFFFFFFFFull << 64);
  float n = (float)x;
  assert(isinf(n) && n == INFINITY);
  fesetround(FE_TOWARDZERO);
  float z = (float)x;
  fesetround(FE_TONEAREST);
  assert(z == FLT_MAX);
  return 0;
}
