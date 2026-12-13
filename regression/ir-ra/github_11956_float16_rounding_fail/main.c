#include <assert.h>

_Float16 nondet_f16(void);

int main(void)
{
  _Float16 x = nondet_f16();
  __ESBMC_assume(x == (_Float16)2048);
  assert(x + (_Float16)1 != x); /* 2049 rounds to 2048 */
  return 0;
}
