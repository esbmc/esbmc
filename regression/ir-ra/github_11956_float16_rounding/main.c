#include <assert.h>

_Float16 nondet_f16(void);

int main(void)
{
  _Float16 x = nondet_f16();
  __ESBMC_assume(x == (_Float16)2);
  _Float16 y = x + (_Float16)1;
  assert(y > x && y < (_Float16)4);
  return 0;
}
