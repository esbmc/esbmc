#include <assert.h>
unsigned nondet_uint(void);
int main()
{
  unsigned x = nondet_uint();
  __CPROVER_assume(x != 0);
  assert(__builtin_clz(x) + __builtin_ctz(x) <= 31);
  return 0;
}
