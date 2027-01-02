#include <assert.h>
unsigned nondet_uint(void);
int main()
{
  unsigned x = nondet_uint();
  assert(__builtin_clz(x) >= 0);
  return 0;
}
