#include <assert.h>
unsigned nondet_uint(void);
int main()
{
  unsigned x = nondet_uint();
  int a = x ? __builtin_clz(x) : 32;
  int b = x && __builtin_ctz(x) < 4;
  int c = !x || __builtin_clz(x) < 32;
  assert(a <= 32 && b <= 1 && c);
  return 0;
}
