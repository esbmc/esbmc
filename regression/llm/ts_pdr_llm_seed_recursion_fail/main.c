/* The check unwinds the recursive callee once, so it accepts x <= i, which a
 * second call breaks. Assumed unchecked, it hid the bug. */
#include <assert.h>
unsigned nondet_uint(void);
unsigned f(unsigned n)
{
  return n == 0 ? 0 : 1 + f(n - 1);
}
int main(void)
{
  unsigned n = nondet_uint() % 3, i = 0, x = 0;
  while (i < n)
  {
    x = x + f(nondet_uint() % 3);
    i++;
  }
  assert(x <= n);
  return 0;
}
