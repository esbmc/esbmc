/* Two reads of one location through a pointer the value-set cannot resolve,
 * with no write between them, must agree (#5369). --no-pointer-check keeps the
 * unresolvable dereference itself from being reported, which would mask the
 * assertion. */
#include <assert.h>

unsigned long nondet_ulong(void);

int main(void)
{
  int *p = (int *)nondet_ulong();
  int a = *p;
  int b = *p;
  assert(a == b);
  return 0;
}
