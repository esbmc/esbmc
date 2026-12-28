/* Inlining removes the call to a function without a body, which may still
 * write the location (#5369). */
#include <assert.h>

unsigned long nondet_ulong(void);
void external(int *);

int main(void)
{
  int *p = (int *)nondet_ulong();
  int a = *p;
  external(p);
  assert(a == *p);
  return 0;
}
