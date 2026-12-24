/* A nondet_ function without a body may fill the buffer it is passed (#5369).
 */
#include <assert.h>

unsigned long nondet_ulong(void);
void nondet_fill(int *);

int main(void)
{
  int *p = (int *)nondet_ulong();
  int a = *p;
  nondet_fill(p);
  assert(a == *p);
  return 0;
}
