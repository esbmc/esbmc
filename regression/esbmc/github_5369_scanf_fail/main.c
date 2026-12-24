/* scanf writes through its argument even where symex resolves it to no object
 * (#5369). */
#include <assert.h>
#include <stdio.h>

unsigned long nondet_ulong(void);

int main(void)
{
  int *p = (int *)nondet_ulong();
  int a = *p;
  scanf("%d", p);
  int b = *p;
  assert(a == b);
  return 0;
}
