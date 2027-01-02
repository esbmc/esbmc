/* A write to a field of an address-taken struct, which symex splits into its
 * fields, may be to the unresolvable location (#5369). */
#include <assert.h>

struct pair
{
  int x;
  int y;
};
unsigned long nondet_ulong(void);

int main(void)
{
  struct pair s = {0, 0};
  struct pair *q = &s;
  int *p = (int *)nondet_ulong();
  int a = *p;
  s.x = 5;
  assert(a == *p);
  return q->y;
}
