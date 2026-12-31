#include <assert.h>
int nondet_int(void);
int x, y;
struct S { int *p; };
struct S ga[2];
int main(void)
{
  ga[0].p = &x;
  ga[1].p = &y;
  int i = nondet_int() & 1;
  int *p = ga[i].p;
  *p = 1;
  assert(x == !i && y == i);
}
