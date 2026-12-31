#include <assert.h>
int nondet_int(void);
int x, y;
struct S
{
  int *p;
};
struct S ga[2];
int main(void)
{
  ga[0].p = &x;
  ga[1].p = &y;
  int *p = ga[nondet_int() & 1].p;
  *p = 1;
  assert(x + y == 1);
}
