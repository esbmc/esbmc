#include <assert.h>
int nondet_int(void);
int y;
struct S
{
  int *p;
};
union U
{
  struct S s;
  int *a[1];
};
union U ga[2];
int main(void)
{
  ga[0].a[0] = &y;
  ga[1].a[0] = &y;
  int *p = ga[nondet_int() & 1].s.p;
  *p = 1;
  assert(y == 1);
}
