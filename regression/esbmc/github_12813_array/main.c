/* A pointer written through an array member keeps both targets (#12813) */
#include <assert.h>

struct S
{
  int *a[1];
};
int nondet_int(void);

int main()
{
  int x = 1, y = 2, z = 3;
  int *p = &x;
  struct S v;
  v.a[0] = nondet_int() ? &y : &z;
  *(struct S *)&p = v;
  *p = 6;
  assert(x == 1 && (y == 6) != (z == 6));
}
