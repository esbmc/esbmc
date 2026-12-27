/* #12005: the path through a target with no body joins the other targets' paths. */
#include <assert.h>

int nondet_int(void);
int get(int *p);
int def_get(int *p)
{
  *p = 8;
  return 8;
}

int main(void)
{
  int (*f)(int *) = nondet_int() ? get : def_get;
  int x = 7;
  int r = f(&x);
  assert(r == 8);
  return 0;
}
