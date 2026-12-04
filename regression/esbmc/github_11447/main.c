/* #11447: the object *p names is chosen at the call, before f changes p. */
#include <assert.h>
int nondet_int(void);
int a, b, c;
int *p;
int f(void)
{
  p = &b;
  return 1;
}
int main(void)
{
  int choose_c = nondet_int();
  p = choose_c ? &c : &a;
  *p = f();
  assert(!(choose_c && a == 1));
  return 0;
}
