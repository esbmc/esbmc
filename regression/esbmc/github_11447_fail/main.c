/* #11447: with p == &c at the call, c (or b) receives the result. */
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
  assert(b != 1 && c != 1);
  return 0;
}
