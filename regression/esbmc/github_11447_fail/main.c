#include <assert.h>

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
  assert(b == 0);
  return 0;
}
