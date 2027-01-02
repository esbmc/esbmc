/* #12005: a function-pointer call to a function with no body writes only what it may reach. */
#include <assert.h>

int nondet_int(void);
void peek(const int *p);
void set(int *p);
void def_set(int *p)
{
  *p = 8;
}

int main(void)
{
  int x = 7, y = 7;
  void (*g)(const int *) = peek;
  g(&x);
  assert(x == 7);
  void (*f)(int *) = nondet_int() ? set : def_set;
  f(&y);
  if (f == def_set)
    assert(y == 8);
  return 0;
}
